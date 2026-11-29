"""Prepare overlapping PTM holdout strata with shared labeled input formats.

Grouping and project/charge cap allocation are adapted from alphanovo_baselines;
materialization uses AlphaNovo's existing converters and shared entry mapping:
https://github.com/BorgwardtLab/alphanovo_baselines/blob/7b281597ab7add9c94dd37a7f551134eea0bbcda/integration/experiments/benchmark/build_ptm_holdout_cell.py
"""

import hashlib
import json
import random
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyarrow as pa
import typer
import yaml
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphanovo.peptides import modification_metadata
from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils.logging import configure_logging
from experiments.benchmark.prepare import write_prepared_inputs
from experiments.benchmark.staging import normalize_species
from scripts.preprocessing.convert_hdf_arrow import arrow_to_hdf

app = typer.Typer(add_completion=False)

_ALPHABET = Alphabet()
_MODIFICATION_MASSES = _ALPHABET.masses
_METAPTCM_MODIFICATION_NAMES = {"GlyGly@K": "GG@K", "Gluratylation@K": "Glutarylation@K"}

#: Modification tokens the alphabet declares, without their brackets.
MODIFICATION_TOKENS: frozenset[str] = frozenset(
    name.strip("[]") for name in _MODIFICATION_MASSES if name.startswith("[")
)

#: Share the scorer's mass-equivalence map when grouping strata.
_EQUIVALENCES: dict[str, str] = {
    token.strip("[]"): representative.strip("[]")
    for token, representative in _ALPHABET.mass_equivalences.items()
    if token.startswith("[")
}

#: Bare-residue equivalents cannot define a distinct mass-scored modification stratum.
UNMEASURABLE_TOKENS: dict[str, str] = {
    token: representative
    for token, representative in _EQUIVALENCES.items()
    if representative not in MODIFICATION_TOKENS
}

#: Group strata without rewriting reference annotations: isobaric tokens can name different residues.
ISOBARIC_MERGES: dict[str, str] = {
    token: representative for token, representative in _EQUIVALENCES.items() if representative in MODIFICATION_TOKENS
}

#: Punctuation interferes with job identifiers, overrides and native spectrum titles.
SLUG_PATTERN = re.compile(r"^[a-z0-9_]+$")

#: `normalize_species` strips these, so a slug ending in one would not round-trip.
FORBIDDEN_SLUG_SUFFIXES = ("_predictions", "_reverse_false", "_default")


def canonical_token(token: str) -> str | None:
    """Resolve a modification token to the stratum that owns it.

    Returns ``None`` for a modification isobaric with a bare amino acid, since
    mass-based scoring cannot distinguish them.

    Example
    -------
    >>> from experiments.benchmark.build_ptm_holdout import canonical_token
    >>> canonical_token("Acetyl@Protein_N-term")
    'Acetyl@Any_N-term'
    >>> canonical_token("Phospho@S")
    'Phospho@S'
    >>> canonical_token("Deamidated@N") is None
    True
    """
    if token in UNMEASURABLE_TOKENS:
        return None
    return ISOBARIC_MERGES.get(token, token)


def stratum_slug(token: str) -> str:
    """Reduce a modification token to a filesystem- and pipeline-safe stratum name.

    Example
    -------
    >>> from experiments.benchmark.build_ptm_holdout import stratum_slug
    >>> stratum_slug("Dimethyl:2H(4)13C(2)@Any_N-term")
    'dimethyl_2h_4_13c_2_any_n_term'
    >>> stratum_slug("Gln->pyro-Glu@Q^Any_N-term")
    'gln_pyro_glu_q_any_n_term'
    """
    slug = re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", token.lower())).strip("_")
    if not SLUG_PATTERN.match(slug):
        raise ValueError(f"slug {slug!r} for token {token!r} escapes [a-z0-9_]")
    if normalize_species(slug) != slug:
        raise ValueError(f"slug {slug!r} is not a normalize_species fixed point")
    if slug.endswith(FORBIDDEN_SLUG_SUFFIXES):
        raise ValueError(f"slug {slug!r} ends in a suffix normalize_species strips")
    return slug


def parse_psm_tokens(mods: str, mod_sites: str, sequence: str) -> list[tuple[str, int]]:
    """Return a PSM's ``(token, site)`` pairs with AlphaBase spellings.

    Reject missing or unknown modifications, invalid sites and multiple modifications
    at one site. :func:`canonical_token` groups isobaric tokens into strata.
    """
    if not mods:
        raise ValueError(f"unmodified PSM in a PTM holdout: {sequence!r}")
    tokens = mods.split(";")
    sites = mod_sites.split(";")
    if len(tokens) != len(sites):
        raise ValueError(f"{sequence!r}: {len(tokens)} modifications but {len(sites)} sites")

    resolved: list[tuple[str, int]] = []
    seen: set[int] = set()
    for name, site_text in zip(tokens, sites, strict=True):
        token = modification_metadata(_METAPTCM_MODIFICATION_NAMES.get(name, name)).name
        if f"[{token}]" not in _MODIFICATION_MASSES:
            raise ValueError(f"{sequence!r}: unknown modification {token!r}")
        site = int(site_text)
        if site < -1 or site > len(sequence):
            raise ValueError(f"{sequence!r}: modification site {site} outside -1..{len(sequence)}")
        if site in seen:
            raise ValueError(f"{sequence!r}: two modifications share site {site}")
        seen.add(site)
        resolved.append((token, site))
    return resolved


def stratum_tokens(pairs: list[tuple[str, int]]) -> set[str]:
    """Return the strata this PSM belongs to, dropping tokens that are not measurable."""
    strata = set()
    for token, _ in pairs:
        representative = canonical_token(token)
        if representative is not None:
            strata.add(representative)
    return strata


def allocate_cap(
    groups: dict[tuple[str, int], list[int]],
    cap: int,
    rng: random.Random,
) -> list[int]:
    """Sample at most ``cap`` PSM indices by source project and charge.

    Allocate each group's quota in proportion to its PSM count using the
    largest-remainder method, with ties broken by group key. Small groups may
    receive no PSMs.

    Parameters
    ----------
    groups : dict
        PSM indices keyed by source project and charge.
    cap : int
        Maximum PSM entries sampled per stratum.
    rng : random.Random
        Random generator for sampling within each group.

    Returns
    -------
    list[int]
        Selected indices in source order.
    """
    assert cap > 0, "the stratum cap must retain PSMs"
    total = sum(len(rows) for rows in groups.values())
    if total <= cap:
        return sorted(index for rows in groups.values() for index in rows)

    exact = {key: len(rows) * cap / total for key, rows in groups.items()}
    quota = {key: min(int(value), len(groups[key])) for key, value in exact.items()}
    remaining = cap - sum(quota.values())
    order = sorted(groups, key=lambda key: (-(exact[key] - quota[key]), key))
    for key in order:
        if remaining <= 0:
            break
        if quota[key] < len(groups[key]):
            quota[key] += 1
            remaining -= 1

    drawn: list[int] = []
    for key in sorted(groups):
        rows = sorted(groups[key])
        drawn.extend(rows if quota[key] >= len(rows) else rng.sample(rows, quota[key]))
    return sorted(drawn)


def _stratum_rng(seed: int, slug: str) -> random.Random:
    """Per-stratum RNG derived from the run seed, so one stratum's draw cannot shift another's."""
    digest = hashlib.blake2b(f"{seed}:{slug}".encode(), digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))  # noqa: S311 - subsampling only, not cryptographic


def _observed_precursors(table: pa.Table) -> np.ndarray:
    """Require measured precursor masses for labelled inference spectra."""
    if "precursor_mz_observed" not in table.column_names:
        raise ValueError("labelled Arrow spectra require precursor_mz_observed for inference")
    precursors = np.asarray(table.column("precursor_mz_observed").to_pylist(), dtype=np.float64)
    if not np.all(np.isfinite(precursors) & (precursors > 0)):
        raise ValueError("precursor_mz_observed must be finite and positive for every Arrow spectrum")
    return precursors


def _observed_charges(table: pa.Table) -> np.ndarray:
    """Validate supplied acquisition charges while retaining missing and zero values."""
    if "charge_observed" not in table.column_names:
        raise ValueError("labelled Arrow spectra require charge_observed from the acquisition for inference")
    charges = np.asarray(table.column("charge_observed").to_pylist(), dtype=np.float64)
    if not np.all(np.isnan(charges) | (np.isfinite(charges) & (charges >= 0) & (charges == np.floor(charges)))):
        raise ValueError("charge_observed must be missing or a nonnegative integer for every Arrow spectrum")
    return charges


def _write_arrow(table: pa.Table, directory: Path) -> Path:
    """Write one stratum as a single IPC-stream shard, the form ``arrow_to_hdf`` reads."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "data-00000-of-00001.arrow"
    with path.open("wb") as handle, pa.ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)
    return path


def load_source(source: Path) -> pa.Table:
    """Concatenate every Arrow shard of the holdout subset into one table."""
    shards = sorted(source.glob("data-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"no Arrow shards in {source}")
    tables = []
    for shard in shards:
        with pa.memory_map(str(shard), "rb") as handle:
            tables.append(pa.ipc.open_stream(handle).read_all())
    table = pa.concat_tables(tables)
    _observed_precursors(table)
    _observed_charges(table)
    logger.info(f"loaded {table.num_rows:,} PSM entries from {len(shards)} shards in {source}")
    return table


def plan_strata(
    table: pa.Table,
) -> tuple[dict[str, dict[tuple[str, int], list[int]]], dict[str, str], pa.Table]:
    """Assign every PSM to each stratum it belongs to without changing its reference chemistry.

    Parameters
    ----------
    table : pyarrow.Table
        Holdout PSM entries with complete labels, project names and charges.

    Returns
    -------
    tuple[dict, dict, pyarrow.Table]
        Per-stratum project/charge memberships, display-token names and the
        source table with AlphaBase spellings for reference modifications.
    """
    sequences = table.column("sequence").to_pylist()
    mods = table.column("mods").to_pylist()
    mod_sites = table.column("mod_sites").to_pylist()
    projects = table.column("metadata_project_name").to_pylist()
    charges = table.column("charge").to_pylist()

    strata: dict[str, dict[tuple[str, int], list[int]]] = defaultdict(lambda: defaultdict(list))
    display: dict[str, str] = {}
    for row in range(table.num_rows):
        pairs = parse_psm_tokens(mods[row], mod_sites[row], sequences[row])
        mods[row] = ";".join(token for token, _ in pairs)
        group = (projects[row], 0 if pd.isna(charges[row]) else int(charges[row]))
        for token in stratum_tokens(pairs):
            slug = stratum_slug(token)
            display[slug] = token
            strata[slug][group].append(row)

    logger.info(
        f"planned {len(strata)} strata over {table.num_rows:,} PSMs; "
        f"{len(UNMEASURABLE_TOKENS)} tokens excluded as mass-identical to a bare residue"
    )
    field = table.schema.field("mods")
    table = table.set_column(table.schema.get_field_index("mods"), field, pa.array(mods, type=field.type))
    return dict(strata), display, table


def _materialize(  # noqa: PLR0913 - cohort identity and statistical selection are explicit
    table: pa.Table,
    strata: dict[str, dict[tuple[str, int], list[int]]],
    display: dict[str, str],
    destination: Path,
    *,
    dataset: str,
    cap: int,
    psms_min: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    projects = table.column("metadata_project_name").to_pylist()
    references_all, mappings_all, manifest = [], [], []
    for slug, groups in sorted(strata.items()):
        available = sum(len(indices) for indices in groups.values())
        projects_available = Counter(projects[index] for indices in groups.values() for index in indices)
        record = {
            "stratum": slug,
            "modification": display[slug],
            "psm_entries_available": available,
            "psms_emitted": 0,
            "built": available >= psms_min,
            "top_project": projects_available.most_common(1)[0][0],
            "n_projects": len(projects_available),
            "n_projects_sampled": 0,
        }
        if record["built"]:
            drawn = allocate_cap(groups, cap, _stratum_rng(seed, slug))
            subset = table.take(pa.array(drawn, type=pa.int64()))
            for name, values in (("precursor_mz", _observed_precursors(subset)), ("charge", _observed_charges(subset))):
                subset = subset.set_column(subset.schema.get_field_index(name), name, pa.array(values))
            with tempfile.TemporaryDirectory(dir=destination) as scratch:
                directory = Path(scratch)
                _write_arrow(subset, directory / "arrow")
                arrow_to_hdf(directory / "arrow", directory / "spectra.hdf")
                library = SpecLibFlat()
                library.load_hdf(str(directory / "spectra.hdf"))
                references, mapping = write_prepared_inputs(
                    library,
                    destination / dataset / slug,
                    dataset=dataset,
                    species=slug,
                    name=slug,
                    excluded_backbones=set(),
                    seen_psms=set(),
                    rt_unit="minutes",
                )
            references_all.append(references)
            mappings_all.append(mapping)
            record["psms_emitted"] = len(references)
            record["n_projects_sampled"] = len({projects[index] for index in drawn})
            logger.info("{}: retained {} PSMs from {} sampled entries", slug, len(references), len(drawn))
        manifest.append(record)
    if not references_all:
        raise ValueError("no PTM strata meet the configured minimum PSM count")
    return (
        pd.concat(references_all, ignore_index=True),
        pd.concat(mappings_all, ignore_index=True),
        pd.DataFrame(manifest),
    )


def prepare_holdout(  # noqa: PLR0913 - preserve explicit population and selection controls
    source: Path,
    output_root: Path,
    *,
    dataset: str,
    cap: int,
    psms_min: int,
    seed: int,
) -> pd.DataFrame:
    """Write labeled PTM strata and their prepared reference and mapping tables.

    Parameters
    ----------
    source : pathlib.Path
        Arrow holdout shards with complete labels and acquisition metadata.
    output_root : pathlib.Path
        Fresh output directory.
    dataset : str
        Benchmark name recorded in standardized identities.
    cap, psms_min, seed : int
        Per-stratum sampling cap, minimum available PSM entries and random seed.
        Sampling precedes exact-PSM deduplication, preserving the original cohort.

    Returns
    -------
    pandas.DataFrame
        Stratum manifest with available PSM entries and retained PSM counts.
    """
    assert cap > 0
    assert psms_min > 0
    if output_root.exists():
        raise FileExistsError(output_root)
    table = load_source(source)
    strata, display, table = plan_strata(table)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_root.name}-", dir=output_root.parent) as scratch:
        destination = Path(scratch)
        references, mapping, manifest = _materialize(
            table, strata, display, destination, dataset=dataset, cap=cap, psms_min=psms_min, seed=seed
        )
        mapping["native_path"] = mapping["native_path"].map(
            lambda path: str(output_root.resolve() / Path(path).relative_to(destination.resolve()))
        )
        references.to_parquet(destination / "references.parquet", index=False)
        mapping.to_parquet(destination / "input_mapping.parquet", index=False)
        manifest.to_csv(destination / "manifest.csv", index=False)
        entries = [
            {"path": "references.parquet", "dataset": dataset, "species": species}
            for species in references.species.unique()
        ]
        (destination / "references.yaml").write_text(yaml.safe_dump({"references": entries}, sort_keys=False))
        summary = {
            "source": str(source),
            "source_psm_entries": table.num_rows,
            "cap": cap,
            "min_psms": psms_min,
            "seed": seed,
            "isobaric_merges": ISOBARIC_MERGES,
            "unmeasurable_tokens": UNMEASURABLE_TOKENS,
            "strata_planned": len(strata),
            "strata_built": int(manifest.built.sum()),
            "psms": len(references),
            "spectra": len(references.drop_duplicates(["source_file", "source_spectrum_id"])),
        }
        (destination / "metadata.json").write_text(json.dumps(summary, indent=2) + "\n")
        destination.rename(output_root)
    assert manifest.psms_emitted.sum() == len(references)
    return manifest


@app.command()
def build(  # noqa: PLR0913 - explicit CLI selection settings
    source: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    output_root: Annotated[Path, typer.Argument()],
    dataset: str = "ptm_holdout",
    cap: int = 5000,
    min_psms: int = 3,
    seed: int = 42,
) -> None:
    """Prepare capped PTM strata in a fresh benchmark directory."""
    configure_logging(output_root.with_suffix(".log"))
    prepare_holdout(source, output_root, dataset=dataset, cap=cap, psms_min=min_psms, seed=seed)


if __name__ == "__main__":
    app()
