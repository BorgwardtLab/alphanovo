"""Build a per-modification benchmark cell from the v0.8.3 PTM holdout Arrow subset.

The benchmark suite fans out over a "species" axis: one HDF for AlphaNovo, one MGF for every
competitor, one metrics row and one PSM shard per name. This builder reuses that axis for
modifications, so a per-PTM arm needs no new scoring, bootstrap or PR-curve plumbing — each
stratum is one modification and behaves exactly like a species.

Why this is a sibling of ``build_five_v083_deleaked`` rather than a parameterization of it: that
module pins ``_EXPECTED_TOTAL_SPECTRA`` and ``_EXPECTED_SPECIES_COUNTS`` as literals and
``_validate_results`` hard-fails on anything else, by design — it attests one published cell. The
transactional publish, the refuse-to-overwrite rule and the count manifest are worth copying; the
five-species arithmetic is not.

Three properties the rest of the suite silently depends on:

* **Slugs are ``[a-z0-9_]`` only.** A modification name carries ``:``, ``(``, ``)``, ``[``, ``]``,
  ``,``, ``.``, ``>`` and ``^``, and each one breaks something concrete downstream — ``:`` the
  colon-delimited SLURM job id, the brackets and comma the Hydra override *value* grammar, ``,`` the
  ``TITLE=Index=N,SourceFile=X`` convention, ``.`` RNoVA's title-dot-split fallback. The slug is
  also a fixed point of :func:`experiments.benchmark.staging.normalize_species`, which every read
  path applies, so the on-disk name and the name in ``master_table.csv`` are the same string.
* **Isobaric tokens share strata here, and the merge map is the alphabet's own.**
  ``Alphabet.mass_equivalences`` collapses every exactly-isobaric token (4 dp) onto one
  representative and ``Alphabet._decode_to_mass_equivalent`` already applies it at scoring time,
  so a builder that split them would emit two strata the scorer cannot tell apart —
  ``Pro->(2S,4R)-4-fluoroproline`` and ``Pro->(2S,4S)-4fluoroproline`` are one measurement, not two.
  The source annotation itself remains unchanged because isobaric full-residue tokens can name
  different base residues. Deriving the grouping from that map rather than a hand-written list is
  what keeps the builder and scorer from drifting when the alphabet changes.
* **A token isobaric with a bare residue owns no stratum at all.** Deamidation of asparagine *is*
  aspartate to within 1e-5 Da, so "Deamidated@N recall" would be aspartate recall — unanswerable
  for every model, not just AlphaNovo. Those tokens stay in the MGF, because the PSM is real, but
  they are dropped from the stratum axis and recorded in ``metadata.json``.
* **Strata overlap.** A PSM carrying three modifications is emitted into three strata. That is what
  "recall on phosphopeptides" means, and it is why the manifest publishes per-stratum counts rather
  than a partition.

Example
-------
>>> from experiments.benchmark.build_ptm_holdout_cell import canonical_token, stratum_slug
>>> canonical_token("GlyGly@K")
'GG@K'
>>> stratum_slug("Pro->(2S,4R)-4-fluoroproline@P")
'pro_2s_4r_4_fluoroproline_p'
"""

import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils.converters.speclib_to_mgf import format_sequence_with_mods
from experiments.benchmark.staging import normalize_species
from scripts.preprocessing.convert_hdf_arrow import arrow_to_hdf

app = typer.Typer(add_completion=False, help=__doc__)

_ALPHABET = Alphabet()
_MODIFICATION_MASSES = _ALPHABET.masses

#: Modification tokens the alphabet declares, without their brackets.
MODIFICATION_TOKENS: frozenset[str] = frozenset(
    name.strip("[]") for name in _MODIFICATION_MASSES if name.startswith("[")
)

#: `Alphabet.mass_equivalences` maps every exactly-isobaric token (4 dp) onto one representative,
#: and `Alphabet._decode_to_mass_equivalent` already applies it at scoring time. Deriving the
#: builder's merges from the same map is what keeps a stratum from splitting across two token
#: strings the scorer cannot tell apart — a hand-maintained list drifts the moment the alphabet does.
_EQUIVALENCES: dict[str, str] = {
    token.strip("[]"): representative.strip("[]")
    for token, representative in _ALPHABET.mass_equivalences.items()
    if token.startswith("[")
}

#: Tokens whose mass equivalent is a bare amino acid, not another modification. Deamidation of N
#: *is* aspartate to within 0.00001 Da, so no mass spectrometer and no de novo model can distinguish
#: them; a "Deamidated@N recall" would really be "aspartate recall". These are excluded from the
#: stratum axis and recorded with the residue they are indistinguishable from.
UNMEASURABLE_TOKENS: dict[str, str] = {
    token: representative
    for token, representative in _EQUIVALENCES.items()
    if representative not in MODIFICATION_TOKENS
}

#: The subset that groups one modification with another on the stratum axis. It must never rewrite
#: the reference annotation: equivalent full-residue masses may have different base residues and
#: therefore different mass shifts when the MGF sequence is rendered.
ISOBARIC_MERGES: dict[str, str] = {
    token: representative for token, representative in _EQUIVALENCES.items() if representative in MODIFICATION_TOKENS
}

#: Everything outside this set breaks a downstream consumer; see the module docstring.
SLUG_PATTERN = re.compile(r"^[a-z0-9_]+$")

#: `normalize_species` strips these, so a slug ending in one would not round-trip.
FORBIDDEN_SLUG_SUFFIXES = ("_predictions", "_reverse_false", "_default")


def canonical_token(token: str) -> str | None:
    """Resolve a modification token to the stratum that owns it.

    Returns ``None`` when the token is mass-identical to a bare amino acid, which means it is not
    measurable as a modification at all and gets no stratum.

    Example
    -------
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


def parse_row_tokens(mods: str, mod_sites: str, sequence: str) -> list[tuple[str, int]]:
    """Return this PSM's original ``(token, site)`` pairs after validating them.

    An unmeasurable token keeps its own name here: the PSM still exists, the MGF must still carry
    the modification, and the scorer collapses it onto the residue itself. Only the *stratum axis*
    drops it — see :func:`canonical_token`.

    Raises rather than warns on an unknown modification or two modifications sharing a site: the
    MGF writer would silently drop one of a colliding pair, and a silently corrupted ground truth
    is worse than a failed build.
    """
    if not mods:
        raise ValueError(f"unmodified PSM in a PTM holdout: {sequence!r}")
    tokens = mods.split(";")
    sites = mod_sites.split(";")
    if len(tokens) != len(sites):
        raise ValueError(f"{sequence!r}: {len(tokens)} modifications but {len(sites)} sites")

    resolved: list[tuple[str, int]] = []
    seen: set[int] = set()
    for token, site_text in zip(tokens, sites, strict=True):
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
    """Draw at most ``cap`` row indices, proportional over source project and charge.

    Largest-remainder allocation, so the drawn subset reproduces the stratum's project/charge mix
    instead of over-representing whichever group the shard order happened to put first. Ties in the
    remainder are broken by group key, not by dict order, so the result does not depend on
    insertion order.

    Proportional means exactly that: a group holding a fraction of the stratum smaller than one
    drawn row **rounds to zero and is not sampled**. That is the correct estimator — a project
    contributing 0.02% of a stratum should contribute 0 or 1 spectra, and forcing it to 1 would
    over-weight the smallest studies. The manifest therefore reports project diversity from the
    *available* rows, not the drawn ones, so a stratum never looks less diverse than its source.
    """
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


def reindex_spectra(table: pa.Table) -> pa.Table:
    """Renumber ``spec_idx``/``_spec_idx`` to this stratum's own row order.

    ``spec_idx`` is unique only WITHIN one source raw file, and a stratum draws from many -- 149 of
    them for ``acetyl_k`` alone. Carrying the source value through gives a stratum with duplicate
    keys, and the two consumers then disagree: the MGF numbers spectra ``Index=0..n-1`` so every
    competitor sees all n, while the HDF keys on ``spec_idx`` and collapses the collisions, so
    AlphaNovo sees fewer. Measured on the first build: 5,000 MGF spectra against 4,699 unique
    ``spec_idx``, i.e. AlphaNovo scored on a 6% smaller denominator than every competitor.

    Even ``(raw_name, spec_idx)`` is not unique here (4,924 of 5,000), so the row index is the only
    sound key. It is assigned before the Arrow, HDF and MGF are written from the same table, which
    is what makes ``spec_idx == TITLE=Index=N == SCANS=N`` hold by construction.
    """
    index = pa.array(range(table.num_rows), type=pa.int64())
    for column in ("spec_idx", "_spec_idx"):
        position = table.schema.get_field_index(column)
        if position >= 0:
            table = table.set_column(position, column, index)
    return table


def _observed_precursors(table: pa.Table) -> np.ndarray:
    """Require measured precursor masses for labelled inference spectra."""
    if "precursor_mz_observed" not in table.column_names:
        raise ValueError("labelled Arrow spectra require precursor_mz_observed for inference")
    precursors = np.asarray(table.column("precursor_mz_observed").to_pylist(), dtype=np.float64)
    if not np.all(np.isfinite(precursors) & (precursors > 0)):
        raise ValueError("precursor_mz_observed must be finite and positive for every Arrow spectrum")
    return precursors


def _observed_charges(table: pa.Table) -> np.ndarray:
    """Require acquisition charges, with zero retaining common-unavailable references."""
    if "charge_observed" not in table.column_names:
        raise ValueError("labelled Arrow spectra require charge_observed from the acquisition for inference")
    charges = np.asarray(table.column("charge_observed").to_pylist(), dtype=np.float64)
    if not np.all(np.isfinite(charges) & (charges >= 0) & (charges == np.floor(charges))):
        raise ValueError("charge_observed must be a nonnegative integer for every Arrow spectrum")
    return charges.astype(np.int64)


def _write_mgf(table: pa.Table, path: Path, slug: str) -> None:
    """Write one stratum's MGF, mirroring the benchmark-suite convention (``SEQ=`` included)."""
    precursors = _observed_precursors(table)
    sequences = table.column("sequence").to_pylist()
    mods = table.column("mods").to_pylist()
    mod_sites = table.column("mod_sites").to_pylist()
    charges = _observed_charges(table)
    retention_times = table.column("rt").to_pylist()
    peak_mzs = table.column("mzs").to_pylist()
    peak_intensities = table.column("intensities").to_pylist()

    with path.open("w") as handle:
        for row in range(table.num_rows):
            handle.write("BEGIN IONS\n")
            handle.write(f"TITLE=Index={row},SourceFile={slug}\n")
            handle.write(f"SCANS={row}\n")
            handle.write(f"PEPMASS={float(precursors[row])!r}\n")
            handle.write(f"CHARGE={int(charges[row])}+\n")
            retention_time = float(retention_times[row])
            if retention_time > 0:
                handle.write(f"RTINSECONDS={retention_time * 60!r}\n")
            handle.write(f"SEQ={format_sequence_with_mods(sequences[row], mods[row], mod_sites[row])}\n")
            mz_array = np.asarray(peak_mzs[row], dtype="<f4")
            intensity_array = np.asarray(peak_intensities[row], dtype="<f4")
            handle.writelines(
                f"{float(mz)!r} {float(intensity)!r}\n" for mz, intensity in zip(mz_array, intensity_array, strict=True)
            )
            handle.write("END IONS\n\n")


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
    logger.info(f"loaded {table.num_rows:,} rows from {len(shards)} shards in {source}")
    return table


def plan_strata(
    table: pa.Table,
) -> tuple[dict[str, dict[tuple[str, int], list[int]]], dict[str, str], pa.Table]:
    """Assign every PSM to each stratum it belongs to without changing its reference chemistry.

    Returns the stratum -> (project, charge) -> row-index map, the stratum -> display-token map
    that figure tick labels read, and the original table whose modification annotations are used
    to materialize Arrow, HDF and MGF references.
    """
    sequences = table.column("sequence").to_pylist()
    mods = table.column("mods").to_pylist()
    mod_sites = table.column("mod_sites").to_pylist()
    projects = table.column("metadata_project_name").to_pylist()
    charges = table.column("charge").to_pylist()

    strata: dict[str, dict[tuple[str, int], list[int]]] = defaultdict(lambda: defaultdict(list))
    display: dict[str, str] = {}
    for row in range(table.num_rows):
        pairs = parse_row_tokens(mods[row], mod_sites[row], sequences[row])
        group = (projects[row], int(charges[row]))
        for token in stratum_tokens(pairs):
            slug = stratum_slug(token)
            display[slug] = token
            strata[slug][group].append(row)

    logger.info(
        f"planned {len(strata)} strata over {table.num_rows:,} PSMs; "
        f"{len(UNMEASURABLE_TOKENS)} tokens excluded as mass-identical to a bare residue"
    )
    return dict(strata), display, table


@app.command()
def build(  # noqa: PLR0913 - each build knob stays an explicit CLI option
    source: Path = typer.Argument(..., help="Arrow directory of the PTM holdout subset"),
    output_root: Path = typer.Argument(..., help="Cell root to create"),
    cap: int = typer.Option(5000, help="Maximum PSMs per stratum"),
    min_psms: int = typer.Option(3, help="Strata below this are recorded but not materialized"),
    seed: int = typer.Option(42, help="Subsample seed"),
    overwrite: bool = typer.Option(  # noqa: FBT001
        False,  # noqa: FBT003
        "--overwrite",
        help="Replace an existing cell root.",
    ),
) -> None:
    """Materialize the per-modification cell: one Arrow, HDF and MGF per stratum."""
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f"{output_root} exists; pass --overwrite to replace it")
        shutil.rmtree(output_root)

    table = load_source(source)
    strata, display, references = plan_strata(table)

    staging = output_root.with_name(output_root.name + ".building")
    if staging.exists():
        shutil.rmtree(staging)
    try:
        manifest, totals = _materialize(references, strata, display, staging, cap=cap, min_psms=min_psms, seed=seed)
        payload = {
            "schema_version": 1,
            "source": str(source),
            "source_rows": table.num_rows,
            "cap": cap,
            "min_psms": min_psms,
            "seed": seed,
            "isobaric_merges": ISOBARIC_MERGES,
            "unmeasurable_tokens": UNMEASURABLE_TOKENS,
            "strata_planned": len(strata),
            "strata_built": len(totals),
            "stratum_rows_emitted": sum(totals.values()),
            "manifest": manifest,
        }
        (staging / "metadata.json").write_text(json.dumps(payload, indent=1))
        staging.replace(output_root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    logger.info(
        f"built {len(totals)} strata ({sum(totals.values()):,} stratum-rows) in {output_root}; "
        f"{len(strata) - len(totals)} below --min-psms {min_psms}"
    )


def _materialize(  # noqa: PLR0913 - one stratum is identified by its data, plan and every build knob
    references: pa.Table,
    strata: dict[str, dict[tuple[str, int], list[int]]],
    display: dict[str, str],
    staging: Path,
    *,
    cap: int,
    min_psms: int,
    seed: int,
) -> tuple[list[dict], dict[str, int]]:
    """Write every eligible stratum and return the manifest rows plus emitted row counts."""
    for subdirectory in ("arrow", "hdf", "mgf"):
        (staging / subdirectory).mkdir(parents=True)

    projects_column = references.column("metadata_project_name").to_pylist()
    manifest: list[dict] = []
    totals: dict[str, int] = {}
    for slug in sorted(strata):
        groups = strata[slug]
        available = sum(len(rows) for rows in groups.values())
        built = available >= min_psms
        drawn = allocate_cap(groups, cap, _stratum_rng(seed, slug)) if built else []

        # Diversity is reported from every row the stratum HAS, not from the capped draw: a project
        # below one drawn row rounds out of the sample, and a manifest built from the draw would
        # under-report how many studies actually back the stratum.
        available_mix = Counter(projects_column[index] for rows in groups.values() for index in rows)
        row: dict[str, object] = {
            "stratum": slug,
            "modification": display[slug],
            "psms_available": available,
            "psms_emitted": len(drawn),
            "built": built,
            "projects": dict(available_mix.most_common()),
        }
        if built:
            subset = reindex_spectra(references.take(pa.array(drawn, type=pa.int64())))
            subset = subset.set_column(
                subset.schema.get_field_index("charge"), "charge", pa.array(_observed_charges(subset), type=pa.int64())
            )
            _write_arrow(subset, staging / "arrow" / slug)
            mgf_path = staging / "mgf" / f"{slug}.mgf"
            _write_mgf(subset, mgf_path, slug)
            hdf_path = staging / "hdf" / f"{slug}.hdf"
            arrow_to_hdf(staging / "arrow" / slug, hdf_path)
            row["projects_sampled"] = len(Counter(projects_column[index] for index in drawn))
            row["mgf_path"] = mgf_path.relative_to(staging).as_posix()
            row["hdf_path"] = hdf_path.relative_to(staging).as_posix()
            totals[slug] = len(drawn)
            logger.info(f"{slug}: {len(drawn):,} of {available:,} PSMs")
        manifest.append(row)

    _write_manifest(manifest, staging / "manifest.csv")
    return manifest, totals


def _write_manifest(manifest: list[dict], path: Path) -> None:
    """Write the flat manifest every downstream reader joins on, keyed by stratum slug."""
    frame = pd.DataFrame(
        [
            {
                "stratum": row["stratum"],
                "modification": row["modification"],
                "psms_available": row["psms_available"],
                "psms_emitted": row["psms_emitted"],
                "built": row["built"],
                "top_project": next(iter(row.get("projects", {})), ""),
                "n_projects": len(row.get("projects", {})),
                "n_projects_sampled": row.get("projects_sampled", 0),
            }
            for row in manifest
        ]
    )
    frame.to_csv(path, index=False)


@app.command()
def verify(cell_root: Path = typer.Argument(..., help="Built cell root to re-check")) -> None:
    """Re-check a built cell: MGF spectra == HDF rows == the manifest's emitted count, per stratum.

    Every downstream consumer joins these three on the stratum slug, and a disagreement is exactly
    the failure that produces a model scored against a denominator it never saw. This reads the
    artifacts back rather than trusting the build's own bookkeeping.
    """
    metadata = json.loads((cell_root / "metadata.json").read_text())
    manifest = pd.read_csv(cell_root / "manifest.csv")
    built = manifest[manifest["built"]]

    failures: list[str] = []
    for record in built.itertuples():
        mgf_path = cell_root / "mgf" / f"{record.stratum}.mgf"
        with mgf_path.open() as handle:
            spectra = sum(line.startswith("BEGIN IONS") for line in handle)
        speclib = SpecLibFlat()
        speclib.load_hdf(str(cell_root / "hdf" / f"{record.stratum}.hdf"), load_mod_seq=True)
        hdf_rows = len(speclib.precursor_df)
        if spectra != record.psms_emitted:
            failures.append(f"{record.stratum}: MGF {spectra} != manifest {record.psms_emitted}")
        if hdf_rows != record.psms_emitted:
            failures.append(f"{record.stratum}: HDF {hdf_rows} != manifest {record.psms_emitted}")
        if normalize_species(mgf_path.name) != record.stratum:
            failures.append(f"{record.stratum}: slug is not a normalize_species fixed point")

    emitted = int(built["psms_emitted"].sum())
    if emitted != metadata["stratum_rows_emitted"]:
        failures.append(f"manifest total {emitted} != metadata {metadata['stratum_rows_emitted']}")
    if failures:
        raise ValueError("cell verification failed:\n  " + "\n  ".join(failures))

    logger.info(
        f"{cell_root}: {len(built)} strata verified, {emitted:,} stratum-rows, "
        f"{len(manifest) - len(built)} strata below --min-psms"
    )


if __name__ == "__main__":
    app()
