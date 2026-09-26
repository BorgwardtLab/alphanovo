"""Provenance-bound biological sources and full-catalogue peptide exclusion.

Run on a compute node: reference identity checks stream the original catalogue.
Taxonomy describes sequence ancestry, not dietary origin or species-level FDR.
"""

import fcntl
import hashlib
import json
import os
from itertools import chain
from pathlib import Path
from uuid import uuid4

import pandas as pd

from experiments.metaproteomics_explorations import species_contribution
from experiments.metaproteomics_explorations.cli import _file_identity
from experiments.metaproteomics_explorations.dda_verification import REFERENCE_BASES
from experiments.metaproteomics_explorations.isobaric_taxonomy import (
    _load_taxonomy,
    _query_automaton,
    _read_fasta_partition,
    _scan_presence,
    _Taxonomy,
)

SOURCE_GROUPS = (
    ("microbial", "Bacteria / archaea"),
    ("plants", "Plants"),
    ("fungi", "Fungi"),
    ("human", "Human"),
    ("viral", "Viruses"),
    ("eukaryota", "Other eukaryotes"),
    ("unresolved", "Unresolved"),
)
_SCHEMA = "metaproteomics_anplus_sequence_sources/v1"
_TABLE = "peptide_sources.parquet"
_COMPLETION = "FIGURE_SOURCES.json"
_BATCH_SIZE = 5000
# Precedence matters: host, plants and fungi are also eukaryotes.
_ROOTS = (
    (9606, "human"),
    (33090, "plants"),
    (4751, "fungi"),
    (2, "microbial"),
    (2157, "microbial"),
    (10239, "viral"),
    (2759, "eukaryota"),
)


def _source_group(taxid: int, taxonomy: _Taxonomy) -> str:
    lineage = taxonomy.lineage(taxid)
    if lineage is not None:
        for root, group in _ROOTS:
            if root in lineage:
                return group
    return "unresolved"


def _component_identities(paths: list[Path]) -> tuple[list[dict], str]:
    """Hash each component and their byte-exact concatenation in one streaming pass."""
    concatenated = hashlib.sha256()
    identities = []
    for path in paths:
        before = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
                concatenated.update(block)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise ValueError(f"catalogue component changed during reading: {path}")
        identities.append(
            {
                "path": str(path.resolve()),
                "size": after.st_size,
                "mtime_ns": after.st_mtime_ns,
                "sha256": digest.hexdigest(),
            }
        )
    return identities, concatenated.hexdigest()


def _context(output_root: Path) -> dict:
    directory = output_root / species_contribution.DIRECTORY
    cache: dict = {}
    plan, inputs = species_contribution._load_plan(directory, cache)
    mapping_path = directory / "MAPPING.json"
    mapping = json.loads(mapping_path.read_text())
    species_contribution._validate_identity(mapping["plan"], "source mapping plan", cache, path=directory / "PLAN.json")
    if (
        mapping["schema"] != species_contribution.SCHEMA
        or mapping["producer"] != plan["producer"]
        or mapping["inputs"] != plan["inputs"]
        or inputs.get("population", {}).get("kind") != "anplus_identifications"
    ):
        raise ValueError("source annotation requires a coherent completed INPUTS/PLAN/MAPPING")
    peptide_identity = mapping["outputs"]["peptide_lca.parquet"]
    species_contribution._validate_identity(
        peptide_identity, "source peptide table", cache, path=directory / "peptide_lca.parquet"
    )
    references = inputs["references"]
    taxonomy = {name: references[name] for name in ("nodes", "names")}
    for name, identity in taxonomy.items():
        species_contribution._validate_identity(identity, f"source taxonomy {name}", cache)

    partitions, filename = REFERENCE_BASES["uhgp90"]
    if tuple(partitions) != ("microbial.faa", "human.faa", "contaminant.faa"):
        raise ValueError("unsupported canonical catalogue components; expected UHGP90 + human + cRAP")
    searches = inputs["searches"]
    canonical = searches["uhgp90_standard"]
    if not canonical or set(canonical) != set(searches["uhgp90"]):
        raise ValueError("source annotation requires matching nonempty canonical/AN search cohorts")
    backgrounds = [run["source_identity"]["files"]["background_fasta"] for run in canonical.values()]
    catalogue = backgrounds[0]
    if any(identity != catalogue for identity in backgrounds):
        raise ValueError("canonical searches do not bind one identical original catalogue")
    species_contribution._validate_identity(
        catalogue, "canonical source catalogue", cache, path=output_root / "verification" / filename
    )
    components, concatenation = _component_identities([output_root / "reference" / name for name in partitions])
    if components[0] != references["uhgp90"]:
        raise ValueError("UHGP90 component identity differs from completed mapping")
    if sum(int(part["size"]) for part in components) != catalogue["size"] or concatenation != catalogue["sha256"]:
        raise ValueError("UHGP90 + human + cRAP concatenation differs from the bound canonical catalogue")
    return {
        "producer": _file_identity(Path(__file__)),
        "scientific_producers": [
            _file_identity(Path(species_contribution.__file__).with_name(name)) for name in plan["producer"]
        ],
        "mapping": _file_identity(mapping_path),
        "inputs": plan["inputs"],
        "plan": mapping["plan"],
        "peptides": peptide_identity,
        "taxonomy": taxonomy,
        "catalogue": catalogue,
        "components": components,
        "concatenation_sha256": concatenation,
        "canonical_runs": sorted(canonical),
        "mapping_rules": inputs["mapping"],
        "population": inputs["population"],
        "source_roots": [[root, group] for root, group in _ROOTS],
    }


def _validate_table(table: pd.DataFrame) -> None:
    if list(table.columns) != ["norm", "source_group", "outside_catalogue"]:
        raise ValueError("corrupt committed source annotation columns")
    if (
        table["norm"].isna().any()
        or table["norm"].eq("").any()
        or table["norm"].duplicated().any()
        or not table["source_group"].isin(dict(SOURCE_GROUPS)).all()
        or table["outside_catalogue"].dtype != bool
    ):
        raise ValueError("corrupt committed source annotation values")


def _read_committed(directory: Path) -> tuple[dict, pd.DataFrame]:
    record = json.loads((directory / _COMPLETION).read_text())
    if record["schema"] != _SCHEMA:
        raise ValueError("unsupported source annotation schema")
    species_contribution._validate_identity(
        record["output"], "committed source annotation", {}, path=directory / _TABLE
    )
    table = pd.read_parquet(directory / _TABLE)
    _validate_table(table)
    if record["rows"] != len(table) or record["outside_catalogue_peptides"] != int(table["outside_catalogue"].sum()):
        raise ValueError("source annotation completion counts disagree")
    dependencies = record["dependencies"]
    required = {
        "producer",
        "scientific_producers",
        "mapping",
        "inputs",
        "plan",
        "peptides",
        "taxonomy",
        "catalogue",
        "components",
        "concatenation_sha256",
        "canonical_runs",
        "mapping_rules",
        "population",
        "source_roots",
    }
    if not isinstance(dependencies, dict) or set(dependencies) != required:
        raise ValueError("source annotation dependencies are missing or malformed")
    identity_keys = {"path", "size", "mtime_ns", "sha256"}
    identities = [dependencies[key] for key in ("producer", "mapping", "inputs", "plan", "peptides", "catalogue")]
    identities.extend(dependencies["scientific_producers"])
    identities.extend(dependencies["taxonomy"].values())
    identities.extend(dependencies["components"])
    if any(not isinstance(identity, dict) or set(identity) != identity_keys for identity in identities):
        raise ValueError("source annotation dependency identities are malformed")
    return record, table


def _committed(directory: Path) -> tuple[dict, pd.DataFrame] | None:
    completion = directory / _COMPLETION
    if not completion.exists():
        # A table without the last-written marker is uncommitted, never reused.
        return None
    try:
        return _read_committed(directory)
    except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
        raise ValueError(f"corrupt committed source annotations at {completion}: {exc}") from exc


def _annotations(lca: pd.DataFrame, dependencies: dict) -> pd.DataFrame:
    taxonomy = _load_taxonomy(
        Path(dependencies["taxonomy"]["nodes"]["path"]), Path(dependencies["taxonomy"]["names"]["path"])
    )
    if taxonomy.lineage(1) != (1,):
        raise ValueError("source taxonomy has no valid NCBI root")
    groups = {int(taxid): _source_group(int(taxid), taxonomy) for taxid in lca["taxid"].unique()}
    table = lca[["norm"]].reset_index(drop=True).copy()
    table["source_group"] = pd.array(lca["taxid"].map(groups), dtype="string")
    incomplete = lca["taxonomy_incomplete"].to_numpy()
    table.loc[incomplete | ~lca["uniref_hit"].to_numpy(), "source_group"] = "unresolved"
    table["outside_catalogue"] = False
    candidates = lca.loc[lca["uniref_hit"] & ~lca["uhgp90_hit"], "norm"].tolist()
    host_and_crap = [Path(part["path"]) for part in dependencies["components"][1:]]
    outside: set[str] = set()
    for start in range(0, len(candidates), _BATCH_SIZE):
        batch = candidates[start : start + _BATCH_SIZE]
        automaton = _query_automaton(batch)
        records = chain.from_iterable(_read_fasta_partition(path, 0, 1) for path in host_and_crap)
        depths = _scan_presence(automaton, records, len(batch))
        outside.update(peptide for peptide, depth in zip(batch, depths, strict=True) if depth is None)
        # Release this automaton before constructing the next (potentially large) batch.
        del automaton
    table["outside_catalogue"] = table["norm"].isin(outside)
    return table


def _publish(directory: Path, table: pd.DataFrame, dependencies: dict) -> dict:
    token = uuid4().hex
    temporary_table = directory / f".{_TABLE}.{token}.tmp"
    temporary_completion = directory / f".{_COMPLETION}.{token}.tmp"
    try:
        table.to_parquet(temporary_table, index=False)
        # The lock excludes readers; removing the old marker makes an interruption
        # between the two renames recoverable as an uncommitted generation.
        (directory / _COMPLETION).unlink(missing_ok=True)
        temporary_table.replace(directory / _TABLE)
        record = {
            "schema": _SCHEMA,
            "dependencies": dependencies,
            "output": _file_identity(directory / _TABLE),
            "rows": len(table),
            "outside_catalogue_peptides": int(table["outside_catalogue"].sum()),
        }
        with temporary_completion.open("w") as handle:
            handle.write(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary_completion.replace(directory / _COMPLETION)
        return record
    finally:
        temporary_table.unlink(missing_ok=True)
        temporary_completion.unlink(missing_ok=True)


def _bound_frame(lca: pd.DataFrame, dependencies: dict) -> None:
    original = pd.read_parquet(dependencies["peptides"]["path"])
    if (
        lca["norm"].duplicated().any()
        or len(lca) != len(original)
        or set(lca["norm"]) != set(original["norm"])
        or not set(original).issubset(lca)
    ):
        raise ValueError("source annotation requires the complete bound peptide population")
    supplied = lca.set_index("norm").reindex(original["norm"])
    expected = original.set_index("norm")
    if not supplied[list(expected)].equals(expected):
        raise ValueError("supplied LCA values differ from the completed scientific peptide table")
    for name in ("uniref_hit", "uhgp90_hit", "taxonomy_incomplete", "catalogue", "appended"):
        if name not in original or original[name].dtype != bool:
            raise ValueError(f"source annotation requires boolean {name}")


def annotate_sources(output_root: Path, lca: pd.DataFrame) -> pd.DataFrame:
    """Add sources under the AN+ depth-two sequence model only.

    This distinct scientific model cannot certify spectrum-constrained Figure 5
    attribution or exclusion. The anchor workflow instead uses every owner's
    precursor windows in ``outputs.anchor_figure_catalogue``.

    Preserve the supplied scientific columns, row order and index. Source groups
    follow common ancestry, including TaxID 10239 viruses, not protein names.
    Catalogue exclusion requires a UniRef100 hit and no UHGP90, human or cRAP
    depth-two I/L-normalized match. Frozen provenance and committed caches must
    agree; incomplete taxonomy remains unresolved.
    """
    directory = output_root / species_contribution.DIRECTORY
    with (directory / ".figure_sources.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        committed = _committed(directory)
        dependencies = _context(output_root)
        _bound_frame(lca, dependencies)
        if committed is not None and committed[0]["dependencies"] == dependencies:
            table = committed[1]
        else:
            table = _annotations(lca, dependencies)
            _validate_table(table)
            _publish(directory, table, dependencies)
        if set(table["norm"]) != set(lca["norm"]):
            raise ValueError("committed source annotations changed the bound peptide population")
        annotations = table.set_index("norm").reindex(lca["norm"])
        result = lca.copy()
        result["source_group"] = pd.array(annotations["source_group"], dtype="string")
        result["outside_catalogue"] = annotations["outside_catalogue"].to_numpy(dtype=bool)
        return result


def load_source_provenance(output_root: Path) -> dict:
    """Return the validated source completion and its discoverable file identity.

    Parameters
    ----------
    output_root : pathlib.Path
        Frozen experiment root previously passed to :func:`annotate_sources`.

    Returns
    -------
    dict
        ``completion_identity`` and full ``completion`` record. Nested file
        identities are compatible with ``_frozen_file_identities`` traversal.

    Raises
    ------
    ValueError
        The completion is missing, corrupt, or stale against current dependencies.
        Run ``annotate_sources`` to recompute a valid but stale cache.
    """
    directory = output_root / species_contribution.DIRECTORY
    with (directory / ".figure_sources.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        committed = _committed(directory)
        if committed is None:
            raise ValueError("source annotations are not committed; run annotate_sources first")
        if committed[0]["dependencies"] != _context(output_root):
            raise ValueError("source annotation dependencies changed; run annotate_sources again")
        return {"completion_identity": _file_identity(directory / _COMPLETION), "completion": committed[0]}
