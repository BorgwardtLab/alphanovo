"""AN+ catalogue/appended peptide support with an independent AN- comparison.

The optional depth-two sequence-grid workflow is a distinct scientific model;
it does not certify spectrum-constrained Figure 5 attribution.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_equivalent import MASS_TOL
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations.cli import (
    DEFAULT_OUTPUT_ROOT,
    _file_identity,
    _frozen_file_identities,
    _json_digest,
    _sha256,
    _validate_file_identity,
    _write_json_atomic,
)
from experiments.metaproteomics_explorations.dda_verification import (
    DECOY_PREFIX,
    PREDICTION_TAG,
    PSM_COLUMNS,
    validated_analysis_identity,
    validated_run_searches,
)
from experiments.metaproteomics_explorations.isobaric_taxonomy import ReferenceFiles, merge_partitions, scan_peptides

app = typer.Typer(add_completion=False, help=__doc__)
ORIGINAL_DIRECTORY = Path("reference_extra/isobaric_taxonomy")
DIRECTORY = Path("reference_extra/anplus_isobaric_taxonomy")
RANKS = ["domain", "phylum", "class", "order", "family", "genus", "species"]
SPECIES_TABLE = "fig5_species_contributions.csv"
SPECIES_RUN_TABLE = "fig5_species_contributions_by_run.csv"
INPUT_SCHEMA = "metaproteomics_anplus_isobaric_inputs/v1"
PLAN_SCHEMA = "metaproteomics_isobaric_taxonomy_plan/v2"
SCHEMA = "metaproteomics_anplus_isobaric_taxonomy/v1"
MAPPING_RULES = {
    "depth": 2,
    "normalization": "I/L",
    "taxonomy": "all-hit NCBI LCA",
    "mass_tolerance_da": MASS_TOL,
}


def _producer() -> dict[str, str]:
    return {
        name: _sha256(Path(__file__).with_name(name)) for name in ("species_contribution.py", "isobaric_taxonomy.py")
    }


def _atomic_parquet(table: pd.DataFrame, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.tmp")
    table.to_parquet(temporary, index=False)
    temporary.replace(destination)


def _accepted_peptides(path: Path) -> dict[str, set[str]]:
    """Read both assignment populations from the same accepted AN+ search."""
    sequences: dict[str, set[str]] = {"catalogue": set(), "appended": set()}
    for chunk in pd.read_csv(path, sep="\t", usecols=PSM_COLUMNS, dtype=str, chunksize=250_000):
        if chunk["Protein"].isna().any():
            raise ValueError(f"{path}: assignment without protein")
        accepted = chunk.loc[~chunk["Protein"].str.startswith(DECOY_PREFIX)]
        if accepted["Peptide"].isna().any() or accepted["Peptide"].eq("").any():
            raise ValueError(f"{path}: assignment without peptide")
        appended = accepted["Protein"].str.startswith(PREDICTION_TAG)
        for source, mask in (("catalogue", ~appended), ("appended", appended)):
            sequences[source].update(accepted.loc[mask, "Peptide"].map(normalize_peptide_sequence))
    return sequences


def peptide_populations(evidence: pd.DataFrame) -> pd.DataFrame:
    """Collapse AN+ memberships with appended count precedence.

    Parameters
    ----------
    evidence : pandas.DataFrame
        Normalized peptide memberships with boolean ``catalogue`` and ``appended``.

    Returns
    -------
    pandas.DataFrame
        One row per norm, both memberships, disjoint ``catalogue_only`` and the
        overlapping audit flag ``shared_assignments``.
    """
    for name in ("catalogue", "appended"):
        if evidence[name].dtype != bool or evidence[name].isna().any():
            raise ValueError(f"AN+ membership requires boolean {name}")
    if evidence["norm"].isna().any() or not (evidence["catalogue"] | evidence["appended"]).all():
        raise ValueError("AN+ membership contains an unowned peptide")
    result = evidence.groupby("norm", as_index=False)[["catalogue", "appended"]].any()
    result["catalogue_only"] = result["catalogue"] & ~result["appended"]
    result["shared_assignments"] = result["catalogue"] & result["appended"]
    return result.sort_values("norm").reset_index(drop=True)


def annotate_species(table: pd.DataFrame, baseline_species_support: set[int]) -> pd.DataFrame:
    """Compare completed AN+ species with independent AN- species support.

    Parameters
    ----------
    table : pandas.DataFrame
        Unique AN+ peptide taxonomy and assignment memberships.
    baseline_species_support : set of int
        Species TaxIDs supported by complete independent AN- peptide LCAs over
        the full comparison population, before selecting display subsets.

    Returns
    -------
    pandas.DataFrame
        Copy with ``an_only_species`` and ``beyond_uhgp90``. Catalogue assignment
        is not AN- support; absence of support is not biological absence.
    """
    if table["norm"].duplicated().any():
        raise ValueError("taxonomy must have exactly one row per normalized peptide")
    result = table.copy()
    result["beyond_uhgp90"] = result["uniref_hit"] & ~result["uhgp90_hit"]
    result["an_only_species"] = False
    resolved = result["species"].notna() & result["species_taxid"].notna()
    if "taxonomy_incomplete" in result:
        resolved &= ~result["taxonomy_incomplete"]
    result.loc[resolved, "an_only_species"] = ~result.loc[resolved, "species_taxid"].isin(baseline_species_support)
    return result


def species_counts(table: pd.DataFrame) -> pd.DataFrame:
    """Count species-resolved distinct peptides, partitioned without overlap.

    Parameters
    ----------
    table : pandas.DataFrame
        Cohort or per-run peptide table with source flags and NCBI lineage columns.
        Nullable Boolean ``an_only_species`` values preserve an unperformed
        independent baseline comparison rather than asserting absence or support.

    Returns
    -------
    pandas.DataFrame
        All resolved species, including species omitted by the figure's display cap.
        These are descriptive peptide-support counts, not species-level FDR estimates.
    """
    if table["norm"].duplicated().any():
        raise ValueError("species counts require exactly one row per normalized peptide")
    if not table["catalogue_only"].eq(table["catalogue"] & ~table["appended"]).all():
        raise ValueError("AN+ count partitions disagree with memberships")
    if not pd.api.types.is_bool_dtype(table["an_only_species"].dtype):
        raise ValueError("species counts require Boolean or explicitly unknown baseline markers")
    resolved = table.loc[table["species"].notna()]
    if resolved.groupby("species_taxid")["an_only_species"].nunique(dropna=False).gt(1).any():
        raise ValueError("one species has conflicting baseline markers")
    keys = ["species_taxid", *RANKS]
    result = resolved.groupby(keys, dropna=False, as_index=False).agg(
        catalogue_peptides=("catalogue_only", "sum"),
        appended_peptides=("appended", "sum"),
        shared_assignments_peptides=("shared_assignments", "sum"),
        beyond_uhgp90_peptides=("beyond_uhgp90", "sum"),
        total_peptides=("norm", "size"),
        an_only_detected=("an_only_species", "first"),
    )
    return result.sort_values(["an_only_detected", "total_peptides"], ascending=[False, False])


@app.command()
def prepare(
    uniref_fasta: Path = typer.Option(..., exists=True),
    nodes: Path = typer.Option(..., exists=True),
    names: Path = typer.Option(..., exists=True),
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> None:
    """Freeze AN+-only sequence-grid queries without altering an existing frozen cohort."""
    directory = output_root / DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)
    if any((directory / name).exists() for name in ("INPUTS.json", "queries.parquet", "evidence_by_run.parquet")):
        raise ValueError("Preparation requires a fresh output root; frozen inputs are immutable")
    configure_logging(directory / "prepare.log")
    identity = validated_analysis_identity(output_root, require_current_producer=False)
    records: list[dict[str, object]] = []
    cohorts: dict[str, set[str]] = {}
    completions: dict[str, dict] = {}
    for search in ("uhgp90_standard", "uhgp90"):
        searches = validated_run_searches(
            output_root, search, require_current_producer=False, analysis_identity=identity
        )
        cohorts[search] = set(searches)
        completions[search] = {sample: run.completion for sample, run in searches.items()}
        if search == "uhgp90":
            for sample, run in sorted(searches.items()):
                populations = _accepted_peptides(run.psm_path)
                records.extend(
                    {
                        "sample": sample,
                        "norm": norm,
                        "catalogue": norm in populations["catalogue"],
                        "appended": norm in populations["appended"],
                    }
                    for norm in sorted(populations["catalogue"] | populations["appended"])
                )
    if cohorts["uhgp90_standard"] != cohorts["uhgp90"]:
        raise ValueError("canonical and augmented searches do not cover the same runs")
    evidence = pd.DataFrame(records, columns=["sample", "norm", "catalogue", "appended"])
    queries = peptide_populations(evidence)[["norm", "catalogue", "appended"]]
    _atomic_parquet(evidence, directory / "evidence_by_run.parquet")
    _atomic_parquet(queries, directory / "queries.parquet")
    inputs = {
        "schema": INPUT_SCHEMA,
        "producer": _producer(),
        "mapping": MAPPING_RULES,
        "population": {"kind": "anplus_identifications", "search_arm": "uhgp90", "peptide_count": len(queries)},
        "analysis_identity": identity,
        "searches": completions,
        "references": {
            "uniref100": _file_identity(uniref_fasta),
            "uhgp90": _file_identity(output_root / "reference/microbial.faa"),
            "nodes": _file_identity(nodes),
            "names": _file_identity(names),
        },
        "queries": _file_identity(directory / "queries.parquet"),
        "evidence": _file_identity(directory / "evidence_by_run.parquet"),
    }
    _write_json_atomic(directory / "INPUTS.json", inputs)
    logger.info(f"Prepared {len(queries):,} distinct peptides across {len(cohorts['uhgp90']):,} matched runs")


def validate_original_inputs(inputs: dict) -> None:
    """Validate immutable legacy provenance, not AN+ population completion."""
    if inputs.get("schema") != "metaproteomics_isobaric_taxonomy/v1" or inputs.get("mapping") != MAPPING_RULES:
        raise ValueError("unsupported immutable original input provenance")


def _check_inputs(inputs: dict) -> None:
    if inputs["schema"] != INPUT_SCHEMA or inputs["mapping"] != MAPPING_RULES:
        raise ValueError("unsupported frozen input schema or scientific mapping rules")
    if (
        inputs.get("population", {}).get("kind") != "anplus_identifications"
        or inputs["population"].get("search_arm") != "uhgp90"
    ):
        raise ValueError("sequence-grid inputs must explicitly identify the AN+ cohort")


def _query_population(inputs: dict) -> pd.DataFrame:
    queries = pd.read_parquet(inputs["queries"]["path"])
    evidence = pd.read_parquet(inputs["evidence"]["path"])
    cohorts = [set(inputs["searches"][search]) for search in ("uhgp90_standard", "uhgp90")]
    if not cohorts[0] or cohorts[0] != cohorts[1]:
        raise ValueError("AN- and AN+ searches do not cover the same nonempty cohort")
    if evidence.empty or evidence["sample"].isna().any() or set(evidence["sample"]) != cohorts[0]:
        raise ValueError("evidence lies outside the frozen search cohort")
    if evidence.duplicated(["sample", "norm"]).any():
        raise ValueError("duplicate per-run peptide evidence")
    for frame in (queries, evidence):
        if frame["norm"].isna().any() or frame["norm"].eq("").any():
            raise ValueError("empty frozen peptide sequence")
        if not frame["norm"].map(normalize_peptide_sequence).equals(frame["norm"]):
            raise ValueError("frozen peptides are not I/L normalized")
        if any(frame[column].dtype != bool or frame[column].isna().any() for column in ("catalogue", "appended")):
            raise ValueError("frozen peptide assignment flags must be boolean")
        if not (frame["catalogue"] | frame["appended"]).all():
            raise ValueError("frozen peptide lacks source evidence")
    expected = peptide_populations(evidence)[["norm", "catalogue", "appended"]]
    if inputs["population"]["peptide_count"] != len(queries) or not queries.equals(expected):
        raise ValueError("frozen query population/denominator does not match AN+ metadata and cohort evidence")
    return queries


def _check_grid(plan_record: dict, query_count: int) -> None:
    for key in ("query_shards", "reference_partitions"):
        if type(plan_record[key]) is not int or plan_record[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if plan_record["query_shards"] > query_count:
        raise ValueError("query shard count exceeds the peptide population")


@app.command()
def plan(
    query_shards: int = typer.Option(..., min=1),
    reference_partitions: int = typer.Option(..., min=1),
    validation_workers: int = typer.Option(..., min=1),
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> None:
    """Validate frozen provenance and bind a fresh execution grid on a compute node."""
    directory = output_root / DIRECTORY
    configure_logging(directory / "plan.log")
    inputs_path = directory / "INPUTS.json"
    input_identity = _file_identity(inputs_path)
    inputs = json.loads(inputs_path.read_text())
    _check_inputs(inputs)
    if type(validation_workers) is not int or validation_workers < 1:
        raise ValueError("validation_workers must be a positive integer")
    identities = _frozen_file_identities(inputs)
    with ThreadPoolExecutor(max_workers=validation_workers) as executor:
        # Consume every result: a failed hash must prevent publication.
        list(executor.map(lambda identity: _validate_file_identity(identity, "frozen mapping input"), identities))
    queries = _query_population(inputs)
    record = {
        "schema": PLAN_SCHEMA,
        "producer": _producer(),
        "inputs": input_identity,
        "query_shards": query_shards,
        "reference_partitions": reference_partitions,
    }
    _check_grid(record, len(queries))
    _write_json_atomic(directory / "PLAN.json", record)
    logger.info(f"Planned {query_shards} query shards x {reference_partitions} reference partitions")


def _identity(path: Path, cache: dict) -> dict:
    key = str(path.resolve())
    if key not in cache:
        cache[key] = _file_identity(path)
    return cache[key]


def _validate_identity(identity: dict, label: str, cache: dict, *, path: Path | None = None) -> None:
    if path is not None and identity["path"] != str(path.resolve()):
        raise ValueError(f"stale or mixed artifact: {label} path changed")
    if _identity(Path(identity["path"]), cache) != identity:
        raise ValueError(f"stale or mixed artifact: {label} identity changed")


def _load_plan(directory: Path, cache: dict) -> tuple[dict, dict]:
    record = json.loads((directory / "PLAN.json").read_text())
    if record["schema"] != PLAN_SCHEMA or record["producer"] != _producer():
        raise ValueError("mapping execution producer changed; create a new plan")
    _validate_identity(record["inputs"], "planned inputs", cache, path=directory / "INPUTS.json")
    inputs = json.loads((directory / "INPUTS.json").read_text())
    _check_inputs(inputs)
    return record, inputs


def _grid_frames(directory: Path, record: dict, queries: pd.DataFrame, cache: dict) -> tuple[list, list]:
    _check_grid(record, len(queries))
    destination = directory / "partitions" / _json_digest(record)
    cells = [(q, r) for q in range(record["query_shards"]) for r in range(record["reference_partitions"])]
    if {path.name for path in destination.glob("*.json")} != {f"{q}_{r}.json" for q, r in cells}:
        raise ValueError("mapping grid has missing or unexpected cells")
    frames, identities = [], []
    digest = _json_digest(record)
    for q, r in cells:
        path = destination / f"{q}_{r}.json"
        manifest = json.loads(path.read_text())
        if (
            manifest["schema"] != SCHEMA
            or manifest["plan_digest"] != digest
            or manifest["query_shard"] != q
            or manifest["reference_partition"] != r
        ):
            raise ValueError(f"{path}: stale or mixed mapping grid cell")
        _validate_identity(manifest["output"], "mapping grid output", cache, path=destination / f"{q}_{r}.parquet")
        table = pd.read_parquet(manifest["output"]["path"])
        expected = queries.iloc[q :: record["query_shards"]]["norm"]
        if table["norm"].duplicated().any() or set(table["norm"]) != set(expected):
            raise ValueError(f"{path}: mapping grid cell changed the query population")
        frames.append(table)
        identities.append(_identity(path, cache))
    return frames, identities


def _check_reference_stats(inputs: dict) -> None:
    for identity in inputs["references"].values():
        path = Path(identity["path"])
        stat = path.stat()
        if stat.st_size != identity["size"] or stat.st_mtime_ns != identity["mtime_ns"]:
            raise ValueError(f"reference changed since preparation: {path}")


@app.command()
def map_shard(
    shard: int = typer.Option(..., min=0),
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> None:
    """Map one query/reference grid cell without repeating spectral searches."""
    directory = output_root / DIRECTORY
    cache: dict = {}
    record, inputs = _load_plan(directory, cache)
    _validate_identity(inputs["queries"], "query population", cache)
    queries = pd.read_parquet(inputs["queries"]["path"])
    _check_grid(record, len(queries))
    if shard < 0 or shard >= record["query_shards"] * record["reference_partitions"]:
        raise typer.BadParameter("grid task outside the planned range")
    q, r = divmod(shard, record["reference_partitions"])
    destination = directory / "partitions" / _json_digest(record)
    destination.mkdir(parents=True, exist_ok=True)
    configure_logging(destination / f"{q}_{r}.log")
    _check_reference_stats(inputs)
    queries = queries.iloc[q :: record["query_shards"]]
    references = inputs["references"]
    table = scan_peptides(
        queries["norm"].tolist(),
        ReferenceFiles(
            Path(references["uniref100"]["path"]),
            Path(references["uhgp90"]["path"]),
            Path(references["nodes"]["path"]),
            Path(references["names"]["path"]),
        ),
        reference_partition=r,
        reference_partitions=record["reference_partitions"],
    )
    if table["norm"].duplicated().any() or set(table["norm"]) != set(queries["norm"]):
        raise ValueError("mapper changed the query population")
    _check_reference_stats(inputs)
    output = destination / f"{q}_{r}.parquet"
    _atomic_parquet(table, output)
    _write_json_atomic(
        destination / f"{q}_{r}.json",
        {
            "schema": SCHEMA,
            "plan_digest": _json_digest(record),
            "query_shard": q,
            "reference_partition": r,
            "output": _file_identity(output),
        },
    )
    logger.info(f"Completed grid cell {q}/{r}: {len(table):,} peptides")


def _baseline_comparison(directory: Path, inputs: dict, cache: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read explicit provenance-bound AN- support, retaining its incomplete rows."""
    completion = directory / "BASELINE.json"
    record = json.loads(completion.read_text())
    if (
        record.get("schema") != "anchor_anminus_comparison/v1"
        or record.get("scientific_model") != "spectrum_constrained_mass_intervals/v1"
        or record.get("execution_complete") is not True
        or record.get("search_arm") != "uhgp90_standard"
    ):
        raise ValueError("baseline comparison must be a completed independent AN- reduction")
    for identity in _frozen_file_identities(record):
        _validate_identity(identity, "baseline comparison", cache)
    original = json.loads(Path(record["inputs"]["original_input_manifest"]["path"]).read_text())
    validate_original_inputs(original)
    if original["searches"] != inputs["searches"] or record["references"] != inputs["references"]:
        raise ValueError("baseline comparison belongs to another search/reference cohort")
    tables = []
    for name in ("baseline_peptide_lca.parquet", "baseline_memberships.parquet"):
        _validate_identity(record["outputs"][name], "baseline comparison output", cache, path=directory / name)
        tables.append(pd.read_parquet(directory / name))
    baseline, memberships = tables
    if (
        baseline["norm"].duplicated().any()
        or memberships.duplicated(["sample", "norm"]).any()
        or set(memberships["norm"]) != set(baseline["norm"])
        or set(memberships["sample"]) != set(inputs["searches"]["uhgp90"])
    ):
        raise ValueError("baseline comparison changed its cohort or memberships")
    return *tables, _identity(completion, cache)


@app.command()
def merge(baseline_comparison: Path = typer.Option(..., exists=True), output_root: Path = DEFAULT_OUTPUT_ROOT) -> None:
    """Merge the AN+ sequence grid with explicit independent baseline support."""
    directory = output_root / DIRECTORY
    configure_logging(directory / "merge.log")
    cache: dict = {}
    record, inputs = _load_plan(directory, cache)
    for identity in _frozen_file_identities(inputs):
        _validate_identity(identity, "isobaric mapping input", cache)
    queries = _query_population(inputs)
    frames, shard_identities = _grid_frames(directory, record, queries, cache)
    references = inputs["references"]
    mapped = merge_partitions(frames, Path(references["nodes"]["path"]), Path(references["names"]["path"]))
    if mapped["norm"].duplicated().any() or set(mapped["norm"]) != set(queries["norm"]):
        raise ValueError("mapping grid does not cover the complete query population")
    baseline, memberships, baseline_identity = _baseline_comparison(Path(baseline_comparison), inputs, cache)
    table = peptide_populations(queries).merge(mapped, on="norm", how="left", validate="1:1")
    table = annotate_species(table, set(baseline["species_taxid"].dropna().astype(int)))
    _atomic_parquet(table, directory / "peptide_lca.parquet")
    species_counts(table).to_csv(directory / SPECIES_TABLE, index=False)
    baseline_local = memberships.merge(baseline[["norm", "species_taxid"]], on="norm", validate="m:1")
    baseline_by_run = {
        sample: set(group["species_taxid"].dropna().astype(int))
        for sample, group in baseline_local.groupby("sample", sort=False)
    }
    evidence = pd.read_parquet(inputs["evidence"]["path"])
    by_run = []
    for sample, group in evidence.groupby("sample", sort=True):
        frame = peptide_populations(group).merge(mapped, on="norm", how="left", validate="1:1")
        counts = species_counts(annotate_species(frame, baseline_by_run[sample]))
        counts.insert(0, "sample", sample)
        by_run.append(counts)
    pd.concat(by_run, ignore_index=True).to_csv(directory / SPECIES_RUN_TABLE, index=False)
    outputs = {
        name: _file_identity(directory / name) for name in ("peptide_lca.parquet", SPECIES_TABLE, SPECIES_RUN_TABLE)
    }
    _write_json_atomic(
        directory / "MAPPING.json",
        {
            "schema": SCHEMA,
            "producer": record["producer"],
            "inputs": record["inputs"],
            "plan": _identity(directory / "PLAN.json", cache),
            "shards": shard_identities,
            "outputs": outputs,
            "baseline_comparison": baseline_identity,
        },
    )
    logger.info(f"Published {len(table):,} AN+ sequence-grid peptides and independent baseline comparison")


def load_taxonomy(output_root: Path) -> pd.DataFrame:
    """Load AN+ depth-two sequence-grid taxonomy, not the anchor scientific model."""
    directory = output_root / DIRECTORY
    manifest = json.loads((directory / "MAPPING.json").read_text())
    cache: dict = {}
    _validate_identity(manifest["plan"], "mapping plan", cache, path=directory / "PLAN.json")
    record, inputs = _load_plan(directory, cache)
    if (
        manifest["schema"] != SCHEMA
        or manifest["producer"] != record["producer"]
        or manifest["inputs"] != record["inputs"]
    ):
        raise ValueError("isobaric taxonomy has stale or mixed input/plan provenance")
    for identity in _frozen_file_identities([inputs, manifest]):
        _validate_identity(identity, "isobaric taxonomy", cache)
    queries = _query_population(inputs)
    _, shard_identities = _grid_frames(directory, record, queries, cache)
    if manifest["shards"] != shard_identities:
        raise ValueError("isobaric taxonomy has stale or mixed grid manifests")
    expected_outputs = {"peptide_lca.parquet", SPECIES_TABLE, SPECIES_RUN_TABLE}
    if set(manifest["outputs"]) != expected_outputs:
        raise ValueError("isobaric taxonomy has missing or unexpected outputs")
    _, _, baseline_identity = _baseline_comparison(Path(manifest["baseline_comparison"]["path"]).parent, inputs, cache)
    if manifest["baseline_comparison"] != baseline_identity:
        raise ValueError("independent baseline comparison changed")
    for name, identity in manifest["outputs"].items():
        _validate_identity(identity, "isobaric taxonomy output", cache, path=directory / name)
    table = pd.read_parquet(directory / "peptide_lca.parquet")
    if table["norm"].duplicated().any() or set(table["norm"]) != set(queries["norm"]):
        raise ValueError("isobaric taxonomy changed the complete query population")
    return table


if __name__ == "__main__":
    app()
