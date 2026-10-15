"""Render package-rule AN+ attribution without an AN- taxonomy comparison."""

import os
import shutil
import time
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.entrapment import REPORTED_PSM_ACCEPTANCE
from alphanovo.utils.logging import configure_logging
from experiments.metaproteomics_explorations import figures, isobaric_taxonomy, species_contribution
from experiments.metaproteomics_explorations.artifact_paths import FIGURE_SUMMARY, OUTPUT_ROOT
from experiments.metaproteomics_explorations.package_mapping_queries import MODEL, POLICY
from outputs import anchor_mapping_runner as runner
from outputs.anchor_figure_data import _rank_annotations, _species_counts
from outputs.anchor_mapping_figure import DATA_NAMES, RETIRED_NAMES, artwork_checks, check_layout

app = typer.Typer(add_completion=False, no_args_is_help=True)
REPO = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = OUTPUT_ROOT / "package_mapping"
DEFAULT_SUMMARY = FIGURE_SUMMARY
DEFAULT_SOURCE = FIGURE_SUMMARY
BOOLEAN_COLUMNS = (
    "catalogue",
    "appended",
    "population_coverage_complete",
    "search_complete",
    "taxonomy_complete",
    "uniref_hit",
    "uhgp90_hit",
    "uniref_search_complete",
    "uhgp_search_complete",
    "host_crap_present",
    "host_crap_search_complete",
)
OUTPUT_NAMES = (*DATA_NAMES, "peptides_by_run.parquet", "mapping_by_assignment.csv")


def _check_template(layout: dict, summary: Path, source_summary: Path) -> None:
    """Validate current inputs and artwork before replacing the canonical publication."""
    runner.check_identity(layout["source_figure_provenance"], digest=True)
    for record in layout["outputs"].values():
        runner.check_identity(record, digest=True)
    for record in layout["inputs"].values():
        path = Path(record["path"])
        if not path.is_relative_to(summary):
            runner.check_identity(record, digest=True)
            continue
        original = layout["outputs"].get(path.name)
        if (
            original is None
            or not Path(original["path"]).is_relative_to(source_summary)
            or any(original[field] != record[field] for field in ("size", "mtime_ns", "sha256"))
        ):
            raise ValueError(f"Template has no immutable source for replaced figure input: {path}")
    if "baseline_layout" in layout:
        runner.check_identity(layout["baseline_layout"], digest=True)


def _baseline_layout(layout: dict, work: Path) -> dict:
    """Retain historical assertions in an immutable manifest, not a second artwork bundle."""
    if "baseline_layout" in layout:
        record = layout["baseline_layout"]
        runner.check_identity(record, digest=True)
        return record
    path = work / "SOURCE_LAYOUT.json"
    if path.exists():
        if runner.read_json(path) != layout:
            raise ValueError("Saved baseline differs from the source layout; use a fresh work directory")
    else:
        runner.write_json(path, layout)
    return runner.identity(path)


def _read_completed(prepared: Path, reduced: Path) -> tuple[dict, dict, dict]:
    preparation_path = prepared / "PREPARATION.json"
    reduction_path = reduced / "REDUCTION.json"
    preparation = runner.read_json(preparation_path)
    reduction = runner.read_json(reduction_path)
    subset = preparation["schema"] == "figure5_taxonomy_subset_preparation/v1"
    for record, schemas in (
        (preparation, {"package_mapping_preparation/v1", "figure5_taxonomy_subset_preparation/v1"}),
        (reduction, {"package_mapping_reduction/v1"}),
    ):
        if record["schema"] not in schemas or record["scientific_model"] != MODEL or not record["complete"]:
            raise ValueError("Package figures require complete, correctly labelled package mapping results")
    if preparation["policy"] != POLICY:
        raise ValueError("Package matching policy differs from this figure adapter")
    if reduction["preparation"] != runner.identity(preparation_path):
        raise ValueError("Reduction belongs to another query preparation")
    runner.check_identity(reduction["scan"], digest=True)
    runner.check_identity(preparation["cohort_input_manifest"], digest=True)
    inputs = runner.read_json(preparation["cohort_input_manifest"]["path"])
    if subset:
        audit = runner.read_json(runner.check_identity(preparation["coverage_audit"], digest=True))
        if (
            audit["schema"] != "figure5_taxonomy_subset_audit/v1"
            or audit["status"] != "complete"
            or audit["scientific_model"] != MODEL
            or audit["policy"] != POLICY
            or any(record["acceptance"] != REPORTED_PSM_ACCEPTANCE for record in (audit, preparation, inputs))
            or audit["invalid_exception_norms"] != 0
            or reduction["method"] != "exact_retained_owner_lca_union/v1"
            or reduction["coverage_audit"] != preparation["coverage_audit"]
            or inputs["coverage_audit"] != preparation["coverage_audit"]
            or inputs["native_results"] != audit["inputs"]["current_results"]
            or inputs["prepared_searches"] != audit["inputs"]["current_prepared"]
            or preparation["population"]["owners"] != audit["owners"]
            or preparation["population"]["norms"] != audit["norms"]
        ):
            raise ValueError("Subset figure data lacks an exact complete retained-owner derivation")
        runner.check_identity(reduction["historical_reduction"], digest=True)
        runner.check_identity(preparation["historical_preparation"], digest=True)
        for record in audit["outputs"].values():
            runner.check_identity(record, digest=True)
    return preparation, reduction, inputs


def _read_result(reduced: Path, reduction: dict, name: str) -> pd.DataFrame:
    record = reduction["files"][name]
    if Path(record["path"]).resolve() != (reduced / name).resolve():
        raise ValueError(f"Unexpected package result path: {name}")
    return pd.read_parquet(runner.check_identity(record, digest=True))


def _annotate_assignments(table: pd.DataFrame) -> pd.DataFrame:
    result = table.copy()
    result["catalogue_only"] = result["catalogue"] & ~result["appended"]
    result["shared_assignments"] = result["catalogue"] & result["appended"]
    result["an_only_species"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    result["beyond_uhgp90"] = (
        result["uniref_hit"]
        & result["population_coverage_complete"]
        & result["uhgp_search_complete"]
        & ~result["uhgp90_hit"]
    )
    return result


def _validate_population(table: pd.DataFrame, memberships: pd.DataFrame, inputs: dict) -> None:
    population = inputs["population"]
    if table["norm"].isna().any() or table["norm"].duplicated().any() or len(table) != population["peptide_count"]:
        raise ValueError("Package peptide table changed the augmented-search population")
    if int(table["owner_count"].sum()) != population["accepted_psms"] or not table["owner_count"].gt(0).all():
        raise ValueError("Package peptide table lost accepted spectral observations")
    if not table["population_coverage_complete"].all():
        raise ValueError("Package mapping does not cover the complete accepted population")
    queries = pd.read_parquet(runner.check_identity(inputs["queries"], digest=True))
    flags = ["catalogue", "appended"]
    expected = queries.set_index("norm")[flags].sort_index()
    actual = table.set_index("norm")[flags].sort_index()
    if not expected.equals(actual):
        raise ValueError("Package mapping changed catalogue/appended memberships")
    census = pd.read_parquet(runner.check_identity(inputs["evidence"], digest=True))
    if memberships.duplicated(["sample", "norm"]).any():
        raise ValueError("Package mapping duplicated per-run peptide membership")
    membership_columns = ["sample", "norm", *flags]
    observed_memberships = memberships[membership_columns].set_index(["sample", "norm"]).sort_index()
    expected_memberships = census[membership_columns].set_index(["sample", "norm"]).sort_index()
    if not observed_memberships.equals(expected_memberships):
        raise ValueError("Package mapping changed within-run identification membership")


def _validate_attribution(table: pd.DataFrame) -> None:
    for column in BOOLEAN_COLUMNS:
        if not pd.api.types.is_bool_dtype(table[column].dtype) or table[column].isna().any():
            raise ValueError(f"Missing or invalid completion field: {column}")
    for name in ("known_hit_lca", "all_hit_lca"):
        table[name] = pd.to_numeric(table[name], errors="raise").astype("Int64")
        if not table[name].dropna().gt(0).all():
            raise ValueError(f"Nonpositive taxonomic identifier: {name}")
    complete = table["search_complete"] & table["taxonomy_complete"]
    if not table["known_hit_lca"].where(complete).fillna(0).eq(table["all_hit_lca"].fillna(0)).all():
        raise ValueError("Package attribution bypassed search/taxonomy completeness")
    if not table["taxonomy_complete"].eq(table["invalid_taxid_count"].eq(0)).all():
        raise ValueError("Invalid taxonomy evidence was discarded")
    statuses = [
        runner.result_status(search_complete=search, taxonomy_complete=taxonomy, has_hits=hit)
        for search, taxonomy, hit in zip(
            table["search_complete"], table["taxonomy_complete"], table["uniref_hit"], strict=True
        )
    ]
    if table["status"].tolist() != statuses:
        raise ValueError("Package outcome labels contradict the retained evidence")


def build_figure_data(prepared: Path, reduced: Path, output: Path) -> dict:
    """Build complete AN+ figure tables without assessing AN- species support.

    Parameters
    ----------
    prepared : pathlib.Path
        Completed package-query preparation directory.
    reduced : pathlib.Path
        Completed package result directory covering all declared references.
    output : pathlib.Path
        Fresh destination for figure tables and their completion manifest.

    Returns
    -------
    dict
        Provenance-bound data completion with the unchanged AN+ denominator.
    """
    preparation, reduction, inputs = _read_completed(prepared, reduced)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in (*OUTPUT_NAMES, "DATA.json")):
        raise ValueError("Figure data destination already contains scientific results")
    table = _read_result(reduced, reduction, "peptide_maps.parquet")
    memberships = _read_result(reduced, reduction, "memberships.parquet")
    population = inputs["population"]
    _validate_attribution(table)
    _validate_population(table, memberships, inputs)
    logger.info("Validated {} distinct AN+ peptides and {} accepted PSMs", len(table), int(table["owner_count"].sum()))
    table["taxonomy_incomplete"] = ~(table["search_complete"] & table["taxonomy_complete"])
    table["taxid"] = table["all_hit_lca"].fillna(0).astype("int64")
    table = _annotate_assignments(_rank_annotations(table, preparation))
    complete_absence = (
        table["population_coverage_complete"]
        & table["uhgp_search_complete"]
        & ~table["uhgp90_hit"]
        & table["host_crap_search_complete"]
        & ~table["host_crap_present"]
    )
    table["outside_catalogue"] = table["uniref_hit"] & complete_absence
    table["outside_catalogue_status"] = pd.Series("incomplete_exclusion", index=table.index, dtype="string")
    table.loc[complete_absence & ~table["uniref_hit"], "outside_catalogue_status"] = "no_known_uniref_hit"
    table.loc[table["outside_catalogue"], "outside_catalogue_status"] = "outside_catalogue"
    table.loc[table["uhgp90_hit"] | table["host_crap_present"], "outside_catalogue_status"] = "catalogue_present"
    cohort_counts = _species_counts(table)
    mapped = table.drop(columns=["catalogue", "appended", "catalogue_only", "shared_assignments"])
    local = _annotate_assignments(memberships.merge(mapped, on="norm", how="left", validate="m:1"))
    run_counts = []
    for sample, group in local.groupby("sample", sort=True):
        counts = _species_counts(group)
        counts.insert(0, "sample", sample)
        run_counts.append(counts)
    by_assignment = []
    for label, selected in (
        ("catalogue_only", table["catalogue_only"]),
        ("appended", table["appended"]),
    ):
        for status, count in table.loc[selected, "status"].value_counts().items():
            by_assignment.append({"assignment": label, "status": status, "distinct_peptides": int(count)})
    species_contribution._atomic_parquet(table, output / "fig5_peptide_lca.parquet")
    species_contribution._atomic_parquet(local, output / "peptides_by_run.parquet")
    cohort_counts.to_csv(output / "fig5_species_contributions.csv", index=False)
    run_table = (
        pd.concat(run_counts, ignore_index=True)
        if run_counts
        else cohort_counts.iloc[:0].assign(sample=pd.Series(dtype="string"))
    )
    run_table.to_csv(output / "fig5_species_contributions_by_run.csv", index=False)
    pd.DataFrame(by_assignment, columns=["assignment", "status", "distinct_peptides"]).to_csv(
        output / "mapping_by_assignment.csv", index=False
    )
    record = {
        "schema": "package_mapping_figure_data/v1",
        "scientific_model": MODEL,
        "complete": True,
        "execution_complete": True,
        "population": population,
        "inputs": {
            "preparation": runner.identity(prepared / "PREPARATION.json"),
            "reduction": runner.identity(reduced / "REDUCTION.json"),
            "cohort": preparation["cohort_input_manifest"],
        },
        "outputs": {name: runner.identity(output / name) for name in OUTPUT_NAMES},
        "source_group_counts": table["source_group"].value_counts().to_dict(),
        "rank_resolution_totals": {rank: int(table[rank].notna().sum()) for rank in isobaric_taxonomy.RANKS},
        "denominator": len(table),
        "psm_denominator": int(table["owner_count"].sum()),
        "baseline_comparison": "not_performed",
        "semantics": {
            "population": "All accepted augmented AN+ search identifications, including catalogue and appended assignments.",
            "taxonomy": "All package-mode hits from every observation union to the cohort peptide LCA; incomplete search or taxonomy remains unresolved.",
            "baseline": "No AN- mapping or species-support comparison. Nullable AN-only flags are unassessed, not false evidence of absence or support.",
            "per_run": "Unique local sample/peptide memberships use the cohort peptide taxonomy and local catalogue/appended flags.",
            "outside_catalogue": "Positive UniRef evidence requires complete absence from UHGP, human and cRAP before catalogue exclusion is asserted.",
        },
        "producer": runner.identity(__file__),
    }
    runner.write_json(output / "DATA.json", record)
    return record


def _validate_search_population(path: Path, population: dict, search_arm: str) -> None:
    table = pd.read_csv(path)
    augmented = table.loc[table["arm"].eq("AN+")]
    if len(augmented) != 1:
        raise ValueError("Figure identification table must contain one AN+ cohort")
    sources = population["sources"]
    expected = {
        "search_arm": search_arm,
        "basis_spectra": sources["catalogue"]["owners"],
        "appended_spectra": sources["appended"]["owners"],
        "accepted_spectra": population["owners"],
        "basis_sequences": population["norms"] - sources["appended"]["norms"],
        "appended_sequences": sources["appended"]["norms"],
        "distinct_normalized_sequences": population["norms"],
    }
    observed = augmented.iloc[0]
    if any(observed[name] != value for name, value in expected.items()):
        raise ValueError("Figure identification counts do not describe the full augmented-search population")


def _copy_figure_data(data_directory: Path, summary: Path, assignment_records: dict[str, dict]) -> list[str]:
    names = {name for name in figures.FIGURE_OUTPUT_NAMES if not name.startswith("prediction_conversion")} | {
        "fig5_taxonomic_resolution.csv"
    }
    by_run_name = f"{figures.UHGP90_ASSIGNMENTS_STEM}_by_run.csv"
    if by_run_name not in assignment_records:
        names.discard(by_run_name)
    assignment_paths = {name: runner.check_identity(record, digest=True) for name, record in assignment_records.items()}
    (summary / "FIGURE_LAYOUT_PROVENANCE.json").unlink(missing_ok=True)
    for name in (set(figures.FIGURE_OUTPUT_NAMES) | RETIRED_NAMES) - names:
        (summary / name).unlink(missing_ok=True)
    for name in DATA_NAMES:
        shutil.copy2(data_directory / name, summary / name)
    for name, source in assignment_paths.items():
        destination = summary / name
        if not destination.exists() or not source.samefile(destination):
            shutil.copy2(source, destination)
    return sorted(names)


def _render_panels(summary: Path, lca: pd.DataFrame, per_sample: pd.DataFrame, assignment_path: Path) -> dict:
    pm = per_sample[["sample", "norm"]]
    assignments = figures._read_search_assignments(assignment_path)
    pm.to_parquet(summary / figures.ANPLUS_IDENTIFICATIONS_NAME, index=False)
    root = figures._draw_composite(pm, assignments, lca, summary)
    species_data = figures._species_by_sample_matrix(per_sample)
    figures._species_by_sample(per_sample, root, summary / "species_by_sample.png", species_data=species_data)
    figures._species_dotplot(per_sample, root, summary / "species_by_sample_dots.png", species_data=species_data)
    figures._species_by_sample_legend(per_sample, summary / "species_by_sample_legend", species_data=species_data)
    figures._taxonomy_specificity_summary(figures._complete_uniref_hits(lca)).to_csv(
        summary / "fig5_taxonomic_resolution.csv", index=False
    )
    return artwork_checks(summary)


def _load_figure_data(prepared: Path, reduced: Path, directory: Path, *, reuse: bool) -> dict:
    if not reuse:
        return build_figure_data(prepared, reduced, directory)
    data = runner.read_json(directory / "DATA.json")
    if (
        data["schema"] != "package_mapping_figure_data/v1"
        or data["scientific_model"] != MODEL
        or not data["complete"]
        or data["inputs"]["preparation"] != runner.identity(prepared / "PREPARATION.json")
        or data["inputs"]["reduction"] != runner.identity(reduced / "REDUCTION.json")
    ):
        raise ValueError("Figure data belongs to another or incomplete mapping")
    runner.check_identity(data["producer"], digest=True)
    for name in OUTPUT_NAMES:
        record = data["outputs"][name]
        if Path(record["path"]).resolve() != (directory / name).resolve():
            raise ValueError(f"Unexpected cached figure data path: {name}")
        runner.check_identity(record, digest=True)
    return data


@app.command()
def render(  # noqa: PLR0913, PLR0915 -- validate, render and bind canonical artwork
    *,
    prepared: Path = typer.Option(DEFAULT_ROOT / "preparation"),
    reduced: Path = typer.Option(DEFAULT_ROOT / "reduction"),
    summary: Path = typer.Option(DEFAULT_SUMMARY),
    work: Path = typer.Option(DEFAULT_ROOT / "figure_update"),
    source_summary: Path = typer.Option(DEFAULT_SOURCE),
    search_assignments: Path | None = typer.Option(default=None),
    reuse_data: bool = typer.Option(default=False),
) -> None:
    """Update canonical artwork from completed package mapping and an existing template.

    Parameters
    ----------
    prepared, reduced : pathlib.Path
        Completed package preparation and reduction directories.
    summary : pathlib.Path
        Sole shared canonical figure directory.
    work : pathlib.Path
        Figure data, progress and provenance directory, not an alternate artwork root.
    source_summary : pathlib.Path
        Current provenance-bound layout, which may be the canonical summary itself.
        Historical assertions are retained in an immutable baseline manifest;
        replaced scientific tables and artwork are not immutable template inputs.
    search_assignments : pathlib.Path, optional
        Measured AN-/AN+ identification counts bound by the cohort input manifest.
        If omitted, use the layout's counts only after validating the AN+ population.
    reuse_data : bool
        Validate and reuse completed tables only while every bound input and producer
        identity still matches. After producer edits, rebuild in a fresh work directory;
        historical producer hashes are never replaced with current-code identities.
    """
    job_id = os.environ["SLURM_JOB_ID"]
    prepared, reduced, summary, work, source_summary = (
        path.resolve() for path in (prepared, reduced, summary, work, source_summary)
    )
    if summary != FIGURE_SUMMARY.resolve():
        raise ValueError("Render Figure 5 only in the canonical shared summary")
    if work == summary or work.is_relative_to(summary) or summary.is_relative_to(work):
        raise ValueError("Figure work and canonical summary directories must be disjoint")
    work.mkdir(parents=True, exist_ok=True)
    configure_logging(work / "figure.log")
    preparation, reduction, inputs = _read_completed(prepared, reduced)
    template_path = source_summary / "FIGURE_LAYOUT_PROVENANCE.json"
    layout = runner.read_json(template_path)
    _check_template(layout, summary, source_summary)
    assignment_name = f"{figures.UHGP90_ASSIGNMENTS_STEM}.csv"
    if search_assignments is None:
        assignment_record = layout["inputs"][assignment_name]
    else:
        assignment_record = inputs["search_assignments"]
        if runner.identity(search_assignments.resolve()) != assignment_record:
            raise ValueError("Search assignments do not match the cohort input manifest")
    assignment_path = runner.check_identity(assignment_record, digest=True)
    _validate_search_population(assignment_path, preparation["population"], inputs["population"]["search_arm"])
    assignment_records = {assignment_name: assignment_record}
    by_run_record = inputs.get("search_assignments_by_run")
    if by_run_record is not None:
        runner.check_identity(by_run_record, digest=True)
        assignment_records[f"{figures.UHGP90_ASSIGNMENTS_STEM}_by_run.csv"] = by_run_record
    template_identity = runner.identity(template_path)
    baseline_identity = _baseline_layout(layout, work)
    data_directory = work / "data"
    data = _load_figure_data(prepared, reduced, data_directory, reuse=reuse_data)
    lca = pd.read_parquet(data_directory / "fig5_peptide_lca.parquet")
    per_sample = pd.read_parquet(data_directory / "peptides_by_run.parquet")
    summary.mkdir(parents=True, exist_ok=True)
    state_path = work / "FIGURE_UPDATE.json"
    state = {
        "complete": False,
        "scientific_model": MODEL,
        "summary": str(summary),
        "job_id": job_id,
        "phase": "rendering",
    }
    runner.write_json(state_path, state)
    runner.check_identity(baseline_identity, digest=True)
    started = time.perf_counter()
    try:
        names = _copy_figure_data(data_directory, summary, assignment_records)
        measurements = _render_panels(summary, lca, per_sample, summary / assignment_name)
        producers = {
            Path(path).resolve()
            for path in (
                __file__,
                figures.__file__,
                figures.figure_foods.__file__,
                figures.figure_sources.__file__,
                species_contribution.__file__,
                _rank_annotations.__code__.co_filename,
                runner.__file__,
            )
        }
        provenance = {
            "schema": "metaproteomics_figure_layout/v2",
            "scientific_model": MODEL,
            "population": inputs["population"],
            "source_figure_provenance": layout["source_figure_provenance"],
            "baseline_layout": baseline_identity,
            "inputs": {
                **assignment_records,
                "anplus_cohort": preparation["cohort_input_manifest"],
                "package_preparation": runner.identity(prepared / "PREPARATION.json"),
                "package_scan": reduction["scan"],
                "package_reduction": runner.identity(reduced / "REDUCTION.json"),
                "package_figure_data": runner.identity(data_directory / "DATA.json"),
                figures.ANPLUS_IDENTIFICATIONS_NAME: runner.identity(summary / figures.ANPLUS_IDENTIFICATIONS_NAME),
                "fig5_peptide_lca.parquet": runner.identity(summary / "fig5_peptide_lca.parquet"),
            },
            "producers": {str(path.relative_to(REPO)): runner.identity(path) for path in producers},
            "outputs": {name: runner.identity(summary / name) for name in names},
            "mapping_completion": reduction,
            "figure_data_completion": data,
            "artwork_measurements": measurements,
            "baseline_comparison": "not_performed",
            "semantics": "Package sequence/composition rules, all modes and observations unioned. Panel b and underlying peptide tables retain all AN+ catalogue and appended identifications; panels d-f show completed UniRef100 taxonomic hits only. No AN- taxonomy mapping or species-support markers; panel b uses bound measured search-identification counts only. The historical template supplies layout provenance, never scientific tables or artwork.",
        }
        runner.write_json(summary / "FIGURE_LAYOUT_PROVENANCE.json", provenance)
        check_layout(provenance)
        runner.check_identity(baseline_identity, digest=True)
        if source_summary != summary:
            runner.check_identity(template_identity, digest=True)
        state.update(
            complete=True,
            phase="complete",
            elapsed_seconds=time.perf_counter() - started,
            provenance=runner.identity(summary / "FIGURE_LAYOUT_PROVENANCE.json"),
            artwork_measurements=measurements,
        )
        runner.write_json(state_path, state)
        logger.info("Updated canonical shared package-rule AN+ figure: {}", summary)
    except BaseException as error:
        (summary / "FIGURE_LAYOUT_PROVENANCE.json").unlink(missing_ok=True)
        state.update(phase="failed", error=f"{type(error).__name__}: {error}")
        runner.write_json(state_path, state)
        raise


if __name__ == "__main__":
    app()
