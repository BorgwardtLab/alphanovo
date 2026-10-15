"""Project completed Figure 5 evidence onto the probability-filtered owners."""

import copy
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from typing import Annotated

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import typer
from loguru import logger

from alphanovo.utils import entrapment
from experiments.metaproteomics_explorations import figure5_artwork as artwork
from experiments.metaproteomics_explorations import figure5_search_results as reports
from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations import reinjection_results as recovery
from experiments.metaproteomics_explorations import uhgp_clustering_report as clustering
from scripts.dda_search import peptide_inputs

app = typer.Typer(add_completion=False, no_args_is_help=True)
SCHEMA = "figure5_probability_validation_projection/v1"


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _identity(path: Path) -> dict:
    return peptide_inputs.file_identity(path)


def _checked(identity: dict, label: str) -> Path:
    peptide_inputs.validate_file_identity(identity, label)
    return Path(identity["path"])


def _state(path: Path) -> tuple[int, ...]:
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


@contextmanager
def _historical_sources(root: Path, scope: str, proof: Path | None = None) -> Iterator[dict]:
    names = (
        (
            "results/assessment/COMPLETE.json",
            "results/assessment/observations.parquet",
            "results/assessment/recovery_support.parquet",
            "results/accepted/COMPLETE.json",
            "results/accepted/candidates.parquet",
            "preflight/COMPLETE.json",
        )
        if scope == "reinjection"
        else (
            "COMPLETE.json",
            "population/INPUTS.json",
            "population/COMPLETE.json",
            "population/peptides.parquet",
            "population/observations.parquet",
            "mapping/COMPLETE.json",
            "mapping/peptides.parquet",
            "mapping/eligible.parquet",
            "spectra/COMPLETE.json",
            "spectra/observations.parquet",
            "spectra/local.parquet",
            "spectra/examples.json",
            "alignments/COMPLETE.json",
            "alignments/pairs.parquet",
            "alignments/loci.parquet",
            "EXAMPLE_CRITERIA.json",
            "summary/COMPLETE.json",
        )
    )
    bindings = {name: _identity(root / name) for name in names}
    if scope == "pooled":
        if proof is None:
            raise ValueError("Pooled validation reuse requires its preexisting historical SHA proof")
        recorded = {Path(row["path"]).resolve(): row for row in _read(proof)["inputs"]}
        for name, identity in bindings.items():
            expected = recorded.get((root / name).resolve())
            if expected is None or any(identity[key] != expected[key] for key in ("size", "sha256")):
                raise ValueError(f"Historical lineage proof omits or contradicts {name}")
        bindings["historical_sha_proof"] = _identity(proof)
        for name in names:
            if name.endswith("COMPLETE.json"):
                marker = _read(root / name)
                if marker.get("status") != "complete" and marker.get("complete") is not True:
                    raise ValueError(f"Historical validation stage is incomplete: {name}")
    yield bindings
    for name, identity in bindings.items():
        _checked(identity, f"unchanged historical validation source {name}")


def exact_owner_subset(original: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    """Select unique owners while requiring every original observation field to match."""
    if original.observation_id.duplicated().any() or selected.observation_id.duplicated().any():
        raise ValueError("Validation observations repeat an owner")
    old = original.set_index("observation_id", drop=False)
    new = selected.set_index("observation_id", drop=False)
    if not set(new.index) <= set(old.index) or not set(new.columns) <= set(old.columns):
        raise ValueError("Fresh accepted observations escape the historical assessment")
    subset = old.loc[new.index].copy()
    if not subset[list(new.columns)].reset_index(drop=True).equals(new.reset_index(drop=True)):
        raise ValueError("Fresh accepted observation fields changed")
    return subset.reset_index(drop=True)


def comparison_projection(  # noqa: C901 -- validate independent completion and physical-owner invariants
    observations: pd.DataFrame, records: Iterable[dict]
) -> pd.DataFrame:
    """Recompute retained AN-minus ownership flags from exhaustive prior witnesses."""
    frame = observations.copy().set_index("observation_id", drop=False)
    plus = frame.accepted & frame.arm.eq("augmented")
    complete = plus & frame.comparison_state.isin(["complete_hit", "complete_no_hit"])
    if not frame.loc[plus, "comparison_state"].isin(recovery.STATES).all():
        raise ValueError("Unknown historical comparison completion state")
    required = set(
        frame.index[
            plus
            & (
                frame.comparison_state.eq("complete_hit")
                | frame.same_spectrum_alternative
                | frame.elsewhere_alternative
            )
        ]
    )
    frame.loc[complete, "comparison_state"] = "complete_no_hit"
    frame.loc[plus, ["same_spectrum_alternative", "elsewhere_alternative"]] = False
    minus = {
        row.observation_id: (row.fold, row.run, row.scan)
        for row in frame.loc[frame.accepted & frame.arm.eq("standard")].itertuples()
    }
    witnessed = set()
    physical = {row.observation_id: (row.fold, row.run, row.scan) for row in frame.loc[plus].itertuples()}
    complete_owners = set(frame.index[complete])
    states = frame.comparison_state.to_dict()
    same, elsewhere = set(), set()
    for row in records:
        owner = row["observation_id"]
        if owner not in frame.index:
            continue
        if owner not in physical:
            raise ValueError("Comparison witness belongs to a non-query owner")
        witnessed.add(owner)
        fold, plus_run, plus_scan = physical[owner]
        for run, scan, identifier in row["accepted_an_minus_owners"]:
            if identifier not in minus:
                continue
            if minus[identifier] != (fold, run, scan):
                raise ValueError("Comparison witness changed fold or physical ownership")
            if states[owner] == "invalid":
                raise ValueError("Positive comparison witness contradicts an invalid assessment")
            if owner in complete_owners:
                states[owner] = "complete_hit"
            (same if (run, scan) == (plus_run, plus_scan) else elsewhere).add(owner)
    if required - witnessed:
        raise ValueError("Historical positive comparison has no ownership witnesses")
    frame["comparison_state"] = frame.index.map(states)
    frame.loc[plus, "same_spectrum_alternative"] = frame.index[plus].isin(same)
    frame.loc[plus, "elsewhere_alternative"] = frame.index[plus].isin(elsewhere)
    return frame.reset_index(drop=True)


def _comparison_records(identity: dict, owners: set[str], output: Path, memory_bytes: int = 256 * 1024**2) -> dict:
    path = Path(identity["path"])
    before, digest, counts = _state(path), hashlib.sha256(), Counter()
    needle = b'"purpose": "comparison_ownership"'
    with path.open("rb") as source, output.open("x") as target:
        while line := source.readline(memory_bytes + 1):
            if len(line) > memory_bytes:
                raise MemoryError("One historical witness record exceeds the explicit parser byte budget")
            digest.update(line)
            counts["source_lines"] += 1
            if needle not in line:
                continue
            row = json.loads(line)
            if row["purpose"] != "comparison_ownership":
                raise ValueError("Historical witness purpose changed")
            if row["observation_id"] in owners:
                target.write(json.dumps(row, sort_keys=True) + "\n")
                counts["retained_records"] += 1
    if _state(path) != before or before[2] != identity["size"] or digest.hexdigest() != identity["sha256"]:
        raise ValueError("Historical assessment witnesses changed")
    return dict(counts)


def _selected_rows(path: Path, owners: set[str], columns: list[str] | None = None) -> pd.DataFrame:
    selected = []
    keys = pa.array(list(owners), type=pa.string())
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=columns, use_threads=False):
        retained = batch.filter(pc.is_in(batch.column("observation_id"), value_set=keys))
        if retained.num_rows:
            selected.append(retained.to_pandas())
    if selected:
        return pd.concat(selected, ignore_index=True)
    return pq.ParquetFile(path).schema_arrow.empty_table().to_pandas()


def _recovery_tables(observations: pd.DataFrame, candidates: pd.DataFrame, support: pd.DataFrame, output: Path) -> dict:
    plus = observations.loc[observations.accepted & observations.arm.eq("augmented")]
    coverage = {fold: recovery.recovery_coverage_state(frame.recovery_state) for fold, frame in plus.groupby("fold")}
    candidates = candidates.copy()
    candidates["recovery_coverage_state"] = candidates.fold.map(coverage).fillna("complete_no_hit")
    candidate_rows = recovery.candidate_recovery(candidates, observations, support)
    folds = []
    for fold in "ABC":
        row = (
            recovery.conventional_summary(observations, fold)
            | recovery.comparison_counts(observations, fold)
            | recovery.source_counts(observations, fold)
        )
        selected = candidate_rows.loc[candidate_rows.fold.eq(fold)]
        row.update(
            frozen_candidate_denominator=len(selected),
            full_length_searchable_candidate_denominator=int(selected.full_length_searchable.sum()),
        )
        for key in (
            "exact_full_length_recovered",
            "ambiguous_full_length_support",
            "fully_screened_reference_absent_recovery",
            "full_length_recovered_at_least_once",
        ):
            row[key] = int(selected[key].sum())
        folds.append(row)
    output.mkdir(parents=True)
    observations.to_parquet(output / "observations.parquet", index=False)
    candidate_rows.to_parquet(output / "candidate_recovery.parquet", index=False)
    recovery.peptide_table(observations).to_parquet(output / "peptides.parquet", index=False)
    pd.DataFrame(folds).to_csv(output / "per_fold.csv", index=False)
    states = plus[["reference_state", "comparison_state", "recovery_state"]]
    return {
        "status": "complete",
        "scientific_coverage_complete": not bool(states.isin({"incomplete", "invalid"}).any().any()),
        "state_counts": {column: states[column].value_counts().to_dict() for column in states},
        "outputs": {path.name: _identity(path) for path in output.glob("*.parquet")},
        "fold_summary": _identity(output / "per_fold.csv"),
    }


def _source_report(run_root: Path, scope: str) -> tuple[dict, Path]:
    names = (
        [name for name in reports.EXPECTED_SEARCHES if not name.startswith("pooled_")]
        if scope == "reinjection"
        else ["pooled_standard", "pooled_augmented"]
    )
    reports.validate_refreshed_reports(run_root, tuple(names))
    complete = _read(run_root / "reporting" / scope / "COMPLETE.json")
    expected = {
        "prepared": _identity(run_root / "PREPARED.json"),
        "search_reports": {name: _identity(run_root / "reporting/searches" / name / "COMPLETE.json") for name in names},
    }
    if (
        complete["schema"] != reports.RESULTS_SCHEMA
        or complete["status"] != "complete"
        or complete["policy"] != reports.POLICY
        or complete["inputs"] != expected
        or complete["scope"] != scope
    ):
        raise ValueError("Scoped reporting aggregation differs from the refreshed reports or policy")
    return complete, _checked(complete["outputs"][f"{scope}_observations"], "fresh scoped observations")


def _refresh_reinjection(run_root: Path, historical: Path, output: Path, source: Path) -> dict:
    names = [f"crossfit_{fold}_{mode}" for fold in "ABC" for mode in ("standard", "augmented")]
    fresh = pd.read_parquet(source, filters=[("search_name", "in", names)])
    assessment_path = historical / "results/assessment/COMPLETE.json"
    assessment = _read(assessment_path)
    accepted_path = _checked(assessment["accepted"], "historical accepted population")
    accepted = _read(accepted_path)
    if accepted["status"] != "complete":
        raise ValueError("Historical accepted validation population is incomplete")
    for label in ("prepared", "index", "validation", "producer"):
        _checked(assessment[label], f"historical assessment {label}")
    previous = _read(Path(assessment["prepared"]["path"]))
    if (
        previous["binding"]["accepted"] != assessment["accepted"]
        or assessment["binding"]["accepted"] != assessment["accepted"]
    ):
        raise ValueError("Historical assessment input lineage changed")
    old = _selected_rows(
        _checked(assessment["outputs"]["observations"], "historical assessment observations"), set(fresh.observation_id)
    )
    selected = exact_owner_subset(old, fresh)
    original_states = selected[list(recovery.ASSESSMENT_COLUMNS)].copy()
    witness_path = output / "comparison_ownership.jsonl"
    witness_counts = _comparison_records(
        assessment["outputs"]["witnesses"],
        set(selected.loc[selected.arm.eq("augmented"), "observation_id"]),
        witness_path,
    )
    with witness_path.open() as handle:
        selected = comparison_projection(selected, (json.loads(line) for line in handle))
    if not selected[["reference_state", "recovery_state"]].equals(
        original_states[["reference_state", "recovery_state"]]
    ):
        raise ValueError("Projection changed owner-local historical assessment states")
    support = _selected_rows(
        _checked(assessment["outputs"]["recovery_support"], "historical full-length support"),
        set(selected.observation_id),
    )
    candidates = pd.read_parquet(_checked(accepted["outputs"]["candidates"], "frozen candidate denominator"))
    preflight = copy.deepcopy(_read(_checked(accepted["preflight"], "historical validation preflight")))
    prepared = reports.validate_refresh_preparation(run_root)
    historical_prepared = _read(Path(preflight["bridge"]["prepared"]["path"]))
    if prepared["catalog"]["sha256"] != historical_prepared["catalog"]["sha256"]:
        raise ValueError("Validation projection changed the frozen candidate catalogue")
    preflight["root"] = str(output)
    preflight["bridge"] = {
        "schema": SCHEMA,
        "prepared": _identity(run_root / "PREPARED.json"),
        "historical_preflight": accepted["preflight"],
        "acceptance": entrapment.REPORTED_PSM_ACCEPTANCE,
    }
    artwork._write(output / "preflight/COMPLETE.json", preflight)
    record = _recovery_tables(selected, candidates, support, output / "results/report")
    record.update(
        schema=SCHEMA,
        acceptance=entrapment.REPORTED_PSM_ACCEPTANCE,
        qualification=artwork.QUALIFICATION,
        historical_assessment=_identity(assessment_path),
        accepted_population=_identity(source),
        witness_projection=witness_counts,
        producer=_identity(Path(__file__)),
    )
    return record


def _pooled_population_projection(run_root: Path, historical: Path, output: Path, source: Path) -> tuple:
    prepared = reports.validate_refresh_preparation(run_root)
    old_inputs = _read(historical / "population/INPUTS.json")
    historical_prepared = _read(_checked(old_inputs["provenance"]["prepared"], "historical pooled preparation"))
    if prepared["catalog"]["sha256"] != historical_prepared["catalog"]["sha256"]:
        raise ValueError("Pooled validation projection changed the searched catalogue")
    population = pd.read_parquet(historical / "population/peptides.parquet", columns=["norm"])
    old_exact = pd.read_parquet(historical / "mapping/peptides.parquet")
    old_eligible = pd.read_parquet(historical / "mapping/eligible.parquet")
    plus_report = _read(run_root / "reporting/searches/pooled_augmented/COMPLETE.json")
    parent = pd.read_parquet(_checked(plus_report["outputs"]["searchable_products"], "unchanged offered parent forms"))
    (output / "population").mkdir()
    artwork._pooled_population(source, parent, output / "population")
    fresh_population = pd.read_parquet(output / "population/peptides.parquet")
    if not set(fresh_population.norm) <= set(population.norm):
        raise ValueError("Probability filtering introduced a new peptide")
    appended = fresh_population.loc[fresh_population.appended_assignment]
    if not set(appended.norm) <= set(old_exact.norm):
        raise ValueError("Appended peptide has no completed historical exact assessment")
    new_fields = [
        name
        for name in fresh_population
        if name not in {"baseline_exact_status", "baseline_spectrum_status", "incomplete_screening"}
    ]
    appended = appended[new_fields]
    exact = old_exact.drop(columns=[name for name in new_fields if name != "norm" and name in old_exact]).merge(
        appended, on="norm", validate="one_to_one"
    )
    eligible = (
        old_eligible.drop(columns=[name for name in new_fields if name != "norm" and name in old_eligible])
        .merge(appended, on="norm", validate="one_to_one")
        .set_index("norm", verify_integrity=True)
    )
    return fresh_population, exact, eligible


def _refresh_pooled(run_root: Path, historical: Path, output: Path, source: Path) -> dict:
    fresh_population, exact, eligible = _pooled_population_projection(run_root, historical, output, source)
    expected = []
    for batch in pq.ParquetFile(output / "population/observations.parquet").iter_batches(
        batch_size=8192, use_threads=False
    ):
        frame = batch.to_pandas()
        expected.append(frame.loc[frame.norm.isin(eligible.index) & frame.arm.eq("AN+") & frame.accepted])
    expected = pd.concat(expected, ignore_index=True)
    historical_owners = _selected_rows(historical / "population/observations.parquet", set(expected.observation_id))
    exact_owner_subset(historical_owners, expected)
    observations = _selected_rows(historical / "spectra/observations.parquet", set(expected.observation_id))
    actual = dict(zip(observations.observation_id, observations.norm, strict=True))
    if observations.observation_id.duplicated().any() or actual != dict(
        zip(expected.observation_id, expected.norm, strict=True)
    ):
        raise ValueError("Retained pooled owners have missing or duplicated historical spectral evidence")
    local = _selected_rows(historical / "spectra/local.parquet", set(expected.observation_id))
    loci = pd.read_parquet(historical / "alignments/loci.parquet", filters=[("norm", "in", list(eligible.index))])
    pairs = pd.read_parquet(
        historical / "alignments/pairs.parquet", filters=[("pair_id", "in", list(loci.pair_id.unique()))]
    )
    examples = _read(historical / "spectra/examples.json")
    examples["examples"] = [
        row for row in examples["examples"] if row["observation_id"] in actual and row["norm"] in eligible.index
    ]
    for directory in ("mapping", "alignments", "spectra", "summary"):
        (output / directory).mkdir()
    loci.to_parquet(output / "alignments/loci.parquet", index=False)
    pairs.to_parquet(output / "alignments/pairs.parquet", index=False)
    artwork._write(output / "spectra/examples.json", examples)
    artwork._copy_certificate(historical / "EXAMPLE_CRITERIA.json", output / "EXAMPLE_CRITERIA.json")
    summary = output / "summary"
    clustering._summarize_peptide_evidence(
        actual_owners=actual, local=local, loci=loci, observations=observations, output=summary, peptides=eligible
    )
    figures = summary / "figures"
    figures.mkdir()
    _, _, _, denominator, _, proof = clustering._write_summary_tables(
        alignment=_read(historical / "alignments/COMPLETE.json"),
        exact=exact,
        figures=figures,
        loci=loci,
        observations=observations,
        output=summary,
        peptides=eligible,
        population=fresh_population,
        root=output,
        spectral=_read(historical / "spectra/COMPLETE.json"),
    )
    exact.to_parquet(output / "mapping/peptides.parquet", index=False)
    return {
        "schema": SCHEMA,
        "status": "complete",
        "complete": True,
        "acceptance": entrapment.REPORTED_PSM_ACCEPTANCE,
        "eligible_peptides": denominator,
        "all_expected_observations_accounted": True,
        "scientific_coverage_complete": not bool(eligible.incomplete_screening.any()),
        "retained_spectral_owners": len(observations),
        "retained_loci": len(loci),
        "incomplete_peptides": int(eligible.incomplete_screening.sum()),
        "historical_mapping": _identity(historical / "mapping/COMPLETE.json"),
        "historical_summary": _identity(historical / "summary/COMPLETE.json"),
        "accepted_population": _identity(source),
        "producer": _identity(Path(__file__)),
        "artwork": proof,
        "outputs": {str(path.relative_to(output)): _identity(path) for path in output.rglob("*") if path.is_file()},
    }


@app.command()
def refresh(  # noqa: PLR0913 -- explicit immutable source generation, lineage proof and private staging
    run_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    historical_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output: Annotated[Path, typer.Option()],
    scope: Annotated[str, typer.Option()],
    scratch_root: Annotated[Path, typer.Option(exists=True, file_okay=False)] = Path(gettempdir()),
    historical_proof: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
) -> None:
    """Publish a new owner projection without opening historical database caches."""
    if scope not in {"reinjection", "pooled"}:
        raise ValueError("Unknown validation projection scope")
    if output.exists() or output.resolve().is_relative_to((artwork.SHARED / "summary").resolve()):
        raise ValueError("Validation projection requires a new generation destination")
    complete, source = _source_report(run_root, scope)
    current = {
        "preparation": _identity(run_root / "PREPARED.json"),
        "scoped_completion": _identity(run_root / "reporting" / scope / "COMPLETE.json"),
        "accepted_population": complete["outputs"][f"{scope}_observations"],
    }
    for name, identity in complete["inputs"]["search_reports"].items():
        current[f"report:{name}"] = identity
        for label, artifact in _read(Path(identity["path"]))["outputs"].items():
            current[f"report:{name}:{label}"] = artifact
    producers = {
        module.__name__: _identity(Path(module.__file__))
        for module in (artwork, clustering, recovery, reports, files, entrapment, peptide_inputs)
    }
    producers[__name__] = _identity(Path(__file__))
    with TemporaryDirectory(prefix="fig5-validation-", dir=scratch_root) as temporary:
        private = Path(temporary) / "validation"
        private.mkdir()
        sink = logger.add(Path(temporary) / "refresh.log")
        try:
            with _historical_sources(historical_root, scope, historical_proof) as bindings:
                record = (_refresh_reinjection if scope == "reinjection" else _refresh_pooled)(
                    run_root, historical_root, private, source
                )
            for label, identity in (current | producers).items():
                _checked(identity, f"unchanged validation refresh input {label}")
            record["historical_inputs"] = bindings
            record["inputs"] = current
            record["producers"] = producers
            record["accepted_population"] = current["accepted_population"]
            record["evidence_reuse"] = (
                "Exact retained observation fields; unchanged frozen candidate and reference domains. "
                "Historical owner-local evidence is projected, not rescreened or recertified. "
                "Reinjection comparison flags are recomputed against retained accepted AN-minus owners. "
                "Incomplete and invalid evidence remains qualified; it never establishes absence."
            )
            report = private / ("results/report" if scope == "reinjection" else "summary")
            artwork._write(report / "COMPLETE.json", record)
            artwork._write(
                private / "COMPLETE.json", {"schema": SCHEMA, "status": "complete", "scope": scope, "result": record}
            )
        finally:
            logger.remove(sink)
        (Path(temporary) / "refresh.log").rename(private / "refresh.log")

        def unchanged() -> None:
            for label, identity in (bindings | current | producers).items():
                _checked(identity, f"unchanged published validation input {label}")

        artwork._publish_guarded(private, output, unchanged)


if __name__ == "__main__":
    app()
