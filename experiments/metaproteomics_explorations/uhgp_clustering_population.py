"""Freeze the reconciled paired pooled PSM-derived UHGP analysis population.

Separately filtered peptide report membership is an annotation, not an extra gate.
All qualifying target PSMs and their observation-specific assignments are retained.
"""

import csv
import json
import os
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import typer

from alphanovo.utils.entrapment import ACCEPT_PROBABILITY, passes_percolator_probability
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import package_mapping_pooled as pooled
from experiments.metaproteomics_explorations.reinjection_results import _ion_key, _proteins, _rows, _target
from experiments.metaproteomics_explorations.validation import require as _require
from outputs import anchor_mapping_runner as runner

app = typer.Typer(add_completion=False, no_args_is_help=True)
ACCEPTANCE = {
    "reported_psm_probability_minimum": ACCEPT_PROBABILITY,
    "probability_comparator": ">=",
    "probability_field": "Probability",
    "probability_aggregation": "inclusive reported PSM Probability >= 0.99 in both target search conditions before counting or peptide deduplication",
    "criterion": "target membership in independently filtered pooled psm.tsv with reported Probability >= 0.99; separately filtered peptide report membership is annotation",
    "peptide_report_join": "literal Peptide membership before normalization; does not change main acceptance",
    "psm_fdr": 0.01,
    "separate_peptide_report_fdr": 0.01,
    "ion_report_additional_requirement": False,
    "protein_level_fdr": False,
    "require_supporting_accepted_psm": True,
    "normalization": "alphanovo.utils.peptides.normalize_peptide_sequence",
    "assignment": "primary Protein and every Mapped Proteins token; not primary-only",
}
FLAGS = (
    "appended_assignment",
    "primary_appended_assignment",
    "full_length_appended_literal",
    "full_length_appended_normalized",
    "appended_subsequence",
)
OBS_SCHEMA = pa.schema(
    [
        ("observation_id", pa.string()),
        ("arm", pa.string()),
        ("run", pa.string()),
        ("scan", pa.int64()),
        ("charge", pa.int64()),
        ("spectrum", pa.string()),
        ("norm", pa.string()),
        ("sequence", pa.string()),
        ("modified_form", pa.string()),
        ("target", pa.bool_()),
        ("peptide_report_member", pa.bool_()),
        ("accepted", pa.bool_()),
        *[(name, pa.bool_()) for name in FLAGS],
        ("primary_protein", pa.string()),
        ("protein_ids", pa.list_(pa.string())),
        ("psm_report_row", pa.int64()),
        ("psm_raw", pa.string()),
    ]
)
ASSIGN_SCHEMA = pa.schema(
    [
        ("observation_id", pa.string()),
        ("norm", pa.string()),
        ("arm", pa.string()),
        ("accepted", pa.bool_()),
        ("primary_protein", pa.string()),
        ("mapped_proteins", pa.list_(pa.string())),
        ("appended_proteins", pa.list_(pa.string())),
        ("appended_recovery", pa.list_(pa.string())),
    ]
)
REPORT_SCHEMA = pa.schema(
    [
        ("arm", pa.string()),
        ("sequence", pa.string()),
        ("norm", pa.string()),
        ("target", pa.bool_()),
        ("supporting_target_psm", pa.bool_()),
        ("report_row", pa.int64()),
        ("report_raw", pa.string()),
    ]
)
PEPTIDE_SCHEMA = pa.schema(
    [
        ("norm", pa.string()),
        ("accepted_an_minus", pa.bool_()),
        ("accepted_an_plus", pa.bool_()),
        ("an_plus_exclusive", pa.bool_()),
        *[(name, pa.bool_()) for name in FLAGS],
        ("accepted_psms_an_minus", pa.int64()),
        ("accepted_psms_an_plus", pa.int64()),
        ("literal_sequences", pa.list_(pa.string())),
        ("baseline_exact_status", pa.string()),
        ("baseline_spectrum_status", pa.string()),
        ("incomplete_screening", pa.bool_()),
    ]
)


def _record(path: Path, value: dict) -> None:
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _bind(record: dict) -> dict:
    path = runner.check_identity(record, digest=True)
    return runner.identity(path, digest=False) | {"sha256": record["sha256"]}


def _workflow_filter(path: Path) -> None:
    values = dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)
    if values.get("phi-report.filter") != dda.PEPTIDE_LEVEL_FILTER:
        raise ValueError(f"Unexpected acceptance settings: {path}")
    if values.get("phi-report.dont-use-prot-proph-file") != "true":
        raise ValueError(f"Unexpected protein-level acceptance: {path}")


def _write_batch(writer: pq.ParquetWriter, rows: list[dict], schema: pa.Schema) -> None:
    if rows:
        writer.write_table(pa.Table.from_pylist(rows, schema=schema))
        rows.clear()


def _psm_observation_owner(
    *, arm: str, observed_runs: set[str], row: dict[str, str], runs: list[dict], seen: set[str]
) -> tuple:
    parts = row["Spectrum"].rsplit(".", 3)
    if len(parts) != 4:
        raise ValueError(f"Malformed spectrum: {row['Spectrum']}")
    run, first, last, z = parts
    sequence, modified, charge = _ion_key(row, psm=True)
    if run not in runs or not first.isdigit() or int(first) < 1 or int(first) != int(last) or int(z) != charge:
        raise ValueError(f"Invalid observation owner: {row['Spectrum']}")
    owner = f"{arm}:{run}:{int(first)}:{charge}"
    if owner in seen:
        raise ValueError(f"Duplicate observation: {owner}")
    seen.add(owner)
    observed_runs.add(run)
    return run, first, sequence, modified, charge, owner


def _appended_assignment_states(
    *, appended: list[str], candidates: dict, norm: str, owner: str, sequence: str
) -> list[str]:
    states = []
    for protein in appended:
        candidate = candidates[protein]
        candidate_norm = normalize_peptide_sequence(candidate)
        if sequence == candidate:
            state = "full_length_literal"
        elif norm == candidate_norm:
            state = "full_length_normalized_only"
        elif norm in candidate_norm:
            state = "proper_subsequence_normalized"
        else:
            raise ValueError(f"Assigned peptide absent from appended entry: {owner} {protein}")
        states.append(state)
    return states


def _census(  # noqa: PLR0913 -- explicit scientific inputs and resource controls
    arm: str,
    reports: dict,
    runs: set[str],
    candidates: dict,
    population: dict,
    obs_writer: pq.ParquetWriter,
    assignment_writer: pq.ParquetWriter,
    report_writer: pq.ParquetWriter,
) -> dict:
    """Stream every report row and retain literal joins and spectrum ownership.

    Parameters
    ----------
    arm : str
        AN- or AN+ search identity.
    reports : dict
        Bound PSM and separately filtered peptide report identities.
    runs : set of str
        Frozen acquisition cohort.
    candidates : dict
        Appended FASTA identifier to literal sequence.
    population : dict
        Mutable normalized-peptide summaries shared between arms.
    obs_writer, assignment_writer, report_writer : pyarrow.parquet.ParquetWriter
        Streaming output writers.

    Returns
    -------
    dict
        Measured reconciliation counts, never historical expected counts.
    """
    peptide_rows = list(_rows(Path(reports["peptide"]["path"]), {"Peptide", "Protein", "Probability"}))
    allowed = {row["Peptide"] for row in peptide_rows if _target(row)}
    psm_literals, psm_norms, accepted_norms, seen, observed_runs = set(), set(), set(), set(), set()
    qualifying_literals = set()
    counts = Counter(dict.fromkeys(("psm_report_rows", "target_psm_rows", "decoy_psm_rows", "accepted_psms"), 0))
    per_run = Counter(dict.fromkeys(runs, 0))
    observations, assignments, report_batch = [], [], []
    for ordinal, row in enumerate(
        _rows(
            Path(reports["psm"]["path"]),
            {"Spectrum", "Peptide", "Modified Peptide", "Charge", "Protein", "Probability", "Mapped Proteins"},
        ),
        2,
    ):
        run, first, sequence, modified, charge, owner = _psm_observation_owner(
            arm=arm, observed_runs=observed_runs, row=row, runs=runs, seen=seen
        )
        target = _target(row)
        accepted = target and passes_percolator_probability(row["Probability"])
        norm = normalize_peptide_sequence(sequence)
        proteins = _proteins(row)
        appended = [protein for protein in proteins if protein.startswith(dda.PREDICTION_TAG)]
        _require(arm != "AN-" or not target or (not appended), "Baseline has appended assignments")
        states = _appended_assignment_states(
            appended=appended, candidates=candidates, norm=norm, owner=owner, sequence=sequence
        )
        flags = dict(
            zip(
                FLAGS,
                (
                    bool(appended),
                    row["Protein"].startswith(dda.PREDICTION_TAG),
                    "full_length_literal" in states,
                    any(state.startswith("full_length") for state in states),
                    "proper_subsequence_normalized" in states,
                ),
                strict=True,
            )
        )
        observations.append(
            {
                "observation_id": owner,
                "arm": arm,
                "run": run,
                "scan": int(first),
                "charge": charge,
                "spectrum": row["Spectrum"],
                "norm": norm,
                "sequence": sequence,
                "modified_form": modified,
                "target": target,
                "peptide_report_member": sequence in allowed,
                "accepted": accepted,
                **flags,
                "primary_protein": row["Protein"],
                "protein_ids": list(proteins),
                "psm_report_row": ordinal,
                "psm_raw": json.dumps(row, sort_keys=True, separators=(",", ":")),
            }
        )
        assignments.append(
            {
                "observation_id": owner,
                "norm": norm,
                "arm": arm,
                "accepted": accepted,
                "primary_protein": proteins[0],
                "mapped_proteins": list(proteins[1:]),
                "appended_proteins": appended,
                "appended_recovery": states,
            }
        )
        counts["psm_report_rows"] += 1
        counts["target_psm_rows" if target else "decoy_psm_rows"] += 1
        if target:
            psm_literals.add(sequence)
            psm_norms.add(norm)
        if accepted:
            qualifying_literals.add(sequence)
            counts["accepted_psms"] += 1
            per_run[run] += 1
            accepted_norms.add(norm)
            item = population.setdefault(
                norm, {"minus": 0, "plus": 0, "literals": set(), **dict.fromkeys(FLAGS, False)}
            )
            item["minus" if arm == "AN-" else "plus"] += 1
            item["literals"].add(sequence)
            if arm == "AN+":
                for flag in FLAGS:
                    item[flag] |= flags[flag]
        if len(observations) >= 10000:
            _write_batch(obs_writer, observations, OBS_SCHEMA)
            _write_batch(assignment_writer, assignments, ASSIGN_SCHEMA)
    _write_batch(obs_writer, observations, OBS_SCHEMA)
    _write_batch(assignment_writer, assignments, ASSIGN_SCHEMA)
    _require(observed_runs == runs and set(per_run) == runs, "Reports do not support every frozen run")
    for ordinal, row in enumerate(peptide_rows, 2):
        report_batch.append(
            {
                "arm": arm,
                "sequence": row["Peptide"],
                "norm": normalize_peptide_sequence(row["Peptide"]),
                "target": _target(row),
                "supporting_target_psm": _target(row) and row["Peptide"] in qualifying_literals,
                "report_row": ordinal,
                "report_raw": json.dumps(row, sort_keys=True, separators=(",", ":")),
            }
        )
        if len(report_batch) >= 10000:
            _write_batch(report_writer, report_batch, REPORT_SCHEMA)
    _write_batch(report_writer, report_batch, REPORT_SCHEMA)
    return dict(counts) | {
        "target_psm_literal_sequences": len(psm_literals),
        "target_psm_norms": len(psm_norms),
        "peptide_report_rows": len(peptide_rows),
        "target_peptide_report_literals": len(allowed),
        "target_peptide_report_norms": len({normalize_peptide_sequence(value) for value in allowed}),
        "peptide_report_literals_without_supporting_psm": len(allowed - qualifying_literals),
        "psm_literals_outside_peptide_report": len(psm_literals - allowed),
        "accepted_literal_sequences": len(qualifying_literals),
        "accepted_norms": len(accepted_norms),
        "separate_peptide_report_supported_literals": len(allowed & qualifying_literals),
        "accepted_psms_by_run": dict(sorted(per_run.items())),
    }


def _validated_paired_runtime(  # noqa: PLR0913 -- explicit scientific inputs and stage state
    *, launch: dict, launch_root: Path, minus: dict, plus: dict, preflight: dict, runs: list[str]
) -> tuple:
    configuration = _load(launch_root / "msfragger_an.json")
    validated = _load(launch_root / "msfragger_an/VALIDATED_INPUTS.json")
    _require(
        configuration["fasta"] == launch["augmented"] and validated["fasta"] == launch["augmented"],
        "Executed AN+ FASTA differs",
    )
    mzml = {Path(row["path"]).stem: row for row in configuration["mzml"]}
    baseline_mzml = {Path(row["path"]).stem: row for row in preflight["mzml"]}
    executed_mzml = {Path(row["source"]["path"]).stem: row["source"] for row in validated["spectra"]}
    _require(
        set(mzml) == set(runs)
        and mzml == executed_mzml
        and (
            {k: (v["size"], v["sha256"]) for k, v in mzml.items()}
            == {k: (v["size"], v["sha256"]) for k, v in baseline_mzml.items()}
        ),
        "Executed acquisition inputs differ",
    )
    for row in mzml.values():
        runner.check_identity(row)
    plus_params = _bind(pooled._completion_output(plus, "fragger.params"))
    minus_params = runner.identity(Path(minus["workflow"]["path"]).parent / "fragger.params")
    actual = pooled.evidence.read_settings(Path(plus_params["path"]))
    baseline_settings = pooled.evidence.read_settings(Path(minus_params["path"]))
    common = {key: value for key, value in actual.items() if key not in ("database_name", "num_threads")}
    baseline_common = {
        key: value for key, value in baseline_settings.items() if key not in ("database_name", "num_threads")
    }
    _require(common == baseline_common, "Paired search chemistry differs")
    for key, value in pooled.evidence.EXPECTED_PARAMS.items():
        if actual.get(key) != value:
            raise ValueError(f"Unexpected search setting: {key}")
    workflow_path = launch_root / "msfragger_an/search.workflow"
    pooled._validate_execution_workflow(plus, workflow_path)
    settings = {
        "effective_settings": common,
        "anplus_fragger_params": plus_params,
        "baseline_fragger_params": minus_params,
        "anplus_workflow": runner.identity(workflow_path),
        "baseline_workflow": _bind(minus["workflow"]),
    }
    profile = {
        "search_settings": common,
        "source": "effective completed MSFragger settings; fragment annotation uses current package, not stale legacy annotation manifest",
    }
    _workflow_filter(Path(settings["anplus_workflow"]["path"]))
    _workflow_filter(Path(minus["workflow"]["path"]))
    reports = {}
    for arm, psm_path in (("AN-", minus["psm"]), ("AN+", pooled._completion_output(plus, "psm.tsv"))):
        psm = _bind(psm_path)
        reports[arm] = {
            "psm": psm,
            "peptide": runner.identity(Path(psm["path"]).with_name("peptide.tsv")),
            "filter_log": runner.identity(Path(psm["path"]).with_name("filter.log")),
        }
    references = {"baseline": _bind(minus["search_fasta"]), "augmented": _bind(launch["augmented"])}
    references["baseline_target_decoy"] = _bind(minus["target_decoy_fasta"])
    references["augmented_target_decoy"] = runner.identity(Path(actual["database_name"]))
    return (settings, reports, references, mzml, profile)


@app.command()
def freeze(
    output: Path = typer.Option(...),
    launch_root: Path = typer.Option(...),
    baseline_root: Path = typer.Option(pooled.DEFAULT_BASELINE_ROOT),
) -> None:
    """Bind paired search inputs and publish a complete accepted-population freeze.

    Parameters
    ----------
    output : pathlib.Path
        Empty population directory beneath the authorized analysis run.
    launch_root : pathlib.Path
        Actual completed pooled AN+ search root.
    baseline_root : pathlib.Path
        Actual completed paired AN- search root.

    Raises
    ------
    RuntimeError
        If run outside Slurm or output already has a completion record.
    ValueError
        If input identities, cohort, chemistry or observation ownership disagree.
    """
    _require(
        "SLURM_JOB_ID" in os.environ,
        "Population census and provenance hashing require sbatch",
        error=RuntimeError,
    )
    _require(not (output / "COMPLETE.json").exists(), "Population is already frozen", error=RuntimeError)
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    csv.field_size_limit(sys.maxsize)
    launch = _load(launch_root / "LAUNCH.json")
    plus = _load(launch_root / "msfragger_an/COMPLETE.json")
    minus = _load(baseline_root / "standard/COMPLETE.json")
    preflight = _load(Path(minus["inputs"]["path"]))
    runs = launch["runs"]
    _require(len(runs) == 48 and len(set(runs)) == 48 and (runs == preflight["runs"]), "Paired 48-run cohorts differ")
    generation_path = Path(launch["augmented"]["path"]).parent / "COMPLETE.json"
    generation = _load(generation_path)
    generation_preflight = _load(Path(generation["inputs"]["path"]))
    _require(
        generation["fasta"] == launch["augmented"] and generation_preflight["analysis"]["cohort"]["samples"] == runs,
        "Candidate generation is not cohort-bound",
    )
    _require(
        len(
            {
                record["sha256"]
                for record in (
                    launch["reference"],
                    preflight["basis"],
                    minus["search_fasta"],
                    generation_preflight["basis"],
                )
            }
        )
        == 1,
        "Paired baseline FASTAs differ",
    )
    (settings, reports, references, mzml, profile) = _validated_paired_runtime(
        launch=launch, launch_root=launch_root, minus=minus, plus=plus, preflight=preflight, runs=runs
    )
    candidates = {}
    for header, sequence in dda._read_fasta_entries(Path(references["augmented"]["path"])):
        protein = header.split()[0]
        if protein.startswith(dda.PREDICTION_TAG):
            if protein in candidates:
                raise ValueError(f"Duplicate appended identifier: {protein}")
            candidates[protein] = sequence
    _require(
        len(candidates) == generation["statistics"]["appended"],
        "Appended FASTA population differs from generation completion",
    )
    candidate_schema = pa.schema([("protein_id", pa.string()), ("sequence", pa.string()), ("norm", pa.string())])
    pq.write_table(
        pa.Table.from_pylist(
            [{"protein_id": p, "sequence": s, "norm": normalize_peptide_sequence(s)} for p, s in candidates.items()],
            schema=candidate_schema,
        ),
        output / "candidates.parquet",
        compression="zstd",
    )
    inputs = {
        "acceptance": ACCEPTANCE,
        "runs": runs,
        "mzml": mzml,
        "reports": reports,
        "references": references,
        "chemistry_profile": profile,
        "search_settings": settings,
        "candidate_construction": launch["augmented_construction"],
        "candidate_generation": _bind(generation["inputs"]),
        "provenance": {
            str(path): runner.identity(path)
            for path in (
                launch_root / "LAUNCH.json",
                launch_root / "msfragger_an/COMPLETE.json",
                baseline_root / "standard/COMPLETE.json",
                generation_path,
                Path(minus["inputs"]["path"]),
            )
        },
        "producer": runner.identity(__file__),
        "psm_probability": runner.identity(sys.modules[passes_percolator_probability.__module__].__file__),
        "normalization_source": runner.identity(sys.modules[normalize_peptide_sequence.__module__].__file__),
        "schemas": {
            "observations": str(OBS_SCHEMA),
            "assignments": str(ASSIGN_SCHEMA),
            "peptide_reports": str(REPORT_SCHEMA),
            "peptides": str(PEPTIDE_SCHEMA),
        },
        "ownership": "observation_id = AN arm:run:integer native scan:charge; same scan in distinct arms is distinct evidence; no observation borrows constraints",
        "assignment_schema": "one row per PSM; mapped_proteins retains all nonprimary tokens; appended_proteins and appended_recovery are parallel lists",
        "coordinates": "native scans one-based; original Protein Start/End one-based inclusive retained verbatim in psm_raw, not treated as catalogue mapping witnesses",
        "modified_form": "literal MSFragger Modified Peptide, or Peptide if blank; Assigned Modifications also retained in psm_raw",
        "mass_units": "original MSFragger masses Da and m/z Th in psm_raw; tolerances in bound effective settings",
        "unmeasured_mapping": "baseline_exact_status and baseline_spectrum_status initially not_screened; incomplete_screening=true, never absence",
        "command": sys.argv,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
    }
    _record(output / "INPUTS.json", inputs)
    population, counts = {}, {}
    with (
        pq.ParquetWriter(output / "observations.parquet", OBS_SCHEMA, compression="zstd") as ow,
        pq.ParquetWriter(output / "assignments.parquet", ASSIGN_SCHEMA, compression="zstd") as aw,
        pq.ParquetWriter(output / "peptide_reports.parquet", REPORT_SCHEMA, compression="zstd") as rw,
    ):
        for arm in ("AN-", "AN+"):
            counts[arm] = _census(arm, reports[arm], set(runs), candidates, population, ow, aw, rw)
            print(json.dumps({"arm": arm, "counts": counts[arm]}), flush=True)
    rows = [
        {
            "norm": norm,
            "accepted_an_minus": item["minus"] > 0,
            "accepted_an_plus": item["plus"] > 0,
            "an_plus_exclusive": item["plus"] > 0 and item["minus"] == 0,
            **{key: item[key] for key in FLAGS},
            "accepted_psms_an_minus": item["minus"],
            "accepted_psms_an_plus": item["plus"],
            "literal_sequences": sorted(item["literals"]),
            "baseline_exact_status": "not_screened",
            "baseline_spectrum_status": "not_screened",
            "incomplete_screening": True,
        }
        for norm, item in sorted(population.items())
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=PEPTIDE_SCHEMA), output / "peptides.parquet", compression="zstd")
    for group in reports.values():
        for record in group.values():
            runner.check_identity(record)
    for record in references.values():
        runner.check_identity(record)
    summary = {
        "union_norms": len(rows),
        "shared_norms": sum(r["accepted_an_minus"] and r["accepted_an_plus"] for r in rows),
        "an_plus_exclusive_norms": sum(r["an_plus_exclusive"] for r in rows),
        **{key + "_norms": sum(r[key] for r in rows) for key in FLAGS},
        "appended_an_plus_exclusive_norms": sum(r["an_plus_exclusive"] and r["appended_assignment"] for r in rows),
    }
    result = {
        "complete": True,
        "acceptance": ACCEPTANCE,
        "psm_probability": runner.identity(sys.modules[passes_percolator_probability.__module__].__file__),
        "inputs": runner.identity(output / "INPUTS.json"),
        "counts": counts,
        "summary": summary,
        "outputs": {path.name: runner.identity(path) for path in sorted(output.glob("*.parquet"))},
        "elapsed_seconds": time.monotonic() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
    }
    _record(output / "COMPLETE.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    app()
