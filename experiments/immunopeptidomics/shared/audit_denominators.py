"""Check fixed-cohort spectrum opportunity and complete evaluation denominators.

Equal run counts or recall denominators are insufficient: every labelled spectrum in the frozen
cohort must have been supplied to each model. Generation records describe completed outputs.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared.deleak import BENCHMARKS, shared_rawbases, variant
from experiments.immunopeptidomics.shared.eval_model import (
    EVAL_OUTPUT_SUFFIXES,
    GENERATION_SCHEMA_VERSION,
    eval_output_paths,
    generation_evidence,
    generation_marker_path,
)
from experiments.immunopeptidomics.shared.input_evidence import cohort_labels

app = typer.Typer(add_completion=False, help=__doc__)

type _MarkerIssues = dict[str, list[str]]


def _new_marker_issues() -> _MarkerIssues:
    return {
        "markers_missing": [],
        "files_missing": [],
        "run_list_mismatches": [],
        "marker_errors": [],
    }


def _audit_output_files(output_paths: dict[str, Path], model: str, issues: _MarkerIssues) -> None:
    for suffix, path in output_paths.items():
        if not path.is_file():
            issues["files_missing"].append(f"{model}:{suffix}")


def _load_marker(marker_path: Path, model: str, issues: _MarkerIssues) -> dict[str, object] | None:
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        issues["marker_errors"].append(f"{model}:{type(exc).__name__}")
        return None
    if not isinstance(marker, dict):
        issues["marker_errors"].append(f"{model}:marker-not-object")
        return None
    return marker


def _audit_marker_metadata(
    marker: dict[str, object],
    model: str,
    expected_runs: list[str],
    issues: _MarkerIssues,
) -> None:
    if marker.get("schema_version") != GENERATION_SCHEMA_VERSION:
        issues["marker_errors"].append(f"{model}:schema-version")
    if marker.get("shared_runs") != expected_runs:
        issues["run_list_mismatches"].append(model)


def _audit_output_entry(
    entry: object,
    path: Path,
    model: str,
    suffix: str,
    issues: _MarkerIssues,
) -> None:
    if not isinstance(entry, dict):
        issues["marker_errors"].append(f"{model}:{suffix}:entry")
        return
    if entry.get("path") != path.name:
        issues["marker_errors"].append(f"{model}:{suffix}:path")


def _audit_marker_outputs(
    marker: dict[str, object],
    output_paths: dict[str, Path],
    model: str,
    issues: _MarkerIssues,
) -> None:
    outputs = marker.get("outputs")
    if not isinstance(outputs, dict):
        issues["marker_errors"].append(f"{model}:outputs-not-object")
        return
    if set(outputs) != set(EVAL_OUTPUT_SUFFIXES):
        issues["marker_errors"].append(f"{model}:output-set")
    for suffix, path in output_paths.items():
        _audit_output_entry(outputs.get(suffix), path, model, suffix, issues)


def _audit_marker(  # noqa: PLR0913 - each generation dependency is explicit
    prefix: Path,
    model: str,
    expected_runs: list[str],
    pred_dir: str,
    gt_path: str,
    cohort_path: str,
    alphabet_contract: str | None,
) -> _MarkerIssues:
    """Check one completed output set, its cohort, and the scientific input contract."""
    issues = _new_marker_issues()
    output_paths = eval_output_paths(prefix)
    _audit_output_files(output_paths, model, issues)

    marker_path = generation_marker_path(prefix)
    if not marker_path.is_file():
        issues["markers_missing"].append(model)
        return issues
    marker = _load_marker(marker_path, model, issues)
    if marker is None:
        return issues

    _audit_marker_metadata(marker, model, expected_runs, issues)
    _audit_marker_outputs(marker, output_paths, model, issues)
    if model == "alphanovo" and alphabet_contract is None:
        issues["marker_errors"].append(
            f"{model}:input-evidence:AlphaNovo publication requires an explicitly configured saved alphabet contract"
        )
        return issues
    try:
        generation_evidence(pred_dir, gt_path, cohort_path, model=model, alphabet_contract=alphabet_contract)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        issues["marker_errors"].append(f"{model}:input-evidence:{exc}")
    return issues


def _n_labeled(path: Path) -> int:
    """Read and validate the single denominator recorded in an overall table."""
    values = pd.read_csv(path, usecols=["n_labeled"])["n_labeled"]
    if len(values) != 1:
        raise ValueError(f"{path} must contain exactly one overall row")
    return int(values.iloc[0])


def _audit_models(  # noqa: PLR0913 - compare outputs against independent cohort and input evidence
    eval_dir: str,
    pred_dirs: dict[str, str],
    expected_runs: list[str],
    labeled: int,
    gt_path: str,
    cohort_path: str,
    alphabet_contracts: dict[str, str],
) -> tuple[dict[str, int], dict[str, list[str]], list[str]]:
    """Audit all registered model generations and return their aggregated failures."""
    counts: dict[str, int] = {}
    issue_groups: dict[str, list[str]] = {
        "markers_missing": [],
        "files_missing": [],
        "run_list_mismatches": [],
        "marker_errors": [],
        "denominator_mismatches": [],
    }
    incomplete_models: list[str] = []
    for model, pred_dir in pred_dirs.items():
        prefix = Path(eval_dir) / f"eval_{model}"
        issues = _audit_marker(
            prefix, model, expected_runs, pred_dir, gt_path, cohort_path, alphabet_contracts.get(model)
        )
        for name, values in issues.items():
            issue_groups[name].extend(values)
        try:
            counts[model] = _n_labeled(eval_output_paths(prefix)["overall"])
        except (OSError, ValueError, KeyError) as exc:
            issue_groups["marker_errors"].append(f"{model}:overall:{type(exc).__name__}")
        else:
            if counts[model] != labeled:
                issue_groups["denominator_mismatches"].append(f"{model}:{counts[model]}")
        if any(issues.values()) or model not in counts or counts.get(model) != labeled:
            incomplete_models.append(model)
    return counts, issue_groups, incomplete_models


def audit_variant(key: str, *, deleaked: bool) -> dict[str, object]:
    """Audit every publication artifact and denominator for one benchmark variant.

    Parameters
    ----------
    key : str
        Benchmark key in :data:`deleak.BENCHMARKS`.
    deleaked : bool
        Whether to audit the deleaked variant.

    Returns
    -------
    dict[str, object]
        One CLI-ready report row with counts and concrete cohort/output failures.
    """
    bench = BENCHMARKS[key]
    gt_path, eval_dir, suffix = variant(key, deleaked=deleaked)
    try:
        expected_runs = sorted(shared_rawbases(bench))
        labeled = len(cohort_labels(gt_path, bench.cohort_path).drop_duplicates(["rawbase", "scan"]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {
            "benchmark": key,
            "variant": suffix.lstrip("_") or "full",
            "ok": False,
            "marker_errors": f"cohort:{exc}",
            "models_expected": len(bench.pred_dirs) + len(bench.unavailable_models),
            "unavailable_models": bench.unavailable_models,
            "models_complete": 0,
        }

    shared_path = Path(bench.eval_dir) / "shared_rawbases.txt"
    listed_runs = set(shared_path.read_text(encoding="utf-8").split()) if shared_path.is_file() else set()
    expected_run_set = set(expected_runs)
    run_list_match = listed_runs == expected_run_set
    counts, issue_groups, incomplete_models = _audit_models(
        eval_dir,
        bench.pred_dirs,
        expected_runs,
        labeled,
        gt_path,
        bench.cohort_path,
        bench.alphabet_contracts,
    )

    disagreeing = sorted(set(counts.values()) - {labeled})
    ok = run_list_match and not incomplete_models
    return {
        "benchmark": key,
        "variant": suffix.lstrip("_") or "full",
        "shared_runs": len(expected_runs),
        "runs_on_disk": len(listed_runs),
        "runs_missing": ",".join(sorted(expected_run_set - listed_runs)),
        "runs_extra": ",".join(sorted(listed_runs - expected_run_set)),
        "run_list_match": run_list_match,
        "gt_labeled": labeled,
        "models_expected": len(bench.pred_dirs) + len(bench.unavailable_models),
        "unavailable_models": bench.unavailable_models,
        "models_scored": len(counts),
        "models_complete": len(bench.pred_dirs) - len(incomplete_models),
        "models_missing": ",".join(model for model in bench.pred_dirs if model not in counts),
        "models_incomplete": ",".join(incomplete_models),
        "n_labeled_values": ",".join(str(n) for n in sorted(set(counts.values()))),
        "disagreeing": ",".join(str(n) for n in disagreeing),
        **{name: ",".join(values) for name, values in issue_groups.items()},
        "ok": ok,
    }


@app.command()
def main(dataset: str = typer.Option(None, help="Single benchmark key; omit for all.")) -> None:
    """Report the denominator of every registered benchmark variant and exit non-zero on disagreement."""
    keys = list(BENCHMARKS) if dataset is None else [dataset]
    rows = [audit_variant(key, deleaked=deleaked) for key in keys for deleaked in (False, True)]
    report = pd.DataFrame(rows)
    logger.info("\n" + report.to_string(index=False))

    broken = report[~report["ok"]]
    if not broken.empty:
        logger.error(f"{len(broken)} variant(s) do not share one denominator")
        sys.exit(1)
    logger.info("every available model of every variant was scored on the same labeled spectra")


if __name__ == "__main__":
    app()
