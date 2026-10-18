"""Evaluate native/adapted HLA predictions on a frozen spectrum cohort.

Use three positional paths and required --cohort-path; --rawbase-file is optional.
Missing inputs fail before publication. Missing predictions on supplied spectra are recall misses.
Sequencing correctness uses PTM-aware, same-spectrum Novor mass matching.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from experiments.benchmark.artifacts import file_identity, source_identity
from experiments.immunopeptidomics.shared import input_evidence as ie
from experiments.immunopeptidomics.shared import novor
from experiments.immunopeptidomics.shared.atomic_io import write_csv_atomic, write_text_atomic
from external_model_evals.alphanovo import load_alphabet_contract

GENERATION_SCHEMA_VERSION = 3
EVAL_OUTPUT_SUFFIXES = ("overall", "per_allele", "per_length", "curve", "per_allele_curve")
app = typer.Typer(add_completion=False, help=__doc__)


@dataclass(frozen=True)
class _OutputPayload:
    overall: dict[str, object]
    per_allele: pd.DataFrame
    per_length: pd.DataFrame
    scored: pd.DataFrame
    shared_runs: list[str]
    evidence: dict


def _threshold_curve(frame: pd.DataFrame) -> pd.DataFrame:
    """One point per achievable non-NaN-score threshold; ties are indivisible."""
    columns = ["coverage", "pep_recall", "aa_recall", "metric_endpoint"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    selected = frame[frame["emitted"] & frame["score"].notna()].sort_values("score", ascending=False)
    if selected.empty:
        return pd.DataFrame(columns=columns)
    groups = selected.groupby("score", sort=True).agg(
        n=("novor_match", "size"), matches=("novor_match", "sum"), aa=("n_match_aa", "sum")
    )
    cumulative = groups.sort_index(ascending=False).cumsum()
    return pd.DataFrame(
        {
            "coverage": cumulative["n"].to_numpy() / len(frame),
            "pep_recall": cumulative["matches"].to_numpy() / len(frame),
            "aa_recall": cumulative["aa"].to_numpy() / frame["n_targ_aa"].sum(),
            "metric_endpoint": novor.METRIC_ENDPOINT,
        }
    )


def summarize(df: pd.DataFrame) -> dict:
    """Summarize PTM-aware accuracy after input opportunity has been verified."""
    return {**novor.summarize(df), "n_supplied": len(df), "n_no_input": 0}


def eval_output_paths(out_prefix: str | Path) -> dict[str, Path]:
    return {suffix: Path(f"{out_prefix}_{suffix}.csv") for suffix in EVAL_OUTPUT_SUFFIXES}


def generation_marker_path(out_prefix: str | Path) -> Path:
    return Path(f"{out_prefix}_generation.json")


def generation_evidence(
    pred_dir: str,
    gt_parquet: str,
    cohort_path: str,
    *,
    model: str | None = None,
    alphabet_contract: str | Path | None = None,
) -> dict:
    evidence = ie.verify_input_receipt(
        pred_dir, gt_parquet, cohort_path, model=model, alphabet_contract=alphabet_contract
    )
    if evidence["alphabet_contract"] is not None:
        load_alphabet_contract(Path(evidence["alphabet_contract"]["path"]))
    labels = ie.cohort_labels(gt_parquet, cohort_path)
    keys = ie.spectrum_keys(labels)
    return {
        **evidence,
        "evaluated_spectra": {"n": len(keys), "sha256": ie.keys_sha256(keys)},
        "reference_chemistry": [file_identity(path) for path in novor.chemistry_paths(gt_parquet, cohort_path)],
        "metric_endpoint": novor.METRIC_ENDPOINT,
        "producer": source_identity(Path(__file__).resolve().parents[3]),
    }


def _write_generation_marker(out_prefix: str | Path, shared_runs: list[str], evidence: dict) -> None:
    marker = {
        "schema_version": GENERATION_SCHEMA_VERSION,
        "outputs": {suffix: {"path": path.name} for suffix, path in eval_output_paths(out_prefix).items()},
        "shared_runs": shared_runs,
        "evidence": evidence,
    }
    write_text_atomic(json.dumps(marker, indent=2, sort_keys=True) + "\n", generation_marker_path(out_prefix))


def _write_outputs(out_prefix: str | Path, payload: _OutputPayload) -> None:
    assert payload.overall["n_supplied"] == len(payload.scored), "summary and scored spectrum counts differ"
    assert set(payload.scored["rawbase"]) <= set(payload.shared_runs), "scored spectra include undeclared runs"
    paths = eval_output_paths(out_prefix)
    write_csv_atomic(pd.DataFrame([payload.overall]), paths["overall"], sep=",")
    write_csv_atomic(payload.per_allele, paths["per_allele"], sep=",")
    write_csv_atomic(payload.per_length, paths["per_length"], sep=",")
    _dump_curve(payload.scored, paths["curve"])
    _dump_per_allele_curve(payload.scored, paths["per_allele_curve"])
    _write_generation_marker(out_prefix, payload.shared_runs, payload.evidence)


def evaluate_model(  # noqa: PLR0913 - explicit prediction, cohort, and saved vocabulary inputs
    pred_dir: str,
    gt_parquet: str,
    out_prefix: str,
    rawbase_file: str | None = None,
    cohort_path: str | None = None,
    alphabet_contract: str | Path | None = None,
) -> pd.DataFrame:
    generation_marker_path(out_prefix).unlink(missing_ok=True)
    if cohort_path is None:
        if rawbase_file is None:
            raise ValueError(
                "a frozen cohort manifest is required; prediction presence does not define the denominator"
            )
        cohort_path = str(Path(rawbase_file).with_name("input_cohort.json"))
    cohort = ie.load_cohort(cohort_path)
    keep = set(cohort["runs"])
    if rawbase_file and set(Path(rawbase_file).read_text().split()) != keep:
        raise ValueError("declared run list differs from the frozen input cohort")
    evidence = generation_evidence(pred_dir, gt_parquet, cohort_path, alphabet_contract=alphabet_contract)
    bound_contract = evidence["alphabet_contract"]
    m = novor.score_predictions(
        pred_dir,
        gt_parquet,
        cohort_path,
        alphabet_contract=bound_contract["path"] if bound_contract is not None else None,
    )
    m["input_supplied"] = True
    gt_peptides = set(m["pep_gt"])
    correctly_assigned = set(m.loc[m["novor_match"], "pep_gt"])
    overall = summarize(m)
    overall.update(
        {
            "reference_backbone_recall": len(correctly_assigned) / len(gt_peptides) if gt_peptides else float("nan"),
            "correctly_assigned_unique_peptides": len(correctly_assigned),
            "gt_peptides": len(gt_peptides),
        }
    )
    per_allele = m.groupby("allele").apply(lambda d: pd.Series(summarize(d)), include_groups=False).reset_index()
    m["len_bin"] = pd.cut(
        m["nAA"], [0, 12, 15, 18, 21, 25, 100], labels=["<=12", "13-15", "16-18", "19-21", "22-25", ">25"]
    )
    per_length = (
        m.groupby("len_bin", observed=True).apply(lambda d: pd.Series(summarize(d)), include_groups=False).reset_index()
    )
    _write_outputs(out_prefix, _OutputPayload(overall, per_allele, per_length, m, sorted(keep), evidence))
    print("OVERALL:", overall)
    return m


def _dump_curve(m: pd.DataFrame, path: str | Path, n_points: int = 500) -> None:
    curve = _threshold_curve(m)
    if len(curve) > n_points:
        curve = curve.iloc[np.linspace(0, len(curve) - 1, n_points).astype(int)]
    write_csv_atomic(curve, path, sep=",")


def _dump_per_allele_curve(m: pd.DataFrame, path: str | Path, n_points: int = 200) -> None:
    blocks = []
    for allele, group in m.groupby("allele"):
        curve = _threshold_curve(group)
        if len(curve) > n_points:
            curve = curve.iloc[np.linspace(0, len(curve) - 1, n_points).astype(int)]
        curve.insert(0, "allele", allele)
        blocks.append(curve)
    frame = (
        pd.concat(blocks, ignore_index=True)
        if blocks
        else pd.DataFrame(columns=["allele", "coverage", "pep_recall", "aa_recall", "metric_endpoint"])
    )
    write_csv_atomic(frame, path, sep=",")


@app.command()
def main(  # noqa: PLR0913 - CLI exposes distinct prediction, reference, cohort and vocabulary paths
    pred_dir: str = typer.Argument(...),
    gt_parquet: str = typer.Argument(...),
    out_prefix: str = typer.Argument(...),
    cohort_path: str = typer.Option(..., "--cohort-path"),
    rawbase_file: str | None = typer.Option(None, "--rawbase-file"),
    alphabet_contract: Path | None = typer.Option(None, "--alphabet-contract"),
) -> None:
    """Write PTM-aware metrics for a supplied frozen cohort."""
    evaluate_model(pred_dir, gt_parquet, out_prefix, rawbase_file, cohort_path, alphabet_contract)


if __name__ == "__main__":
    app()
