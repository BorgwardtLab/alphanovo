import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from experiments.immunopeptidomics.shared import audit_denominators, deleak, eval_model


def _benchmark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    models: tuple[str, ...] = ("model_a", "model_b"),
) -> tuple[deleak.Benchmark, Path, Path]:
    gt_path = tmp_path / "gt.parquet"
    pd.DataFrame([{"rawbase": "run_a", "scan": 1, "peptide_unmod": "AAAA", "sample": "sample_a", "nAA": 4}]).to_parquet(
        gt_path, index=False
    )
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    pred_dirs: dict[str, str] = {}
    columns = ["spec_idx", "predicted_0_detokenized_unmodified", "score"]
    for model in models:
        pred_dir = tmp_path / f"predictions_{model}"
        pred_dir.mkdir()
        pd.DataFrame([[1, "AAAA", 0.9]], columns=columns).to_csv(
            pred_dir / "run_a_predictions.csv",
            index=False,
        )
        pred_dirs[model] = str(pred_dir)

    bench = deleak.Benchmark("I", str(gt_path), str(eval_dir), pred_dirs)
    registry = {"fixture": bench}
    monkeypatch.setattr(deleak, "BENCHMARKS", registry)
    monkeypatch.setattr(audit_denominators, "BENCHMARKS", registry)
    shared_path = eval_dir / "shared_rawbases.txt"
    shared_path.write_text("run_a\n")
    return bench, gt_path, shared_path


def _publish(bench: deleak.Benchmark, gt_path: Path, shared_path: Path) -> None:
    for model, pred_dir in bench.pred_dirs.items():
        eval_model.evaluate_model(
            pred_dir,
            str(gt_path),
            str(Path(bench.eval_dir) / f"eval_{model}"),
            str(shared_path),
        )


def _marker(prefix: Path) -> dict[str, Any]:
    return json.loads(Path(f"{prefix}_generation.json").read_text())


def _rewrite_marker(prefix: Path, marker: dict[str, Any]) -> None:
    Path(f"{prefix}_generation.json").write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n")


def test_eval_generation_marker_authenticates_all_five_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench, gt_path, shared_path = _benchmark(tmp_path, monkeypatch)
    _publish(bench, gt_path, shared_path)

    prefix = Path(bench.eval_dir) / "eval_model_a"
    marker = _marker(prefix)
    assert marker["schema_version"] == 1
    assert marker["shared_runs"] == ["run_a"]
    assert marker["shared_runs_sha256"] == eval_model.shared_runs_sha256(["run_a"])
    assert set(marker["outputs"]) == set(eval_model.EVAL_OUTPUT_SUFFIXES)
    for suffix, path in eval_model.eval_output_paths(prefix).items():
        entry = marker["outputs"][suffix]
        assert entry == {"path": path.name, "sha256": eval_model.sha256_file(path)}

    report = audit_denominators.audit_variant("fixture", deleaked=False)
    assert report["ok"] is True
    assert report["models_complete"] == 2


@pytest.mark.parametrize("fail_after", range(1, 6))
def test_interrupted_eval_never_retains_a_completion_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_after: int,
) -> None:
    bench, gt_path, shared_path = _benchmark(tmp_path, monkeypatch, models=("model_a",))
    prefix = Path(bench.eval_dir) / "eval_model_a"
    for path in eval_model.eval_output_paths(prefix).values():
        path.write_text("stale\n")
    marker_path = Path(f"{prefix}_generation.json")
    marker_path.write_text('{"stale": true}\n')

    write_csv_atomic = eval_model.write_csv_atomic
    writes = 0

    def interrupt_after_write(frame: pd.DataFrame, out: str | Path, *, sep: str = ",") -> None:
        nonlocal writes
        write_csv_atomic(frame, out, sep=sep)
        writes += 1
        if writes == fail_after:
            raise KeyboardInterrupt

    monkeypatch.setattr(eval_model, "write_csv_atomic", interrupt_after_write)
    with pytest.raises(KeyboardInterrupt):
        eval_model.evaluate_model(
            bench.pred_dirs["model_a"],
            str(gt_path),
            str(prefix),
            str(shared_path),
        )

    assert not marker_path.exists()
    assert all(path.exists() for path in eval_model.eval_output_paths(prefix).values())
    report = audit_denominators.audit_variant("fixture", deleaked=False)
    assert report["ok"] is False
    assert report["markers_missing"] == "model_a"


def test_empty_curves_are_explicit_schema_valid_csvs(tmp_path: Path) -> None:
    scored = pd.DataFrame(
        {
            "score": pd.Series(dtype=float),
            "exact": pd.Series(dtype=bool),
            "aa_recall": pd.Series(dtype=float),
            "allele": pd.Series(dtype=str),
        }
    )
    curve = tmp_path / "curve.csv"
    per_allele_curve = tmp_path / "per_allele_curve.csv"

    eval_model._dump_curve(scored, curve)
    eval_model._dump_per_allele_curve(scored, per_allele_curve)

    assert pd.read_csv(curve).columns.tolist() == ["coverage", "pep_recall", "aa_recall"]
    assert pd.read_csv(curve).empty
    assert pd.read_csv(per_allele_curve).columns.tolist() == ["allele", "coverage", "pep_recall", "aa_recall"]
    assert pd.read_csv(per_allele_curve).empty


@pytest.mark.parametrize("suffix", eval_model.EVAL_OUTPUT_SUFFIXES)
def test_audit_rejects_hash_drift_in_every_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
) -> None:
    bench, gt_path, shared_path = _benchmark(tmp_path, monkeypatch)
    _publish(bench, gt_path, shared_path)
    prefix = Path(bench.eval_dir) / "eval_model_a"
    path = eval_model.eval_output_paths(prefix)[suffix]
    path.write_bytes(path.read_bytes() + b"\n")

    report = audit_denominators.audit_variant("fixture", deleaked=False)
    assert report["ok"] is False
    assert f"model_a:{suffix}" in report["hash_mismatches"]


@pytest.mark.parametrize("suffix", ["curve", "per_allele_curve"])
def test_audit_rejects_missing_curve_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
) -> None:
    bench, gt_path, shared_path = _benchmark(tmp_path, monkeypatch)
    _publish(bench, gt_path, shared_path)
    prefix = Path(bench.eval_dir) / "eval_model_a"
    eval_model.eval_output_paths(prefix)[suffix].unlink()

    report = audit_denominators.audit_variant("fixture", deleaked=False)
    assert report["ok"] is False
    assert f"model_a:{suffix}" in report["files_missing"]


def test_audit_rejects_equal_count_different_run_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench, gt_path, shared_path = _benchmark(tmp_path, monkeypatch)
    _publish(bench, gt_path, shared_path)
    shared_path.write_text("run_b\n")
    for model in bench.pred_dirs:
        prefix = Path(bench.eval_dir) / f"eval_{model}"
        marker = _marker(prefix)
        marker["shared_runs"] = ["run_b"]
        marker["shared_runs_sha256"] = eval_model.shared_runs_sha256(["run_b"])
        _rewrite_marker(prefix, marker)

    report = audit_denominators.audit_variant("fixture", deleaked=False)
    assert report["ok"] is False
    assert report["shared_runs"] == report["runs_on_disk"] == 1
    assert report["runs_missing"] == "run_a"
    assert report["runs_extra"] == "run_b"
    assert report["run_list_mismatches"] == "model_a,model_b"


def test_audit_rejects_rehashed_wrong_denominator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench, gt_path, shared_path = _benchmark(tmp_path, monkeypatch)
    _publish(bench, gt_path, shared_path)
    prefix = Path(bench.eval_dir) / "eval_model_a"
    overall_path = eval_model.eval_output_paths(prefix)["overall"]
    overall = pd.read_csv(overall_path)
    overall.loc[0, "n_labeled"] = 2
    eval_model.write_csv_atomic(overall, overall_path)
    marker = _marker(prefix)
    marker["outputs"]["overall"]["sha256"] = eval_model.sha256_file(overall_path)
    _rewrite_marker(prefix, marker)

    report = audit_denominators.audit_variant("fixture", deleaked=False)
    assert report["ok"] is False
    assert report["denominator_mismatches"] == "model_a:2"
