import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from alphanovo.constants import MODIFICATIONS
from alphanovo.tokenizers import Alphabet
from experiments.benchmark import artifacts
from experiments.immunopeptidomics.shared import audit_denominators, campaign, deleak, eval_model, input_evidence, novor


def _benchmark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    models: tuple[str, ...] = ("model_a", "model_b"),
    runs: tuple[str, ...] = ("run_a",),
    scans: tuple[int, ...] = (1,),
    supplied_scans: tuple[int, ...] | None = None,
    prediction_rows: list[list] | None = None,
    alphabet_contract: Path | None = None,
    reference_peptide: str = "AAAA",
    reference_mods: str = "",
    reference_sites: str = "",
) -> tuple[deleak.Benchmark, Path, Path]:
    gt_path = tmp_path / "gt.parquet"
    pd.DataFrame(
        [
            {
                "rawbase": run,
                "scan": scan,
                "peptide_unmod": reference_peptide,
                "sequence": reference_peptide,
                "mods": reference_mods,
                "mod_sites": reference_sites,
                "sample": "sample_a",
                "nAA": len(reference_peptide),
            }
            for run in runs
            for scan in scans
        ]
    ).to_parquet(gt_path, index=False)
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    shared_path = eval_dir / "shared_rawbases.txt"
    shared_path.write_text("".join(f"{run}\n" for run in runs))
    cohort_path = eval_dir / "input_cohort.json"
    input_evidence.freeze_cohort(gt_path, shared_path, cohort_path)
    input_dir = tmp_path / "mgf"
    input_dir.mkdir()
    for run in runs:
        (input_dir / f"{run}.mgf").write_text(
            "".join(
                f"BEGIN IONS\nSCANS={scan}\nPEPMASS=400\nCHARGE=2+\n100 10\nEND IONS\n"
                for scan in (scans if supplied_scans is None else supplied_scans)
            )
        )
    inventory = input_evidence.input_inventory(input_dir, "mgf")
    pred_dirs: dict[str, str] = {}
    columns = ["spec_idx", "peptide_prediction" if alphabet_contract else "prediction_raw", "score"]
    for model in models:
        pred_dir = tmp_path / f"predictions_{model}"
        pred_dir.mkdir()
        manifest_path = pred_dir / "input_manifest.json"
        manifest = {
            "schema_version": 1,
            "model": model,
            "cohort": artifacts.file_identity(cohort_path),
            "reference": input_evidence.reference_identity(gt_path),
            "inputs": inventory,
        }
        if alphabet_contract is not None:
            manifest["alphabet_contract"] = artifacts.file_identity(alphabet_contract)
        manifest_path.write_text(json.dumps(manifest))
        for run in runs:
            prediction = pred_dir / f"{run}_predictions.csv"
            rows = prediction_rows if prediction_rows is not None else [[scan, "AAAA", 0.9] for scan in scans]
            pd.DataFrame(rows, columns=columns).to_csv(prediction, index=False)
        pred_dirs[model] = str(pred_dir)

    bench = deleak.Benchmark("I", str(gt_path), str(eval_dir), pred_dirs)
    registry = {"fixture": bench}
    monkeypatch.setattr(deleak, "BENCHMARKS", registry)
    monkeypatch.setattr(audit_denominators, "BENCHMARKS", registry)
    return bench, gt_path, shared_path


def _write_evaluation_outputs(bench: deleak.Benchmark, gt_path: Path, shared_path: Path) -> None:
    for model, pred_dir in bench.pred_dirs.items():
        eval_model.evaluate_model(
            pred_dir,
            str(gt_path),
            str(Path(bench.eval_dir) / f"eval_{model}"),
            str(shared_path),
        )


def test_explicit_unavailable_model_is_reported_without_imputing_predictions(tmp_path, monkeypatch):
    original, gt, runs = _benchmark(tmp_path, monkeypatch)
    config = tmp_path / "campaign.json"
    reason = "Native candidate initialization failed"
    config.write_text(
        json.dumps(
            {
                "fixture": {
                    "gt": original.gt,
                    "eval_dir": original.eval_dir,
                    "cohort_path": original.cohort_path,
                    "pred_dirs": {"model_a": original.pred_dirs["model_a"]},
                    "unavailable_models": {"model_b": reason},
                }
            }
        )
    )
    monkeypatch.setenv("HLA_CAMPAIGN_CONFIG", str(config))
    configured = deleak._configured_benchmarks()
    monkeypatch.setattr(deleak, "BENCHMARKS", configured)
    monkeypatch.setattr(audit_denominators, "BENCHMARKS", configured)
    bench = configured["fixture"]
    assert bench.unavailable_models == {"model_b": reason}
    assert bench.gt == original.gt
    assert bench.cohort_path == original.cohort_path
    _write_evaluation_outputs(bench, gt, runs)
    report = audit_denominators.audit_variant("fixture", deleaked=False)
    assert report["ok"] is True
    assert report["models_expected"] == 2
    assert report["models_complete"] == 1
    assert report["unavailable_models"] == {"model_b": reason}
    assert report["gt_labeled"] == 1
    assert not (Path(bench.eval_dir) / "eval_model_b_overall.csv").exists()
    Path(bench.cohort_path).unlink()
    assert audit_denominators.audit_variant("fixture", deleaked=False)["unavailable_models"] == {"model_b": reason}


@pytest.mark.parametrize(
    ("active", "unavailable"),
    [
        (("model_a",), {}),
        (("model_a",), {"model_b": ""}),
        (("model_a",), {"model_b": "   "}),
        (("model_a",), {"model_b": None}),
        (("model_a", "model_b"), {"model_b": "Unavailable"}),
        (("model_a",), {"unknown": "Unavailable"}),
        (("model_a", "unknown"), {"model_b": "Unavailable"}),
    ],
)
def test_hla_availability_rejects_silent_missing_overlap_unknown_or_empty_reasons(
    tmp_path, monkeypatch, active, unavailable
):
    original, _, _ = _benchmark(tmp_path, monkeypatch)
    config = tmp_path / "campaign.json"
    config.write_text(
        json.dumps(
            {
                "fixture": {
                    "gt": original.gt,
                    "eval_dir": original.eval_dir,
                    "cohort_path": original.cohort_path,
                    "pred_dirs": {model: str(tmp_path / model) for model in active},
                    "unavailable_models": unavailable,
                }
            }
        )
    )
    monkeypatch.setenv("HLA_CAMPAIGN_CONFIG", str(config))
    with pytest.raises(ValueError, match="every registered model exactly once"):
        deleak._configured_benchmarks()


def _marker(prefix: Path) -> dict[str, Any]:
    return json.loads(Path(f"{prefix}_generation.json").read_text())


def _rewrite_marker(prefix: Path, marker: dict[str, Any]) -> None:
    Path(f"{prefix}_generation.json").write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n")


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
            "novor_match": pd.Series(dtype=bool),
            "n_match_aa": pd.Series(dtype=int),
            "n_targ_aa": pd.Series(dtype=int),
            "emitted": pd.Series(dtype=bool),
            "allele": pd.Series(dtype=str),
        }
    )
    curve = tmp_path / "curve.csv"
    per_allele_curve = tmp_path / "per_allele_curve.csv"

    eval_model._dump_curve(scored, curve)
    eval_model._dump_per_allele_curve(scored, per_allele_curve)

    assert pd.read_csv(curve).columns.tolist() == ["coverage", "pep_recall", "aa_recall", "metric_endpoint"]
    assert pd.read_csv(curve).empty
    assert pd.read_csv(per_allele_curve).columns.tolist() == [
        "allele",
        "coverage",
        "pep_recall",
        "aa_recall",
        "metric_endpoint",
    ]
    assert pd.read_csv(per_allele_curve).empty


@pytest.mark.parametrize("suffix", ["curve", "per_allele_curve"])
def test_audit_rejects_missing_curve_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
) -> None:
    bench, gt_path, shared_path = _benchmark(tmp_path, monkeypatch)
    _write_evaluation_outputs(bench, gt_path, shared_path)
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
    _write_evaluation_outputs(bench, gt_path, shared_path)
    shared_path.write_text("run_b\n")
    for model in bench.pred_dirs:
        prefix = Path(bench.eval_dir) / f"eval_{model}"
        marker = _marker(prefix)
        marker["shared_runs"] = ["run_b"]
        _rewrite_marker(prefix, marker)

    report = audit_denominators.audit_variant("fixture", deleaked=False)
    assert report["ok"] is False
    assert report["models_complete"] == 0


def test_audit_rejects_wrong_denominator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench, gt_path, shared_path = _benchmark(tmp_path, monkeypatch)
    _write_evaluation_outputs(bench, gt_path, shared_path)
    prefix = Path(bench.eval_dir) / "eval_model_a"
    overall_path = eval_model.eval_output_paths(prefix)["overall"]
    overall = pd.read_csv(overall_path)
    overall.loc[0, "n_labeled"] = 2
    eval_model.write_csv_atomic(overall, overall_path)

    report = audit_denominators.audit_variant("fixture", deleaked=False)
    assert report["ok"] is False
    assert report["denominator_mismatches"] == "model_a:2"


def test_missing_input_is_not_an_abstention(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bench, gt, runs = _benchmark(
        tmp_path, monkeypatch, scans=(1, 2), supplied_scans=(1,), prediction_rows=[[1, "AAAA", 0.9]]
    )
    with pytest.raises(ValueError, match="no input opportunity for 1 labelled spectra"):
        _write_evaluation_outputs(bench, gt, runs)
    assert not eval_model.generation_marker_path(Path(bench.eval_dir) / "eval_model_a").exists()
    assert audit_denominators.audit_variant("fixture", deleaked=False)["ok"] is False


def test_supplied_spectrum_without_prediction_is_a_recall_miss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bench, gt, runs = _benchmark(tmp_path, monkeypatch, scans=(1, 2), prediction_rows=[[1, "AAAA", 0.9]])
    _write_evaluation_outputs(bench, gt, runs)
    overall = pd.read_csv(Path(bench.eval_dir) / "eval_model_a_overall.csv").iloc[0]
    assert overall["n_labeled"] == 2
    assert overall["n_abstained"] == 1
    assert overall["peptide_recall"] == 0.5
    assert overall["peptide_precision"] == 1.0
    assert audit_denominators.audit_variant("fixture", deleaked=False)["ok"] is True


def test_equal_runs_and_spectrum_counts_cannot_hide_different_input_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench, gt, runs = _benchmark(tmp_path, monkeypatch, scans=(1, 2), supplied_scans=(1, 3))
    with pytest.raises(ValueError, match="no input opportunity"):
        _write_evaluation_outputs(bench, gt, runs)


def test_invalid_emissions_blanks_ties_and_missing_confidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [[1, "AAAA", 0.5], [2, "AAAA", 0.5], [3, "A?AA", 0.9], [4, "", 0.8], [5, "AAAA", None]]
    bench, gt, runs = _benchmark(tmp_path, monkeypatch, scans=(1, 2, 3, 4, 5, 6), prediction_rows=rows)
    scored = eval_model.evaluate_model(bench.pred_dirs["model_a"], str(gt), str(tmp_path / "evaluated"), str(runs))
    summary = eval_model.summarize(scored)
    assert summary["n_predicted"] == 4
    assert summary["n_invalid_emitted"] == 1
    assert summary["n_abstained"] == 2
    assert summary["peptide_recall"] == 0.5
    assert summary["peptide_precision"] == 0.75
    assert summary["n_unranked_emitted"] == 1
    assert summary["confidence_curve_status"] == "missing_confidence"
    assert scored.loc[scored["scan"].isin([3, 4, 6]), "pep_pred"].tolist() == ["", "", ""]
    curve = eval_model._threshold_curve(scored)
    assert curve["coverage"].tolist() == pytest.approx([1 / 6, 3 / 6])
    assert curve["pep_recall"].tolist() == pytest.approx([0.0, 2 / 6])
    pd.testing.assert_frame_equal(curve, eval_model._threshold_curve(scored.iloc[::-1]))


@pytest.fixture
def native_contract(tmp_path):
    alphabet = Alphabet(
        amino_acids=["A", "M"],
        modifications={"[Oxidation@M]": MODIFICATIONS["[Oxidation@M]"]},
        smiles_equivalences={},
    )
    contract = tmp_path / "alphabet.json"
    contract.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "amino_acids": ["A", "M"],
                "modifications": {"[Oxidation@M]": MODIFICATIONS["[Oxidation@M]"]},
                "smiles_equivalences": {},
                "tokens": alphabet.tokens,
            }
        )
    )
    return alphabet, contract


def test_native_hla_evaluation_uses_saved_ids_and_rejects_different_contract(tmp_path, monkeypatch, native_contract):
    alphabet, contract = native_contract
    correct = alphabet.encode("AAAM", "Oxidation@M", "4")
    invalid = [alphabet.cls_idx, alphabet.tok_to_idx["A"], alphabet.unk_idx, alphabet.eos_idx]
    rows = [[1, correct, 1.0], [2, invalid, 0.8], [3, [alphabet.cls_idx, alphabet.eos_idx], 0.6]]
    bench, gt, runs = _benchmark(
        tmp_path,
        monkeypatch,
        models=("alphanovo",),
        scans=(1, 2, 3, 4),
        prediction_rows=rows,
        alphabet_contract=contract,
        reference_peptide="AAAM",
        reference_mods="Oxidation@M",
        reference_sites="4",
    )
    prefix = tmp_path / "native_eval"
    scored = eval_model.evaluate_model(bench.pred_dirs["alphanovo"], str(gt), str(prefix), str(runs))
    summary = eval_model.summarize(scored)
    assert (summary["n_predicted"], summary["n_invalid_emitted"], summary["n_abstained"]) == (2, 1, 2)
    assert summary["peptide_recall"] == 0.25
    assert summary["peptide_precision"] == 0.5
    foreign = tmp_path / "different_alphabet.json"
    foreign.write_bytes(contract.read_bytes())
    with pytest.raises(ValueError, match="differs from input manifest"):
        eval_model.evaluate_model(
            bench.pred_dirs["alphanovo"], str(gt), str(prefix), str(runs), alphabet_contract=foreign
        )


def test_confidence_curve_uses_micro_aa_counts_and_infinite_thresholds() -> None:
    frame = pd.DataFrame(
        {
            "score": [float("inf"), 0.5, 0.5, float("-inf"), float("nan")],
            "novor_match": [True, False, True, False, True],
            "n_match_aa": [2, 1, 8, 0, 4],
            "n_targ_aa": [2, 4, 8, 2, 4],
            "emitted": True,
        }
    )
    curve = eval_model._threshold_curve(frame)
    assert curve["coverage"].tolist() == pytest.approx([0.2, 0.6, 0.8])
    assert curve["pep_recall"].tolist() == pytest.approx([0.2, 0.4, 0.4])
    assert curve["aa_recall"].tolist() == pytest.approx([2 / 20, 11 / 20, 11 / 20])
    pd.testing.assert_frame_equal(curve, eval_model._threshold_curve(frame.iloc[::-1]))


def test_deleaked_variant_retains_full_input_opportunity_requirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench, gt, runs = _benchmark(tmp_path, monkeypatch, scans=(1, 2), supplied_scans=(1,))
    pd.read_parquet(gt).iloc[:1].to_parquet(bench.gt_deleaked, index=False)
    with pytest.raises(ValueError, match="no input opportunity"):
        eval_model.evaluate_model(bench.pred_dirs["model_a"], bench.gt_deleaked, str(tmp_path / "deleaked"), str(runs))


def test_cohort_does_not_follow_prediction_availability(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bench, _, _ = _benchmark(tmp_path, monkeypatch)
    prediction = Path(bench.pred_dirs["model_a"]) / "run_a_predictions.csv"
    prediction.rename(prediction.with_name("different_run_predictions.csv"))
    assert deleak.shared_rawbases(bench) == {"run_a"}


def test_reference_recall_excludes_unlabelled_prediction_spectra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench, gt, runs = _benchmark(
        tmp_path,
        monkeypatch,
        supplied_scans=(1, 2, 3),
        prediction_rows=[[1, "CCCC", 0.9], [2, "AAAA", 0.7], [3, "DDDD", 0.6]],
    )
    _write_evaluation_outputs(bench, gt, runs)
    overall = pd.read_csv(Path(bench.eval_dir) / "eval_model_a_overall.csv").iloc[0]
    assert overall["gt_peptides"] == 1
    assert overall["reference_backbone_recall"] == 0.0
    assert overall["correctly_assigned_unique_peptides"] == 0


@pytest.mark.parametrize("change", ["missing_file", "different_spectra"])
def test_input_manifest_cannot_mask_missing_supplied_spectra(tmp_path, monkeypatch, change):
    bench, gt, runs = _benchmark(tmp_path, monkeypatch, models=("model_a",), scans=(1, 2))
    source = tmp_path / "mgf" / "run_a.mgf"
    if change == "missing_file":
        source.unlink()
        expected_error = FileNotFoundError
    else:
        source.write_text(source.read_text().replace("SCANS=2", "SCANS=3"))
        expected_error = ValueError
    with pytest.raises(expected_error):
        eval_model.evaluate_model(bench.pred_dirs["model_a"], str(gt), str(tmp_path / "evaluated"), str(runs))
    assert not eval_model.generation_marker_path(tmp_path / "evaluated").exists()


def test_prediction_outputs_require_complete_cohort(tmp_path, monkeypatch):
    bench, gt, _ = _benchmark(tmp_path, monkeypatch, models=("model_a",), runs=("run_a", "run_b"))
    pred_dir = Path(bench.pred_dirs["model_a"])
    cohort = Path(bench.eval_dir) / "input_cohort.json"
    inputs = input_evidence.load_input_spectra(pred_dir, gt, cohort)
    assert set(inputs.itertuples(index=False, name=None)) == {("run_a", 1), ("run_b", 1)}
    missing = pred_dir / "run_b_predictions.csv"
    missing.unlink()
    with pytest.raises(ValueError, match="cohort is incomplete"):
        input_evidence.verify_input_receipt(pred_dir, gt, cohort)


def test_native_campaign_wrapper_produces_scorable_bound_ids(tmp_path, monkeypatch, native_contract):
    alphabet, contract = native_contract
    bench, gt, runs = _benchmark(
        tmp_path, monkeypatch, models=(), reference_peptide="AAAM", reference_mods="Oxidation@M", reference_sites="4"
    )
    native_ids = alphabet.encode("AAAM", "Oxidation@M", "4")
    csv_content = f'spec_idx,peptide_prediction,score\n1,"{native_ids}",1.0\n'
    runner_path = tmp_path / "runner.py"
    runner_path.write_text(
        "import sys\nfrom pathlib import Path\n\n"
        "assert 'SCANS=1' in (Path(sys.argv[1]) / 'run_a.mgf').read_text()\n"
        f"(Path(sys.argv[2]) / 'run_a_predictions.csv').write_text({csv_content!r})\n"
    )
    pred_dir = tmp_path / "native_campaign"
    args = [
        "run",
        "--cohort",
        bench.cohort_path,
        "--input-dir",
        str(tmp_path / "mgf"),
        "--input-format",
        "mgf",
        "--pred-dir",
        str(pred_dir),
        "--model",
        "alphanovo",
    ]
    command = ["--", sys.executable, str(runner_path), "{input_dir}", "{pred_dir}"]
    runner = CliRunner()
    missing = runner.invoke(campaign.app, [*args, *command])
    assert missing.exit_code == 2
    assert not pred_dir.exists()
    result = runner.invoke(campaign.app, [*args, "--alphabet-contract", str(contract), *command])
    assert result.exit_code == 0, result.exception
    scored = eval_model.evaluate_model(
        str(pred_dir), str(gt), str(tmp_path / "campaign_eval"), str(runs), alphabet_contract=contract
    )
    assert eval_model.summarize(scored)["peptide_recall"] == 1.0


def test_audit_rejects_legacy_backbone_generation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bench, gt, runs = _benchmark(tmp_path, monkeypatch)
    _write_evaluation_outputs(bench, gt, runs)
    prefix = Path(bench.eval_dir) / "eval_model_a"
    marker = _marker(prefix)
    marker["schema_version"] = 2
    _rewrite_marker(prefix, marker)
    assert audit_denominators.audit_variant("fixture", deleaked=False)["ok"] is False


def test_wrong_ptm_never_recovers_reference_backbone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bench, gt, runs = _benchmark(
        tmp_path,
        monkeypatch,
        reference_peptide="AMMA",
        reference_mods="Oxidation@M",
        reference_sites="2",
        scans=(1, 2),
        prediction_rows=[[1, "AMMA", 0.9], [2, "AMM[Oxidation]A", 0.8]],
    )
    _write_evaluation_outputs(bench, gt, runs)
    overall = pd.read_csv(Path(bench.eval_dir) / "eval_model_a_overall.csv").iloc[0]
    assert overall["peptide_recall"] == 0.0
    assert overall["peptide_precision"] == 0.0
    assert overall["reference_backbone_recall"] == 0.0
    assert overall["correctly_assigned_unique_peptides"] == 0
    assert overall["gt_peptides"] == 1


def test_typer_requires_cohort_and_writes_ptm_aware_outputs(tmp_path, monkeypatch):
    bench, gt, _runs = _benchmark(tmp_path, monkeypatch)
    prefix = tmp_path / "cli_eval"
    args = [bench.pred_dirs["model_a"], str(gt), str(prefix)]
    runner = CliRunner()
    assert runner.invoke(eval_model.app, args).exit_code == 2
    result = runner.invoke(eval_model.app, [*args, "--cohort-path", bench.cohort_path])
    assert result.exit_code == 0, result.exception
    overall = pd.read_csv(f"{prefix}_overall.csv").iloc[0]
    assert overall["peptide_recall"] == 1.0
    assert overall["metric_endpoint"] == novor.METRIC_ENDPOINT


def test_curve_ranks_predictions_not_reference_search_scores(tmp_path, monkeypatch):
    bench, gt, runs = _benchmark(
        tmp_path, monkeypatch, scans=(1, 2), prediction_rows=[[1, "CCCC", 0.1], [2, "AAAA", 0.9]]
    )
    labels = pd.read_parquet(gt)
    labels["score"] = [100.0, 1.0]
    labels.to_parquet(gt)
    scored = eval_model.evaluate_model(bench.pred_dirs["model_a"], str(gt), str(tmp_path / "ranked"), str(runs))
    curve = eval_model._threshold_curve(scored)
    assert curve["coverage"].tolist() == [0.5, 1.0]
    assert curve["pep_recall"].tolist() == [0.5, 0.5]
    assert curve["aa_recall"].tolist() == [0.5, 0.5]
