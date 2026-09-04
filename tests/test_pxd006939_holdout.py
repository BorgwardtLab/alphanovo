import hashlib
import json
from pathlib import Path
from typing import Any

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from experiments.immunopeptidomics import make_pxd6939_summary_rows
from experiments.immunopeptidomics.hla_1 import (
    make_pxd6939_hla1_length_recall,
    make_pxd6939_hla1_motif_mirror,
)
from experiments.immunopeptidomics.hla_2 import make_pxd6939_hla2_motif_mirror, make_pxd6939_length_recall
from experiments.immunopeptidomics.shared import deleak, denovo_spectra, eval_model, logo, panel_style, search_recovery
from experiments.immunopeptidomics.shared.PXD006939 import build_gt


def _write_run(path: Path, *, spec_idx: int, sequence: str) -> None:
    precursor = np.empty(1, dtype=[("spec_idx", "<i8"), ("sequence", "S32")])
    precursor["spec_idx"] = spec_idx
    precursor["sequence"] = sequence.encode()
    with h5py.File(path, "w") as handle:
        handle.create_group("library").create_dataset("precursor_df", data=precursor)


def _write_source(source: Path) -> None:
    source.mkdir()
    _write_run(source / "class_i.hdf", spec_idx=4, sequence="PEPTIDEI")
    _write_run(source / "class_ii.hdf", spec_idx=9, sequence="LONGPEPTIDE")
    pd.DataFrame(
        [
            {
                "hla_class": "I",
                "hdf_file": "class_i.hdf",
                "ms_run_name": "run_i",
                "sample_name": "sample_i",
                "hla_a": "A*02:01",
                "hla_b": "B*07:02",
                "hla_c": "C*07:02",
                "hla_drb1": "",
            },
            {
                "hla_class": "II",
                "hdf_file": "class_ii.hdf",
                "ms_run_name": "run_ii",
                "sample_name": "sample_ii",
                "hla_a": "",
                "hla_b": "",
                "hla_c": "",
                "hla_drb1": "DRB1*04:01",
            },
        ]
    ).to_csv(source / "samples.csv", index=False)


def test_build_deleaked_reads_the_selected_source_directory(tmp_path: Path) -> None:
    source = tmp_path / "heldout"
    _write_source(source)
    out_i = tmp_path / "class_i.parquet"
    out_ii = tmp_path / "class_ii.parquet"

    build_gt._build_outputs(
        source,
        source / "samples.csv",
        out_i,
        out_ii,
        expected_rows={"I": 1, "II": 1},
    )

    class_i = pd.read_parquet(out_i)
    class_ii = pd.read_parquet(out_ii)
    assert class_i.to_dict("records") == [
        {
            "rawbase": "run_i",
            "scan": 5,
            "peptide_unmod": "PEPTIDEI",
            "nAA": 8,
            "sample": "sample_i",
            "hla": "A*02:01;B*07:02;C*07:02",
        }
    ]
    assert class_ii.to_dict("records") == [
        {
            "rawbase": "run_ii",
            "scan": 10,
            "peptide_unmod": "LONGPEPTIDE",
            "nAA": 11,
            "sample": "sample_ii",
            "dr": "DRB1*04:01",
        }
    ]


@pytest.mark.parametrize("selected_source_name", ["repro", "deleaked", "runtime"])
@pytest.mark.parametrize("protected_root_name", ["repro", "deleaked", "selected"])
@pytest.mark.parametrize("output_index", [0, 1], ids=["class_i", "class_ii"])
def test_build_outputs_rejects_every_immutable_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    selected_source_name: str,
    protected_root_name: str,
    output_index: int,
) -> None:
    roots = {name: tmp_path / name for name in ("repro", "deleaked", "runtime")}
    for root in roots.values():
        root.mkdir()
    monkeypatch.setattr(build_gt, "REPRO_DIR", roots["repro"])
    monkeypatch.setattr(build_gt, "DELEAKED_REPRO_DIR", roots["deleaked"])
    selected_source = roots[selected_source_name]
    protected_root = selected_source if protected_root_name == "selected" else roots[protected_root_name]
    outputs = [tmp_path / "class_i.parquet", tmp_path / "class_ii.parquet"]
    outputs[output_index] = protected_root / "forbidden.parquet"

    with pytest.raises(ValueError, match="read-only source directory"):
        build_gt._build_outputs(
            selected_source,
            selected_source / "samples.csv",
            outputs[0],
            outputs[1],
            expected_rows={"I": 1, "II": 1},
        )


def test_class_ii_staging_failure_preserves_both_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "heldout"
    _write_source(source)
    out_i = tmp_path / "class_i.parquet"
    out_ii = tmp_path / "class_ii.parquet"
    prior_i = b"previous class I"
    prior_ii = b"previous class II"
    out_i.write_bytes(prior_i)
    out_ii.write_bytes(prior_ii)
    to_parquet = pd.DataFrame.to_parquet

    def fail_class_ii(frame: pd.DataFrame, path: Path, *args: Any, **kwargs: Any) -> None:
        if "dr" in frame.columns:
            raise RuntimeError("class II staging failed")
        to_parquet(frame, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_class_ii)

    with pytest.raises(RuntimeError, match="class II staging failed"):
        build_gt._build_outputs(
            source,
            source / "samples.csv",
            out_i,
            out_ii,
            expected_rows={"I": 1, "II": 1},
        )

    assert out_i.read_bytes() == prior_i
    assert out_ii.read_bytes() == prior_ii
    assert not [path for path in tmp_path.iterdir() if path.name.startswith(".")]


def test_materialize_preserves_source_managed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "heldout"
    source.mkdir()
    full_gt = tmp_path / "benchmark_gt.parquet"
    heldout_gt = tmp_path / "benchmark_gt_deleaked.parquet"
    pd.DataFrame({"scan": [7]}).to_parquet(heldout_gt, index=False)
    benchmark = deleak.Benchmark(
        "I",
        str(full_gt),
        str(tmp_path / "eval"),
        {},
        heldout_source=str(source),
        heldout_rows=1,
    )
    monkeypatch.setattr(deleak, "BENCHMARKS", {"heldout": benchmark})
    monkeypatch.setattr(deleak, "load_gt", lambda _: pytest.fail("source-managed ground truth was re-filtered"))

    report = deleak._run("heldout", write=True)

    assert report.empty
    assert pd.read_parquet(heldout_gt)["scan"].tolist() == [7]


def test_materialize_rejects_stale_source_managed_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "heldout"
    source.mkdir()
    full_gt = tmp_path / "benchmark_gt.parquet"
    pd.DataFrame({"scan": [7]}).to_parquet(tmp_path / "benchmark_gt_deleaked.parquet", index=False)
    benchmark = deleak.Benchmark(
        "I",
        str(full_gt),
        str(tmp_path / "eval"),
        {},
        heldout_source=str(source),
        heldout_rows=2,
    )
    monkeypatch.setattr(deleak, "BENCHMARKS", {"heldout": benchmark})

    with pytest.raises(ValueError, match="has 1 rows, expected 2"):
        deleak._run("heldout", write=True)


def test_search_recovery_uses_only_shared_runs(tmp_path: Path) -> None:
    gt = pd.DataFrame(
        [
            {"rawbase": "shared", "scan": 1, "peptide_unmod": "AAAA", "sample": "s1", "nAA": 4},
            {"rawbase": "extra", "scan": 1, "peptide_unmod": "BBBB", "sample": "s2", "nAA": 4},
        ]
    )
    gt_path = tmp_path / "gt.parquet"
    gt.to_parquet(gt_path, index=False)
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()
    columns = ["spec_idx", "predicted_0_detokenized_unmodified", "score"]
    pd.DataFrame([[1, "CCCC", 0.9], [2, "AAAA", 0.7], [3, "DDDD", 0.6]], columns=columns).to_csv(
        pred_dir / "shared_predictions.csv",
        index=False,
    )
    pd.DataFrame([[1, "BBBB", 0.8]], columns=columns).to_csv(pred_dir / "extra_predictions.csv", index=False)
    shared_runs = tmp_path / "shared_rawbases.txt"
    shared_runs.write_text("shared\n")
    prefix = tmp_path / "eval_model"

    scored = eval_model.evaluate_model(str(pred_dir), str(gt_path), str(prefix), str(shared_runs))

    overall = pd.read_csv(f"{prefix}_overall.csv").iloc[0]
    assert scored["rawbase"].tolist() == ["shared"]
    assert overall["gt_peptides"] == 1
    assert overall["denovo_search_recovery"] == 0.0
    assert overall["novel_peptides"] == 1


def _write_per_run_fasta_bundle(root: Path) -> None:
    reference = root / "reference.fasta"
    reference.write_text(">reference\nREFERENCE\n")
    specs = (
        ("hla1", "run_b", ("EEEE", "FFFF")),
        ("hla1", "run_a", ("FFFF", "GGGG")),
        ("hla2", "run_c", ("HHHH",)),
    )
    filter_totals = {"unique_count": 0, "collapsed_count": 0, "appended": 0}
    output_records = 0
    output_bytes = 0
    for hla_class, rawbase, additions in specs:
        output_path = root / "fasta" / hla_class / f"{rawbase}.fasta"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tail = "".join(
            f">a|alphanovo_{index}|alphanovo_{index}\n{peptide}\n" for index, peptide in enumerate(additions, start=1)
        )
        output_path.write_text(reference.read_text() + tail)
        stats = {
            "unique_count": len(additions) + 2,
            "collapsed_count": len(additions) + 1,
            "appended": len(additions),
        }
        output = {
            "path": str(output_path),
            "source_records": 1,
            "appended_records": len(additions),
            "records": 1 + len(additions),
            "bytes": output_path.stat().st_size,
            "sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        }
        payload = {
            "status": "complete",
            "hla_class": hla_class,
            "rawbase": rawbase,
            "settings": search_recovery.PER_RUN_FASTA_SETTINGS,
            "filter_stats": stats,
            "output": output,
        }
        summary_path = root / "summary" / hla_class / f"{rawbase}.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(payload))
        for key, value in stats.items():
            filter_totals[key] += value
        output_records += output["records"]
        output_bytes += output["bytes"]
    audit = {
        "status": "complete",
        "errors": [],
        "runs_expected": len(specs),
        "runs_manifest": len(specs),
        "runs_complete": len(specs),
        "runs_by_class": {"hla1": 2, "hla2": 1},
        "filter_stats": filter_totals,
        "output_records": output_records,
        "output_bytes": output_bytes,
        "reference_fasta": str(reference),
        "reference_records": 1,
        "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
    }
    (root / "audit.json").write_text(json.dumps(audit))


def test_fasta_additions_load_unique_sequences_from_complete_audited_bundle(tmp_path: Path) -> None:
    _write_per_run_fasta_bundle(tmp_path)

    additions = search_recovery.load_fasta_additions(tmp_path, "hla1")

    assert additions == {"EEEE", "FFFF", "GGGG"}


def test_fasta_additions_reject_score_filtered_artifact(tmp_path: Path) -> None:
    _write_per_run_fasta_bundle(tmp_path)
    path = tmp_path / "summary" / "hla1" / "run_a.json"
    payload = json.loads(path.read_text())
    payload["settings"]["score_filter"] = 0.9
    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="unexpected filter settings"):
        search_recovery.load_fasta_additions(tmp_path, "hla1")


def test_fasta_additions_reject_content_drift_with_unchanged_size(tmp_path: Path) -> None:
    _write_per_run_fasta_bundle(tmp_path)
    path = tmp_path / "fasta" / "hla1" / "run_a.fasta"
    path.write_text(path.read_text().replace("GGGG", "DDDD"))

    with pytest.raises(ValueError, match="output digest disagrees"):
        search_recovery.load_fasta_additions(tmp_path, "hla1")


def test_confidence_yield_curve_applies_one_cutoff_to_recovery_and_candidates() -> None:
    calibration = pd.DataFrame(
        [
            {"rawbase": "run", "scan": 1, "pep_gt": "AAAAAAAA", "pep_pred": "AAAAAAAA", "score": 0.99},
            {"rawbase": "run", "scan": 2, "pep_gt": "CCCCCCCC", "pep_pred": "CCCCCCCC", "score": 0.95},
            {"rawbase": "run", "scan": 3, "pep_gt": "DDDDDDDD", "pep_pred": "FFFFFFFF", "score": 0.90},
            {"rawbase": "run", "scan": 4, "pep_gt": "EEEEEEEE", "pep_pred": "EEEEEEEE", "score": 0.80},
        ]
    )
    full_labels = calibration[["rawbase", "scan", "pep_gt"]].assign(sample="sample")
    full_labels = pd.concat(
        [
            full_labels,
            pd.DataFrame([{"rawbase": "excluded", "scan": 1, "pep_gt": "KNWNKNWN", "sample": "other"}]),
        ],
        ignore_index=True,
    )
    candidates = pd.DataFrame(
        [
            {"rawbase": "run", "scan": 10, "pep_pred": "GGGGGGGG", "score": 0.96},
            {"rawbase": "run", "scan": 11, "pep_pred": "GGGGGGGG", "score": 0.90},
            {"rawbase": "run", "scan": 12, "pep_pred": "HHHHHHHH", "score": 0.92},
            {"rawbase": "run", "scan": 13, "pep_pred": "KNWNKNWN", "score": 0.99},
            {"rawbase": "run", "scan": 14, "pep_pred": "LLLLLLLL", "score": 0.99},
        ]
    )
    predictions = pd.concat(
        [calibration[["rawbase", "scan", "pep_pred", "score"]], candidates],
        ignore_index=True,
    )

    curve = search_recovery.confidence_yield_curve(
        calibration,
        full_labels,
        predictions,
        {"GGGGGGGG", "HHHHHHHH"},
        target_precisions=(0.75, 1.0),
    )

    assert curve[
        [
            "target_precision",
            "score_threshold",
            "empirical_precision",
            "calibration_psms",
            "calibration_exact_psms",
            "recovered_search_peptides",
            "beyond_search_candidates",
        ]
    ].to_dict("records") == [
        {
            "target_precision": 0.75,
            "score_threshold": 0.8,
            "empirical_precision": 0.75,
            "calibration_psms": 4,
            "calibration_exact_psms": 3,
            "recovered_search_peptides": 3,
            "beyond_search_candidates": 2,
        },
        {
            "target_precision": 1.0,
            "score_threshold": 0.95,
            "empirical_precision": 1.0,
            "calibration_psms": 2,
            "calibration_exact_psms": 2,
            "recovered_search_peptides": 2,
            "beyond_search_candidates": 1,
        },
    ]

    dense_curve = search_recovery.confidence_yield_curve(
        calibration,
        full_labels,
        predictions,
        {"GGGGGGGG", "HHHHHHHH"},
    )
    np.testing.assert_allclose(
        dense_curve["target_precision"],
        np.linspace(0.90, 1.00, 101),
    )

    uncalibrated = calibration.assign(pep_pred="FFFFFFFF")
    uncalibrated_predictions = pd.concat(
        [uncalibrated[["rawbase", "scan", "pep_pred", "score"]], candidates],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="requested precision 100.000%"):
        search_recovery.confidence_yield_curve(
            uncalibrated,
            full_labels,
            uncalibrated_predictions,
            {"GGGGGGGG", "HHHHHHHH"},
            target_precisions=(1.0,),
        )


def test_confidence_yield_panel_draws_both_candidate_classes() -> None:
    curve = pd.DataFrame(
        {
            "target_precision": [0.90, 0.95, 1.0],
            "recovered_search_peptides": [100, 90, 20],
            "beyond_search_candidates": [200, 110, 10],
        }
    )
    fig, ax = plt.subplots()

    search_recovery.draw_confidence_yield(ax, curve)

    assert {line.get_gid() for line in ax.lines} == {
        "confidence-search-recovered",
        "confidence-beyond-search",
    }
    assert {text.get_gid() for text in ax.texts} == {
        "confidence-search-label",
        "confidence-candidate-label",
    }
    plt.close(fig)


def test_recovery_counts_rejects_different_search_peptide_sets() -> None:
    first = pd.DataFrame([{"pep_gt": "AAAA", "pep_pred": "AAAA", "score": 0.9}])
    second = pd.DataFrame([{"pep_gt": "BBBB", "pep_pred": "BBBB", "score": 0.9}])

    with pytest.raises(ValueError, match="search-peptide denominator"):
        search_recovery.recovery_counts({"first": first, "second": second})


def test_recovery_counts_orders_models_over_one_shared_search_set() -> None:
    first = pd.DataFrame(
        [
            {"pep_gt": "AAAA", "pep_pred": "AAAA"},
            {"pep_gt": "BBBB", "pep_pred": "BBBB"},
            {"pep_gt": "CCCC", "pep_pred": "XXXX"},
        ]
    )
    second = first.assign(pep_pred=["AAAA", "YYYY", "ZZZZ"])

    counts = search_recovery.recovery_counts({"first": first, "second": second})

    assert counts.index.tolist() == ["second", "first"]
    assert counts["search_peptides"].tolist() == [3, 3]
    assert counts["recovered_search_peptides"].tolist() == [1, 2]


@pytest.mark.parametrize(
    ("module", "hla_class"),
    [
        (make_pxd6939_hla1_length_recall, "hla1"),
        (make_pxd6939_length_recall, "hla2"),
    ],
)
def test_confidence_yield_uses_class_specific_fasta_additions(
    monkeypatch: pytest.MonkeyPatch,
    module: Any,
    hla_class: str,
) -> None:
    labels = pd.DataFrame(
        [
            {
                "rawbase": "run",
                "scan": 1,
                "sample": "sample",
                "peptide_unmod": "AAAAAAAAA",
                "pep_gt": "AAAAAAAAA",
                "nAA": 9,
            }
        ]
    )
    predictions = pd.DataFrame([{"rawbase": "run", "scan": 1, "pep_pred": "AAAAAAAAA", "score": 0.95}])
    expected_curve = pd.DataFrame(
        [
            {
                "target_precision": 0.95,
                "recovered_search_peptides": 1,
                "beyond_search_candidates": 1,
            }
        ]
    )

    def fake_additions(artifact_root: str, requested_class: str) -> set[str]:
        assert artifact_root == module.PXD006939_PER_RUN_FASTA_ROOT
        assert requested_class == hla_class
        return {"NOVELPEP"}

    def fake_curve(
        calibration: pd.DataFrame,
        full_labels: pd.DataFrame,
        all_predictions: pd.DataFrame,
        additions: set[str],
    ) -> pd.DataFrame:
        assert len(calibration) == 1
        assert len(full_labels) == 1
        pd.testing.assert_frame_equal(all_predictions, predictions)
        assert additions == {"NOVELPEP"}
        return expected_curve

    monkeypatch.setattr(module, "shared_rawbases", lambda _benchmark: {"run"})
    monkeypatch.setattr(module.ds, "load_labels", lambda _path: labels)
    monkeypatch.setattr(module.ds, "load_top_beam", lambda _path: predictions)
    monkeypatch.setattr(module, "load_fasta_additions", fake_additions)
    monkeypatch.setattr(module, "confidence_yield_curve", fake_curve)
    if module is make_pxd6939_hla1_length_recall:
        monkeypatch.setattr(module, "panel_models", lambda *, deleaked: ["alphanovo"])
        _, recovery, _, curve = module._load_scored_frames("heldout", [9], deleaked=True)
    else:
        recovery, curve = module._load_scored_frames("heldout", ["alphanovo"])

    assert recovery["search_peptides"].tolist() == [1]
    pd.testing.assert_frame_equal(curve, expected_curve)


def test_full_search_truth_vetoes_heldout_scans_and_peptides_from_excluded_runs() -> None:
    full_labels = pd.DataFrame(
        [
            {"rawbase": "run", "scan": 1, "pep_gt": "AAAA", "sample": "s1"},
            {"rawbase": "run", "scan": 2, "pep_gt": "BBBB", "sample": "s1"},
            {"rawbase": "excluded", "scan": 1, "pep_gt": "KNOWN", "sample": "s2"},
        ]
    )
    predictions = pd.DataFrame(
        [
            {"rawbase": "run", "scan": 1, "pep_pred": "CCCC", "score": 0.99},
            {"rawbase": "run", "scan": 3, "pep_pred": "EEEE", "score": 0.95},
            {"rawbase": "run", "scan": 4, "pep_pred": "AAAA", "score": 0.96},
            {"rawbase": "run", "scan": 5, "pep_pred": "GG<UNK>", "score": 0.97},
            {"rawbase": "run", "scan": 6, "pep_pred": "HHHHH", "score": 0.98},
            {"rawbase": "run", "scan": 7, "pep_pred": "KNOWN", "score": 0.99},
            {"rawbase": "unsearched", "scan": 1, "pep_pred": "IIII", "score": 0.99},
        ]
    )
    shared_predictions = predictions[predictions["rawbase"] == "run"]

    novel = denovo_spectra.novel_on_unidentified(shared_predictions, full_labels, length_range=(4, 4))

    assert novel[["rawbase", "scan", "pep_pred"]].to_dict("records") == [
        {"rawbase": "run", "scan": 3, "pep_pred": "EEEE"}
    ]


def test_hla2_motif_power_and_psms_are_restricted_to_allele_carriers() -> None:
    allele_a, allele_b = "DRB1*01:01", "DRB1*02:01"
    search_a = f"Q{'A' * 9}RR"
    search_b = f"DDD{'E' * 9}FFF"
    prediction_a = f"SSS{'C' * 9}TTT"
    gt_rows = [{"rawbase": "a", "scan": 1, "sample": "sa", "dr": allele_a, "peptide_unmod": search_a}]
    gt_rows.extend(
        {"rawbase": "b", "scan": scan, "sample": "sb", "dr": allele_b, "peptide_unmod": "SHARED"}
        for scan in range(1, 6)
    )
    gt_rows.extend(
        {"rawbase": "c", "scan": scan, "sample": "sb", "dr": allele_b, "peptide_unmod": search_b}
        for scan in range(1, 4)
    )
    gt = pd.DataFrame(gt_rows)
    predictions = gt[["rawbase", "scan"]].assign(pep_pred=prediction_a)
    cores = pd.DataFrame(
        [
            {"allele": allele_a, "set": "GT", "peptide": search_a, "core": "A" * 9, "rank_el": 1.0},
            {"allele": allele_b, "set": "GT", "peptide": search_b, "core": "E" * 9, "rank_el": 1.0},
            {"allele": allele_a, "set": "alphanovo", "peptide": prediction_a, "core": "C" * 9, "rank_el": 1.0},
        ]
    )

    assert make_pxd6939_hla2_motif_mirror.top_powered_alleles(gt, cores, count=3) == [allele_b, allele_a]
    with pytest.raises(ValueError, match="count must be positive"):
        make_pxd6939_hla2_motif_mirror.top_powered_alleles(gt, cores, count=0)
    core_lookups = make_pxd6939_hla2_motif_mirror._build_core_lookups(cores, [allele_a])
    up, down = make_pxd6939_hla2_motif_mirror.mirror_sequences(gt, predictions, core_lookups, allele_a)
    assert up == [f"--Q{'A' * 9}RR-"]
    assert down == [prediction_a]


def test_hla1_summary_mirrors_select_one_powered_allele_per_locus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    allele_counts = {
        "A*01:01": 2,
        "A*02:01": 1,
        "B*07:02": 2,
        "B*08:01": 2,
        "C*03:04": 1,
        "C*04:01": 3,
    }
    peptides = {allele: f"{amino_acid * 9}" for allele, amino_acid in zip(allele_counts, "ACDEFG", strict=True)}
    labels = []
    predictions = []
    binders = []
    genotypes = {}
    scan = 0
    for allele, count in allele_counts.items():
        sample = f"sample-{allele}"
        genotypes[sample] = [allele]
        peptide = peptides[allele]
        binders.append({"allele": allele, "peptide": peptide})
        for _ in range(count):
            scan += 1
            labels.append(
                {
                    "rawbase": "run",
                    "scan": scan,
                    "sample": sample,
                    "peptide_unmod": peptide,
                    "pep_gt": peptide,
                    "nAA": 9,
                }
            )
            predictions.append({"rawbase": "run", "scan": scan, "pep_pred": "LLLLLLLLL"})

    monkeypatch.setattr(
        make_pxd6939_hla1_motif_mirror,
        "load_inputs",
        lambda _gt: (pd.DataFrame(labels), pd.DataFrame(predictions), pd.DataFrame(binders), genotypes),
    )
    mirrors = make_pxd6939_hla1_motif_mirror.top_locus_mirrors("ground-truth")

    assert {locus: mirror[0] for locus, mirror in mirrors.items()} == {
        "A": "A*01:01",
        "B": "B*07:02",
        "C": "C*04:01",
    }
    assert mirrors["A"][1:] == (["AAAAAAAAA", "AAAAAAAAA"], ["LLLLLLLLL", "LLLLLLLLL"])


def test_logo_fills_exact_shared_bits_height_with_reference_style() -> None:
    sequences = [f"ACD{'A' * 9}EFG"]
    ylim = logo.shared_mirror_ylim([(sequences, sequences)])
    assert ylim == pytest.approx(np.log2(20))

    panel_style.apply_panel_style()
    fig, ax = plt.subplots()
    logo.draw_mirror_logo(
        ax,
        sequences,
        sequences,
        open_groove=True,
        core_start=make_pxd6939_hla2_motif_mirror.FLANK_RESIDUES,
        position_labels=make_pxd6939_hla2_motif_mirror.MOTIF_POSITION_LABELS,
        ylim=ylim,
    )
    vertices_y = np.concatenate([patch.get_path().vertices[:, 1] for patch in ax.patches])

    assert vertices_y.max() == pytest.approx(ylim)
    assert vertices_y.min() == pytest.approx(-ylim)
    assert [tick.get_text() for tick in ax.get_yticklabels()] == ["4.32", "2.16", "0", "2.16", "4.32"]
    assert [tick.get_text() for tick in ax.get_xticklabels()] == list(
        make_pxd6939_hla2_motif_mirror.MOTIF_POSITION_LABELS
    )
    assert ax.get_xlim() == pytest.approx((0.5, 15.5))
    boundaries = sorted(float(line.get_xdata()[0]) for line in ax.lines if line.get_linestyle() == "--")
    assert boundaries == pytest.approx([3.5, 12.5])
    context_labels = {
        text.get_gid(): text
        for text in ax.texts
        if text.get_gid() and text.get_gid().startswith(logo.MIRROR_CONTEXT_GID_PREFIX)
    }
    assert {gid: text.get_text() for gid, text in context_labels.items()} == {
        "mirror-context-up": "Search",
        "mirror-context-down": "AlphaNovo",
    }
    assert context_labels["mirror-context-up"].get_position()[1] > 0
    assert context_labels["mirror-context-down"].get_position()[1] < 0
    assert {text.get_color() for text in context_labels.values()} == {logo.MIRROR_CONTEXT_COLOR}
    assert plt.rcParams["font.size"] == 6
    assert plt.rcParams["axes.titlesize"] == 5
    assert plt.rcParams["axes.linewidth"] == pytest.approx(0.33)
    assert plt.rcParams["grid.linewidth"] == pytest.approx(0.25)
    assert plt.rcParams["xtick.major.width"] == pytest.approx(0.25)
    assert plt.rcParams["patch.linewidth"] == pytest.approx(0.33)
    plt.close(fig)


def test_marker_legends_and_summary_rows_preserve_figure_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    handle = panel_style.model_handles(["alphanovo"], markers=True)[0]
    assert handle.get_marker() == panel_style.model_marker("alphanovo")

    panel_stems = make_pxd6939_summary_rows.ROW_SPECS["hla1"]
    source_aspects = [1.0, 1.5, 2.0, 1.25, 0.75]
    for index, (stem, aspect) in enumerate(zip(panel_stems, source_aspects, strict=True)):
        plt.imsave(
            tmp_path / f"{stem}_deleaked.png",
            np.full((20, round(20 * aspect), 3), index / len(panel_stems)),
        )

    figure_text: list[str] = []
    rendered_aspects: list[float] = []
    save_fixed_canvas = make_pxd6939_summary_rows._save_fixed_canvas

    def capture_figure_contract(fig: plt.Figure, out_dir: Path, name: str) -> Path:
        fig.canvas.draw()
        figure_text.extend(text.get_text() for text in fig.texts)
        rendered_aspects.extend(
            ax.get_position().width
            * make_pxd6939_summary_rows.DBL_W
            / (ax.get_position().height * make_pxd6939_summary_rows.ROW_HEIGHT_IN)
            for ax in fig.axes
        )
        return save_fixed_canvas(fig, out_dir, name)

    monkeypatch.setattr(make_pxd6939_summary_rows, "_save_fixed_canvas", capture_figure_contract)
    output = make_pxd6939_summary_rows.render_row("hla1", deleaked=True, panels_dir=tmp_path)

    assert figure_text == []
    assert rendered_aspects == pytest.approx(source_aspects, rel=0.02)
    assert plt.imread(output).shape[:2] == (330, 2160)
    assert output.with_suffix(".pdf").is_file()


def test_scored_spectra_scores_every_model_on_the_shared_runs() -> None:
    lab = pd.DataFrame(
        [
            {"rawbase": "shared", "scan": 1, "sample": "s1", "peptide_unmod": "AAAA", "pep_gt": "AAAA", "nAA": 4},
            {"rawbase": "extra", "scan": 1, "sample": "s2", "peptide_unmod": "BBBB", "pep_gt": "BBBB", "nAA": 4},
        ]
    )
    preds = pd.DataFrame(
        [
            {"rawbase": "shared", "scan": 1, "pep_pred": "AAAA", "score": 0.9},
            {"rawbase": "extra", "scan": 1, "pep_pred": "BBBB", "score": 0.8},
        ]
    )

    scored = denovo_spectra.scored_spectra(preds, lab, {"shared"})

    assert scored["rawbase"].tolist() == ["shared"]
    assert scored["exact"].tolist() == [True]


def test_scored_spectra_rejects_a_model_missing_a_shared_run() -> None:
    lab = pd.DataFrame(
        [{"rawbase": "shared", "scan": 1, "sample": "s1", "peptide_unmod": "AAAA", "pep_gt": "AAAA", "nAA": 4}]
    )
    preds = pd.DataFrame([{"rawbase": "other", "scan": 1, "pep_pred": "AAAA", "score": 0.9}])

    with pytest.raises(ValueError, match="lacks predictions for 1 shared runs"):
        denovo_spectra.scored_spectra(preds, lab, {"shared"})
