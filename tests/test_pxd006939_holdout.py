from pathlib import Path
from typing import Any

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from experiments.immunopeptidomics.hla_1 import (
    make_pxd6939_hla1_motif_mirror,
)
from experiments.immunopeptidomics.hla_2 import (
    make_pxd6939_hla2_motif_mirror,
    make_pxd6939_length_recall,
)
from experiments.immunopeptidomics.shared import deleak, denovo_spectra, logo, panel_style, search_recovery
from experiments.immunopeptidomics.shared.PXD006939 import build_gt


def _write_run(path: Path, *, spec_idx: int, sequence: str) -> None:
    precursor = np.zeros(1, dtype=[("spec_idx", "<i8"), ("sequence", "S32"), ("mods", "S64"), ("mod_sites", "S32")])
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
            "sequence": "PEPTIDEI",
            "mods": "",
            "mod_sites": "",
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
            "sequence": "LONGPEPTIDE",
            "mods": "",
            "mod_sites": "",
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

    deleak.materialize("heldout")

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
        deleak.materialize("heldout")


def test_recovery_counts_rejects_different_search_peptide_sets() -> None:
    first = pd.DataFrame([{"pep_gt": "AAAA", "novor_match": True}])
    second = pd.DataFrame([{"pep_gt": "BBBB", "novor_match": True}])

    with pytest.raises(ValueError, match="search-peptide denominator"):
        search_recovery.recovery_counts({"first": first, "second": second})


def test_recovery_counts_orders_models_over_one_shared_search_set() -> None:
    first = pd.DataFrame(
        [
            {"pep_gt": "AAAA", "pep_pred": "AAAA", "novor_match": True},
            {"pep_gt": "BBBB", "pep_pred": "BBBB", "novor_match": True},
            {"pep_gt": "CCCC", "pep_pred": "CCCC", "novor_match": False},
        ]
    )
    second = first.assign(novor_match=[True, False, False])

    counts = search_recovery.recovery_counts({"first": first, "second": second})

    assert counts.index.tolist() == ["second", "first"]
    assert counts["gt_peptides"].tolist() == [3, 3]
    assert counts["correctly_assigned_unique_peptides"].tolist() == [1, 2]
    assert counts["reference_backbone_recall"].tolist() == pytest.approx([1 / 3, 2 / 3])


@pytest.fixture
def current_hla2_spectra():
    return pd.DataFrame(
        {
            "pep_gt": ["A" * 9] * 3 + ["A" * 26],
            "nAA": [9, 9, 9, 26],
            "emitted": [True, True, False, True],
            "novor_match": [True, False, False, True],
            "n_targ_aa": [9, 9, 9, 26],
            "n_pred_aa": [9, 9, 0, 26],
            "n_match_aa": [9, 0, 0, 26],
            "mass_valid": [True, True, False, True],
            "valid": [True, True, False, True],
            "score": [0.9, 0.8, float("nan"), 0.7],
        }
    )


def test_length_panel_recomputes_current_metrics_despite_stale_table(tmp_path, monkeypatch, current_hla2_spectra):
    stale = tmp_path / "eval_alphanovo_per_length.csv"
    pd.DataFrame(
        [
            {
                "len_bin": "<=12",
                "peptide_recall": 1.0,
                "peptide_precision": 1.0,
                "n_labeled": 999,
                "metric_endpoint": "ptm_aware_novor",
            }
        ]
    ).to_csv(stale, index=False)
    stale_bytes = stale.read_bytes()
    monkeypatch.setattr(
        make_pxd6939_length_recall.novor, "load_scored_frames", lambda *_args: {"alphanovo": current_hla2_spectra}
    )

    counts, recovery, metrics = make_pxd6939_length_recall._load_scored_frames("current_reference", ["alphanovo"])

    assert counts.to_dict() == {"<=12": 3, ">25": 1}
    current = metrics["alphanovo"].set_index("len_bin")
    assert current.loc["<=12", "peptide_recall"] == pytest.approx(1 / 3)
    assert current.loc["<=12", "peptide_precision"] == 0.5
    assert recovery.loc["alphanovo", "gt_peptides"] == 2
    assert recovery.loc["alphanovo", "correctly_assigned_unique_peptides"] == 2
    assert stale.read_bytes() == stale_bytes


def test_length_panel_requires_shared_reference_length_counts(monkeypatch, current_hla2_spectra):
    monkeypatch.setattr(
        make_pxd6939_length_recall.novor,
        "load_scored_frames",
        lambda *_args: {"first": current_hla2_spectra, "second": current_hla2_spectra.iloc[1:]},
    )
    with pytest.raises(ValueError, match="labelled-spectrum length denominators"):
        make_pxd6939_length_recall._load_scored_frames("current_reference", ["first", "second"])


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
