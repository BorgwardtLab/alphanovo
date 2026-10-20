"""Rendered canvas and atlas contracts for standalone HLA panels."""

import json
import re
from itertools import groupby
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from alphanovo.utils.figures.defaults import plot_settings
from experiments.benchmark import ptm_support_performance
from experiments.immunopeptidomics.hla_1 import make_pxd6939_hla1_length_recall as hla1_length
from experiments.immunopeptidomics.hla_1 import make_pxd6939_hla1_motif_mirror as hla1_motifs
from experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_length_recall import (
    _save_top_locus_populations,
    draw_length_metric,
)
from experiments.immunopeptidomics.hla_2 import make_pxd6939_hla2_motif_mirror as hla2_motifs
from experiments.immunopeptidomics.shared import panel_style
from experiments.immunopeptidomics.shared.motifs import MirrorPopulation


@pytest.fixture(autouse=True)
def manuscript_style():
    with mpl.rc_context():
        panel_style.apply_panel_style()
        yield


def _assert_export_size(path: Path, size_inches: tuple[float, float]) -> None:
    with Image.open(path) as image:
        np.testing.assert_allclose(image.size, np.array(size_inches) * panel_style.DPI, atol=1)
    media_box = re.search(
        rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", path.with_suffix(".pdf").read_bytes()
    )
    assert media_box is not None
    x0, y0, x1, y1 = map(float, media_box.groups())
    np.testing.assert_allclose([x1 - x0, y1 - y0], np.array(size_inches) * 72, atol=1e-6)


def test_length_panel_retains_authored_canvas_under_tight_global_default(tmp_path: Path) -> None:
    assert mpl.rcParams["savefig.bbox"] is None
    counts = pd.Series([100, 300, 200, 50], index=[8, 9, 10, 11])
    frames = {"alphanovo": pd.DataFrame({"nAA": counts.index, "recall": [0.5, 0.7, 0.6, 0.3]})}
    size = (panel_style.COL_W, panel_style.COL_W * 0.78)
    fig, ax = plt.subplots(figsize=size)
    draw_length_metric(ax, frames, "recall", "PTM-aware peptide recall", counts)
    ax.set_ylabel("matched / labelled spectra")
    fig.tight_layout()
    with mpl.rc_context({"savefig.bbox": "tight"}):
        path = panel_style.save_figure_formats(fig, tmp_path, "length")
    _assert_export_size(path, size)
    assert {text.get_text() for text in ax.texts} >= {"100", "300", "200", "50"}


@pytest.mark.parametrize("kind", ["text", "scatter", "height"])
def test_exports_reject_overflow_before_writing(tmp_path: Path, kind: str) -> None:
    fig = plt.figure(figsize=(2, 2))
    if kind == "text":
        fig.text(1.01, 0.5, "outside", ha="left")
    elif kind == "scatter":
        ax = fig.add_axes((0.1, 0.1, 1.0, 0.8))
        ax.scatter([1.0], [0.5], clip_on=False)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_axis_off()
    else:
        fig.set_figheight(plot_settings.max_figure_height_mm / 25.4 + 0.1)
    with pytest.raises(AssertionError, match="overflows|maximum height"):
        panel_style.save_figure_formats(fig, tmp_path, "overflow")
    assert not list(tmp_path.glob("overflow.*"))


def test_training_support_exports_unkeyed_data_panels_and_one_compact_key(tmp_path: Path) -> None:
    data = pd.DataFrame(
        {
            "training_psms": [100, 1000, 10000, 100000],
            "training_unique_sequences": [10, 100, 1000, 10000],
            "value": [0.4, 0.6, 0.7, 0.8],
        }
    )
    statistics = ptm_support_performance._correlation_tests(data)
    figures = {
        "relationships": ptm_support_performance._draw_relationships(data, statistics, "alphanovo", "pep_recall"),
        "three_d": ptm_support_performance._draw_three_dimensional(data, "alphanovo", "pep_recall"),
    }
    for name, figure in figures.items():
        assert not figure.legends
        assert all(ax.get_legend() is None for ax in figure.axes)
        path = panel_style.save_figure_formats(figure, tmp_path, name)
        _assert_export_size(path, tuple(figure.get_size_inches()))
        with Image.open(path) as image:
            pixels = np.asarray(image)
            ys, xs = np.where(pixels[:, :, :3].min(axis=2) < 240)
            assert (xs.max() - xs.min() + 1) / image.width >= 0.92
            assert (ys.max() - ys.min() + 1) / image.height >= 0.92
    legend_path = panel_style.save_legend_handles(
        [ptm_support_performance._model_handle("alphanovo")], tmp_path, "legend"
    )
    with Image.open(legend_path) as image:
        pixels = np.asarray(image)
        ys, xs = np.where(pixels[:, :, :3].min(axis=2) < 240)
        assert (xs.max() - xs.min() + 1) / image.width >= 0.92
        assert (ys.max() - ys.min() + 1) / image.height >= 0.92


def test_all_declared_hla2_alleles_export_as_bounded_stacks_with_one_receipt(tmp_path: Path) -> None:
    alleles = Path(hla2_motifs.__file__).with_name("drb1_alleles_pxd6939.txt").read_text().splitlines()
    sequences = ["AAACDEFGHIKLAAA", "CCAACEFGHIKLCCA", "CCAACEFGHIKLCCA"]
    counts = {"n_paired": len(sequences), "n_eligible": len(sequences) + 1, "n_missing_input": 0}
    populations = {allele: MirrorPopulation(sequences, sequences, sequences, sequences, counts) for allele in alleles}
    width = plot_settings.preset_sizes["single"] / 25.4
    hla2_motifs._save_motif_atlas(populations, width, tmp_path, "hla2_all")

    outputs = sorted(tmp_path.glob("hla2_all_stack*.png"))
    assert [path.stem for path in outputs] == ["hla2_all_stack1", "hla2_all_stack2", "hla2_all_stack3"]
    for path, n_facets in zip(outputs, [5, 5, 4], strict=True):
        height = n_facets * hla2_motifs.FACET_HEIGHT_IN + hla2_motifs.FOOTER_IN
        assert height * 25.4 <= plot_settings.max_figure_height_mm
        _assert_export_size(path, (width, height))
    receipts = json.loads((tmp_path / "hla2_all_populations.json").read_text())
    assert list(receipts) == alleles
    assert len(receipts) == 14
    assert all(receipt["n_paired"] == len(sequences) for receipt in receipts.values())


def test_top_hla2_motifs_keep_one_full_width_facet_per_allele(tmp_path: Path) -> None:
    sequences = ["AAACDEFGHIKLAAA", "CCAACEFGHIKLCCA", "CCAACEFGHIKLCCA"]
    counts = {"n_paired": len(sequences), "n_eligible": len(sequences) + 1, "n_missing_input": 0}
    populations = {
        allele: MirrorPopulation(sequences, sequences, sequences, sequences, counts)
        for allele in ("DRB1*01:01", "DRB1*11:01", "DRB1*15:01")
    }

    hla2_motifs._save_motif_atlas(populations, panel_style.COL_W, tmp_path, "hla2_top")

    height = len(populations) * hla2_motifs.FACET_HEIGHT_IN + hla2_motifs.FOOTER_IN
    _assert_export_size(tmp_path / "hla2_top.png", (panel_style.COL_W, height))
    with Image.open(tmp_path / "hla2_top.png") as image:
        ink_rows = (np.asarray(image)[:, :, :3].min(axis=2) < 240).any(axis=1)
        nonempty = np.flatnonzero(ink_rows)
        internal = ink_rows[nonempty[0] : nonempty[-1] + 1]
        empty_bands = [len(list(group)) for ink, group in groupby(internal) if not ink]
        title_clearance_px = mpl.rcParams["axes.titlepad"] / 72 * plot_settings.resolution["dpi"]
        assert max(empty_bands) <= title_clearance_px + 2
    receipts = json.loads((tmp_path / "hla2_top_populations.json").read_text())
    assert list(receipts) == list(populations)
    assert all(receipt["n_eligible"] == counts["n_eligible"] for receipt in receipts.values())


def test_top_hla1_loci_have_full_width_titles_inside_canvas(tmp_path: Path) -> None:
    sequences = ["ACDEFGHIK", "CCDEFGHIK", "CCDEFGHIK"]
    counts = {"n_paired": len(sequences), "n_eligible": len(sequences) + 1, "n_missing_input": 0}
    populations = {
        allele: MirrorPopulation(sequences, sequences, sequences, sequences, counts)
        for allele in ("A*02:01", "B*07:02", "C*07:02")
    }

    def save_checked(figure: plt.Figure, name: str) -> Path:
        assert all("N=" in axis.get_title() for axis in figure.axes)
        assert not any(
            text.get_gid() in {"mirror-population-up", "mirror-population-down"}
            for axis in figure.axes
            for text in axis.texts
        )
        return panel_style.save_tile(figure, name)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(panel_style, "PANELS_DIR", tmp_path)
        patch.setattr(hla1_length, "save_tile", save_checked)
        path = _save_top_locus_populations(populations, "hla1_top", "")
    _assert_export_size(path, (panel_style.COL_W, 3 * 1.3 + 0.42))
    receipt = json.loads(path.with_name(f"{path.stem}_populations.json").read_text())
    assert list(receipt) == list(populations)
    assert all(value["n_paired"] == len(sequences) for value in receipt.values())


def test_hla1_atlas_wraps_measured_titles_before_they_leave_the_canvas(tmp_path: Path) -> None:
    sequences = ["ACDEFGHIK", "CCDEFGHIK", "CCDEFGHIK"]
    counts = {"n_paired": len(sequences), "n_eligible": len(sequences) + 1, "n_missing_input": 0}
    populations = {
        f"HLA-A*{number:02}:01:01:01 (typed allele)": MirrorPopulation(
            sequences, sequences, sequences, sequences, counts
        )
        for number in range(1, 25)
    }
    width = panel_style.DBL_W
    assert hla1_motifs._minimum_motif_cell_width(populations, np.log2(20)) > width / 6
    hla1_motifs._save_motif_atlas(populations, width, tmp_path, "hla1_all", "compact")
    images = sorted(tmp_path.glob("hla1_all_stack*.png"))
    assert len(images) == 2
    for path in images:
        with Image.open(path) as image:
            assert image.width == pytest.approx(width * panel_style.DPI, abs=1)
            assert image.height / panel_style.DPI * 25.4 <= plot_settings.max_figure_height_mm
    receipt = json.loads((tmp_path / "hla1_all_populations.json").read_text())
    assert list(receipt) == list(populations)
