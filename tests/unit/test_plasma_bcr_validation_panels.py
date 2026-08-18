from pathlib import Path

import pandas as pd
import pytest
from matplotlib import pyplot as plt

from experiments.plasma.panels import plasma_bcr_validation_panels
from experiments.plasma.panels.plasma_bcr_validation_panels import (
    _draw_depth_rarefaction,
    _draw_validation_funnel,
    _load_depth_rarefaction,
    _load_validation_stages,
    _ValidationStages,
)


def _write_peptides(path: Path, peptides: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"peptide": peptides}).to_csv(path, sep="\t", index=False)


def _write_match_summary(
    results_dir: Path,
    candidates: list[int],
    own_hits: list[int],
    own_only: list[int],
) -> None:
    path = results_dir / "05_bcr_matches" / "peptide_match_summary.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "individual": range(1, 19),
            "n_candidate_peptides": candidates,
            "n_with_self_BCR_hit": own_hits,
            "n_individual_specific_BCR_hit": own_only,
        }
    ).to_csv(path, sep="\t", index=False)


def _write_depth_sources(results_dir: Path, first_specific: float = 420) -> Path:
    _write_match_summary(results_dir, [2_000] * 18, [1_500] * 18, [20] * 18)
    repertoire_path = results_dir / "05_bcr_matches" / "repertoire_summary.tsv"
    pd.DataFrame({"individual": range(1, 19), "n_productive": [3_000_000] * 18}).to_csv(
        repertoire_path, sep="\t", index=False
    )
    path = results_dir / "12_depth_rarefaction" / "rarefaction_by_depth.tsv"
    path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "depth_target": [2_000, 50_000, 2_000_000],
            "mean_realized_records": [2_000.0, 47_500.0, 1_800_000.0],
            "total_with_self_BCR_hit": [7_000, 19_000, 26_000],
            "total_individual_specific_BCR_hit": [first_specific, 480, 330],
        }
    ).to_csv(path, sep="\t", index=False)
    return path


def test_validation_stages_sum_per_donor_and_collapse_retained_il_counts(tmp_path: Path) -> None:
    _write_match_summary(
        tmp_path,
        [3, 4, *([0] * 16)],
        [2, 3, *([0] * 16)],
        [1, 2, *([0] * 16)],
    )
    _write_peptides(tmp_path / "06_blast" / "retained.tsv", ["AIL", "ALL"])

    stages = _load_validation_stages(tmp_path)

    assert stages == _ValidationStages(candidates=7, own_repertoire=5, own_only=3, retained=1)


def test_depth_rarefaction_uses_realized_control_and_exact_full_depth(tmp_path: Path) -> None:
    _write_depth_sources(tmp_path)

    table = _load_depth_rarefaction(tmp_path)

    assert table["depth_target"].tolist() == [2_000, 50_000, 2_000_000, 3_000_000]
    assert table["mean_realized_records"].tolist() == pytest.approx([2_000.0, 47_500.0, 1_800_000.0, 3_000_000.0])
    assert table["total_with_self_BCR_hit"].tolist() == [7_000, 19_000, 26_000, 27_000]
    assert table["total_individual_specific_BCR_hit"].tolist() == [420, 480, 330, 360]


@pytest.mark.parametrize(
    ("first_specific", "message"),
    [(7_001, "non-nested"), (float("nan"), "non-finite")],
)
def test_depth_rarefaction_rejects_invalid_evidence_counts(
    tmp_path: Path,
    first_specific: float,
    message: str,
) -> None:
    _write_depth_sources(tmp_path, first_specific)

    with pytest.raises(ValueError, match=message):
        _load_depth_rarefaction(tmp_path)


def test_validation_control_panels_show_exact_endpoints() -> None:
    stages = _ValidationStages(candidates=153_002, own_repertoire=27_285, own_only=333, retained=294)
    depth = pd.DataFrame(
        {
            "depth_target": [2_000, 50_000, 5_000_000, 5_432_966],
            "mean_realized_records": [2_000.0, 47_500.0, 2_816_815.8, 2_850_902.3],
            "total_with_self_BCR_hit": [7_043, 19_236, 27_269, 27_285],
            "total_individual_specific_BCR_hit": [425, 486, 332, 333],
        }
    )
    figures = [_draw_validation_funnel(stages), _draw_depth_rarefaction(depth)]
    try:
        funnel_labels = {text.get_text() for text in figures[0].axes[0].texts}
        depth_labels = {text.get_text() for axis in figures[1].axes for text in axis.texts}
        assert {"153,002", "27,285", "333", "294"}.issubset(funnel_labels)
        assert {"50k subsample", "27,285", "333"}.issubset(depth_labels)
        comparison_lines = [
            line
            for line in figures[1].axes[0].lines
            if len(line.get_xdata()) == 2 and all(value == 47_500 for value in line.get_xdata())
        ]
        assert len(comparison_lines) == 1
        assert figures[0].axes[0].get_xscale() == "linear"
        # The first four patches are the grey 100% track; the rest carry the retained share.
        retained_widths = [patch.get_width() for patch in figures[0].axes[0].patches[-4:]]
        assert retained_widths == pytest.approx([100.0, 100 * 27_285 / 153_002, 100 * 333 / 27_285, 100 * 294 / 333])
        assert figures[1].axes[0].get_xscale() == "log"
        assert [axis.get_ylabel() for axis in figures[1].axes] == [
            "Own-repertoire hits",
            "Own-repertoire-only hits",
        ]
        assert all(axis.get_yscale() == "linear" for axis in figures[1].axes)
    finally:
        for figure in figures:
            plt.close(figure)


def test_run_writes_only_two_validation_control_panels(
    monkeypatch,
    tmp_path: Path,
) -> None:
    stages = _ValidationStages(candidates=4, own_repertoire=3, own_only=2, retained=1)
    depth = pd.DataFrame({"total_individual_specific_BCR_hit": [1]})
    panel = object()
    monkeypatch.setattr(plasma_bcr_validation_panels, "_load_validation_stages", lambda _path: stages)
    monkeypatch.setattr(plasma_bcr_validation_panels, "_load_depth_rarefaction", lambda _path: depth)
    monkeypatch.setattr(plasma_bcr_validation_panels, "_draw_validation_funnel", lambda _stages: panel)
    monkeypatch.setattr(plasma_bcr_validation_panels, "_draw_depth_rarefaction", lambda _depth: panel)
    emitted = []
    monkeypatch.setattr(
        plasma_bcr_validation_panels,
        "save_panel",
        lambda _figure, _out_dir, stem, *, formats: emitted.append((stem, formats)),
    )

    plasma_bcr_validation_panels.run(results_dir=tmp_path, out_dir=tmp_path)

    assert emitted == [
        ("plasma_bcr_validation_funnel", ("pdf", "png", "svg", "html")),
        ("plasma_bcr_depth_specificity", ("pdf", "png", "svg", "html")),
    ]
