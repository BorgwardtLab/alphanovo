import numpy as np
import pandas as pd
import pytest

from experiments.aa_score_fragment_evidence.candidate_edits import (
    Edit,
    candidate_edits,
    isobaric_substitutions,
    original_residue_index,
    swap_peaks,
)
from experiments.aa_score_fragment_evidence.peak_ablation import PeakEdit, ablation_passes, peak_edit
from experiments.aa_score_fragment_evidence.perturbation_figures import (
    determining_sites,
    edit_offset,
    evidence_class,
    series_deltas,
)

MASSES = {
    "G": 57.02146,
    "A": 71.03711,
    "S": 87.03203,
    "T": 101.04768,
    "N": 114.04293,
    "Q": 128.05858,
    "K": 128.09496,
    "[Phospho@S]": 166.99836,
    "[Phospho@T]": 181.01401,
}


def test_isobaric_substitutions_pair_residues_of_equal_mass_only() -> None:
    substitutions = isobaric_substitutions(MASSES, tolerance=0.02)
    assert (("N",), ("G", "G")) in substitutions
    assert (("A", "G"), ("Q",)) in substitutions
    # Lysine is 0.036 Da heavier than AG.
    assert not any("K" in old + new for old, new in substitutions)


def test_candidate_edits_swap_substitute_and_move_phosphates() -> None:
    residues = ["[Phospho@S]", "N", "T"]
    edits = candidate_edits(residues, MASSES, isobaric_substitutions(MASSES, 0.02), same_mass=0.001)
    assert {edit.detail for edit in edits} == {"[Phospho@S]N>N[Phospho@S]", "NT>TN", "N>GG", "1>3"}
    moved = next(edit for edit in edits if edit.kind == "phospho")
    assert moved.residues == ("S", "N", "[Phospho@T]")
    assert (moved.start, moved.stop) == (1, 3)


@pytest.mark.parametrize(
    ("edit", "n_new", "expected_index", "expected_edited"),
    [
        (Edit("isobaric", (), 2, 2, 2, 3, "N>GG"), 4, [1, 2, 2, 3], [False, True, True, False]),
        (Edit("isobaric", (), 2, 3, 2, 2, "GG>N"), 3, [1, 2, 4], [False, True, False]),
        (Edit("swap", (), 2, 3, 2, 3, "AS>SA"), 4, [1, 2, 3, 4], [False, True, True, False]),
        (Edit("phospho", (), 1, 3, 1, 3, "1>3"), 4, [1, 2, 3, 4], [True, False, True, False]),
    ],
)
def test_edited_residues_stand_for_their_decoded_residues(
    edit: Edit, n_new: int, expected_index: list[int], expected_edited: list[bool]
) -> None:
    index, edited = original_residue_index(edit, n_new)
    assert index.tolist() == expected_index
    assert edited.tolist() == expected_edited


def test_swap_moves_b_ions_up_and_y_ions_down_by_the_mass_difference_per_charge() -> None:
    site_peaks = pd.DataFrame(
        {"mz": np.float32([300.0, 400.0, 500.0]), "ion": ["b", "y", "other"], "charge": [1, 2, 1]}
    )
    mz, moved, intensity = swap_peaks(site_peaks, np.float32([300.0, 400.0, 500.0]), np.float32([0.1, 0.2, 0.3]), 10.0)
    np.testing.assert_allclose(mz, [300.0, 400.0])
    np.testing.assert_allclose(moved, [310.0, 395.0])
    np.testing.assert_allclose(intensity, [0.1, 0.2])


def test_peak_edit_removes_scales_and_adds_input_peaks_in_mz_order() -> None:
    items = [{"mzs": np.float32([100.0, 200.0, 300.0]), "intensities": np.float32([0.5, 0.5, 0.5])}]
    passes = pd.DataFrame(
        [
            {"row": 0} | peak_edit("site", 1, mz=np.float32([100.0])),
            {"row": 0} | peak_edit("site", 1, factor=0.5, mz=np.float32([200.0])),
            {"row": 0} | peak_edit("swap", 0, added_mz=np.float32([250.0]), added_intensity=np.float32([0.9])),
        ]
    )
    removed, scaled, added = (PeakEdit(items, passes)[index] for index in range(3))
    np.testing.assert_allclose(removed["mzs"], [200.0, 300.0])
    np.testing.assert_allclose(scaled["intensities"], [0.5, 0.25, 0.5])
    np.testing.assert_allclose(added["mzs"], [100.0, 200.0, 250.0, 300.0])
    np.testing.assert_allclose(added["intensities"], [0.5, 0.5, 0.9, 0.5])
    assert added["spec_idx"] == 2


def test_ablation_passes_edit_each_ion_series_and_scale_all_ions() -> None:
    peaks = pd.DataFrame(
        {
            "source_file": "file",
            "spec_idx": 0,
            "mz": np.float32([100.0, 110.0, 120.0, 130.0, 140.0, 150.0]),
            "site": [1, 1, 2, 0, 0, 0],
            "ion": ["b", "y", "other", "none", "none", "none"],
            "charge": 1,
        }
    )
    rows = pd.Series([0], index=pd.MultiIndex.from_tuples([("file", 0)], names=["source_file", "spec_idx"]))
    items = [{"mzs": peaks["mz"].to_numpy()}]
    passes = ablation_passes(peaks, rows, items, np.random.default_rng(0))
    counts = passes.groupby(["kind", "site", "ions"]).size().to_dict()
    # Site 1: all ions at five factors, and b, y and b+y removed; site 2 has no b or y ion.
    assert counts == {
        ("baseline", 0, "all"): 1,
        ("site", 1, "all"): 5,
        ("site", 1, "b"): 1,
        ("site", 1, "y"): 1,
        ("site", 1, "by"): 1,
        ("site", 2, "all"): 5,
        ("control", 1, "all"): 5,
        ("control", 1, "b"): 1,
        ("control", 1, "y"): 1,
        ("control", 1, "by"): 1,
        ("control", 2, "all"): 5,
    }
    control = passes[passes["kind"] == "control"]
    assert all(np.isin(mz, [130.0, 140.0, 150.0]).all() for mz in control["removed_mz"])


def edit_rows(kind: str, start: int, stop: int, residue_index: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "spectra": "s",
            "source_file": "f",
            "spec_idx": 0,
            "kind": kind,
            "edit_start": start,
            "edit_stop": stop,
            "detail": f"{kind}{start}",
            "original_residue_index": residue_index,
        }
    )


def test_edit_offset_counts_residues_from_the_edited_block() -> None:
    assert edit_offset(edit_rows("swap", 3, 4, [1, 2, 3, 4, 5, 7])).tolist() == [-2, -1, 0, 0, 1, 3]


def test_determining_sites_count_covered_sites_inside_each_block() -> None:
    edits = pd.concat(
        [
            edit_rows("swap", 2, 3, [1]),
            edit_rows("swap", 4, 5, [1]),
            edit_rows("phospho", 1, 4, [1]),
            edit_rows("isobaric", 2, 2, [1]),
        ]
    )
    first = pd.DataFrame(
        {
            "spectra": "s",
            "source_file": "f",
            "spec_idx": 0,
            "residue_index": [1, 2, 3, 4, 5],
            "site_right_intensity_by": [0.0, 0.3, 0.0, 0.0, np.nan],
        }
    )
    blocks = determining_sites(edits, first, "site_right_intensity_by").set_index("detail")
    assert blocks.loc[["swap2", "swap4", "phospho1", "isobaric2"], ["sites", "covered"]].to_numpy().tolist() == [
        [1, 1],
        [1, 0],
        [3, 1],
        [0, 0],
    ]
    assert evidence_class(blocks).loc[["swap2", "swap4", "isobaric2"]].tolist() == ["covered", "uncovered", "no site"]


def test_series_deltas_keep_sites_with_every_series_and_their_interaction() -> None:
    def rows(site: int, ions: str, delta: float) -> dict:
        return {
            "spectra": "s",
            "source_file": "f",
            "spec_idx": 0,
            "kind": "site",
            "factor": 0.0,
            "site": site,
            "ions": ions,
            "residue_index": site,
            "offset": -1,
            "delta": delta,
        }

    ablation = pd.DataFrame(
        [rows(2, "b", -0.1), rows(2, "y", -0.2), rows(2, "by", -0.5), rows(2, "all", -0.6), rows(3, "b", -0.1)]
    )
    wide = series_deltas(ablation)
    assert wide["site"].tolist() == [2]
    assert wide["interaction"].iloc[0] == pytest.approx(-0.2)
