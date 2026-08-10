"""Match features that score how well a peptide explains its own spectrum.

The features exist because the pipeline's ``Score`` is the de novo model's confidence in its own
call, fixed before the genome search runs, so target and decoy PSMs never compete on it. These
tests pin the two properties that make the replacement worth having: the ladder is arithmetically
correct against a hand-computed peptide, and a peptide that does not explain the spectrum scores
lower than one that does.
"""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from kaleidoscope.rescore_features import (
    FEATURE_TABLE_COLUMNS,
    Spectrum,
    build_run_features,
    fragment_match_features,
    iter_spectrum_peaks,
    neutral_peptide_mass,
    peptide_masses,
    theoretical_fragment_mz,
)

PEPTIDE = "PEPTIDEK"

# Hand-computed from the monoisotopic residue masses, one water for the free termini and one
# proton per charge. b_k is the first k residues, y_k the last k plus the water.
B_IONS_1PLUS = (
    98.06004031661,
    227.10263340536,
    324.15539725497,
    425.20307572415,
    538.28713970268,
    653.31408272697,
    782.35667581572,
)
Y_IONS_1PLUS = (
    147.11280416622,
    276.15539725497,
    391.18234027926,
    504.26640425779,
    605.31408272697,
    702.36684657658,
    831.40943966533,
)
NEUTRAL_MASS = 927.45492704794
PRECURSOR_MZ_2PLUS = 464.73473999097

# Two protons on the b2 neutral, halved.
B2_ION_2PLUS = 114.05495493618

MASS_TOLERANCE = 1e-6


def _ladder_spectrum(mz: tuple[float, ...], intensity: float = 1.0) -> Spectrum:
    """Build a peak list from an explicit ion list, ascending as the reader guarantees."""
    peaks = np.sort(np.asarray(mz, dtype=np.float64))
    return Spectrum(peaks, np.full(peaks.size, intensity, dtype=np.float64))


def test_the_ladder_reproduces_hand_computed_ions() -> None:
    ions = theoretical_fragment_mz(peptide_masses(PEPTIDE))

    assert ions.shape == (2, len(PEPTIDE) - 1, 2)
    assert ions[0, :, 0] == pytest.approx(B_IONS_1PLUS, abs=MASS_TOLERANCE)
    # The y ladder is emitted shortest first, so y1 leads and y7 trails.
    assert ions[1, :, 0] == pytest.approx(Y_IONS_1PLUS, abs=MASS_TOLERANCE)
    assert ions[0, 1, 1] == pytest.approx(B2_ION_2PLUS, abs=MASS_TOLERANCE)


def test_the_neutral_mass_is_the_residues_plus_one_water() -> None:
    assert neutral_peptide_mass(peptide_masses(PEPTIDE)) == pytest.approx(NEUTRAL_MASS, abs=MASS_TOLERANCE)


def test_a_precursor_built_from_the_theoretical_mass_has_no_error() -> None:
    """The reported ppm error is exactly zero when the precursor is the peptide's own m/z."""
    theoretical = (neutral_peptide_mass(peptide_masses(PEPTIDE)) + 2 * 1.007276467) / 2
    assert theoretical == pytest.approx(PRECURSOR_MZ_2PLUS, abs=MASS_TOLERANCE)
    assert (theoretical - PRECURSOR_MZ_2PLUS) / PRECURSOR_MZ_2PLUS * 1e6 == pytest.approx(0.0, abs=1e-6)


def test_the_complete_ladder_is_fully_explained() -> None:
    """Every peak is a b or y ion and every ladder position is present."""
    ladder = peptide_masses(PEPTIDE)
    spectrum = _ladder_spectrum(B_IONS_1PLUS + Y_IONS_1PLUS)

    explained, coverage, longest = fragment_match_features(ladder, spectrum)

    assert explained == pytest.approx(1.0)
    assert coverage == pytest.approx(1.0)
    # Seven consecutive b ions over an eight-residue peptide.
    assert longest == pytest.approx(7 / 8)


def test_a_partial_ladder_gives_the_fraction_it_covers() -> None:
    """Three consecutive b ions out of fourteen ladder positions."""
    ladder = peptide_masses(PEPTIDE)
    spectrum = _ladder_spectrum(B_IONS_1PLUS[:3])

    explained, coverage, longest = fragment_match_features(ladder, spectrum)

    assert explained == pytest.approx(1.0)
    assert coverage == pytest.approx(3 / 14)
    assert longest == pytest.approx(3 / 8)


def test_a_broken_series_does_not_count_as_one_run() -> None:
    """b1, b2, b4, b5, b6 is a run of three, not of five."""
    ladder = peptide_masses(PEPTIDE)
    spectrum = _ladder_spectrum(B_IONS_1PLUS[:2] + B_IONS_1PLUS[3:6])

    _explained, coverage, longest = fragment_match_features(ladder, spectrum)

    assert coverage == pytest.approx(5 / 14)
    assert longest == pytest.approx(3 / 8)


def test_the_two_series_do_not_join_into_one_run() -> None:
    """The b ladder ending and the y ladder starting are two runs of one, not one run of two."""
    ladder = peptide_masses(PEPTIDE)
    spectrum = _ladder_spectrum((B_IONS_1PLUS[-1], Y_IONS_1PLUS[0]))

    _explained, _coverage, longest = fragment_match_features(ladder, spectrum)

    assert longest == pytest.approx(1 / 8)


def test_intensity_on_unmatched_peaks_is_not_explained() -> None:
    """Half the intensity sits on the ladder and half on peaks 5 Da away from any ion."""
    ladder = peptide_masses(PEPTIDE)
    mz = np.concatenate((np.asarray(B_IONS_1PLUS), np.asarray(B_IONS_1PLUS) + 5.0))
    order = np.argsort(mz)
    intensity = np.ones(mz.size)

    explained, _coverage, _longest = fragment_match_features(ladder, Spectrum(mz[order], intensity[order]))

    assert explained == pytest.approx(0.5)


def test_one_peak_claimed_by_two_ions_is_counted_once() -> None:
    """A peak two theoretical ions both claim must not be paid for twice.

    Whenever a peptide opens with a repeated residue, b2 doubly charged lands exactly on b1
    singly charged: b2 is twice b1's neutral mass, and halving it with two protons returns b1's
    m/z. ``GGSTK`` puts both at 58.02874.
    """
    ladder = peptide_masses("GGSTK")
    ions = theoretical_fragment_mz(ladder)
    assert ions[0, 0, 0] == ions[0, 1, 1]
    spectrum = Spectrum(np.asarray([ions[0, 0, 0]]), np.asarray([7.0]))

    explained, coverage, _longest = fragment_match_features(ladder, spectrum)

    assert explained == pytest.approx(1.0)
    # The one peak still covers two distinct ladder positions, b1 and b2, out of eight.
    assert coverage == pytest.approx(2 / 8)


def test_pure_noise_explains_almost_nothing() -> None:
    """Two thousand peaks drawn uniformly over the scan range, none of them the peptide's."""
    rng = np.random.default_rng(0)
    ladder = peptide_masses(PEPTIDE)
    spectrum = Spectrum(np.sort(rng.uniform(150.0, 1200.0, size=2000)), rng.uniform(1.0, 100.0, size=2000))

    explained, coverage, longest = fragment_match_features(ladder, spectrum)

    assert explained < 0.02
    assert coverage < 0.2
    assert longest < 0.3


def test_an_empty_spectrum_scores_zero_rather_than_raising() -> None:
    """A precursor the instrument fragmented without recording a peak is normal operation."""
    ladder = peptide_masses(PEPTIDE)
    empty = np.empty(0, dtype=np.float64)

    assert fragment_match_features(ladder, Spectrum(empty, empty)) == (0.0, 0.0, 0.0)


def test_a_spectrum_of_zero_intensity_scores_zero() -> None:
    """Peaks with no intensity leave the explained fraction undefined; it is reported as zero."""
    ladder = peptide_masses(PEPTIDE)
    peaks = _ladder_spectrum(B_IONS_1PLUS).mz

    assert fragment_match_features(ladder, Spectrum(peaks, np.zeros(peaks.size))) == (0.0, 0.0, 0.0)


def test_a_single_residue_has_no_backbone_bond_to_break() -> None:
    ladder = peptide_masses("K")
    spectrum = _ladder_spectrum((147.11280416622,))

    assert theoretical_fragment_mz(ladder).shape == (2, 0, 2)
    assert fragment_match_features(ladder, spectrum) == (0.0, 0.0, 0.0)


def test_a_reversed_peptide_explains_the_spectrum_worse() -> None:
    """The discrimination the pipeline lacks: same spectrum, same mass, wrong residue order.

    ``PEPTIDEK`` reversed with its C-terminal lysine held is ``EDITPEPK``. It has the same
    composition and the same precursor mass, so nothing but the ladder can tell them apart.
    """
    spectrum = _ladder_spectrum(B_IONS_1PLUS + Y_IONS_1PLUS)
    forward = fragment_match_features(peptide_masses(PEPTIDE), spectrum)
    reverse = fragment_match_features(peptide_masses("EDITPEPK"), spectrum)

    assert forward == (pytest.approx(1.0), pytest.approx(1.0), pytest.approx(7 / 8))
    assert reverse[0] < 0.5
    assert reverse[1] < 0.5
    assert reverse[2] < forward[2]


def test_the_match_window_admits_ten_ppm_and_no_more() -> None:
    ladder = peptide_masses(PEPTIDE)
    inside = B_IONS_1PLUS[0] * (1 + 9e-6)
    outside = B_IONS_1PLUS[0] * (1 + 11e-6)

    assert fragment_match_features(ladder, _ladder_spectrum((inside,)))[0] == 1.0
    assert fragment_match_features(ladder, _ladder_spectrum((outside,)))[0] == 0.0


def test_a_residue_modification_shifts_only_the_ions_that_carry_it() -> None:
    """Oxidation on the fourth residue leaves b1 to b3 alone and moves b4 onwards by 15.995."""
    plain = theoretical_fragment_mz(peptide_masses("PEPMIDEK"))
    oxidised = theoretical_fragment_mz(peptide_masses("PEP[Oxidation@M]IDEK"))

    assert oxidised[0, :3, 0] == pytest.approx(plain[0, :3, 0], abs=MASS_TOLERANCE)
    assert oxidised[0, 3:, 0] - plain[0, 3:, 0] == pytest.approx(15.99491461957, abs=MASS_TOLERANCE)
    # y1 to y4 stop short of the methionine, y5 onwards contain it.
    assert oxidised[1, :4, 0] == pytest.approx(plain[1, :4, 0], abs=MASS_TOLERANCE)
    assert oxidised[1, 4:, 0] - plain[1, 4:, 0] == pytest.approx(15.99491461957, abs=MASS_TOLERANCE)


def test_a_terminal_modification_shifts_one_whole_series() -> None:
    """An N-terminal acetyl adds 42.011 to every b ion and to no y ion."""
    plain = theoretical_fragment_mz(peptide_masses(PEPTIDE))
    acetylated = theoretical_fragment_mz(peptide_masses(f"[Acetyl@Any_N-term]{PEPTIDE}"))

    assert acetylated[0, :, 0] - plain[0, :, 0] == pytest.approx(42.01056468403, abs=MASS_TOLERANCE)
    assert acetylated[1, :, 0] == pytest.approx(plain[1, :, 0], abs=MASS_TOLERANCE)


def test_a_unimod_interim_name_resolves_to_the_same_mass() -> None:
    """The de novo model writes GlyGly where alphabase writes GG; both are Unimod 121."""
    interim = peptide_masses("PEPTIDE[GlyGly@K]")
    short = peptide_masses("PEPTIDE[GG@K]")

    assert interim.residue_masses == pytest.approx(short.residue_masses, abs=MASS_TOLERANCE)
    assert short.residue_masses[-1] - peptide_masses(PEPTIDE).residue_masses[-1] == pytest.approx(
        114.04292744138, abs=MASS_TOLERANCE
    )


def test_an_unpriced_modification_fails_loudly() -> None:
    with pytest.raises(KeyError, match=r"NotAModification@K"):
        peptide_masses("PEPTIDE[NotAModification@K]")


def _write_spectrum_hdf(path: Path, spectra: dict[int, tuple[list[float], list[float]]]) -> None:
    """Write the alphabase layout: flat fragment arrays plus per-precursor slice bounds."""
    mz: list[float] = []
    intensity: list[float] = []
    start: list[int] = []
    stop: list[int] = []
    for spec in sorted(spectra):
        peaks, heights = spectra[spec]
        start.append(len(mz))
        mz.extend(peaks)
        intensity.extend(heights)
        stop.append(len(mz))
    with h5py.File(path, "w") as handle:
        handle.create_dataset("library/fragment_df/mz", data=np.asarray(mz, dtype=np.float64))
        handle.create_dataset("library/fragment_df/intensity", data=np.asarray(intensity, dtype=np.float64))
        handle.create_dataset("library/precursor_df/spec_idx", data=np.asarray(sorted(spectra), dtype=np.int64))
        handle.create_dataset("library/precursor_df/flat_frag_start_idx", data=np.asarray(start, dtype=np.int64))
        handle.create_dataset("library/precursor_df/flat_frag_stop_idx", data=np.asarray(stop, dtype=np.int64))


def test_the_reader_slices_each_spectrum_out_of_the_flat_arrays(tmp_path: Path) -> None:
    hdf = tmp_path / "spectra.hdf"
    _write_spectrum_hdf(hdf, {1: ([100.0, 200.0], [1.0, 2.0]), 4: ([300.0], [3.0]), 7: ([], [])})

    read = {spec: (mz.tolist(), height.tolist()) for spec, mz, height in iter_spectrum_peaks(hdf, np.array([1, 7]))}

    assert read == {1: ([100.0, 200.0], [1.0, 2.0]), 7: ([], [])}


def test_the_reader_splits_into_blocks_without_losing_a_spectrum(tmp_path: Path, monkeypatch) -> None:
    """Every spectrum survives when the flat arrays are wider than one read block."""
    hdf = tmp_path / "spectra.hdf"
    spectra = {spec: ([float(spec) * 10, float(spec) * 10 + 1], [1.0, 1.0]) for spec in range(1, 21)}
    _write_spectrum_hdf(hdf, spectra)
    monkeypatch.setattr("kaleidoscope.rescore_features.FRAGMENT_BLOCK_PEAKS", 3)

    read = {spec: mz.tolist() for spec, mz, _height in iter_spectrum_peaks(hdf, np.arange(1, 21))}

    assert read == {spec: peaks for spec, (peaks, _heights) in spectra.items()}


def test_the_reader_rejects_a_spectrum_the_file_does_not_hold(tmp_path: Path) -> None:
    hdf = tmp_path / "spectra.hdf"
    _write_spectrum_hdf(hdf, {1: ([100.0], [1.0])})

    with pytest.raises(KeyError, match="missing 1 requested spectra"):
        list(iter_spectrum_peaks(hdf, np.array([1, 2])))


@pytest.fixture
def synthetic_run(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A one-sample run: a target explained by its full ladder and a decoy explained by nothing.

    The decoy is the reversed peptide against the target's own spectrum, which is what the genome
    decoy track produces, and its precursor is deliberately 100 ppm light.
    """
    run_dir = tmp_path / "plasma_synthetic"
    run_dir.mkdir()
    pd.DataFrame(
        {
            "sample": pd.array(["synthetic"] * 2, dtype="string"),
            "spec_idx": [1, 2],
            "Sequence": pd.array(["PEPTIDEK", "EDITPEPK"], dtype="string"),
            "Decoy": pd.array(["T", "D"], dtype="string"),
            "Annotation": pd.array(["CDS", None], dtype="string"),
            "competition_state": pd.array(["target", "decoy"], dtype="string"),
        }
    ).to_parquet(run_dir / "psm_results.parquet", index=False)

    predictions = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "spec_idx": [1, 2],
            "prec_mz": [PRECURSOR_MZ_2PLUS, PRECURSOR_MZ_2PLUS * (1 - 100e-6)],
            "prec_charge": [2, 2],
            "predicted_mz": [PRECURSOR_MZ_2PLUS, PRECURSOR_MZ_2PLUS],
            "peptide_prediction_detokenized": ["PEPTIDEK", "EDITPEPK"],
            "peptide_prediction_detokenized_unmodified": ["PEPTIDEK", "EDITPEPK"],
            "unused": ["a", "b"],
        }
    ).to_csv(predictions, index=False)

    hdf = tmp_path / "spectra.hdf"
    ladder = sorted(B_IONS_1PLUS + Y_IONS_1PLUS)
    _write_spectrum_hdf(hdf, {1: (ladder, [1.0] * len(ladder)), 2: (ladder, [1.0] * len(ladder))})
    return run_dir, hdf, predictions


def test_the_feature_table_holds_the_contract_columns(synthetic_run: tuple[Path, Path, Path]) -> None:
    features = build_run_features(*synthetic_run)

    assert tuple(features.columns) == FEATURE_TABLE_COLUMNS
    assert len(features) == 2
    assert features["sample"].tolist() == ["synthetic", "synthetic"]
    assert features["competition_state"].tolist() == ["target", "decoy"]


def test_the_target_outscores_the_decoy_on_every_match_feature(synthetic_run: tuple[Path, Path, Path]) -> None:
    features = build_run_features(*synthetic_run).set_index("spec_idx")

    for column in ("feat_explained_intensity", "feat_ion_coverage", "feat_longest_ion_series"):
        assert features.loc[1, column] > features.loc[2, column]
    assert features.loc[1, "feat_explained_intensity"] == pytest.approx(1.0)


def test_the_mass_errors_are_negated_so_larger_is_better(synthetic_run: tuple[Path, Path, Path]) -> None:
    features = build_run_features(*synthetic_run).set_index("spec_idx")

    assert features.loc[1, "feat_neg_abs_ppm_model"] == pytest.approx(0.0, abs=1e-6)
    assert features.loc[1, "feat_neg_abs_ppm_theoretical"] == pytest.approx(0.0, abs=1e-6)
    # The decoy's precursor was set 100 ppm light, so both paths report -100.
    assert features.loc[2, "feat_neg_abs_ppm_model"] == pytest.approx(-100.0, abs=0.02)
    assert features.loc[2, "feat_neg_abs_ppm_theoretical"] == pytest.approx(-100.0, abs=0.02)


def test_charge_and_length_are_carried_through(synthetic_run: tuple[Path, Path, Path]) -> None:
    features = build_run_features(*synthetic_run)

    assert features.feat_charge.tolist() == [2.0, 2.0]
    assert features.feat_peptide_length.tolist() == [8.0, 8.0]


def test_a_prediction_for_a_different_peptide_fails_loudly(synthetic_run: tuple[Path, Path, Path]) -> None:
    """A prediction CSV from another decode would silently mis-score every row."""
    run_dir, hdf, predictions = synthetic_run
    table = pd.read_csv(predictions)
    table.loc[0, "peptide_prediction_detokenized_unmodified"] = "SOMETHINGELSE"
    table.loc[0, "peptide_prediction_detokenized"] = "SOMETHINGELSE"
    table.to_csv(predictions, index=False)

    with pytest.raises(ValueError, match="was searched as PEPTIDEK"):
        build_run_features(run_dir, hdf, predictions)
