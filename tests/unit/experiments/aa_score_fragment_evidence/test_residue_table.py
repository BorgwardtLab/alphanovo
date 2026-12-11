import numpy as np
import pandas as pd
import pytest
from alphabase.spectral_library.flat import SpecLibFlat

from alphanovo.constants import CHARGED_FRAG_TYPES
from alphanovo.model.confidence_head import TOKEN_FEATURE_NAMES, ConfidenceHeadLabelConfig
from alphanovo.tokenizers import Alphabet
from experiments.aa_score_fragment_evidence.residue_table import (
    HeadOutputs,
    SpectrumFile,
    block_tables,
    flanking_site_intensities,
    total_intensity,
)

PEPTIDE = "PEPTIDE"
CHARGE = 2
B2_INTENSITY, Y3_INTENSITY, NOISE_INTENSITY = 4.0, 3.0, 1.0


@pytest.fixture
def alphabet() -> Alphabet:
    return Alphabet()


def _fragment_mz(sequence: str, mods: str, mod_sites: str) -> pd.DataFrame:
    library = SpecLibFlat(charged_frag_types=CHARGED_FRAG_TYPES)
    library.precursor_df = pd.DataFrame(
        {"sequence": [sequence], "mods": [mods], "mod_sites": [mod_sites], "charge": [CHARGE], "nAA": [len(sequence)]}
    )
    library.calc_fragment_mz_df()
    return library.fragment_mz_df


@pytest.fixture
def spectrum_file(alphabet: Alphabet) -> SpectrumFile:
    """One spectrum of PEPTIDE with its b2 and y3 ions and one unmatched peak."""
    fragments = _fragment_mz(PEPTIDE, "", "")
    # Row k of the fragment table is the cleavage site k + 1: b2 cleaves site 2, y3 site nAA - 3 = 4.
    peaks = pd.DataFrame(
        {
            "mz": [fragments.loc[1, "b_z1"], fragments.loc[3, "y_z1"], 1500.0],
            "intensity": np.array([B2_INTENSITY, Y3_INTENSITY, NOISE_INTENSITY], dtype=np.float32),
        }
    ).sort_values("mz", ignore_index=True)
    source = SpecLibFlat()
    source._precursor_df = pd.DataFrame(
        {
            "source_file": ["run"],
            "spec_idx": [7],
            "flat_frag_start_idx": [0],
            "flat_frag_stop_idx": [len(peaks)],
            "charge": [CHARGE],
            "precursor_mz_observed": [500.0],
        }
    )
    source._fragment_df = peaks
    return SpectrumFile(
        source=source,
        identity=source.precursor_df[["source_file", "spec_idx"]],
        total_intensity=total_intensity(source),
        references={0: alphabet.encode(PEPTIDE, "", "")},
    )


def _outputs(alphabet: Alphabet) -> HeadOutputs:
    """Two scored candidates of spectrum row 0: N-terminally acetylated PEPTIDE, then PEPTIDE."""
    candidates = [
        [alphabet.cls_idx, *alphabet.encode(PEPTIDE, "Acetyl@Any_N-term", "0"), alphabet.eos_idx],
        [alphabet.cls_idx, *alphabet.encode(PEPTIDE, "", ""), alphabet.eos_idx, alphabet.padding_idx],
    ]
    tokens = np.array([candidates])
    length = tokens.shape[-1]
    token_features = np.random.default_rng(0).normal(size=(1, 2, length, len(TOKEN_FEATURE_NAMES)))
    return HeadOutputs(
        rows=np.array([0]),
        tokens=tokens,
        # Score of a token = its position / 100, so residue r of candidate 1 scores (r + 1) / 100.
        aa_scores=np.broadcast_to(np.arange(length) / 100, (1, 2, length)).copy(),
        token_features=token_features,
        calibrated_score=np.array([[0.4, 0.6]]),
        uncalibrated_score=np.array([[0.9, -0.2]]),
        generating_direction=np.array([[0, 1]]),
        charge=np.array([CHARGE]),
    )


def test_block_tables_place_residues_between_their_cleavage_sites(
    alphabet: Alphabet, spectrum_file: SpectrumFile
) -> None:
    outputs = _outputs(alphabet)
    candidates, residues = block_tables(
        outputs, spectrum_file, alphabet, ConfidenceHeadLabelConfig(0.001, 0.5, 5), workers=1
    )

    assert candidates["beam_rank"].tolist() == [0, 1]
    assert candidates["n_residues"].tolist() == [7, 7]
    assert candidates["n_terminal_modification_tokens"].tolist() == [1, 0]
    assert candidates["matches_precursor"].tolist() == [True, False]
    assert candidates["candidate_correct"].tolist() == [False, True]
    assert candidates["reference"].tolist() == [PEPTIDE, PEPTIDE]
    assert candidates["sequence"].tolist() == [PEPTIDE, PEPTIDE]
    assert candidates["mods"].tolist() == ["Acetyl@Any_N-term", ""]

    plain = residues[residues["beam_rank"] == 1].set_index("residue_index")
    assert plain.index.tolist() == list(range(1, 8))
    assert "".join(plain["residue"]) == PEPTIDE
    np.testing.assert_allclose(plain["aa_score"], np.arange(1, 8) / 100)
    np.testing.assert_allclose(
        plain["generating_log_probability"], outputs.token_features[0, 1, 1:8, 1], rtol=0, atol=0
    )
    total = B2_INTENSITY + Y3_INTENSITY + NOISE_INTENSITY
    b2, y3 = B2_INTENSITY / total, Y3_INTENSITY / total
    nan = np.nan
    np.testing.assert_allclose(plain["site_left_intensity"], [nan, 0, b2, 0, y3, 0, 0])
    np.testing.assert_allclose(plain["site_right_intensity"], [0, b2, 0, y3, 0, 0, nan])
    np.testing.assert_allclose(plain["site_right_intensity_by"], plain["site_right_intensity"])
    assert plain["residue_correct"].tolist() == [True] * 7

    # The acetyl token is no residue; it moves the b ions off their peaks while y3 still matches.
    acetylated = residues[residues["beam_rank"] == 0].set_index("residue_index")
    np.testing.assert_allclose(acetylated["aa_score"], np.arange(2, 9) / 100)
    np.testing.assert_allclose(acetylated["site_right_intensity"], [0, 0, 0, y3, 0, 0, nan])


def test_block_tables_leave_out_candidates_with_a_mask_token(alphabet: Alphabet, spectrum_file: SpectrumFile) -> None:
    outputs = _outputs(alphabet)
    outputs.tokens[0, 0, 1] = alphabet.mask_idx
    candidates, residues = block_tables(
        outputs, spectrum_file, alphabet, ConfidenceHeadLabelConfig(0.001, 0.5, 5), workers=1
    )
    assert candidates["beam_rank"].tolist() == [1]
    assert set(residues["beam_rank"]) == {1}


def test_flanking_sites_are_missing_without_annotation_or_neighbour() -> None:
    residue_index = np.array([1, 1, 2])
    n_residues = np.array([1, 2, 2])
    first_site_row = np.array([np.nan, 0.0, 0.0])
    left, right = flanking_site_intensities(residue_index, n_residues, first_site_row, np.array([5.0]))
    np.testing.assert_array_equal(left, [np.nan, np.nan, 5.0])
    np.testing.assert_array_equal(right, [np.nan, 5.0, np.nan])
