from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from alphabase.peptide.fragment import create_fragment_mz_dataframe
from alphabase.spectral_library.flat import SpecLibFlat

from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.utils.data import PREDICTION_COLUMN_BAGS, Results
from alphanovo.utils.prediction_speclib_writer import (
    CHARGED_FRAG_TYPES,
    PRECURSOR_METRICS,
    annotate_predictions,
    attach_annotations,
    export_predictions_as_speclib,
)

TEST_DATA = Path(__file__).resolve().parent / "test_data"


@pytest.fixture
def encode_tokens(alphabet):
    """Fixture that provides a token encoder bound to the alphabet fixture."""

    def _encode(sequence: str, mods: str = "", mod_sites: str = "") -> list[int]:
        return alphabet.encode(sequence, mods, mod_sites)

    return _encode


def test_tokens_to_mod_annotations_basic(alphabet, encode_tokens):
    sequence = "ACDM"
    mods = "Oxidation@M"
    mod_sites = "4"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert mods_out == mods
    assert mod_sites_out == mod_sites


def test_tokens_to_mod_annotations_terminal_mods(alphabet, encode_tokens):
    sequence = "PEPTIDE"
    mods = "Acetyl@Protein_N-term;Amidated@Any_C-term"
    mod_sites = "0;-1"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert mods_out.split(";") == ["Acetyl@Protein_N-term", "Amidated@Any_C-term"]
    assert mod_sites_out.split(";") == ["0", "-1"]


def test_tokens_to_mod_annotations_residue_specific_nterm_mod(alphabet, encode_tokens):
    sequence = "QPEPTIDE"
    mods = "Gln->pyro-Glu@Q^Any_N-term"
    mod_sites = "1"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert mods_out == mods
    assert mod_sites_out == mod_sites


def test_tokens_to_mod_annotations_no_mods(alphabet, encode_tokens):
    sequence = "TEST"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert mods_out == ""
    assert mod_sites_out == ""


def test_tokens_to_mod_annotations_multiple_internal_mods(alphabet, encode_tokens):
    """Multiple internal modifications maintain correct 1-based positions without offset drift."""
    sequence = "ACMSDK"  # M at pos 3, S at pos 4 (1-based)
    mods = "Oxidation@M;Phospho@S"
    mod_sites = "3;4"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert mods_out == mods
    assert mod_sites_out == mod_sites


def test_tokens_to_mod_annotations_non_adjacent_mods(alphabet, encode_tokens):
    """Non-adjacent modifications at different positions."""
    sequence = "PEPTMIDEK"  # M at pos 5, K at pos 9 (1-based)
    mods = "Oxidation@M;Acetyl@K"
    mod_sites = "5;9"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert mods_out == mods
    assert mod_sites_out == mod_sites


def test_tokens_to_mod_annotations_nterm_plus_internal(alphabet, encode_tokens):
    """N-terminal modification combined with internal modification."""
    sequence = "PEPTMIDE"  # M at pos 5 (1-based)
    mods = "Acetyl@Protein_N-term;Oxidation@M"
    mod_sites = "0;5"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert set(mods_out.split(";")) == {"Acetyl@Protein_N-term", "Oxidation@M"}
    assert set(mod_sites_out.split(";")) == {"0", "5"}


def test_tokens_to_mod_annotations_internal_plus_cterm(alphabet, encode_tokens):
    """Internal modification combined with C-terminal modification."""
    sequence = "PEPTMIDE"  # M at pos 5 (1-based)
    mods = "Oxidation@M;Amidated@Any_C-term"
    mod_sites = "5;-1"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert set(mods_out.split(";")) == {"Oxidation@M", "Amidated@Any_C-term"}
    assert set(mod_sites_out.split(";")) == {"5", "-1"}


def test_tokens_to_mod_annotations_all_three_positions(alphabet, encode_tokens):
    """N-terminal, internal, and C-terminal modifications together."""
    sequence = "PEPTMIDE"  # M at pos 5 (1-based)
    mods = "Acetyl@Protein_N-term;Oxidation@M;Amidated@Any_C-term"
    mod_sites = "0;5;-1"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    assert set(mods_out.split(";")) == {"Acetyl@Protein_N-term", "Oxidation@M", "Amidated@Any_C-term"}
    assert set(mod_sites_out.split(";")) == {"0", "5", "-1"}


def test_tokens_to_mod_annotations_three_internal_mods(alphabet, encode_tokens):
    """Three internal modifications to verify no cumulative position drift."""
    sequence = "ACMSDMKM"  # M at pos 3, M at pos 6, M at pos 8 (1-based)
    mods = "Oxidation@M;Oxidation@M;Oxidation@M"
    mod_sites = "3;6;8"
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])
    seq_out, mods_out, mod_sites_out = alphabet.tokens_to_mod_annotations(tokens)
    assert seq_out == sequence
    # All three oxidations should be present
    assert mods_out.count("Oxidation@M") == 3
    # Positions should be exactly 3, 6, 8 - no drift
    assert mod_sites_out.split(";") == ["3", "6", "8"]


def test_export_predictions_as_speclib_preserves_beam_identity(tmp_path, alphabet, encode_tokens):
    dataset = InMemoryDataset(str(TEST_DATA / "Apis_mellifera.hdf"))

    precursor = dataset.speclib_flat.precursor_df.iloc[0]
    spec_idx = int(precursor["spec_idx"])
    source_file = precursor["source_file"]
    base_sequence = precursor["sequence"]
    mods = precursor.get("mods", "")
    mod_sites = precursor.get("mod_sites", "")
    alternate_sequence = base_sequence[::-1]

    token_sequence = encode_tokens(base_sequence, mods, mod_sites)
    alternate_tokens = encode_tokens(alternate_sequence)
    scores = [0.9] * max(1, len(token_sequence))
    alternate_scores = [0.8] * max(1, len(alternate_tokens))

    predictions_df = pd.DataFrame(
        {
            "source_file": [source_file, source_file],
            "spec_idx": [spec_idx, spec_idx],
            "beam_rank": [0, 1],
            "peptide_prediction": [token_sequence, alternate_tokens],
            "score": [0.95, 0.85],
            "aa_scores": [scores, alternate_scores],
            "prec_charge": [int(precursor["charge"])] * 2,
            "prec_mz": [float(precursor["precursor_mz"])] * 2,
            "predicted_mz": [float(precursor["precursor_mz"])] * 2,
        }
    )
    results = Results(metrics=None, predictions=predictions_df, name="test_export")
    annotations = annotate_predictions(results=results, alphabet=alphabet, speclib_flat=dataset.speclib_flat)
    results.predictions = attach_annotations(results.predictions, annotations)

    output_path = tmp_path / "test_export.hdf"
    export_predictions_as_speclib(
        results=results,
        alphabet=alphabet,
        speclib_flat=dataset.speclib_flat,
        output_path=output_path,
    )

    exported = SpecLibFlat()
    exported.load_hdf(str(output_path), load_mod_seq=True)

    prec_df = exported.precursor_df
    assert len(prec_df) == 2
    assert set(zip(prec_df["spec_idx"], prec_df["beam_rank"], strict=True)) == {
        (spec_idx, 0),
        (spec_idx, 1),
    }
    by_beam = prec_df.set_index("beam_rank")
    assert by_beam.loc[0, "sequence"] == base_sequence
    assert by_beam.loc[0, "mods"] == (mods or "")
    assert by_beam.loc[0, "mod_sites"] == (mod_sites or "")
    assert by_beam.loc[1, "sequence"] == alternate_sequence
    assert by_beam.loc[1, "mods"] == ""
    assert by_beam.loc[1, "mod_sites"] == ""
    assert prec_df["source_file"].eq(source_file).all()
    assert "source_spec_idx" not in prec_df.columns
    assert prec_df["score"].notna().all()
    expected = results.predictions.set_index("beam_rank")
    assert by_beam[PREDICTION_COLUMN_BAGS].to_dict() == expected[PREDICTION_COLUMN_BAGS].to_dict()
    for metric in PRECURSOR_METRICS:
        assert by_beam[metric].to_dict() == pytest.approx(expected[metric].to_dict())
    assert exported.fragment_df.shape[0] > 0
    assert output_path.exists()


def test_attach_annotations_distinguishes_beams_for_same_spectrum():
    predictions = pd.DataFrame(
        {
            "source_file": ["run.hdf", "run.hdf"],
            "spec_idx": [30771, 30771],
            "beam_rank": [0, 3],
            "peptide_prediction_detokenized_unmodified": ["AAAAPLPGP", "AAAAAPPVP"],
        }
    )
    annotations = pd.DataFrame(
        {
            "source_file": ["run.hdf", "run.hdf"],
            "spec_idx": [30771, 30771],
            "beam_rank": [3, 0],
            "sequence_with_bags": ["[AA]AAA[PPV]P", "[AAA]A[GLPPP]"],
        }
    )

    attached = attach_annotations(predictions, annotations)

    assert attached["sequence_with_bags"].tolist() == [
        "[AAA]A[GLPPP]",
        "[AA]AAA[PPV]P",
    ]


def _top_candidate(dataset: InMemoryDataset, source_file: str, spec_idx: int, tokens: list[int]) -> dict:
    precursor = dataset.speclib_flat.precursor_df
    row = precursor[(precursor["source_file"] == source_file) & (precursor["spec_idx"] == spec_idx)].iloc[0]
    return {
        "source_file": source_file,
        "spec_idx": spec_idx,
        "beam_rank": 0,
        "peptide_prediction": tokens,
        "score": 0.9,
        "prec_charge": int(row["charge"]),
        "prec_mz": float(row["precursor_mz"]),
    }


def test_annotate_predictions_keeps_files_apart_when_spec_idx_repeats(alphabet, encode_tokens):
    """Two files whose spec_idx both start at 0 are annotated against their own peaks."""
    pooled = InMemoryDataset([str(TEST_DATA / "Apis_mellifera.hdf"), str(TEST_DATA / "Mus_musculus.hdf")])
    assert pooled.speclib_flat.precursor_df["spec_idx"].eq(0).sum() == 2
    tokens = [alphabet.cls_idx, *encode_tokens("PEPTIDEK"), alphabet.eos_idx]
    candidates = [
        _top_candidate(pooled, "Apis_mellifera.hdf", 0, tokens),
        _top_candidate(pooled, "Mus_musculus.hdf", 0, tokens),
    ]

    together = annotate_predictions(
        results=Results(metrics=None, predictions=pd.DataFrame(candidates)),
        alphabet=alphabet,
        speclib_flat=pooled.speclib_flat,
    )

    for candidate, name in zip(candidates, ("Apis_mellifera.hdf", "Mus_musculus.hdf"), strict=True):
        alone = annotate_predictions(
            results=Results(metrics=None, predictions=pd.DataFrame([candidate])),
            alphabet=alphabet,
            speclib_flat=InMemoryDataset(str(TEST_DATA / name)).speclib_flat,
        )
        pd.testing.assert_frame_equal(
            together[together["source_file"] == name].reset_index(drop=True), alone, check_dtype=False
        )
    assert together[PREDICTION_COLUMN_BAGS].nunique() == 2


@pytest.fixture
def peptidek_fragment_mz():
    """Singly charged b and y fragment m/z of PEPTIDEK, keyed by (ion type, number)."""
    precursor_df = pd.DataFrame({"sequence": ["PEPTIDEK"], "mods": [""], "mod_sites": [""], "charge": [2], "nAA": [8]})
    fragment_mz = create_fragment_mz_dataframe(precursor_df, ["b_z1", "y_z1"])
    return {
        (ion, number): float(fragment_mz[f"{ion}_z1"].iloc[number - 1 if ion == "b" else 8 - 1 - number])
        for ion in ("b", "y")
        for number in range(1, 8)
    }


def test_annotate_predictions_marks_sites_with_positive_annotated_peaks(alphabet, encode_tokens, peptidek_fragment_mz):
    # Spectrum 7 holds b1, b2, y2, y1 of PEPTIDEK (sites 0, 1, 5, 6), y3 with zero intensity (site 4 stays
    # unobserved), a zero-intensity repeat of b1 after the positive peak (site 0 stays observed) and one
    # unannotated peak. Spectrum 8 has no peaks.
    mz = [
        peptidek_fragment_mz[("b", 1)],
        peptidek_fragment_mz[("b", 1)],
        peptidek_fragment_mz[("b", 2)],
        peptidek_fragment_mz[("y", 3)],
        peptidek_fragment_mz[("y", 2)],
        peptidek_fragment_mz[("y", 1)],
        1234.5678,
    ]
    intensity = [100.0, 0.0, 50.0, 0.0, 80.0, 60.0, 10.0]
    speclib = SpecLibFlat()
    speclib._precursor_df = pd.DataFrame(
        {
            "source_file": ["run.hdf", "run.hdf"],
            "spec_idx": [7, 8],
            "flat_frag_start_idx": [0, len(mz)],
            "flat_frag_stop_idx": [len(mz), len(mz)],
            "precursor_mz": [466.7, 466.7],
            "charge": [2, 2],
        }
    )
    speclib._fragment_df = pd.DataFrame({"mz": mz, "intensity": intensity})
    predictions = pd.DataFrame(
        {
            "source_file": ["run.hdf"] * 3,
            "spec_idx": [7, 7, 8],
            "beam_rank": [0, 1, 0],
            "peptide_prediction": [
                [alphabet.cls_idx, *encode_tokens("PEPTIDEK"), alphabet.eos_idx],
                [alphabet.cls_idx, *encode_tokens("GGGGGGGG"), alphabet.eos_idx],
                [alphabet.cls_idx, *encode_tokens("PEPTIDEK"), alphabet.eos_idx],
            ],
            "score": [0.9, 0.8, 0.7],
            "prec_charge": [2, 2, 2],
            "prec_mz": [466.7, 466.7, 466.7],
        }
    )
    results = Results(metrics=None, predictions=predictions, name="bags")

    annotations = annotate_predictions(results=results, alphabet=alphabet, speclib_flat=speclib)

    assert annotations[["spec_idx", "beam_rank"]].to_numpy().tolist() == [[7, 0], [7, 1], [8, 0]]
    assert annotations[PREDICTION_COLUMN_BAGS].tolist() == ["PE[DIPT]EK", "[GGGGGGGG]", "[DEEIKPPT]"]
    # PEPTIDEK on spectrum 7: 290 of 300 intensity units are annotated, 4 of 7 sites observed, four dense
    # cells hold intensity (the zero-intensity b1 repeat does not displace the positive peak), the Gini
    # coefficient of the 7 x n_types cells with values {50, 60, 80, 100} and zeros elsewhere, and exact
    # m/z matches give zero ppm error. The other candidates annotate nothing.
    n_cells = 7 * len(CHARGED_FRAG_TYPES)
    peptidek_gini = 1 - (700 / 290 + 1) / n_cells
    expected = pd.DataFrame(
        {
            "pif": [290 / 300, 0.0, 0.0],
            "sequence_coverage": [4 / 7, 0.0, 0.0],
            "sequence_gini": [peptidek_gini, 1.0, 1.0],
            "normalized_count": [4 / 7, 0.0, 0.0],
            "mass_accuracy": [0.0, np.inf, np.inf],
        }
    )
    pd.testing.assert_frame_equal(annotations[list(PRECURSOR_METRICS)], expected)
