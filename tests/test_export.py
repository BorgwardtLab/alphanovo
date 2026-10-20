from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from alphabase.spectral_library.flat import SpecLibFlat

from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.utils.data import PREDICTION_COLUMN_BAGS, Results
from alphanovo.utils.prediction_speclib_writer import (
    _attach_sequence_with_bags,
    compute_sequence_with_bags,
    export_predictions_as_speclib,
)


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
    data_dir = Path(__file__).resolve().parent / "test_data"
    dataset_path = data_dir / "Apis_mellifera.hdf"
    dataset = InMemoryDataset(str(dataset_path))

    precursor = dataset.speclib_flat.precursor_df.iloc[0]
    spec_idx = int(precursor["spec_idx"])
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

    output_path = tmp_path / "test_export.hdf"
    export_predictions_as_speclib(
        results=results,
        alphabet=alphabet,
        dataset=dataset,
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
    assert prec_df["source_spec_idx"].eq(spec_idx).all()
    assert prec_df["score"].notna().all()
    assert prec_df["sequence_with_bags"].str.len().gt(0).all()
    assert "sequence_coverage" in prec_df.columns
    assert "sequence_gini" in prec_df.columns
    assert exported.fragment_df.shape[0] > 0
    assert output_path.exists()


def test_attach_sequence_with_bags_distinguishes_beams_for_same_spectrum():
    predictions = pd.DataFrame(
        {
            "spec_idx": [30771, 30771],
            "beam_rank": [0, 3],
            "peptide_prediction_detokenized_unmodified": ["AAAAPLPGP", "AAAAAPPVP"],
        }
    )
    enriched = pd.DataFrame(
        {
            "spec_idx": [30771, 30771],
            "beam_rank": [3, 0],
            "sequence_with_bags": ["[AA]AAA[PPV]P", "[AAA]A[GLPPP]"],
        }
    )

    attached = _attach_sequence_with_bags(predictions, enriched)

    assert attached["sequence_with_bags"].tolist() == [
        "[AAA]A[GLPPP]",
        "[AA]AAA[PPV]P",
    ]


def test_compute_sequence_with_bags_matches_exported_library(tmp_path, alphabet, encode_tokens):
    dataset = InMemoryDataset(str(Path(__file__).resolve().parent / "test_data" / "Apis_mellifera.hdf"))
    fragments = dataset.speclib_flat.fragment_df
    repeated = np.arange(1, len(fragments), 3)
    fragments.loc[repeated, "mz"] = fragments["mz"].to_numpy()[repeated - 1]
    fragments.loc[repeated, "intensity"] = 0.0
    predictions_df = pd.DataFrame(
        [
            {
                "spec_idx": precursor["spec_idx"],
                "beam_rank": beam_rank,
                "peptide_prediction": [alphabet.cls_idx, *encode_tokens(*candidate), alphabet.eos_idx],
                "score": 0.9,
                "prec_charge": precursor["charge"],
                "prec_mz": precursor["precursor_mz"],
            }
            for precursor in dataset.speclib_flat.precursor_df.to_dict("records")
            for beam_rank, candidate in enumerate(
                [
                    (precursor["sequence"], precursor["mods"], precursor["mod_sites"]),
                    (precursor["sequence"][::-1], "", ""),
                ]
            )
        ]
    )
    results = Results(metrics=None, predictions=predictions_df, name="test_bags")

    _, enriched = export_predictions_as_speclib(
        results=results, alphabet=alphabet, dataset=dataset, output_path=tmp_path / "test_bags.hdf"
    )
    sequence_with_bags = compute_sequence_with_bags(results=results, alphabet=alphabet, dataset=dataset)

    assert enriched is not None
    expected = enriched.precursor_df.set_index(["spec_idx", "beam_rank"])[PREDICTION_COLUMN_BAGS].sort_index()
    computed = sequence_with_bags.set_index(["spec_idx", "beam_rank"])[PREDICTION_COLUMN_BAGS].sort_index()
    assert len(computed) == len(predictions_df)
    assert computed.str.contains("[", regex=False).any()
    assert computed.equals(expected)
