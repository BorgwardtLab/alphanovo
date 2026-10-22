from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
from alphabase.peptide.fragment import create_fragment_mz_dataframe
from alphabase.spectral_library.annotate import annotate_spectrum
from alphabase.spectral_library.flat import SpecLibFlat
from alphabase.spectral_library.metrics import apply_precursor_metrics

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
    annotations, library = annotate_predictions(
        results=results,
        alphabet=alphabet,
        speclib_flat=dataset.speclib_flat,
        build_speclib=True,
    )
    results.predictions = attach_annotations(results.predictions, annotations)

    output_path = tmp_path / "test_export.hdf"
    export_predictions_as_speclib(
        results=results,
        library=library,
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

    together, _ = annotate_predictions(
        results=Results(metrics=None, predictions=pd.DataFrame(candidates)),
        alphabet=alphabet,
        speclib_flat=pooled.speclib_flat,
    )

    for candidate, name in zip(candidates, ("Apis_mellifera.hdf", "Mus_musculus.hdf"), strict=True):
        alone, _ = annotate_predictions(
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


@pytest.fixture
def annotation_inputs(alphabet, encode_tokens, peptidek_fragment_mz):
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

    return results, speclib


def test_annotate_predictions_marks_sites_with_positive_annotated_peaks(alphabet, annotation_inputs):
    results, speclib = annotation_inputs
    annotations, library = annotate_predictions(results=results, alphabet=alphabet, speclib_flat=speclib)
    assert library is None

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


@pytest.mark.parametrize("build_speclib", [False, True])
def test_annotation_matches_once_and_exports_shared_metrics(
    tmp_path, alphabet, encode_tokens, annotation_inputs, build_speclib
):
    results, source = annotation_inputs
    results.predictions.loc[[1], "peptide_prediction"] = pd.Series([encode_tokens("PEP")], index=[1])
    results.predictions.loc[1, "score"] = 0.99
    source.precursor_df["nce"] = 27.0
    source_before = source.precursor_df.copy(deep=True)
    peaks_before = source.fragment_df.copy(deep=True)
    with patch("alphanovo.utils.prediction_speclib_writer.annotate_spectrum", wraps=annotate_spectrum) as matcher:
        annotations, library = annotate_predictions(
            results=results,
            alphabet=alphabet,
            speclib_flat=source,
            build_speclib=build_speclib,
        )
        assert matcher.call_count == len(results.predictions)
        assert all("mass_error_ppm" not in call.kwargs for call in matcher.call_args_list)
        if build_speclib:
            results.predictions = attach_annotations(results.predictions, annotations)
            output = tmp_path / "predictions.hdf"
            export_predictions_as_speclib(results=results, library=library, output_path=output)
            assert matcher.call_count == len(results.predictions)
            exported = SpecLibFlat()
            exported.load_hdf(str(output), load_mod_seq=True)
            assert len(exported.fragment_df) == 2 * len(source.fragment_df)
            expected = annotations.set_index(["source_file", "spec_idx", "beam_rank"]).sort_index()
            actual = exported.precursor_df.set_index(["source_file", "spec_idx", "beam_rank"]).sort_index()
            pd.testing.assert_frame_equal(actual[list(annotations.columns[3:])], expected, check_dtype=False)
            assert exported.precursor_df["beam_rank"].tolist() == [1, 0, 0]
            assert exported.precursor_df["nAA"].tolist() == [3, 8, 8]
            assert exported.precursor_df["nce"].eq(27.0).all()
            assert not {"activation", "rt_max", "precursor_mz_observed"}.intersection(exported.precursor_df.columns)
            apply_precursor_metrics(exported)
            recalculated = exported.precursor_df.set_index(["source_file", "spec_idx", "beam_rank"]).sort_index()
            pd.testing.assert_frame_equal(
                recalculated[list(PRECURSOR_METRICS)], expected[list(PRECURSOR_METRICS)], check_dtype=False
            )
        else:
            assert library is None
    pd.testing.assert_frame_equal(source.precursor_df, source_before)
    pd.testing.assert_frame_equal(source.fragment_df, peaks_before)


@pytest.mark.parametrize("sequence", ["PEPTIDEK", "P"])
def test_export_with_all_spectra_empty(tmp_path, alphabet, encode_tokens, annotation_inputs, sequence):
    results, source = annotation_inputs
    results.predictions["peptide_prediction"] = [encode_tokens(sequence) for _ in range(len(results.predictions))]
    source._fragment_df = source.fragment_df.iloc[:0]
    source.precursor_df[["flat_frag_start_idx", "flat_frag_stop_idx"]] = 0
    annotations, library = annotate_predictions(
        results=results, alphabet=alphabet, speclib_flat=source, build_speclib=True
    )
    assert annotations["sequence_coverage"].eq(0).all()
    assert annotations["sequence_gini"].eq(1).all()
    assert annotations["normalized_count"].eq(0).all()
    assert np.isinf(annotations["mass_accuracy"]).all()
    results.predictions = attach_annotations(results.predictions, annotations)
    output = tmp_path / "empty_peaks.hdf"
    export_predictions_as_speclib(results=results, library=library, output_path=output)
    exported = SpecLibFlat()
    exported.load_hdf(str(output), load_mod_seq=True)
    assert len(exported.precursor_df) == len(results.predictions)
    assert exported.fragment_df.empty
    assert exported.fragment_intensity_df.shape == (
        (len(sequence) - 1) * len(results.predictions),
        len(CHARGED_FRAG_TYPES),
    )


@pytest.mark.parametrize("invalid_source", ["duplicate", "missing", "missing_charge"])
def test_annotation_source_contract(alphabet, annotation_inputs, invalid_source):
    results, source = annotation_inputs
    if invalid_source == "duplicate":
        source._precursor_df = pd.concat([source.precursor_df, source.precursor_df.iloc[:1]], ignore_index=True)
        error, match = pd.errors.MergeError, "not a many-to-one merge"
    elif invalid_source == "missing":
        results.predictions.loc[0, "spec_idx"] = 999
        error, match = ValueError, "No spectrum"
    else:
        source._precursor_df = source.precursor_df.drop(columns="charge")
        error, match = KeyError, "charge"
    with pytest.raises(error, match=match):
        annotate_predictions(results=results, alphabet=alphabet, speclib_flat=source)


def test_annotation_retains_length_restriction(alphabet, encode_tokens, annotation_inputs):
    results, source = annotation_inputs
    results.predictions.index = [7, 3, 9]
    results.predictions["peptide_prediction"] = [[], encode_tokens("A" * 50), encode_tokens("A" * 51)]
    annotations, library = annotate_predictions(
        results=results, alphabet=alphabet, speclib_flat=source, build_speclib=True
    )
    assert annotations[["spec_idx", "beam_rank"]].to_numpy().tolist() == [[7, 1]]
    assert library.precursor_df["sequence"].tolist() == ["A" * 50]
    results.predictions = results.predictions.drop(index=3)
    annotations, library = annotate_predictions(
        results=results, alphabet=alphabet, speclib_flat=source, build_speclib=True
    )
    assert annotations.empty
    assert library is None


@pytest.mark.parametrize(
    ("corpus_name", "alphabase_name"), [("GlyGly@K", "GG@K"), ("Gluratylation@K", "Glutarylation@K")]
)
def test_annotation_normalizes_corpus_modifications(
    alphabet, encode_tokens, annotation_inputs, corpus_name, alphabase_name
):
    results, source = annotation_inputs
    results.predictions["peptide_prediction"] = [
        encode_tokens("PEPTIDEK", corpus_name, "8") for _ in range(len(results.predictions))
    ]
    _, library = annotate_predictions(results=results, alphabet=alphabet, speclib_flat=source, build_speclib=True)
    assert library.precursor_df["mods"].eq(alphabase_name).all()
    assert library.precursor_df["mod_sites"].eq("8").all()
