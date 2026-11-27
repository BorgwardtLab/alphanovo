from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
from alphabase.peptide.fragment import create_fragment_mz_dataframe, flatten_fragments
from alphabase.spectral_library.annotate import annotate_fragments_flat
from alphabase.spectral_library.flat import SpecLibFlat
from alphabase.spectral_library.metrics import apply_precursor_metrics

from alphanovo.constants import CHARGED_FRAG_TYPES
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.utils.anchor_bag import compute_anchor_bag
from alphanovo.utils.data import PREDICTION_COLUMN_BAGS, Results
from alphanovo.utils.fragment_annotation import annotate_fragments
from alphanovo.utils.prediction_speclib_writer import (
    CANDIDATE_IDENTITY,
    PRECURSOR_METRICS,
    SPECTRUM_IDENTITY,
    annotate_predictions,
    attach_annotations,
    decode_prediction_table,
    export_predictions_as_speclib,
)

TEST_DATA = Path(__file__).resolve().parent / "test_data"


@pytest.fixture
def encode_tokens(alphabet):
    """Fixture that provides a token encoder bound to the alphabet fixture."""

    def _encode(sequence: str, mods: str = "", mod_sites: str = "") -> list[int]:
        return alphabet.encode(sequence, mods, mod_sites)

    return _encode


@pytest.mark.parametrize(
    ("sequence", "mods", "mod_sites"),
    [
        ("ACDM", "Oxidation@M", "4"),
        ("PEPTIDE", "Acetyl@Protein_N-term;Amidated@Any_C-term", "0;-1"),
        ("QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", "1"),
        ("TEST", "", ""),
        ("ACMSDK", "Oxidation@M;Phospho@S", "3;4"),
        ("PEPTMIDEK", "Oxidation@M;Acetyl@K", "5;9"),
        ("PEPTMIDE", "Acetyl@Protein_N-term;Oxidation@M", "0;5"),
        ("PEPTMIDE", "Oxidation@M;Amidated@Any_C-term", "5;-1"),
        ("PEPTMIDE", "Acetyl@Protein_N-term;Oxidation@M;Amidated@Any_C-term", "0;5;-1"),
        ("ACMSDMKM", "Oxidation@M;Oxidation@M;Oxidation@M", "3;6;8"),
    ],
)
def test_tokens_to_mod_annotations_preserve_chemistry_and_positions(alphabet, encode_tokens, sequence, mods, mod_sites):
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])

    assert alphabet.tokens_to_mod_annotations(tokens) == (sequence, mods, mod_sites)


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
            "prec_mz": [float(precursor["precursor_mz_observed"])] * 2,
            "predicted_mz": [float(precursor["precursor_mz_observed"])] * 2,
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
        "prec_mz": float(row["precursor_mz_observed"]),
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
    # Two positive peaks match b1; AlphaBase retains the last one's intensity.
    # Spectrum 8 has no peaks.
    mz = [
        peptidek_fragment_mz[("b", 1)],
        peptidek_fragment_mz[("b", 1)] * (1 + 5e-6),
        peptidek_fragment_mz[("b", 2)],
        peptidek_fragment_mz[("y", 2)],
        peptidek_fragment_mz[("y", 1)],
        1234.5678,
    ]
    intensity = [100.0, 20.0, 50.0, 80.0, 60.0, 10.0]
    speclib = SpecLibFlat()
    speclib._precursor_df = pd.DataFrame(
        {
            "source_file": ["run.hdf", "run.hdf"],
            "spec_idx": [7, 8],
            "flat_frag_start_idx": [0, len(mz)],
            "flat_frag_stop_idx": [len(mz), len(mz)],
            "precursor_mz_observed": [466.7, 466.7],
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
    n_cells = 7 * len(CHARGED_FRAG_TYPES)
    peptidek_gini = 1 - 650 / (210 * n_cells)
    expected = pd.DataFrame(
        {
            "pif": [310 / 320, 0.0, 0.0],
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
    source.precursor_df["nce"] = 27.0
    source_before = source.precursor_df.copy(deep=True)
    peaks_before = source.fragment_df.copy(deep=True)
    with patch("alphanovo.utils.prediction_speclib_writer.annotate_fragments", wraps=annotate_fragments) as matcher:
        annotations, library = annotate_predictions(
            results=results,
            alphabet=alphabet,
            speclib_flat=source,
            build_speclib=build_speclib,
        )
        matcher.assert_called_once()
        if build_speclib:
            results.predictions = attach_annotations(results.predictions, annotations)
            output = tmp_path / "predictions.hdf"
            export_predictions_as_speclib(results=results, library=library, output_path=output)
            matcher.assert_called_once()
            exported = SpecLibFlat()
            exported.load_hdf(str(output), load_mod_seq=True)
            assert len(exported.fragment_df) == 2 * len(source.fragment_df)
            expected = annotations.set_index(["source_file", "spec_idx", "beam_rank"]).sort_index()
            actual = exported.precursor_df.set_index(["source_file", "spec_idx", "beam_rank"]).sort_index()
            pd.testing.assert_frame_equal(actual[list(annotations.columns[3:])], expected, check_dtype=False)
            assert exported.precursor_df["beam_rank"].tolist() == [0, 1, 0]
            assert exported.precursor_df["nAA"].tolist() == [8, 3, 8]
            assert exported.precursor_df["nce"].eq(27.0).all()
            peptidek = exported.precursor_df.query("spec_idx == 7 and beam_rank == 0").iloc[0]
            assert exported.fragment_intensity_df.loc[peptidek.frag_start_idx, "b_z1"] == 20.0
            assert not {"activation", "rt_max", "precursor_mz"}.intersection(exported.precursor_df.columns)
            assert exported.precursor_df["precursor_mz_observed"].eq(466.7).all()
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
    fast_annotations, _ = annotate_predictions(results=results, alphabet=alphabet, speclib_flat=source)
    pd.testing.assert_frame_equal(fast_annotations, annotations, check_exact=True)
    if len(sequence) == 1:
        assert annotations[["sequence_coverage", "normalized_count"]].isna().all().all()
    else:
        assert annotations[["sequence_coverage", "normalized_count"]].eq(0).all().all()
    assert annotations["sequence_gini"].eq(1).all()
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


def test_annotation_reuses_decoded_rows_in_prediction_order(alphabet, annotation_inputs):
    results, source = annotation_inputs
    results.predictions.index = [7, 7, 3]
    decoded = decode_prediction_table(results.predictions, alphabet)
    expected, _ = annotate_predictions(results=results, alphabet=alphabet, speclib_flat=source)
    with patch.object(alphabet, "decode_peptidoform", side_effect=AssertionError("Decoded a peptide twice")):
        actual, _ = annotate_predictions(results=results, alphabet=alphabet, speclib_flat=source, decoded=decoded)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    with pytest.raises(ValueError, match="same index and row order"):
        annotate_predictions(results=results, alphabet=alphabet, speclib_flat=source, decoded=decoded.iloc[::-1])


def _reference_library(results, alphabet, source):
    decoded = [alphabet.tokens_to_mod_annotations(tokens) for tokens in results.predictions["peptide_prediction"]]
    chemistry = pd.DataFrame(decoded, columns=["sequence", "mods", "mod_sites"])
    precursors = (
        results.predictions[CANDIDATE_IDENTITY].join(chemistry).merge(source.precursor_df, on=SPECTRUM_IDENTITY)
    )
    reference = SpecLibFlat(charged_frag_types=CHARGED_FRAG_TYPES)
    reference.precursor_df = precursors.rename(
        columns={"flat_frag_start_idx": "peak_start_idx", "flat_frag_stop_idx": "peak_stop_idx"}
    ).assign(precursor_idx=np.arange(len(precursors)))
    reference.calc_fragment_mz_df()
    reference._precursor_df, reference._fragment_df = flatten_fragments(
        reference.precursor_df, reference.fragment_mz_df, pd.DataFrame()
    )
    reference = annotate_fragments_flat(reference, source.fragment_df)
    reference.charged_frag_types = CHARGED_FRAG_TYPES
    reference._fragment_df["precursor_idx"] = np.repeat(
        reference.precursor_df.precursor_idx.to_numpy(),
        reference.precursor_df.flat_frag_stop_idx - reference.precursor_df.flat_frag_start_idx,
    )
    reference.calc_dense_fragments()
    apply_precursor_metrics(reference)
    coverage = reference.fragment_intensity_df.sum(axis=1).to_numpy() > 0
    reference.precursor_df[PREDICTION_COLUMN_BAGS] = [
        compute_anchor_bag(row.sequence, coverage[row.frag_start_idx : row.frag_stop_idx]).to_string()
        for row in reference.precursor_df.itertuples()
    ]
    return reference


@pytest.mark.parametrize("intensity_dtype", [np.float16, np.float32, np.float64, np.int32, np.bool_])
def test_annotation_matches_alphabase(alphabet, encode_tokens, annotation_inputs, intensity_dtype):
    results, source = annotation_inputs
    variant = source.precursor_df.iloc[[0]].assign(source_file="other.hdf", charge=1)
    source._precursor_df = pd.concat([source.precursor_df, variant], ignore_index=True)
    modified = encode_tokens("MPEPTIDEK", "Oxidation@M", "1")
    alternate = results.predictions.iloc[[0]].assign(source_file="other.hdf")
    duplicate = results.predictions.iloc[[0]].assign(beam_rank=2)
    short = duplicate.assign(beam_rank=3)
    extra = pd.concat([alternate, alternate.assign(beam_rank=1), duplicate, short], ignore_index=True)
    peptide = results.predictions.peptide_prediction.iloc[0]
    extra["peptide_prediction"] = [modified, peptide, peptide, encode_tokens("P")]
    results.predictions = pd.concat([results.predictions, extra], ignore_index=True)
    # A matched zero-intensity peak still contributes to the median mass error.
    # Reversing source order distinguishes the last matching peak from the closest one.
    peaks = source.fragment_df.iloc[::-1].reset_index(drop=True)
    boundary = peaks["mz"].iloc[-1] * (1 + 20e-6)
    near_tolerance = pd.DataFrame({"mz": [np.nextafter(boundary, 0), np.nextafter(boundary, np.inf)]})
    precursor = pd.DataFrame({"sequence": ["PEPTIDEK"], "mods": [""], "mod_sites": [""], "charge": [2]})
    masses = create_fragment_mz_dataframe(precursor, CHARGED_FRAG_TYPES).to_numpy().ravel()
    mz, counts = np.unique(masses, return_counts=True)
    isobars = mz[counts > 1]
    assert len(isobars) > 0
    peaks = pd.concat([peaks] * 29 + [near_tolerance, pd.DataFrame({"mz": isobars})], ignore_index=True)
    peaks["intensity"] = np.geomspace(1e-4, 1e3, len(peaks)).astype(intensity_dtype)
    peaks.loc[len(peaks) - 4, "intensity"] = intensity_dtype(0)
    source.precursor_df.loc[source.precursor_df.spec_idx == 7, "flat_frag_stop_idx"] = len(peaks)
    source.precursor_df.loc[source.precursor_df.spec_idx == 8, ["flat_frag_start_idx", "flat_frag_stop_idx"]] = len(
        peaks
    )
    source._fragment_df = peaks

    expected = _reference_library(results, alphabet, source)
    columns = [PREDICTION_COLUMN_BAGS, *PRECURSOR_METRICS]
    annotations = expected.precursor_df.set_index(CANDIDATE_IDENTITY)[columns].sort_index()
    for build_speclib in (False, True):
        actual, library = annotate_predictions(
            results=results, alphabet=alphabet, speclib_flat=source, build_speclib=build_speclib
        )
        pd.testing.assert_frame_equal(actual.set_index(CANDIDATE_IDENTITY).sort_index(), annotations, check_exact=True)
        if library is not None:
            pd.testing.assert_frame_equal(library.fragment_df, expected.fragment_df, check_exact=True)
            pd.testing.assert_frame_equal(library.fragment_mz_df, expected.fragment_mz_df, check_exact=True)
            pd.testing.assert_frame_equal(
                library.fragment_intensity_df, expected.fragment_intensity_df, check_exact=True
            )
