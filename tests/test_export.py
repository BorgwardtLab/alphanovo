from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
import torch
from alphabase.peptide.fragment import create_fragment_mz_dataframe, flatten_fragments
from alphabase.spectral_library.annotate import annotate_fragments_flat
from alphabase.spectral_library.flat import SpecLibFlat
from alphabase.spectral_library.metrics import apply_precursor_metrics
from omegaconf import OmegaConf

from alphanovo.constants import CHARGED_FRAG_TYPES, FRAGMENT_MASS_TOL_PPM
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.utils.anchor_bag import compute_anchor_bag
from alphanovo.utils.data import PREDICTION_COLUMN_BAGS
from alphanovo.utils.fragment_annotation import annotate_fragments
from alphanovo.utils.prediction_speclib_writer import (
    ANNOTATION_COLUMNS,
    CANDIDATE_IDENTITY,
    PRECURSOR_METRICS,
    SPECTRUM_IDENTITY,
    SpecLibWriter,
    annotate_predictions,
    attach_annotations,
    decode_prediction_table,
)
from scripts import inference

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
        ("PEPTIDE", "Acetyl@Any_N-term;Amidated@Any_C-term", "0;-1"),
        ("QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", "1"),
        ("TEST", "", ""),
        ("ACMSDK", "Oxidation@M;Phospho@S", "3;4"),
        ("PEPTMIDEK", "Oxidation@M;Acetyl@K", "5;9"),
        ("PEPTMIDE", "Acetyl@Any_N-term;Oxidation@M", "0;5"),
        ("PEPTMIDE", "Oxidation@M;Amidated@Any_C-term", "5;-1"),
        ("PEPTMIDE", "Acetyl@Any_N-term;Oxidation@M;Amidated@Any_C-term", "0;5;-1"),
        ("ACMSDMKM", "Oxidation@M;Oxidation@M;Oxidation@M", "3;6;8"),
    ],
)
def test_tokens_to_mod_annotations_preserve_chemistry_and_positions(alphabet, encode_tokens, sequence, mods, mod_sites):
    tokens = torch.tensor([alphabet.cls_idx, *encode_tokens(sequence, mods, mod_sites), alphabet.eos_idx])

    assert alphabet.tokens_to_mod_annotations(tokens) == (sequence, mods, mod_sites)


def _annotate(predictions, alphabet, speclib_flat, *, build_speclib=False, workers=1):
    return annotate_predictions(
        predictions=predictions,
        decoded=decode_prediction_table(predictions, alphabet),
        speclib_flat=speclib_flat,
        workers=workers,
        build_speclib=build_speclib,
    )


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
            "uncalibrated_score": [0.95, 0.85],
            "aa_scores": [scores, alternate_scores],
            "prec_charge": [int(precursor["charge"])] * 2,
            "prec_mz": [float(precursor["precursor_mz_observed"])] * 2,
            "predicted_mz": [float(precursor["precursor_mz_observed"])] * 2,
        }
    )
    annotations, library = _annotate(predictions_df, alphabet, dataset.speclib_flat, build_speclib=True)
    predictions_df = attach_annotations(predictions_df, annotations)

    output_path = tmp_path / "test_export.hdf"
    SpecLibWriter(output_path).write(library)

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
    assert prec_df["uncalibrated_score"].notna().all()
    expected = predictions_df.set_index("beam_rank")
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


@pytest.fixture
def inference_output(tmp_path, alphabet, annotation_inputs, monkeypatch):
    predictions, library = annotation_inputs
    library._protein_df = pd.DataFrame()
    library.precursor_df["sequence"] = "PEPTIDEK"
    library.precursor_df["mods"] = ""
    library.precursor_df["mod_sites"] = ""
    library.precursor_df["nAA"] = 8
    library.precursor_df["rt"] = 1.0
    library.precursor_df["rt_norm"] = 0.5
    source = tmp_path / "run.hdf"
    library.save_hdf(str(source))
    dataset = InMemoryDataset(str(source))
    controller = Mock(
        model=SimpleNamespace(alphabet=alphabet),
        datamodule=SimpleNamespace(test_dataset=dataset),
    )
    controller.predict_prepared.return_value = (["batch"], None)
    controller.prediction_blocks.side_effect = lambda _batches: iter([predictions.copy(deep=True)])
    monkeypatch.setattr(inference, "ModelController", lambda config: controller)
    return OmegaConf.create(
        {
            "inference": {
                "model": {"checkpoint": "checkpoint.ckpt"},
                "peak_path": str(source),
                "output_path": str(tmp_path / "predictions"),
                "annotate_predictions": True,
                "save_speclib": False,
                "compute_metrics": False,
                "annotation_workers": 1,
            }
        }
    )


@pytest.mark.parametrize("save_speclib", [False, True])
def test_inference_annotation_preserves_candidate_csv(inference_output, save_speclib, monkeypatch):
    config = inference_output
    output = Path(config.inference.output_path)
    config.inference.save_speclib = save_speclib
    inference.main.__wrapped__(config)
    annotated = pd.read_csv(output / "run_predictions.csv")
    assert set(ANNOTATION_COLUMNS).issubset(annotated.columns)
    assert (output / "run.hdf").exists() == save_speclib

    config.inference.output_path = str(output / "without_annotation")
    config.inference.annotate_predictions = False
    config.inference.save_speclib = False
    annotate = Mock(side_effect=AssertionError("Annotation must not run"))
    monkeypatch.setattr(inference, "annotate_predictions", annotate)
    inference.main.__wrapped__(config)
    candidates = pd.read_csv(output / "without_annotation/run_predictions.csv")
    pd.testing.assert_frame_equal(annotated.drop(columns=list(ANNOTATION_COLUMNS)), candidates, check_exact=True)
    assert not set(ANNOTATION_COLUMNS).intersection(candidates.columns)
    assert not (output / "without_annotation/run.hdf").exists()
    annotate.assert_not_called()


def test_inference_rejects_speclib_without_annotation(inference_output):
    inference_output.inference.annotate_predictions = False
    inference_output.inference.save_speclib = True
    with pytest.raises(ValueError, match="requires inference.annotate_predictions=true"):
        inference.main.__wrapped__(inference_output)
    assert not Path(inference_output.inference.output_path).exists()


def _top_candidate(dataset: InMemoryDataset, source_file: str, spec_idx: int, tokens: list[int]) -> dict:
    precursor = dataset.speclib_flat.precursor_df
    row = precursor[(precursor["source_file"] == source_file) & (precursor["spec_idx"] == spec_idx)].iloc[0]
    return {
        "source_file": source_file,
        "spec_idx": spec_idx,
        "beam_rank": 0,
        "peptide_prediction": tokens,
        "uncalibrated_score": 0.9,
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

    together, _ = _annotate(pd.DataFrame(candidates), alphabet, pooled.speclib_flat)

    for candidate, name in zip(candidates, ("Apis_mellifera.hdf", "Mus_musculus.hdf"), strict=True):
        alone, _ = _annotate(pd.DataFrame([candidate]), alphabet, InMemoryDataset(str(TEST_DATA / name)).speclib_flat)
        pd.testing.assert_frame_equal(together[together["source_file"] == name].reset_index(drop=True), alone)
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
            "uncalibrated_score": [0.9, 0.8, 0.7],
            "prec_charge": [2, 2, 2],
            "prec_mz": [466.7, 466.7, 466.7],
        }
    )
    return predictions, speclib


def test_annotate_predictions_marks_sites_with_positive_annotated_peaks(alphabet, annotation_inputs):
    predictions, speclib = annotation_inputs
    annotations, library = _annotate(predictions, alphabet, speclib)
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
    predictions, source = annotation_inputs
    predictions.loc[[1], "peptide_prediction"] = pd.Series([encode_tokens("PEP")], index=[1])
    source.precursor_df["nce"] = 27.0
    source_before = source.precursor_df.copy(deep=True)
    peaks_before = source.fragment_df.copy(deep=True)
    with patch("alphanovo.utils.prediction_speclib_writer.annotate_fragments", wraps=annotate_fragments) as matcher:
        annotations, library = _annotate(predictions, alphabet, source, build_speclib=build_speclib)
        matcher.assert_called_once()
        if build_speclib:
            predictions = attach_annotations(predictions, annotations)
            output = tmp_path / "predictions.hdf"
            SpecLibWriter(output).write(library)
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


def _candidate_tables(library):
    """Order a library's tables by candidate, independent of the row layout the library chose."""
    precursors = library.precursor_df.sort_values("precursor_idx", ignore_index=True)
    dense = np.concatenate(
        [np.arange(*bounds) for bounds in precursors[["frag_start_idx", "frag_stop_idx"]].to_numpy()]
    )
    peaks = np.concatenate(
        [np.arange(*bounds) for bounds in precursors[["flat_frag_start_idx", "flat_frag_stop_idx"]].to_numpy()]
    )
    layout = ["frag_start_idx", "frag_stop_idx", "flat_frag_start_idx", "flat_frag_stop_idx"]
    return [
        precursors.drop(columns=layout),
        library.fragment_mz_df.iloc[dense].reset_index(drop=True),
        library.fragment_intensity_df.iloc[dense].reset_index(drop=True),
        library.fragment_df.iloc[peaks].reset_index(drop=True),
    ]


def test_annotation_in_blocks_matches_one_call(tmp_path, alphabet, annotation_inputs):
    """Each block annotates and exports as the same rows of one call.

    The first block holds only matched candidates, the second an unmatched candidate and
    an empty spectrum, which make AlphaBase change the mass accuracy and PIF dtypes.
    """
    predictions, source = annotation_inputs
    source.fragment_df["intensity"] = source.fragment_df["intensity"].astype(np.float32)
    whole, library = _annotate(predictions, alphabet, source, build_speclib=True)
    SpecLibWriter(tmp_path / "whole.hdf").write(library)

    writer = SpecLibWriter(tmp_path / "blocks.hdf")
    blocks = []
    for rows in (slice(1), slice(1, None)):
        annotations, block = _annotate(predictions[rows], alphabet, source, build_speclib=True)
        writer.write(block)
        blocks.append(annotations)

    pd.testing.assert_frame_equal(blocks[0], whole[:1], check_exact=True)
    pd.testing.assert_frame_equal(blocks[1], whole[1:].reset_index(drop=True), check_exact=True)
    exported = []
    for name in ("blocks.hdf", "whole.hdf"):
        exported.append(SpecLibFlat())
        exported[-1].load_hdf(str(tmp_path / name), load_mod_seq=True)
    for actual, expected in zip(*(_candidate_tables(lib) for lib in exported), strict=True):
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)


@pytest.mark.parametrize("sequence", ["PEPTIDEK", "P"])
def test_export_with_all_spectra_empty(tmp_path, alphabet, encode_tokens, annotation_inputs, sequence):
    predictions, source = annotation_inputs
    predictions["peptide_prediction"] = [encode_tokens(sequence) for _ in range(len(predictions))]
    source._fragment_df = source.fragment_df.iloc[:0]
    source.precursor_df[["flat_frag_start_idx", "flat_frag_stop_idx"]] = 0
    annotations, library = _annotate(predictions, alphabet, source, build_speclib=True)
    fast_annotations, _ = _annotate(predictions, alphabet, source)
    pd.testing.assert_frame_equal(fast_annotations, annotations, check_exact=True)
    if len(sequence) == 1:
        assert annotations[["sequence_coverage", "normalized_count"]].isna().all().all()
    else:
        assert annotations[["sequence_coverage", "normalized_count"]].eq(0).all().all()
    assert annotations["sequence_gini"].eq(1).all()
    assert np.isinf(annotations["mass_accuracy"]).all()
    predictions = attach_annotations(predictions, annotations)
    output = tmp_path / "empty_peaks.hdf"
    SpecLibWriter(output).write(library)
    exported = SpecLibFlat()
    exported.load_hdf(str(output), load_mod_seq=True)
    assert len(exported.precursor_df) == len(predictions)
    assert exported.fragment_df.empty
    assert exported.fragment_intensity_df.shape == (
        (len(sequence) - 1) * len(predictions),
        len(CHARGED_FRAG_TYPES),
    )


@pytest.mark.parametrize("invalid_source", ["duplicate", "missing", "missing_charge"])
def test_annotation_source_contract(alphabet, annotation_inputs, invalid_source):
    predictions, source = annotation_inputs
    if invalid_source == "duplicate":
        source._precursor_df = pd.concat([source.precursor_df, source.precursor_df.iloc[:1]], ignore_index=True)
        error, match = pd.errors.MergeError, "not a many-to-one merge"
    elif invalid_source == "missing":
        predictions.loc[0, "spec_idx"] = 999
        error, match = ValueError, "No spectrum"
    else:
        source._precursor_df = source.precursor_df.drop(columns="charge")
        error, match = KeyError, "charge"
    with pytest.raises(error, match=match):
        _annotate(predictions, alphabet, source)


def test_annotation_retains_length_restriction(alphabet, encode_tokens, annotation_inputs):
    predictions, source = annotation_inputs
    predictions.index = [7, 3, 9]
    predictions["peptide_prediction"] = [[], encode_tokens("A" * 50), encode_tokens("A" * 51)]
    annotations, library = _annotate(predictions, alphabet, source, build_speclib=True)
    assert annotations[["spec_idx", "beam_rank"]].to_numpy().tolist() == [[7, 1]]
    assert library.precursor_df["sequence"].tolist() == ["A" * 50]
    predictions = predictions.drop(index=3)
    annotations, library = _annotate(predictions, alphabet, source, build_speclib=True)
    assert annotations.empty
    assert library is None


def test_annotation_requires_decoded_rows_in_prediction_order(alphabet, annotation_inputs):
    predictions, source = annotation_inputs
    predictions.index = [7, 7, 3]
    decoded = decode_prediction_table(predictions, alphabet)
    with pytest.raises(ValueError, match="same index and row order"):
        annotate_predictions(predictions=predictions, decoded=decoded.iloc[::-1], speclib_flat=source, workers=1)


def _reference_library(predictions, alphabet, source):
    decoded = [alphabet.tokens_to_mod_annotations(tokens) for tokens in predictions["peptide_prediction"]]
    chemistry = pd.DataFrame(decoded, columns=["sequence", "mods", "mod_sites"])
    precursors = predictions[CANDIDATE_IDENTITY].join(chemistry).merge(source.precursor_df, on=SPECTRUM_IDENTITY)
    reference = SpecLibFlat(charged_frag_types=CHARGED_FRAG_TYPES)
    reference.precursor_df = precursors.rename(
        columns={"flat_frag_start_idx": "peak_start_idx", "flat_frag_stop_idx": "peak_stop_idx"}
    ).assign(precursor_idx=np.arange(len(precursors)))
    reference.calc_fragment_mz_df()
    reference._precursor_df, reference._fragment_df = flatten_fragments(
        reference.precursor_df, reference.fragment_mz_df, pd.DataFrame()
    )
    reference = annotate_fragments_flat(reference, source.fragment_df, mass_error_ppm=FRAGMENT_MASS_TOL_PPM)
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


# InMemoryDataset holds float32 intensities.
@pytest.mark.parametrize("intensity_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("workers", [1, 2])
def test_annotation_matches_alphabase(alphabet, encode_tokens, annotation_inputs, intensity_dtype, workers):
    predictions, source = annotation_inputs
    variant = source.precursor_df.iloc[[0]].assign(source_file="other.hdf", charge=1)
    source._precursor_df = pd.concat([source.precursor_df, variant], ignore_index=True)
    modified = encode_tokens("MPEPTIDEK", "Oxidation@M", "1")
    alternate = predictions.iloc[[0]].assign(source_file="other.hdf")
    duplicate = predictions.iloc[[0]].assign(beam_rank=2)
    short = duplicate.assign(beam_rank=3)
    extra = pd.concat([alternate, alternate.assign(beam_rank=1), duplicate, short], ignore_index=True)
    peptide = predictions.peptide_prediction.iloc[0]
    extra["peptide_prediction"] = [modified, peptide, peptide, encode_tokens("P")]
    predictions = pd.concat([predictions, extra], ignore_index=True)
    # A matched zero-intensity peak still contributes to the median mass error.
    # Reversing source order distinguishes the last matching peak from the closest one.
    peaks = source.fragment_df.iloc[::-1].reset_index(drop=True)
    boundary = peaks["mz"].iloc[-1] * (1 + FRAGMENT_MASS_TOL_PPM * 1e-6)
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

    expected = _reference_library(predictions, alphabet, source)
    columns = [PREDICTION_COLUMN_BAGS, *PRECURSOR_METRICS]
    annotations = expected.precursor_df.set_index(CANDIDATE_IDENTITY)[columns].sort_index()
    annotations["pif"] = annotations["pif"].astype(intensity_dtype)
    for build_speclib in (False, True):
        actual, library = _annotate(predictions, alphabet, source, build_speclib=build_speclib, workers=workers)
        pd.testing.assert_frame_equal(actual.set_index(CANDIDATE_IDENTITY).sort_index(), annotations, check_exact=True)
        if library is not None:
            pd.testing.assert_frame_equal(library.fragment_df, expected.fragment_df, check_exact=True)
            pd.testing.assert_frame_equal(library.fragment_mz_df, expected.fragment_mz_df, check_exact=True)
            pd.testing.assert_frame_equal(
                library.fragment_intensity_df, expected.fragment_intensity_df, check_exact=True
            )
