"""Fail-loud and canonicalization guards for the external-model scoring helpers.

Covers review findings C2 (InstaNovo loader must raise on a missing prediction
column), L1 (``extract_species_name`` must canonicalize hyphen/underscore + case
so it mirrors ``normalize_species``), and H8 (``process_file_pair`` must fail
loudly instead of silently dropping a species when predictions cannot load).
Also covers the alignment key the loader reports for the file it read: a
shortfall from an export with no key raises, one from an index-addressed export
is right-padded, and one from a title-addressed export is scattered onto the
spectra its titles name.
"""

import math

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

import external_model_evals.external_model_helpers as external_helpers
from external_model_evals.eval_casanovo_predictions import _load_casanovo_predictions_helper
from external_model_evals.eval_instanovo_predictions import load_instanovo_predictions
from external_model_evals.eval_piprimenovo_predictions import (
    _load_piprimenovo_predictions_helper,
    process_piprimenovo_predictions,
)
from external_model_evals.external_model_helpers import (
    LoadedPredictions,
    SpectrumKeys,
    _load_ground_truth,
    _resolve_mgf_path,
    extract_aa_sequence_and_mod_details,
    extract_species_name,
    prepare_file_pair,
    process_file_pair,
)

_TINY_MGF = """BEGIN IONS
TITLE=scan:1
PEPMASS=500.25
CHARGE=2+
SEQ=PEPTIDE
110.0 10.0
220.0 20.0
END IONS
BEGIN IONS
TITLE=scan:2
PEPMASS=400.2
CHARGE=2+
SEQ=-147.053PEPTIDE
110.0 10.0
220.0 20.0
END IONS
"""

_TWO_PARSEABLE_MGF = """BEGIN IONS
TITLE=scan:1
PEPMASS=500.25
CHARGE=2+
SEQ=PEPTIDE
110.0 10.0
220.0 20.0
END IONS
BEGIN IONS
TITLE=scan:2
PEPMASS=400.2
CHARGE=2+
SEQ=PEPTIDER
110.0 10.0
220.0 20.0
END IONS
"""

_THREE_TITLED_MGF = """BEGIN IONS
TITLE=controllerType=0 controllerNumber=1 scan=11
PEPMASS=500.25
CHARGE=2+
SEQ=PEPTIDE
110.0 10.0
220.0 20.0
END IONS
BEGIN IONS
TITLE=controllerType=0 controllerNumber=1 scan=22
PEPMASS=400.2
CHARGE=2+
SEQ=PEPTIDER
110.0 10.0
220.0 20.0
END IONS
BEGIN IONS
TITLE=controllerType=0 controllerNumber=1 scan=33
PEPMASS=650.5
CHARGE=3+
SEQ=ILPAIR
110.0 10.0
220.0 20.0
END IONS
"""

_SPECTRUM_A = ("controllerType=0 controllerNumber=1 scan=11", 2, 500.25)
_SPECTRUM_B = ("controllerType=0 controllerNumber=1 scan=22", 2, 400.2)
_SPECTRUM_C = ("controllerType=0 controllerNumber=1 scan=33", 3, 650.5)

_REPEATED_TITLE_MGF = _THREE_TITLED_MGF.replace("scan=22", "scan=11").replace("scan=33", "scan=11")
_REPEAT_A = ("controllerType=0 controllerNumber=1 scan=11", 2, 500.25)
_REPEAT_B = ("controllerType=0 controllerNumber=1 scan=11", 2, 400.2)
_REPEAT_C = ("controllerType=0 controllerNumber=1 scan=11", 3, 650.5)


def _named_loader(sequences, spectra, confidence=None):
    """Build a flat row-order payload naming its source spectra, as ModaNovo's loader does."""
    return LoadedPredictions(
        sequences=list(sequences),
        mods=[""] * len(sequences),
        mod_sites=[""] * len(sequences),
        confidence=confidence,
        index_addressed=False,
        source_spectra=SpectrumKeys(
            titles=[title for title, _charge, _mz in spectra],
            charges=[charge for _title, charge, _mz in spectra],
            precursor_mz=[mz for _title, _charge, mz in spectra],
        ),
    )


def test_resolve_mgf_path_matches_hyphenated_mgf(tmp_path):
    """Canonical species key must still locate the real hyphen/capital MGF filename.

    extract_species_name canonicalizes to lowercase_underscore, but the on-disk MGF
    is e.g. ``Apis-mellifera.mgf``; resolution must canonicalize the MGF stems too
    rather than format the key into a literal filename (would 404 and hard-fail).
    """
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "Apis-mellifera.mgf").write_text("BEGIN IONS\nEND IONS\n")
    species = extract_species_name("Apis-mellifera.mztab")  # -> "apis_mellifera"
    assert _resolve_mgf_path(species, str(mgf_dir), "Apis-mellifera.mztab") == str(mgf_dir / "Apis-mellifera.mgf")


def test_resolve_mgf_path_raises_when_species_absent(tmp_path):
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "Apis-mellifera.mgf").write_text("BEGIN IONS\nEND IONS\n")
    with pytest.raises(FileNotFoundError, match="ghost_species"):
        _resolve_mgf_path("ghost_species", str(mgf_dir), "ghost.mztab")


def test_load_instanovo_predictions_raises_on_missing_column(tmp_path):
    """A mis-specified prediction column fails loudly instead of returning []."""
    csv = tmp_path / "preds.csv"
    csv.write_text("predictions\nPEPTIDE\n")
    assert load_instanovo_predictions(str(csv), "predictions") == ["PEPTIDE"]
    with pytest.raises(KeyError, match="nonexistent"):
        load_instanovo_predictions(str(csv), "nonexistent")


def test_extract_species_name_canonicalizes_hyphen_and_case():
    """Hyphenated/mixed-case stems collapse to the same key as normalize_species."""
    assert extract_species_name("Chromera-Velia_predictions.csv") == "chromera_velia"
    assert extract_species_name("/x/Chromera_Velia.mztab") == "chromera_velia"
    assert extract_species_name("Homo-sapiens_reverse_false.csv") == "homo_sapiens"


def test_extract_species_name_embedded_dot():
    """A species name with an embedded dot (H.-sapiens) must normalize the same with or
    without an extension — blind splitext would mangle the bare stem to 'h'."""
    assert extract_species_name("H.-sapiens.mgf") == "h._sapiens"
    assert extract_species_name("H.-sapiens.mztab") == "h._sapiens"
    assert extract_species_name("H.-sapiens") == "h._sapiens"
    assert extract_species_name("H.-sapiens.mgf") == extract_species_name("H.-sapiens")


def test_process_file_pair_raises_when_predictions_fail_to_load():
    """A loader returning None must raise, not silently drop the species."""
    with pytest.raises(ValueError, match="No predictions loaded"):
        process_file_pair("pred.csv", "missing.mgf", lambda _path: None)


def test_process_file_pair_raises_on_shortfall_from_flat_row_order_export(tmp_path):
    """A shortfall the loader reports as flat row order must fail loudly.

    Without index scatter a shortfall means an interior spectrum is missing and
    every later prediction is aligned to the wrong ground truth, so the whole
    tail would score against the wrong spectra. A Casanovo-format mzTab is only
    index-addressed when ``spectra_ref`` carries ``index=``; ModaNovo writes the
    bare peak filename, so its loader reports False and lands here.
    """
    mgf = tmp_path / "sp.mgf"
    mgf.write_text(_TINY_MGF)  # two spectra

    def flat_loader(_path):
        return LoadedPredictions(
            sequences=["PEPTIDE"],
            mods=[""],
            mod_sites=[""],
            confidence=None,
            index_addressed=False,
        )

    with pytest.raises(ValueError, match="Sequence count mismatch.*flat row-order"):
        process_file_pair("pred.csv", str(mgf), flat_loader)


def test_prepare_file_pair_pads_trailing_shortfall_from_index_addressed_export(tmp_path):
    """An index-addressed loader pre-fills interior gaps, so a trailing shortfall pads.

    Padding is sound only because the scatter already placed every prediction at
    its own spectrum index: the missing positions are trailing, so empty
    predictions with NaN confidence keep prediction i paired with spectrum i.
    """
    mgf_path = tmp_path / "sp.mgf"
    mgf_path.write_text(_TWO_PARSEABLE_MGF)

    def index_addressed_loader(_path):
        return LoadedPredictions(
            sequences=["PEPTIDE"],
            mods=[""],
            mod_sites=[""],
            confidence=torch.tensor([0.75]),
            index_addressed=True,
        )

    predictions, targets, _prec_mz, _charge, confidence = prepare_file_pair(
        "pred.csv", str(mgf_path), index_addressed_loader
    )

    assert predictions.shape[0] == 2
    assert targets.shape[0] == 2
    assert confidence is not None
    assert confidence[0].item() == pytest.approx(0.75)
    assert math.isnan(confidence[1].item())


def test_extract_aa_sequence_flags_malformed_nterm_shift_without_raising():
    """A malformed N-terminal mass shift is flagged (not raised) so the cell can fail-soft."""
    sequences, _mods, _sites, parse_failed = extract_aa_sequence_and_mod_details(["PEPTIDE", "-147.053PEPTIDE"])
    assert parse_failed == [False, True]
    assert sequences[0] == "PEPTIDE"


def test_load_ground_truth_failsoft_on_malformed_nterm_shift(tmp_path):
    """``_load_ground_truth`` must return the parse-failed mask instead of aborting the whole cell.

    Regression guard: a ground-truth ``-147.053PEPTIDE`` sequence (a malformed
    N-terminal encoding equal to ``-(E residue + H2O)``) used to raise
    ``ValueError`` and abort scoring for every model on that cell.
    """
    mgf_path = tmp_path / "cell.mgf"
    mgf_path.write_text(_TINY_MGF)
    sequences, _mods, _sites, prec_mz, prec_charge, parse_failed = _load_ground_truth(str(mgf_path))
    assert parse_failed == [False, True]
    assert sequences[0] == "PEPTIDE"
    assert prec_mz is not None
    assert len(prec_mz) == 2
    assert prec_charge is not None
    assert len(prec_charge) == 2


def test_prepare_ground_truth_returns_exact_fields_and_retained_rows(tmp_path):
    mgf_path = tmp_path / "targets.mgf"
    mgf_path.write_text(
        _TINY_MGF
        + """BEGIN IONS
TITLE=scan:3
PEPMASS=650.5
CHARGE=3+
SEQ=ILPAIR
110.0 10.0
220.0 20.0
END IONS
"""
    )

    prepared = external_helpers.prepare_ground_truth(str(mgf_path))

    assert prepared.retained_source_rows.tolist() == [0, 2]
    assert prepared.sequence == ["PEPTIDE", "ILPAIR"]
    assert prepared.mods == ["", ""]
    assert prepared.mod_sites == ["", ""]
    assert prepared.source_row_excluded.tolist() == [False, True, False]
    assert prepared.precursor_mz.tolist() == pytest.approx([500.25, 650.5])
    assert prepared.charge.tolist() == [2, 3]
    assert len(prepared.tokens) == len(prepared.sequence)


def test_prepare_ground_truth_uses_hdf_targets_when_mgf_parser_rejects_a_row(tmp_path):
    mgf_path = tmp_path / "targets.mgf"
    mgf_path.write_text(_TINY_MGF)
    hdf_path = tmp_path / "targets.hdf"
    with h5py.File(hdf_path, "w") as handle:
        precursor = handle.create_group("library/precursor_df")
        precursor.create_dataset("sequence", data=np.asarray([b"PEPTIDE", b"PEPTIDE"]))
        precursor.create_dataset("mods", data=np.asarray([b"", b""]))
        precursor.create_dataset("mod_sites", data=np.asarray([b"", b""]))
        precursor.create_dataset("precursor_mz", data=np.asarray([500.25, 600.0]))
        precursor.create_dataset("charge", data=np.asarray([2, 2]))

    prepared = external_helpers.prepare_ground_truth(str(mgf_path), target_hdf=hdf_path)

    assert prepared.sequence == ["PEPTIDE", "PEPTIDE"]
    assert prepared.retained_source_rows.tolist() == [0, 1]
    assert prepared.source_row_excluded.tolist() == [False, False]


def test_prepare_file_pair_uses_the_shared_ground_truth_contract(tmp_path, monkeypatch):
    mgf_path = tmp_path / "targets.mgf"
    mgf_path.write_text(_TINY_MGF)
    prepared = external_helpers.prepare_ground_truth(str(mgf_path))
    monkeypatch.setattr(external_helpers, "prepare_ground_truth", lambda *_args, **_kwargs: prepared)

    def loader(_path):
        return LoadedPredictions(
            sequences=["PEPTIDE", "PEPTIDE"],
            mods=["", ""],
            mod_sites=["", ""],
            confidence=None,
            index_addressed=False,
        )

    _predictions, targets, *_rest = prepare_file_pair("pred.csv", "unused.mgf", loader)

    assert len(targets) == len(prepared.sequence)


def test_export_prediction_folder_uses_hdf_denominator(tmp_path):
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()
    (pred_dir / "species.csv").touch()
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "species.mgf").write_text(
        "BEGIN IONS\nPEPMASS=100\nCHARGE=1+\nSEQ=A\nEND IONS\n"
        "BEGIN IONS\nPEPMASS=200\nCHARGE=2+\nSEQ=C\nEND IONS\n"
        "BEGIN IONS\nPEPMASS=300\nCHARGE=3+\nSEQ=D\nEND IONS\n"
    )
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    with h5py.File(hdf_dir / "species.hdf", "w") as handle:
        precursor = handle.create_group("library/precursor_df")
        precursor.create_dataset("sequence", data=np.asarray([b"A", b"D"]))
        precursor.create_dataset("mods", data=np.asarray([b"", b""]))
        precursor.create_dataset("mod_sites", data=np.asarray([b"", b""]))
        precursor.create_dataset("precursor_mz", data=np.asarray([100.0, 300.0]))
        precursor.create_dataset("charge", data=np.asarray([1, 3]))

    def loader(_path):
        return LoadedPredictions(
            sequences=["A", "C", "D"],
            mods=["", "", ""],
            mod_sites=["", "", ""],
            confidence=torch.tensor([0.9, 0.1, 0.8]),
            index_addressed=True,
        )

    output = tmp_path / "export.csv"
    external_helpers.export_prediction_folder(
        str(pred_dir),
        str(mgf_dir),
        str(output),
        ".csv",
        loader,
        hdf_dir=str(hdf_dir),
    )

    exported = pd.read_csv(output)
    assert len(exported) == 2
    assert exported["score"].tolist() == pytest.approx([0.9, 0.8])


def test_prepare_file_pair_returns_aligned_metric_inputs(tmp_path):
    mgf_path = tmp_path / "cell.mgf"
    mgf_path.write_text(_TINY_MGF)

    def loader(_path):
        return LoadedPredictions(
            sequences=["PEPTIDE", "PEPTIDE"],
            mods=["", ""],
            mod_sites=["", ""],
            confidence=None,
            index_addressed=False,
        )

    predictions, targets, precursor_mz, precursor_charge, confidence = prepare_file_pair(
        "pred.csv",
        str(mgf_path),
        loader,
    )

    assert predictions.shape[0] == 1
    assert targets.shape[0] == 1
    assert precursor_mz is not None
    assert precursor_mz.shape == (1,)
    assert precursor_charge is not None
    assert precursor_charge.shape == (1,)
    assert confidence is None


def test_export_prediction_folder_uses_headline_mass_matching_semantics(tmp_path, monkeypatch):
    rows = [
        ("PEPTIDE", "", "", "PEPTIDE", "", "", True),
        ("IL", "", "", "LI", "", "", True),
        ("Q", "", "", "K", "", "", True),
        ("M", "Oxidation@M", "1", "M", "Oxidation@M", "1", True),
        ("M", "Oxidation@M", "1", "M", "", "", False),
        ("PEPTIDE", "", "", "", "", "", False),
        ("", "", "", "", "", "", False),
    ]
    pred_dir = tmp_path / "predictions"
    mgf_dir = tmp_path / "mgf"
    pred_dir.mkdir()
    mgf_dir.mkdir()
    (pred_dir / "Species-A.csv").touch()
    (mgf_dir / "Species-A.mgf").touch()

    monkeypatch.setattr(
        external_helpers,
        "_load_ground_truth",
        lambda *_args, **_kwargs: (
            [row[0] for row in rows],
            [row[1] for row in rows],
            [row[2] for row in rows],
            None,
            None,
            [False] * len(rows),
        ),
    )

    def loader(_path):
        return LoadedPredictions(
            sequences=[row[3] for row in rows],
            mods=[row[4] for row in rows],
            mod_sites=[row[5] for row in rows],
            confidence=torch.tensor([0.9] * len(rows)),
            index_addressed=False,
        )

    output = tmp_path / "psm.csv"
    external_helpers.export_prediction_folder(
        str(pred_dir),
        str(mgf_dir),
        str(output),
        ".csv",
        loader,
    )

    exported = pd.read_csv(output)
    assert exported["is_correct"].tolist() == [row[6] for row in rows]


def test_prepare_file_pair_aligns_reversed_complete_title_export(tmp_path):
    mgf_path = tmp_path / "cell.mgf"
    mgf_path.write_text(_THREE_TITLED_MGF)
    loaded = _named_loader(
        ["ILPAIR", "PEPTIDER", "PEPTIDE"],
        [_SPECTRUM_C, _SPECTRUM_B, _SPECTRUM_A],
        confidence=torch.tensor([0.3, 0.2, 0.1]),
    )

    predictions, targets, _precursor_mz, _charge, confidence = prepare_file_pair(
        "pred.mztab",
        str(mgf_path),
        lambda _path: loaded,
    )

    assert torch.equal(predictions, targets)
    assert confidence is not None
    assert confidence.tolist() == pytest.approx([0.1, 0.2, 0.3])


def test_reconcile_places_predictions_on_the_spectra_they_name(tmp_path):
    """An export that skipped an interior spectrum is aligned exactly by title.

    The two predictions name spectra 0 and 2, so they must land there and the
    skipped spectrum 1 must stay in the denominator as an empty prediction with
    NaN confidence, rather than the second prediction shifting onto it.
    """
    mgf_path = tmp_path / "cell.mgf"
    mgf_path.write_text(_THREE_TITLED_MGF)
    loaded = _named_loader(["PEPTIDE", "ILPAIR"], [_SPECTRUM_A, _SPECTRUM_C], confidence=torch.tensor([0.9, 0.7]))

    reconciled = external_helpers._reconcile_prediction_length(loaded, 3, "pred.mztab", str(mgf_path))

    assert reconciled.sequences == ["PEPTIDE", "", "ILPAIR"]
    assert reconciled.mods == ["", "", ""]
    assert reconciled.mod_sites == ["", "", ""]
    assert reconciled.index_addressed is True
    assert reconciled.source_spectra is None
    assert reconciled.confidence is not None
    assert reconciled.confidence[0].item() == pytest.approx(0.9)
    assert math.isnan(reconciled.confidence[1].item())
    assert reconciled.confidence[2].item() == pytest.approx(0.7)


def test_reconcile_resyncs_in_order_when_one_title_names_several_spectra(tmp_path):
    """Where a title is not a key, order plus precursor identity still places every row.

    The nine-species MGFs concatenate several source runs, so one ``scan=N``
    title covers unrelated spectra. ModaNovo reads the file in order and writes
    the rows it did not skip, so walking both sides once and matching title,
    precursor charge and precursor m/z puts the second prediction on spectrum 2
    rather than on the spectrum it skipped.
    """
    mgf_path = tmp_path / "cell.mgf"
    mgf_path.write_text(_REPEATED_TITLE_MGF)
    loaded = _named_loader(["PEPTIDE", "ILPAIR"], [_REPEAT_A, _REPEAT_C], confidence=torch.tensor([0.9, 0.7]))

    reconciled = external_helpers._reconcile_prediction_length(loaded, 3, "pred.mztab", str(mgf_path))

    assert reconciled.sequences == ["PEPTIDE", "", "ILPAIR"]
    assert reconciled.index_addressed is True
    assert reconciled.confidence is not None
    assert reconciled.confidence[0].item() == pytest.approx(0.9)
    assert math.isnan(reconciled.confidence[1].item())
    assert reconciled.confidence[2].item() == pytest.approx(0.7)


def test_reconcile_resync_raises_when_no_later_spectrum_matches(tmp_path):
    """A resync that runs off the end of the MGF must raise, naming the near miss.

    Both predictions name the precursor of spectrum 0, so the second one has no
    unclaimed spectrum left to match; padding or reusing spectrum 0 would score
    a prediction against ground truth it was never produced from.
    """
    mgf_path = tmp_path / "cell.mgf"
    mgf_path.write_text(_REPEATED_TITLE_MGF)
    loaded = _named_loader(["PEPTIDE", "PEPTIDE"], [_REPEAT_A, _REPEAT_A])

    with pytest.raises(ValueError, match=r"Row 1 of pred.mztab.*no spectrum after position 0.*closest candidate"):
        external_helpers._reconcile_prediction_length(loaded, 3, "pred.mztab", str(mgf_path))


def test_reconcile_resync_raises_when_the_precursor_charge_never_matches(tmp_path):
    """A prediction whose charge matches no same-titled spectrum is never placed."""
    mgf_path = tmp_path / "cell.mgf"
    mgf_path.write_text(_REPEATED_TITLE_MGF)
    loaded = _named_loader(["PEPTIDE"], [(_REPEAT_A[0], 5, _REPEAT_A[2])])

    with pytest.raises(ValueError, match=r"charge 5 != 3"):
        external_helpers._reconcile_prediction_length(loaded, 3, "pred.mztab", str(mgf_path))


def test_reconcile_raises_when_the_named_precursor_mz_disagrees(tmp_path):
    """A title that resolves to a spectrum with another precursor is not a match."""
    mgf_path = tmp_path / "cell.mgf"
    mgf_path.write_text(_THREE_TITLED_MGF)
    loaded = _named_loader(["PEPTIDE"], [(_SPECTRUM_A[0], _SPECTRUM_A[1], 501.25)])

    with pytest.raises(ValueError, match=r"precursors disagree: m/z 501.25 != 500.25"):
        external_helpers._reconcile_prediction_length(loaded, 3, "pred.mztab", str(mgf_path))


def test_reconcile_raises_when_a_named_title_is_absent_from_the_mgf(tmp_path):
    """A title the ground truth does not contain means the export is not this cell's."""
    mgf_path = tmp_path / "cell.mgf"
    mgf_path.write_text(_THREE_TITLED_MGF)
    loaded = _named_loader(["PEPTIDE"], [("controllerType=0 controllerNumber=1 scan=99", 2, 500.25)])

    with pytest.raises(ValueError, match="is absent from"):
        external_helpers._reconcile_prediction_length(loaded, 3, "pred.mztab", str(mgf_path))


def test_reconcile_raises_when_two_predictions_claim_the_same_spectrum(tmp_path):
    """Under a unique-title key, two rows naming one spectrum cannot both be right."""
    mgf_path = tmp_path / "cell.mgf"
    mgf_path.write_text(_THREE_TITLED_MGF)
    loaded = _named_loader(["PEPTIDER", "PEPTIDER"], [_SPECTRUM_B, _SPECTRUM_B])

    with pytest.raises(ValueError, match="claims spectrum 1 again"):
        external_helpers._reconcile_prediction_length(loaded, 3, "pred.mztab", str(mgf_path))


def test_prepare_file_pair_scores_a_title_addressed_mztab_end_to_end(tmp_path):
    """A ModaNovo-shaped mzTab with an interior gap scores against the right spectra.

    Row 0 names spectrum 0 and row 1 names spectrum 2, so the tokenized
    predictions must sit at those positions with the skipped spectrum left
    empty, and its confidence must be NaN rather than the next row's score.
    """
    mgf_path = tmp_path / "cell.mgf"
    mgf_path.write_text(_THREE_TITLED_MGF)
    mztab_path = tmp_path / "ModaNovo.mztab"
    mztab_path.write_text(
        "PSH\tsequence\tPSM_ID\taccession\tunique\tdatabase\tdatabase_version\tsearch_engine\t"
        "search_engine_score[1]\tmodifications\tretention_time\tcharge\texp_mass_to_charge\t"
        "spectra_ref\topt_title\n"
        "PSM\tPEPTIDE\t0\tnull\tnull\tnull\tnull\tModaNovo\t0.91\tnull\tnull\t2.0\t500.25\tcell.mgf\t"
        "controllerType=0 controllerNumber=1 scan=11\n"
        "PSM\tILPAIR\t1\tnull\tnull\tnull\tnull\tModaNovo\t0.42\tnull\tnull\t3.0\t650.5\tcell.mgf\t"
        "controllerType=0 controllerNumber=1 scan=33\n"
    )

    predictions, targets, _prec_mz, _charge, confidence = prepare_file_pair(
        str(mztab_path), str(mgf_path), _load_casanovo_predictions_helper
    )

    expected = external_helpers.tokenize_sequences(["PEPTIDE", "", "ILPAIR"], [""] * 3, [""] * 3)
    assert torch.equal(predictions, expected)
    assert targets.shape[0] == 3
    assert confidence is not None
    assert confidence[0].item() == pytest.approx(0.91)
    assert math.isnan(confidence[1].item())
    assert confidence[2].item() == pytest.approx(0.42)


def test_piprimenovo_missing_scan_has_nan_confidence(tmp_path):
    predictions = tmp_path / "predictions.tsv"
    predictions.write_text(
        "label\tprediction\tscore\n"
        "Index=0,SourceFile=species\tPEPTIDE\t0.9\n"
        "Index=2,SourceFile=species\tPEPTIDER\t0.7\n"
    )

    sequences, scores, index_addressed = process_piprimenovo_predictions(str(predictions))

    assert sequences == ["PEPTIDE", "", "PEPTIDER"]
    assert scores[0] == pytest.approx(0.9)
    assert math.isnan(scores[1])
    assert scores[2] == pytest.approx(0.7)
    assert index_addressed


def test_piprimenovo_preserves_author_composite_terminal_token(tmp_path):
    predictions = tmp_path / "predictions.tsv"
    predictions.write_text("label\tprediction\tscore\nIndex=0,SourceFile=species\t[+43.006-17.027]KPEPTIDE\t0.9\n")

    loaded = _load_piprimenovo_predictions_helper(str(predictions))

    assert loaded is not None
    assert loaded.sequences == ["KPEPTIDE"]
    assert loaded.mods == ["Carbamyl+Ammonia-loss@Any_N-term"]
    assert loaded.mod_sites == ["0"]
    assert loaded.confidence is not None
    assert loaded.confidence.tolist() == pytest.approx([0.9])
    tokenized = external_helpers.tokenize_sequences(loaded.sequences, loaded.mods, loaded.mod_sites)
    alphabet = external_helpers.Alphabet()
    peptide_tokens = alphabet.remove_special_tokens(tokenized[0])
    assert peptide_tokens[0].item() == alphabet.unk_idx
    assert len(peptide_tokens) == len("KPEPTIDE") + 1


def test_prediction_terminal_token_preservation_is_opt_in():
    """Opt-in keeps the author token; strict resolves the alphabet's site-anchored name.

    ``Ammonia-loss@C^Any_N-term`` is in the model alphabet, so the strict path now
    scores the residue instead of discarding the whole prediction. The opt-in path
    still has to keep the author's site-free token, which the alphabet cannot
    represent, rather than silently relabelling it.
    """
    strict_sequences, strict_mods, strict_sites, strict_failed = extract_aa_sequence_and_mod_details(
        ["-17.027CPEPTIDE"]
    )
    prediction_sequences, prediction_mods, prediction_sites, prediction_failed = extract_aa_sequence_and_mod_details(
        ["-17.027CPEPTIDE"],
        preserve_prediction_nterm_mods=True,
    )

    assert strict_sequences == ["CPEPTIDE"]
    assert strict_mods == ["Ammonia-loss@C^Any_N-term"]
    assert strict_sites == ["0"]
    assert strict_failed == [False]
    assert prediction_sequences == ["CPEPTIDE"]
    assert prediction_mods == ["Ammonia-loss@Any_N-term"]
    assert prediction_sites == ["0"]
    assert prediction_failed == [False]


def test_prediction_terminal_token_rescues_unrepresentable_site():
    """Only the opt-in rescues a terminal token whose site the alphabet does not allow.

    Ammonia loss exists on C and Q N-termini only, so ``-17.027A...`` resolves to
    nothing; without the opt-in the whole predicted sequence is discarded.
    """
    strict_sequences, _strict_mods, _strict_sites, strict_failed = extract_aa_sequence_and_mod_details(
        ["-17.027APEPTIDE"]
    )
    prediction_sequences, prediction_mods, prediction_sites, prediction_failed = extract_aa_sequence_and_mod_details(
        ["-17.027APEPTIDE"],
        preserve_prediction_nterm_mods=True,
    )

    assert strict_sequences == [""]
    assert strict_failed == [True]
    assert prediction_sequences == ["APEPTIDE"]
    assert prediction_mods == ["Ammonia-loss@Any_N-term"]
    assert prediction_sites == ["0"]
    assert prediction_failed == [False]


def test_prediction_terminal_token_accepts_hyphen_delimiter():
    sequences, mods, sites, failed = extract_aa_sequence_and_mod_details(
        ["-17.027-CPEPTIDE"],
        preserve_prediction_nterm_mods=True,
    )

    assert sequences == ["CPEPTIDE"]
    assert mods == ["Ammonia-loss@Any_N-term"]
    assert sites == ["0"]
    assert failed == [False]
