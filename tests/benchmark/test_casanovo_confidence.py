"""Alignment reporting for Casanovo-family mzTab predictions."""

import math

import pytest

from external_model_evals.eval_casanovo_predictions import (
    _load_casanovo_predictions_helper,
    process_casanovo_confidence_scores,
    process_casanovo_predictions,
)

_MZTAB_HEADER = (
    "PSH\tsequence\tPSM_ID\taccession\tunique\tdatabase\tdatabase_version\tsearch_engine\t"
    "search_engine_score[1]\tspectra_ref"
)


def test_modanovo_mztab_without_scan_index_or_title_is_flat_row_order(tmp_path):
    """An mzTab carrying neither key is flat row order, so a shortfall must raise.

    ModaNovo writes spectra_ref as the bare peak filename, so there is no scan
    index, and its dense ``idx`` column is an output-row counter, not a
    source-row key. Absent an ``opt_title`` column too, both the sequence and
    the confidence path report flat mzTab row order, which is what makes a
    shortfall raise instead of right-padding phantom misses onto misaligned
    ground truth.
    """
    path = tmp_path / "ModaNovo.mztab"
    path.write_text(
        f"{_MZTAB_HEADER}\tidx\n"
        "PSM\tPEPTIDE\t1\tnull\tnull\tnull\tnull\tModaNovo\t0.91\tsample.mgf\t0\n"
        "PSM\tPEPTIDER\t2\tnull\tnull\tnull\tnull\tModaNovo\t-0.12\tsample.mgf\t1\n"
    )

    assert process_casanovo_predictions(str(path)) == (["PEPTIDE", "PEPTIDER"], False)
    assert process_casanovo_confidence_scores(str(path)) == ([0.91, -0.12], False)


def test_casanovo_mztab_with_spectra_ref_index_scatters_both_paths(tmp_path):
    """``index=`` in spectra_ref makes list position the spectrum index for both paths."""
    path = tmp_path / "Casanovo.mztab"
    path.write_text(
        f"{_MZTAB_HEADER}\n"
        "PSM\tPEPTIDE\t1\tnull\tnull\tnull\tnull\tCasanovo\t0.91\tms_run[1]:index=2\n"
        "PSM\tPEPTIDER\t2\tnull\tnull\tnull\tnull\tCasanovo\t-0.12\tms_run[1]:index=0\n"
    )

    sequences, sequences_index_addressed = process_casanovo_predictions(str(path))
    scores, scores_index_addressed = process_casanovo_confidence_scores(str(path))

    assert (sequences, sequences_index_addressed) == (["PEPTIDER", "", "PEPTIDE"], True)
    assert scores_index_addressed is True
    assert scores[0] == -0.12
    assert math.isnan(scores[1])
    assert scores[2] == 0.91


def test_modanovo_opt_title_becomes_the_shared_alignment_key(tmp_path):
    """Without a scan index, the named source spectrum is the key for both value paths.

    The names travel with the payload because only the peak file can resolve
    them, and the loader never sees it. Sequences and scores stay in flat row
    order, positioned by the very same key, so a sequence can never be paired
    with another spectrum's score.
    """
    path = tmp_path / "ModaNovo.mztab"
    path.write_text(
        f"{_MZTAB_HEADER}\tcharge\texp_mass_to_charge\topt_title\tidx\n"
        "PSM\tPEPTIDE\t1\tnull\tnull\tnull\tnull\tModaNovo\t0.91\tsample.mgf\t2.0\t500.25\tscan=11\t0\n"
        "PSM\tPEPTIDER\t2\tnull\tnull\tnull\tnull\tModaNovo\t-0.12\tsample.mgf\t3.0\t650.5\tscan=33\t1\n"
    )

    loaded = _load_casanovo_predictions_helper(str(path))

    assert loaded is not None
    assert loaded.index_addressed is False
    assert loaded.source_spectra is not None
    assert loaded.source_spectra.titles == ["scan=11", "scan=33"]
    assert loaded.source_spectra.charges == [2, 3]
    assert loaded.source_spectra.precursor_mz == pytest.approx([500.25, 650.5])
    assert loaded.sequences == ["PEPTIDE", "PEPTIDER"]
    assert loaded.confidence is not None
    assert loaded.confidence.tolist() == pytest.approx([0.91, -0.12])


def test_opt_title_without_a_precursor_is_not_an_alignment_key(tmp_path):
    """A title alone cannot be checked against the MGF, so it is not accepted as a key.

    Placement is only licensed when the precursor the model read agrees with the
    spectrum it is placed on; without those columns the export is flat row order
    and a shortfall raises.
    """
    path = tmp_path / "TitleOnly.mztab"
    path.write_text(
        f"{_MZTAB_HEADER}\topt_title\nPSM\tPEPTIDE\t1\tnull\tnull\tnull\tnull\tModaNovo\t0.91\tsample.mgf\tscan=11\n"
    )

    loaded = _load_casanovo_predictions_helper(str(path))

    assert loaded is not None
    assert loaded.index_addressed is False
    assert loaded.source_spectra is None


def test_scan_index_takes_precedence_over_a_named_source_spectrum(tmp_path):
    """``index=`` wins over a complete title key, leaving no name for the caller.

    Casanovo and AdaNovo carry ``index=`` on every row, so they must keep taking
    the scan-index path and never be diverted onto spectrum-name alignment.
    """
    path = tmp_path / "BothKeys.mztab"
    path.write_text(
        f"{_MZTAB_HEADER}\tcharge\texp_mass_to_charge\topt_title\n"
        "PSM\tPEPTIDE\t1\tnull\tnull\tnull\tnull\tCasanovo\t0.91\tms_run[1]:index=2\t2.0\t500.25\tscan=11\n"
        "PSM\tPEPTIDER\t2\tnull\tnull\tnull\tnull\tCasanovo\t-0.12\tms_run[1]:index=0\t3.0\t650.5\tscan=33\n"
    )

    loaded = _load_casanovo_predictions_helper(str(path))

    assert loaded is not None
    assert loaded.index_addressed is True
    assert loaded.source_spectra is None
    assert loaded.sequences == ["PEPTIDER", "", "PEPTIDE"]


def test_casanovo_v52_modifications_survive_the_mod_stripped_sequence_column(tmp_path):
    """A spec-compliant Casanovo mzTab is read from its ProForma peptidoform column.

    Casanovo >=5.2 writes ``sequence`` as the bare backbone and puts the modified
    peptidoform in the optional ProForma column. Reading ``sequence`` drops every
    modification, which scores a correct modified prediction as wrong -- measured at
    ~12 pp of peptide recall on the nine-species benchmark, where 37% of the ground
    truth is modified.
    """
    path = tmp_path / "Casanovo.mztab"
    path.write_text(
        f"{_MZTAB_HEADER}\topt_global_cv_MS:1003169_proforma_peptidoform_sequence\n"
        "PSM\tCGHTNNLRPK\t1\tnull\tnull\tnull\tnull\tCasanovo\t0.91\tms_run[1]:index=0\t"
        "C[Carbamidomethyl]GHTNNLRPK\n"
        "PSM\tVMQYFLK\t2\tnull\tnull\tnull\tnull\tCasanovo\t0.42\tms_run[1]:index=1\t"
        "VM[Oxidation]QYFLK\n"
    )

    sequences, index_addressed = process_casanovo_predictions(str(path))

    assert index_addressed is True
    assert sequences == ["C[Carbamidomethyl]GHTNNLRPK", "VM[Oxidation]QYFLK"]


def test_v4_era_mztab_without_a_proforma_column_still_reads_sequence(tmp_path):
    """AdaNovo and Casanovo v4 keep mass shifts in ``sequence`` and have no ProForma column."""
    path = tmp_path / "AdaNovo.mztab"
    path.write_text(
        f"{_MZTAB_HEADER}\nPSM\tC+57.021GHTNNLRPK\t1\tnull\tnull\tnull\tnull\tAdaNovo\t0.91\tms_run[1]:index=0\n"
    )

    assert process_casanovo_predictions(str(path)) == (["C+57.021GHTNNLRPK"], True)


def test_an_empty_proforma_column_falls_back_to_sequence(tmp_path):
    """A present-but-unpopulated ProForma column must not blank out every prediction."""
    path = tmp_path / "EmptyProforma.mztab"
    path.write_text(
        f"{_MZTAB_HEADER}\topt_global_cv_MS:1003169_proforma_peptidoform_sequence\n"
        "PSM\tPEPTIDEK\t1\tnull\tnull\tnull\tnull\tCasanovo\t0.91\tms_run[1]:index=0\tnull\n"
    )

    assert process_casanovo_predictions(str(path)) == (["PEPTIDEK"], True)


@pytest.mark.parametrize(("first_sequence", "first_score"), [("PEPTIDE", ""), ("", "0.1")])
def test_duplicate_index_keeps_sequence_and_score_from_the_first_row(tmp_path, first_sequence, first_score):
    path = tmp_path / "duplicates.mztab"
    path.write_text(
        f"{_MZTAB_HEADER}\n"
        f"PSM\t{first_sequence}\t1\tnull\tnull\tnull\tnull\tCasanovo\t{first_score}\tms_run[1]:index=0\n"
        "PSM\tPEPTIDER\t2\tnull\tnull\tnull\tnull\tCasanovo\t0.99\tms_run[1]:index=0\n"
    )
    assert process_casanovo_predictions(str(path)) == ([first_sequence], True)
    scores, indexed = process_casanovo_confidence_scores(str(path))
    assert indexed
    if first_score:
        assert scores == [float(first_score)]
    else:
        assert math.isnan(scores[0])
    loaded = _load_casanovo_predictions_helper(str(path))
    assert loaded.sequences == [first_sequence]
    if first_score:
        assert loaded.confidence.tolist() == [float(first_score)]
    else:
        assert math.isnan(loaded.confidence[0])


@pytest.mark.parametrize("bad_ref", ["sample.mgf", "ms_run[1]:index=bad", "ms_run[1]:index=-1", "ms_run[1]:index=1.5"])
def test_mixed_malformed_indices_fail_in_both_mztab_value_paths(tmp_path, bad_ref):
    path = tmp_path / "bad_index.mztab"
    path.write_text(
        f"{_MZTAB_HEADER}\n"
        "PSM\tPEPTIDE\t1\tnull\tnull\tnull\tnull\tCasanovo\t0.9\tms_run[1]:index=0\n"
        f"PSM\tPEPTIDER\t2\tnull\tnull\tnull\tnull\tCasanovo\t0.8\t{bad_ref}\n"
    )
    with pytest.raises(ValueError):
        process_casanovo_predictions(str(path))
    with pytest.raises(ValueError):
        process_casanovo_confidence_scores(str(path))
