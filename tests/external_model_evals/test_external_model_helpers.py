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

import json
import math
import textwrap
from functools import partial

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from alphabase.spectral_library.flat import SpecLibFlat
from typer.testing import CliRunner

import external_model_evals.external_model_helpers as external_helpers
from alphanovo.utils.converters.speclib_to_mgf import convert_speclib_to_mgf
from external_model_evals.cli import app
from external_model_evals.eval_casanovo_predictions import _load_casanovo_predictions_helper
from external_model_evals.eval_instanovo_predictions import (
    _load_instanovo_predictions_helper,
    load_instanovo_predictions,
)
from external_model_evals.eval_piprimenovo_predictions import (
    _load_piprimenovo_predictions_helper,
    process_piprimenovo_predictions,
)
from external_model_evals.eval_rnova_predictions import load_rnova_predictions
from external_model_evals.external_model_helpers import (
    LoadedPredictions,
    PreparedGroundTruth,
    SpectrumKeys,
    _load_ground_truth,
    _resolve_mgf_path,
    encode_reference_annotations,
    extract_aa_sequence_and_mod_details,
    extract_species_name,
    prepare_file_pair,
    prepare_ground_truth,
    prepare_hdf_ground_truth,
    process_file_pair,
    process_prediction_folder,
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


def _prepared_reference(sequence: str, mods: str, sites: str) -> PreparedGroundTruth:
    return PreparedGroundTruth(
        sequence=[sequence],
        mods=[mods],
        mod_sites=[sites],
        charge=torch.tensor([2], dtype=torch.int32),
        precursor_mz=torch.tensor([500.0]),
        source_row_excluded=torch.tensor([False]),
        retained_source_rows=torch.tensor([0]),
    )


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
    mgf.write_text(_TWO_PARSEABLE_MGF)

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

    pair = prepare_file_pair("pred.csv", str(mgf_path), index_addressed_loader)

    assert pair.predictions.shape[0] == 2
    assert pair.targets.shape[0] == 2
    assert pair.confidence is not None
    assert pair.confidence[0].item() == pytest.approx(0.75)
    assert math.isnan(pair.confidence[1].item())


def test_extract_aa_sequence_flags_malformed_nterm_shift_without_raising():
    """The annotation audit identifies malformed source rows for regeneration."""
    sequences, _mods, _sites, parse_failed = extract_aa_sequence_and_mod_details(["PEPTIDE", "-147.053PEPTIDE"])
    assert parse_failed == [False, True]
    assert sequences[0] == "PEPTIDE"


def test_load_ground_truth_identifies_malformed_reference_positions(tmp_path):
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
        _TWO_PARSEABLE_MGF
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

    assert prepared.retained_source_rows.tolist() == [0, 1, 2]
    assert prepared.sequence == ["PEPTIDE", "PEPTIDER", "ILPAIR"]
    assert prepared.mods == ["", "", ""]
    assert prepared.mod_sites == ["", "", ""]
    assert prepared.source_row_excluded.tolist() == [False, False, False]
    assert prepared.precursor_mz.tolist() == pytest.approx([500.25, 400.2, 650.5])
    assert prepared.charge.tolist() == [2, 2, 3]
    assert len(prepared.mods) == len(prepared.sequence)


def test_unparseable_mgf_cannot_certify_same_count_hdf_identity(tmp_path):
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

    with pytest.raises(ValueError):
        external_helpers.prepare_ground_truth(str(mgf_path), target_hdf=hdf_path)


@pytest.mark.parametrize(
    ("sequence", "modification", "malformed", "regenerated"),
    [
        ("QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", "-145.085QPEPTIDE", "Q[Gln->pyro-Glu@Q^Any_N-term]PEPTIDE"),
        ("EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term", "-147.053EPEPTIDE", "E[Glu->pyro-Glu@E^Any_N-term]PEPTIDE"),
    ],
)
def test_malformed_pyroglu_reference_requires_regeneration_from_hdf(
    tmp_path, sequence, modification, malformed, regenerated
):
    library = SpecLibFlat()
    library._precursor_df = pd.DataFrame(
        {
            "sequence": [sequence],
            "mods": [modification],
            "mod_sites": ["1"],
            "charge": [3],
            "charge_observed": [2],
            "precursor_mz": [499.0],
            "precursor_mz_observed": [500.25],
            "rt": [12.5],
            "spec_idx": [0],
            "flat_frag_start_idx": [0],
            "flat_frag_stop_idx": [1],
        }
    )
    library._fragment_df = pd.DataFrame({"mz": [100.0], "intensity": [10.0]})
    library._protein_df = pd.DataFrame()
    hdf = tmp_path / "authoritative.hdf"
    library.save_hdf(str(hdf))
    mgf = tmp_path / "targets.mgf"
    mgf.write_text(f"BEGIN IONS\nPEPMASS=500.25\nCHARGE=2+\nSEQ={malformed}\nEND IONS\n")

    with pytest.raises(ValueError, match="Unparseable MGF reference rows.*regenerate the MGF"):
        external_helpers.prepare_ground_truth(str(mgf), target_hdf=hdf)

    convert_speclib_to_mgf(hdf, mgf)
    prepared = external_helpers.prepare_ground_truth(str(mgf), target_hdf=hdf)

    assert f"SEQ={regenerated}\n" in mgf.read_text()
    assert prepared.sequence == [sequence]
    assert prepared.mods == [modification]
    assert prepared.mod_sites == ["1"]
    assert prepared.charge.tolist() == [2]
    assert prepared.precursor_mz.tolist() == [500.25]
    assert prepared.source_row_excluded.tolist() == [False]


@pytest.mark.parametrize("model", ["casanovo", "instanovo", "piprimenovo", "rnova"])
def test_external_cli_rejects_malformed_reference_override(tmp_path, model):
    result = CliRunner().invoke(
        app,
        [
            model,
            str(tmp_path),
            "--mgf-dir",
            str(tmp_path),
            "--output",
            str(tmp_path / "metrics.csv"),
            "--accept-malformed-pyroglu",
        ],
    )

    assert result.exit_code != 0
    assert "No such option" in result.output
    assert not (tmp_path / "metrics.csv").exists()


@pytest.mark.parametrize("pepmass", [500.25, 499.0])
def test_hdf_alignment_uses_observed_precursor_mass(tmp_path, pepmass):
    mgf = tmp_path / "targets.mgf"
    mgf.write_text(f"BEGIN IONS\nPEPMASS={pepmass}\nCHARGE=2+\nSEQ=PEPTIDE\nEND IONS\n")
    hdf = tmp_path / "targets.hdf"
    with h5py.File(hdf, "w") as handle:
        group = handle.create_group("library/precursor_df")
        for name, values in {
            "sequence": [b"PEPTIDE"],
            "mods": [b""],
            "mod_sites": [b""],
            "charge": [3],
            "charge_observed": [2],
            "precursor_mz": [499.0],
            "precursor_mz_observed": [500.25],
        }.items():
            group.create_dataset(name, data=np.asarray(values))

    if pepmass == 499.0:
        with pytest.raises(ValueError, match="absent from the parsed MGF row order"):
            external_helpers.prepare_ground_truth(str(mgf), target_hdf=hdf)
    else:
        prepared = external_helpers.prepare_ground_truth(str(mgf), target_hdf=hdf)
        assert prepared.precursor_mz.tolist() == [500.25]
        assert prepared.charge.tolist() == [2]
        assert prepared.retained_source_rows.tolist() == [0]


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


def test_prediction_folder_omits_dangling_aliases(tmp_path):
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    native = tmp_path / "native.csv"
    native.write_text("title,sequence,score\nspectrum,PEPTIDE,1;1;1;1;1;1;1\n")
    (predictions / "available.csv").symlink_to(native)
    (predictions / "unavailable.csv").symlink_to(tmp_path / "missing.csv")
    mgfs = tmp_path / "mgf"
    mgfs.mkdir()
    for species in ("available", "unavailable"):
        (mgfs / f"{species}.mgf").write_text(
            "BEGIN IONS\nTITLE=spectrum\nPEPMASS=500\nCHARGE=2+\nSEQ=PEPTIDE\nEND IONS\n"
        )
    metrics = tmp_path / "metrics.csv"
    psms = tmp_path / "psms.csv"

    external_helpers.process_prediction_folder(
        str(predictions),
        str(mgfs),
        str(metrics),
        ".csv",
        load_rnova_predictions,
        metric_names=("test/mass_precision_recall_batched",),
    )
    scored = pd.read_csv(metrics)
    assert scored["species"].tolist() == ["available"]

    external_helpers.export_prediction_folder(str(predictions), str(mgfs), str(psms), ".csv", load_rnova_predictions)
    exported = pd.read_csv(psms)
    assert exported["species"].tolist() == ["available"]
    assert exported["is_correct"].tolist() == [True]


def test_prepare_file_pair_returns_aligned_metric_inputs(tmp_path):
    mgf_path = tmp_path / "cell.mgf"
    mgf_path.write_text(_TWO_PARSEABLE_MGF)

    def loader(_path):
        return LoadedPredictions(
            sequences=["PEPTIDE", "PEPTIDE"],
            mods=["", ""],
            mod_sites=["", ""],
            confidence=None,
            index_addressed=False,
        )

    pair = prepare_file_pair(
        "pred.csv",
        str(mgf_path),
        loader,
    )

    assert pair.predictions.shape[0] == 2
    assert pair.targets.shape[0] == 2
    assert pair.precursor_mz.shape == (2,)
    assert pair.charge.shape == (2,)
    assert pair.confidence is None


@pytest.fixture
def unknown_charge_reference(tmp_path):
    path = tmp_path / "reference.mgf"
    path.write_text(_THREE_TITLED_MGF.replace("PEPMASS=400.2\nCHARGE=2+", "PEPMASS=400.2\nCHARGE=0"))
    return path


@pytest.fixture(
    params=[
        pytest.param(
            (
                ".mztab",
                "PSH\tsequence\tPSM_ID\taccession\tunique\tdatabase\tdatabase_version\tsearch_engine\t"
                "search_engine_score[1]\tspectra_ref",
                _load_casanovo_predictions_helper,
            ),
            id="mztab",
        ),
        pytest.param(
            (
                ".mztab",
                "PSH\tsequence\tPSM_ID\taccession\tunique\tdatabase\tdatabase_version\tsearch_engine\t"
                "search_engine_score[1]\tspectra_ref\tcharge\texp_mass_to_charge\topt_title",
                _load_casanovo_predictions_helper,
            ),
            id="named-mztab",
        ),
        pytest.param(
            (
                ".csv",
                "predictions,score",
                partial(_load_instanovo_predictions_helper, instanovo_column="predictions"),
            ),
            id="csv-with-scores",
        ),
        pytest.param(
            (
                ".csv",
                "predictions",
                partial(_load_instanovo_predictions_helper, instanovo_column="predictions"),
            ),
            id="csv-without-scores",
        ),
        pytest.param(
            (
                ".tsv",
                "label\tprediction\tcharge\tscore",
                _load_piprimenovo_predictions_helper,
            ),
            id="tsv",
        ),
    ]
)
def empty_native_export(tmp_path, request):
    extension, header, loader = request.param
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()
    pred_path = pred_dir / f"species{extension}"
    pred_path.write_text(f"{header}\n")
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    mgf_path = mgf_dir / "species.mgf"
    mgf_path.write_text(
        "BEGIN IONS\nTITLE=Index=0\nPEPMASS=500.25\nCHARGE=0\nSEQ=PEPTIDE\n110 10\nEND IONS\n"
        "BEGIN IONS\nTITLE=Index=1\nPEPMASS=400.2\nCHARGE=0\nSEQ=PEPTIDER\n110 10\nEND IONS\n"
    )
    return pred_path, mgf_path, loader


def test_header_only_native_export_keeps_all_unknown_charge_references_as_misses(empty_native_export, tmp_path):
    pred_path, mgf_path, loader = empty_native_export
    pair = prepare_file_pair(str(pred_path), str(mgf_path), loader)
    metrics = process_file_pair(
        str(pred_path),
        str(mgf_path),
        loader,
        metric_names=("test/mass_precision_recall_batched",),
    )
    output = tmp_path / "psms.csv"
    external_helpers.export_prediction_folder(
        str(pred_path.parent), str(mgf_path.parent), str(output), pred_path.suffix, loader
    )
    psms = pd.read_csv(output)

    assert pair.predictions.shape[0] == pair.targets.shape[0] == 2
    assert pair.charge.tolist() == [0, 0]
    assert pair.confidence is not None
    assert pair.confidence.isnan().all()
    recall = metrics["test/mass_precision_recall_batched"]
    assert recall["pep_recall"].item() == 0
    assert recall["aa_recall"].item() == 0
    assert psms["spectrum_id"].tolist() == ["species:0", "species:1"]
    assert psms["backbone_id"].tolist() == ["PEPTLDE", "PEPTLDER"]
    assert psms["pred_masses"].tolist() == ["[]", "[]"]
    assert not psms["emitted"].any()
    assert not psms["is_correct"].any()
    assert psms["score"].isna().all()


@pytest.mark.parametrize("n_known", [1, 2])
def test_header_only_native_export_rejects_missing_known_charge_predictions(empty_native_export, tmp_path, n_known):
    pred_path, mgf_path, loader = empty_native_export
    mgf_path.write_text(mgf_path.read_text().replace("CHARGE=0", "CHARGE=2+", n_known))
    error = rf"0 predictions but .* has {n_known} spectra"

    with pytest.raises(ValueError, match=error):
        process_file_pair(str(pred_path), str(mgf_path), loader)
    output = tmp_path / "psms.csv"
    with pytest.raises(ValueError, match=error):
        external_helpers.export_prediction_folder(
            str(pred_path.parent), str(mgf_path.parent), str(output), pred_path.suffix, loader
        )
    assert not output.exists()


@pytest.mark.parametrize("invalid_header", ["", "PSH\tPSM_ID\tspectra_ref\n"])
def test_malformed_empty_native_export_still_fails_for_unknown_charge_references(empty_native_export, invalid_header):
    pred_path, mgf_path, loader = empty_native_export
    pred_path.write_text(invalid_header)
    expected_error = KeyError if pred_path.suffix == ".csv" and invalid_header else ValueError

    with pytest.raises(expected_error):
        prepare_file_pair(str(pred_path), str(mgf_path), loader)


@pytest.mark.parametrize("addressing", ["index", "flat", "named"])
def test_common_unavailable_charge_expands_native_predictions_to_full_denominator(unknown_charge_reference, addressing):
    loaded = LoadedPredictions(
        sequences=["PEPTIDE", "ILPAIR"],
        mods=["", ""],
        mod_sites=["", ""],
        confidence=torch.tensor([0.9, 0.8]),
        index_addressed=addressing == "index",
    )
    if addressing == "named":
        loaded = _named_loader(
            ["ILPAIR", "PEPTIDE"],
            [("Index=1", 3, 650.5), ("Index=0", 2, 500.25)],
            confidence=torch.tensor([0.8, 0.9]),
        )
    prepared = external_helpers.prepare_ground_truth(str(unknown_charge_reference))
    pair = prepare_file_pair("native.csv", str(unknown_charge_reference), lambda _path: loaded, prepared=prepared)
    rows = external_helpers.psm_rows(
        "cell", pair.predictions, pair.targets, pair.confidence, pair.alphabet, pair.backbone_ids
    )
    metrics = external_helpers.calculate_metrics(
        pair.predictions,
        pair.targets,
        pair.alphabet,
        pair.precursor_mz,
        pair.charge,
        pair.confidence,
        metric_names=("test/mass_precision_recall_batched", "test/mass_matches_precursor"),
    )
    assert prepared.sequence == ["PEPTIDE", "PEPTIDER", "ILPAIR"]
    assert prepared.source_row_excluded.tolist() == [False, False, False]
    assert prepared.retained_source_rows.tolist() == [0, 1, 2]
    assert pair.charge.tolist() == [2, 0, 3]
    assert [row["emitted"] for row in rows] == [True, False, True]
    assert [row["is_correct"] for row in rows] == [True, False, True]
    assert math.isnan(rows[1]["score"])
    assert metrics["test/mass_precision_recall_batched"]["pep_recall"].item() == pytest.approx(2 / 3)
    assert metrics["test/mass_precision_recall_batched"]["aa_recall"].item() == pytest.approx(13 / 21)
    assert "test/mass_matches_precursor" not in metrics


def test_native_prediction_cannot_get_credit_on_an_unavailable_reference(unknown_charge_reference):
    loaded = LoadedPredictions(
        ["PEPTIDE", "PEPTIDER"], ["", ""], ["", ""], torch.tensor([0.9, 1.0]), index_addressed=True
    )
    pair = prepare_file_pair("native.csv", str(unknown_charge_reference), lambda _path: loaded)
    rows = external_helpers.psm_rows(
        "cell", pair.predictions, pair.targets, pair.confidence, pair.alphabet, pair.backbone_ids
    )
    assert [row["is_correct"] for row in rows] == [True, False, False]
    assert rows[1]["emitted"] is False
    assert math.isnan(rows[1]["score"])


def test_full_reference_index_predictions_are_rejected_for_filtered_native_input(unknown_charge_reference):
    loaded = LoadedPredictions(
        ["PEPTIDE", "PEPTIDER", "ILPAIR"], ["", "", ""], ["", "", ""], torch.ones(3), index_addressed=True
    )
    with pytest.raises(ValueError, match="3 predictions.*2 spectra"):
        prepare_file_pair("malicious.csv", str(unknown_charge_reference), lambda _path: loaded)


def test_marked_full_reference_export_preserves_unavailable_rows_without_expanding_twice(
    unknown_charge_reference, tmp_path
):
    path = tmp_path / "scattered.csv"
    pd.DataFrame(
        {
            "title": [0, 1, 2],
            "sequence": ["PEPTIDE", "", "ILPAIR"],
            "score": ["1;1;1;1;1;1;1", "nan", "1;1;1;1;1;1"],
            "benchmark_alignment": ["full_reference"] * 3,
        }
    ).to_csv(path, index=False)
    pair = prepare_file_pair(str(path), str(unknown_charge_reference), load_rnova_predictions)
    rows = external_helpers.psm_rows(
        "cell", pair.predictions, pair.targets, pair.confidence, pair.alphabet, pair.backbone_ids
    )
    assert [row["is_correct"] for row in rows] == [True, False, True]
    assert [row["emitted"] for row in rows] == [True, False, True]
    assert math.isnan(rows[1]["score"])


@pytest.mark.parametrize("unavailable_peptide", ["PEPTIDER", ""])
def test_marked_full_reference_export_rejects_nonblank_or_ranked_unavailable_rows(
    unknown_charge_reference, unavailable_peptide
):
    loaded = LoadedPredictions(
        ["PEPTIDE", unavailable_peptide, "ILPAIR"],
        ["", "", ""],
        ["", "", ""],
        torch.ones(3),
        index_addressed=False,
        reference_aligned=True,
    )
    with pytest.raises(ValueError, match="unavailable rows"):
        prepare_file_pair("malicious.csv", str(unknown_charge_reference), lambda _path: loaded)


def test_full_mgf_native_opportunities_align_before_hdf_reference_subset(unknown_charge_reference, tmp_path):
    hdf = tmp_path / "subset.hdf"
    with h5py.File(hdf, "w") as handle:
        group = handle.create_group("library/precursor_df")
        for name, values in {
            "sequence": [b"PEPTIDE", b"PEPTIDER"],
            "mods": [b"", b""],
            "mod_sites": [b"", b""],
            "charge": [2, 0],
            "precursor_mz": [500.25, 400.2],
        }.items():
            group.create_dataset(name, data=np.asarray(values))
    loaded = LoadedPredictions(
        ["PEPTIDE", "ILPAIR"], ["", ""], ["", ""], torch.tensor([0.9, 0.8]), index_addressed=True
    )
    pair = prepare_file_pair("native.csv", str(unknown_charge_reference), lambda _path: loaded, target_hdf=hdf)
    rows = external_helpers.psm_rows(
        "cell", pair.predictions, pair.targets, pair.confidence, pair.alphabet, pair.backbone_ids
    )
    assert [row["is_correct"] for row in rows] == [True, False]
    assert pair.charge.tolist() == [2, 0]
    assert math.isnan(rows[1]["score"])


@pytest.mark.parametrize("replacement", ["", "CHARGE=\n", "CHARGE=2-\n", "CHARGE=-2\n"])
def test_certified_reference_distinguishes_unknown_from_missing_or_negative_charge(tmp_path, replacement):
    path = tmp_path / "invalid.mgf"
    path.write_text(_TWO_PARSEABLE_MGF.replace("CHARGE=2+\n", replacement, 1))
    with pytest.raises(ValueError, match="explicit nonnegative charge"):
        external_helpers.prepare_ground_truth(str(path))


def test_export_prediction_folder_uses_headline_mass_matching_semantics(tmp_path, monkeypatch):
    rows = [
        ("PEPTIDE", "", "", "PEPTIDE", "", "", True),
        ("IL", "", "", "LI", "", "", True),
        ("Q", "", "", "K", "", "", True),
        ("M", "Oxidation@M", "1", "M", "Oxidation@M", "1", True),
        ("M", "Oxidation@M", "1", "M", "", "", False),
        ("PEPTIDE", "", "", "", "", "", False),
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


def test_psm_rows_rejects_empty_reference_backbone():
    alphabet = external_helpers.evaluation_alphabet()
    empty = torch.tensor([[alphabet.cls_idx, alphabet.eos_idx]])

    with pytest.raises(ValueError):
        external_helpers.psm_rows("species", empty, empty, None, alphabet, ("",))


def test_prepare_file_pair_aligns_reversed_complete_title_export(tmp_path):
    mgf_path = tmp_path / "cell.mgf"
    mgf_path.write_text(_THREE_TITLED_MGF)
    loaded = _named_loader(
        ["ILPAIR", "PEPTIDER", "PEPTIDE"],
        [_SPECTRUM_C, _SPECTRUM_B, _SPECTRUM_A],
        confidence=torch.tensor([0.3, 0.2, 0.1]),
    )

    pair = prepare_file_pair(
        "pred.mztab",
        str(mgf_path),
        lambda _path: loaded,
    )

    assert torch.equal(pair.predictions, pair.targets)
    assert pair.confidence is not None
    assert pair.confidence.tolist() == pytest.approx([0.1, 0.2, 0.3])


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

    pair = prepare_file_pair(str(mztab_path), str(mgf_path), _load_casanovo_predictions_helper)

    expected = external_helpers.tokenize_sequences(["PEPTIDE", "", "ILPAIR"], [""] * 3, [""] * 3)
    assert torch.equal(pair.predictions, expected)
    assert pair.targets.shape[0] == 3
    assert pair.confidence is not None
    assert pair.confidence[0].item() == pytest.approx(0.91)
    assert math.isnan(pair.confidence[1].item())
    assert pair.confidence[2].item() == pytest.approx(0.42)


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


@pytest.fixture
def prediction_export(tmp_path):
    def write(model, sequence):
        path = tmp_path / "predictions.tsv"
        if model == "casanovo":
            path.write_text(
                "PSH\tsequence\tPSM_ID\taccession\tunique\tdatabase\tdatabase_version\tsearch_engine\t"
                "search_engine_score[1]\tspectra_ref\n"
                f"PSM\t{sequence}\t0\tnull\tnull\tnull\tnull\tCasanovo\t0.9\tms_run[1]:index=0\n"
            )
            loader = _load_casanovo_predictions_helper
        elif model == "piprimenovo":
            path.write_text(f"label\tprediction\tscore\nIndex=0,SourceFile=species\t{sequence}\t0.9\n")
            loader = _load_piprimenovo_predictions_helper
        else:
            pd.DataFrame({"predictions": [sequence], "score": [0.9]}).to_csv(path, index=False)

            def loader(value):
                return _load_instanovo_predictions_helper(value, "predictions")

        return path, loader

    return write


@pytest.mark.parametrize(
    ("model", "sequence"),
    [
        ("casanovo", "[Gln->pyro-Glu]-QPEPTIDE"),
        ("piprimenovo", "[-17.027]QPEPTIDE"),
        ("instanovo", "-17.027QPEPTIDE"),
    ],
)
def test_prediction_pyroglu_matches_residue_bound_ground_truth(tmp_path, prediction_export, model, sequence):
    path, loader = prediction_export(model, sequence)
    mgf = tmp_path / "targets.mgf"
    mgf.write_text("BEGIN IONS\nPEPMASS=500\nCHARGE=2+\nSEQ=Q-17.027PEPTIDE\nEND IONS\n")
    pair = prepare_file_pair(str(path), str(mgf), loader)
    rows = external_helpers.psm_rows(
        "species", pair.predictions, pair.targets, pair.confidence, pair.alphabet, pair.backbone_ids
    )
    assert rows[0]["is_correct"]
    assert json.loads(rows[0]["pred_masses"]) == pytest.approx(json.loads(rows[0]["target_masses"]), abs=0.001)
    metrics = external_helpers.calculate_metrics(
        pair.predictions,
        pair.targets,
        pair.alphabet,
        metric_names={"test/mass_precision_recall_batched"},
    )
    assert metrics["test/mass_precision_recall_batched"]["pep_precision"] == pytest.approx(1.0)
    assert metrics["test/mass_precision_recall_batched"]["pep_recall"] == pytest.approx(1.0)


@pytest.mark.parametrize("model", ["casanovo", "piprimenovo", "instanovo"])
@pytest.mark.parametrize(
    ("sequence", "target", "shift_site", "shift"),
    [
        ("PEPT[+57.023]IDE", "PEPTIDE", 3, 57.023),
        ("[-17.027]APEPTIDE", "APEPTIDE", 0, -17.027),
        ("[+43.006-17.027]KPEPTIDE", "KPEPTIDE", 0, 25.979),
    ],
)
def test_prediction_unknown_masses_remain_emitted_errors(
    tmp_path, prediction_export, model, sequence, target, shift_site, shift
):
    path, loader = prediction_export(model, sequence)
    mgf = tmp_path / "targets.mgf"
    mgf.write_text(f"BEGIN IONS\nPEPMASS=500\nCHARGE=2+\nSEQ={target}\nEND IONS\n")
    pair = prepare_file_pair(str(path), str(mgf), loader)
    rows = external_helpers.psm_rows(
        "species", pair.predictions, pair.targets, pair.confidence, pair.alphabet, pair.backbone_ids
    )
    row = rows[0]
    pred_masses = json.loads(row["pred_masses"])
    target_masses = json.loads(row["target_masses"])
    output = tmp_path / "psm.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    exported = pd.read_csv(output).iloc[0]
    assert json.loads(exported["pred_masses"]) == pred_masses
    assert json.loads(exported["target_masses"]) == target_masses
    assert row["emitted"]
    assert not row["is_correct"]
    assert pair.alphabet.unk_idx not in row["pred_sequences"]
    assert sum(pred_masses) - sum(target_masses) == pytest.approx(shift)
    expected_mass = shift + target_masses[shift_site]
    assert pred_masses[shift_site] == pytest.approx(expected_mass)
    metrics = external_helpers.calculate_metrics(
        pair.predictions,
        pair.targets,
        pair.alphabet,
        metric_names={"test/mass_precision_recall_batched"},
    )["test/mass_precision_recall_batched"]
    assert metrics["pep_precision"] == pytest.approx(0.0)
    assert metrics["pep_recall"] == pytest.approx(0.0)
    if shift_site:
        assert metrics["aa_recall"] == pytest.approx(3 / 7)


@pytest.mark.parametrize("model", ["casanovo", "piprimenovo", "instanovo"])
def test_malformed_prediction_keeps_confidence_and_precision_denominator(tmp_path, prediction_export, model):
    path, loader = prediction_export(model, "PEP[unclosed")
    mgf = tmp_path / "targets.mgf"
    mgf.write_text("BEGIN IONS\nPEPMASS=500\nCHARGE=2+\nSEQ=PEPTIDE\nEND IONS\n")
    pair = prepare_file_pair(str(path), str(mgf), loader)
    rows = external_helpers.psm_rows(
        "species", pair.predictions, pair.targets, pair.confidence, pair.alphabet, pair.backbone_ids
    )
    assert rows[0]["emitted"]
    assert not rows[0]["is_correct"]
    assert rows[0]["score"] == pytest.approx(0.9)
    assert json.loads(rows[0]["pred_masses"]) == [None]
    output = tmp_path / "psm.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    assert json.loads(pd.read_csv(output).iloc[0]["pred_masses"]) == [None]
    metrics = external_helpers.calculate_metrics(
        pair.predictions,
        pair.targets,
        pair.alphabet,
        metric_names={"test/mass_precision_recall_batched"},
    )["test/mass_precision_recall_batched"]
    assert metrics["pep_precision"] == pytest.approx(0.0)
    assert metrics["aa_recall"] == pytest.approx(0.0)


def test_piprimenovo_preserves_author_composite_terminal_token(tmp_path):
    predictions = tmp_path / "predictions.tsv"
    predictions.write_text("label\tprediction\tscore\nIndex=0,SourceFile=species\t[+43.006-17.027]KPEPTIDE\t0.9\n")

    loaded = _load_piprimenovo_predictions_helper(str(predictions))

    assert loaded is not None
    assert loaded.sequences == ["KPEPTIDE"]
    assert loaded.mods == ["MassShift:+25.979000@Any_N-term"]
    assert loaded.mod_sites == ["0"]
    assert loaded.confidence is not None
    assert loaded.confidence.tolist() == pytest.approx([0.9])
    alphabet = external_helpers.evaluation_alphabet(loaded.mods)
    tokenized = external_helpers.tokenize_sequences(loaded.sequences, loaded.mods, loaded.mod_sites, alphabet=alphabet)
    peptide_tokens = alphabet.remove_special_tokens(tokenized[0])
    assert alphabet.idx_to_mass[peptide_tokens[0].item()] == pytest.approx(25.979)
    assert alphabet.unk_idx not in peptide_tokens
    assert len(peptide_tokens) == len("KPEPTIDE") + 1


def test_prediction_terminal_token_canonicalization_leaves_ground_truth_unchanged():
    strict_sequences, strict_mods, strict_sites, strict_failed = extract_aa_sequence_and_mod_details(
        ["-17.027CPEPTIDE"]
    )
    prediction_sequences, prediction_mods, prediction_sites, prediction_failed = extract_aa_sequence_and_mod_details(
        ["-17.027CPEPTIDE"],
        prediction=True,
    )

    assert strict_sequences == ["CPEPTIDE"]
    assert strict_mods == ["Ammonia-loss@C^Any_N-term"]
    assert strict_sites == ["1"]
    assert strict_failed == [False]
    assert prediction_sequences == ["CPEPTIDE"]
    assert prediction_mods == ["Ammonia-loss@C^Any_N-term"]
    assert prediction_sites == ["1"]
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
        prediction=True,
    )

    assert strict_sequences == [""]
    assert strict_failed == [True]
    assert prediction_sequences == ["APEPTIDE"]
    assert prediction_mods == ["MassShift:-17.027000@Any_N-term"]
    assert prediction_sites == ["0"]
    assert prediction_failed == [False]


def test_prediction_terminal_token_accepts_hyphen_delimiter():
    sequences, mods, sites, failed = extract_aa_sequence_and_mod_details(
        ["-17.027-CPEPTIDE"],
        prediction=True,
    )

    assert sequences == ["CPEPTIDE"]
    assert mods == ["Ammonia-loss@C^Any_N-term"]
    assert sites == ["1"]
    assert failed == [False]


def test_prepare_hdf_ground_truth_keeps_the_authoritative_full_denominator(tmp_path):
    hdf_path = tmp_path / "targets.hdf"
    with h5py.File(hdf_path, "w") as handle:
        precursor = handle.create_group("library/precursor_df")
        precursor.create_dataset("sequence", data=np.asarray([b"PEPTIDE", b"HNSYTCEATHK"]))
        precursor.create_dataset("mods", data=np.asarray([b"", b"Carbamyl@Any_N-term;Carbamidomethyl@C"]))
        precursor.create_dataset("mod_sites", data=np.asarray([b"", b"0;6"]))
        precursor.create_dataset("precursor_mz", data=np.asarray([500.0, 600.0]))
        precursor.create_dataset("charge", data=np.asarray([2, 3]))

    prepared = prepare_hdf_ground_truth(hdf_path)

    assert prepared.sequence == ["PEPTIDE", "HNSYTCEATHK"]
    assert prepared.mods == ["", "Carbamyl@Any_N-term;Carbamidomethyl@C"]
    assert prepared.source_row_excluded.tolist() == [False, False]
    assert prepared.retained_source_rows.tolist() == [0, 1]


def test_hdf_carbamyl_targets_and_predictions_use_one_mass_alphabet(tmp_path):
    sequence = "HNSYTCEATHK"
    mgf_path = tmp_path / "targets.mgf"
    mgf_path.write_text(
        "".join(
            f"BEGIN IONS\nPEPMASS={500 + index}\nCHARGE=2+\nSEQ=[Carbamyl]-HNSYTC[Carbamidomethyl]EATHK\nEND IONS\n"
            for index in range(3)
        )
    )
    hdf_path = tmp_path / "targets.hdf"
    with h5py.File(hdf_path, "w") as handle:
        precursor = handle.create_group("library/precursor_df")
        precursor.create_dataset("sequence", data=np.asarray([sequence.encode()] * 3))
        precursor.create_dataset(
            "mods",
            data=np.asarray([b"Carbamyl@Any_N-term;Carbamidomethyl@C"] * 3),
        )
        precursor.create_dataset("mod_sites", data=np.asarray([b"0;6"] * 3))
        precursor.create_dataset("precursor_mz", data=np.asarray([500.0, 501.0, 502.0]))
        precursor.create_dataset("charge", data=np.asarray([2, 2, 2]))
    predictions = tmp_path / "predictions.mztab"
    predictions.write_text(
        "PSH\tsequence\tPSM_ID\taccession\tunique\tdatabase\tdatabase_version\tsearch_engine\t"
        "search_engine_score[1]\tspectra_ref\n"
        "PSM\t[UNIMOD:5]-HNSYTC[UNIMOD:4]EATHK\t0\tnull\tnull\tnull\tnull\tCasanovo\t0.9\t"
        "ms_run[1]:index=0\n"
        "PSM\tHNSYTC[UNIMOD:4]EATHK\t1\tnull\tnull\tnull\tnull\tCasanovo\t0.8\t"
        "ms_run[1]:index=1\n"
    )

    pair = prepare_file_pair(
        str(predictions),
        str(mgf_path),
        _load_casanovo_predictions_helper,
        target_hdf=hdf_path,
    )
    rows = external_helpers.psm_rows(
        "species", pair.predictions, pair.targets, pair.confidence, pair.alphabet, pair.backbone_ids
    )

    assert [row["is_correct"] for row in rows] == [True, False, False]
    assert [row["emitted"] for row in rows] == [True, True, False]
    assert pair.alphabet.unk_idx not in pair.targets
    for row in rows:
        target_masses = json.loads(row["target_masses"])
        histidine_mass = pair.alphabet.idx_to_mass[pair.alphabet.tok_to_idx["H"]]
        assert target_masses[0] == pytest.approx(histidine_mass + 43.0058, abs=1e-4)
        assert len(target_masses) == len(sequence)


def test_prepare_ground_truth_retains_oov_reference_for_shared_encoding(tmp_path):
    mgf_path = tmp_path / "targets.mgf"
    mgf_path.write_text("BEGIN IONS\nPEPMASS=500\nCHARGE=2+\nSEQ=+43.006PEPTIDE\nEND IONS\n")

    prepared = external_helpers.prepare_ground_truth(str(mgf_path))
    expected, alphabet = encode_reference_annotations(prepared)

    assert prepared.mods == ["Carbamyl@Any_N-term"]
    assert alphabet.unk_idx not in expected


def test_unknown_prediction_residue_fails_instead_of_becoming_an_empty_match():
    prepared = _prepared_reference("PEPTIDE", "", "")

    def loader(_path):
        return LoadedPredictions(
            sequences=["Z"],
            mods=[""],
            mod_sites=[""],
            confidence=None,
            index_addressed=True,
        )

    with pytest.raises(ValueError, match="Predictions encoded as unknown"):
        prepare_file_pair("pred.csv", "unused.mgf", loader, prepared=prepared)


@pytest.mark.parametrize(
    ("modifications", "prediction", "expected_shift"),
    [
        ("Oxidation@M;Carbamyl@M", "M[UNIMOD:35][UNIMOD:5]PEPTIDE", 59.00072827599),
        ("MassShift:+12.345678901@M;MassShift:+0.123456789@M", "M[+12.345678901][+0.123456789]PEPTIDE", 12.469135690),
    ],
)
def test_stacked_reference_modifications_match_one_prediction_site(modifications, prediction, expected_shift):
    prepared = _prepared_reference(
        "MPEPTIDE",
        modifications,
        "1;1",
    )
    sequence, mods, sites, failed = extract_aa_sequence_and_mod_details(
        [prediction],
        prediction=True,
    )

    def loader(_path):
        return LoadedPredictions(
            sequences=sequence,
            mods=mods,
            mod_sites=sites,
            confidence=None,
            index_addressed=True,
        )

    pair = prepare_file_pair("pred.csv", "unused.mgf", loader, prepared=prepared)

    assert failed == [False]
    row = external_helpers.psm_rows("species", pair.predictions, pair.targets, None, pair.alphabet, pair.backbone_ids)[
        0
    ]
    target_masses = json.loads(row["target_masses"])
    prediction_masses = json.loads(row["pred_masses"])
    assert prediction_masses == pytest.approx(target_masses, rel=0, abs=1e-9)
    assert len(target_masses) == len("MPEPTIDE")
    assert target_masses[0] - pair.alphabet.idx_to_mass[pair.alphabet.tok_to_idx["M"]] == pytest.approx(
        expected_shift, rel=0, abs=1e-9
    )
    assert row["is_correct"]


def test_reference_only_local_modification_is_mass_preserved():
    prepared = _prepared_reference("AC", "CoenzymeA@C", "2")

    targets, alphabet = encode_reference_annotations(prepared)

    peptide_tokens = alphabet.remove_special_tokens(targets[0])
    masses = [alphabet.idx_to_mass[token.item()] for token in peptide_tokens]
    assert alphabet.unk_idx not in peptide_tokens
    assert masses[1] - alphabet.idx_to_mass[alphabet.tok_to_idx["C"]] == pytest.approx(765.0996, abs=1e-4)


@pytest.mark.parametrize(
    ("sequence", "mods", "sites", "message"),
    [
        ("MPEPTIDE", "Oxidation@M", "", "modification/site count"),
        ("APEPTIDE", "Oxidation@M", "1", "residue M"),
        ("MPEPTIDE", "Oxidation@M", "99", "outside"),
        ("PEPTIDE", "NotARealModification@P", "1", "Unresolved"),
        ("PEPTIDE", "Unresolved@Any_N-term", "0", "Nonfinite"),
    ],
)
def test_invalid_reference_annotations_fail_loudly(sequence, mods, sites, message):
    prepared = _prepared_reference(sequence, mods, sites)

    with pytest.raises(ValueError, match=message):
        encode_reference_annotations(prepared)


@pytest.mark.parametrize(
    ("modification", "site", "matches"),
    [("Acetyl@Protein_N-term", "0", True), ("Acetyl@K", "1", False)],
)
def test_hdf_alignment_compares_terminal_chemistry_without_losing_localization(tmp_path, modification, site, matches):
    mgf = tmp_path / "targets.mgf"
    mgf.write_text("BEGIN IONS\nPEPMASS=500\nCHARGE=2+\nSEQ=+42.0106KPEPTIDE\nEND IONS\n")
    hdf = tmp_path / "targets.hdf"
    with h5py.File(hdf, "w") as handle:
        group = handle.create_group("library/precursor_df")
        for name, values in {
            "sequence": [b"KPEPTIDE"],
            "mods": [modification.encode()],
            "mod_sites": [site.encode()],
            "charge": [2],
            "precursor_mz": [500.0],
        }.items():
            group.create_dataset(name, data=np.asarray(values))

    if not matches:
        with pytest.raises(ValueError, match="absent from the parsed MGF row order"):
            external_helpers.prepare_ground_truth(str(mgf), target_hdf=hdf)
    else:
        prepared = external_helpers.prepare_ground_truth(str(mgf), target_hdf=hdf)
        assert prepared.retained_source_rows.tolist() == [0]
        assert prepared.sequence == ["KPEPTIDE"]
        assert prepared.mod_sites == ["0"]


@pytest.mark.parametrize("reverse", [False, True])
def test_same_size_hdf_requires_reference_and_spectrum_order(tmp_path, reverse):
    mgf = tmp_path / "targets.mgf"
    mgf.write_text(_TWO_PARSEABLE_MGF)
    hdf = tmp_path / "targets.hdf"
    order = [1, 0] if reverse else [0, 1]
    with h5py.File(hdf, "w") as handle:
        group = handle.create_group("library/precursor_df")
        for name, values in {
            "sequence": [b"PEPTIDE", b"PEPTIDER"],
            "mods": [b"", b""],
            "mod_sites": [b"", b""],
            "charge": [2, 2],
            "precursor_mz": [500.25, 400.2],
        }.items():
            group.create_dataset(name, data=np.asarray(values)[order])
    if reverse:
        with pytest.raises(ValueError):
            external_helpers.prepare_ground_truth(str(mgf), target_hdf=hdf)
    else:
        prepared = external_helpers.prepare_ground_truth(str(mgf), target_hdf=hdf)
        assert prepared.sequence == ["PEPTIDE", "PEPTIDER"]
        assert prepared.retained_source_rows.tolist() == [0, 1]


@pytest.mark.parametrize(
    ("field", "replacement"),
    [("sequence", [b"PEPTIDER", b"PEPTIDER"]), ("charge", [3, 2]), ("precursor_mz", [501.0, 400.2])],
)
def test_same_size_hdf_rejects_different_reference_identity(tmp_path, field, replacement):
    mgf = tmp_path / "targets.mgf"
    mgf.write_text(_TWO_PARSEABLE_MGF)
    fields = {
        "sequence": [b"PEPTIDE", b"PEPTIDER"],
        "mods": [b"", b""],
        "mod_sites": [b"", b""],
        "charge": [2, 2],
        "precursor_mz": [500.25, 400.2],
    }
    fields[field] = replacement
    hdf = tmp_path / "targets.hdf"
    with h5py.File(hdf, "w") as handle:
        group = handle.create_group("library/precursor_df")
        for name, values in fields.items():
            group.create_dataset(name, data=np.asarray(values))
    with pytest.raises(ValueError):
        external_helpers.prepare_ground_truth(str(mgf), target_hdf=hdf)


@pytest.mark.parametrize("indexed", [False, True])
def test_piprimenovo_blank_ctc_cell_is_an_abstention(tmp_path, indexed):
    path = tmp_path / "blank.tsv"
    labels = ["Index=0,SourceFile=test", "Index=1,SourceFile=test"] if indexed else ["first", "second"]
    path.write_text(f"label\tprediction\tscore\n{labels[0]}\t\t0.9\n{labels[1]}\tPEPTIDE\t0.8\n")
    loaded = _load_piprimenovo_predictions_helper(str(path))
    assert loaded.sequences == ["", "PEPTIDE"]
    assert loaded.mods == ["", ""]
    assert loaded.index_addressed == indexed
    assert math.isnan(loaded.confidence[0])
    assert loaded.confidence[1] == pytest.approx(0.8)


@pytest.mark.parametrize("bad_label", ["bad", "Index=bad", "Index=-1", "Index=1.5"])
def test_piprimenovo_malformed_index_does_not_disappear(tmp_path, bad_label):
    path = tmp_path / "bad_index.tsv"
    path.write_text(f"label\tprediction\tscore\nIndex=0,SourceFile=test\tPEPTIDE\t0.9\n{bad_label}\tPEPTIDER\t0.8\n")
    with pytest.raises(ValueError):
        process_piprimenovo_predictions(str(path))


def test_reference_glygly_alias_matches_gg_prediction():
    prepared = _prepared_reference("AK", "GlyGly@K", "2")
    targets, alphabet = encode_reference_annotations(prepared, ["GG@K"])
    prediction = alphabet.encode("AK", "GG@K", "2")
    target = [token for token in targets[0].tolist() if token not in alphabet.special_indices]
    assert target == prediction


@pytest.mark.parametrize(("sequence", "expected"), [("QIK", "QLK"), ("QLK", "QLK"), ("NAA", "NAA"), ("DAA", "DAA")])
def test_backbone_cluster_identity_uses_source_residues(sequence, expected):
    assert external_helpers.source_backbone_id(sequence) == expected


@pytest.mark.parametrize("sequence", ["", "?AA", "N[Deamidated]AA", [1, 2]])
def test_backbone_cluster_identity_rejects_non_source_sequences(sequence):
    with pytest.raises(ValueError, match="Source reference"):
        external_helpers.source_backbone_id(sequence)


def test_explicit_repair_keeps_all_source_rows_and_full_precision_chemistry(repaired_reference_pair, tmp_path):
    fixture = repaired_reference_pair
    # Campaign inputs are byte copies, not files beneath the recorded cell_root.
    staged = tmp_path / "staged"
    staged.mkdir()
    mgf = staged / fixture["mgf"].name
    hdf = staged / fixture["hdf"].name
    mgf.write_bytes(fixture["mgf"].read_bytes())
    hdf.write_bytes(fixture["hdf"].read_bytes())
    prepared = external_helpers.prepare_ground_truth(str(mgf), target_hdf=hdf, reference_repair=fixture["manifest"])
    assert prepared.retained_source_rows.tolist() == [0, 1, 2]
    assert prepared.source_row_excluded.tolist() == [False, False, False]
    assert prepared.mods == ["Glu->pyro-Glu@E^Any_N-term", "MassShift:-29.992806@M", ""]
    tokens, alphabet = encode_reference_annotations(prepared)
    for row, residue, site, shift in ((0, "E", 0, -18.010565), (1, "M", 1, -29.992806)):
        peptide = alphabet.remove_special_tokens(tokens[row]).tolist()
        observed = alphabet.idx_to_mass[peptide[site]] - alphabet.idx_to_mass[alphabet.tok_to_idx[residue]]
        assert observed == pytest.approx(shift, rel=0, abs=1e-6)


def test_repaired_pair_without_explicit_certificate_stays_strict(repaired_reference_pair):
    fixture = repaired_reference_pair
    with pytest.raises(ValueError):
        external_helpers.prepare_ground_truth(str(fixture["mgf"]), target_hdf=fixture["hdf"])
    with pytest.raises(FileNotFoundError):
        external_helpers.prepare_ground_truth(
            str(fixture["mgf"]),
            target_hdf=fixture["hdf"],
            reference_repair=fixture["manifest"].with_name("missing.json"),
        )


@pytest.mark.parametrize("changed", ["mgf", "hdf"])
def test_repair_rejects_pair_semantic_mismatch(repaired_reference_pair, changed):
    fixture = repaired_reference_pair
    if changed == "mgf":
        fixture["mgf"].write_text(fixture["mgf"].read_text().replace("PEPMASS=500", "PEPMASS=501"))
    else:
        with h5py.File(fixture["hdf"], "r+") as handle:
            handle["library/precursor_df/charge"][0] = 4
    with pytest.raises(ValueError):
        external_helpers.prepare_ground_truth(
            str(fixture["mgf"]), target_hdf=fixture["hdf"], reference_repair=fixture["manifest"]
        )


@pytest.mark.parametrize(("field", "value"), [("row", 99), ("new_mods", ""), ("sequence", "APEPTIDE")])
def test_repair_rejects_forged_patch_assertions(repaired_reference_pair, field, value):
    fixture = repaired_reference_pair
    fixture["report"]["patches"][0][field] = value
    fixture["manifest"].write_text(json.dumps(fixture["report"]))
    with pytest.raises(ValueError):
        external_helpers.prepare_ground_truth(
            str(fixture["mgf"]), target_hdf=fixture["hdf"], reference_repair=fixture["manifest"]
        )


@pytest.mark.parametrize("mutation", ["reorder", "shortfall", "undeclared_target", "invalid_annotation"])
def test_repair_preserves_order_count_and_chemistry_checks(repaired_reference_pair, mutation):
    fixture = repaired_reference_pair
    if mutation == "shortfall":
        text = fixture["mgf"].read_text()
        fixture["mgf"].write_text(text[: text.rindex("BEGIN IONS")])
    elif mutation == "reorder":
        text = fixture["mgf"].read_text()
        blocks = text.split("BEGIN IONS")[1:]
        fixture["mgf"].write_text("".join("BEGIN IONS" + block for block in reversed(blocks)))
    else:
        with h5py.File(fixture["hdf"], "r+") as handle:
            group = handle["library/precursor_df"]
            if mutation == "undeclared_target":
                group["sequence"][2] = b"PEPTIDK"
            else:
                group["mods"][0] = b"Oxidation@M"
                fixture["report"]["patches"][0]["new_mods"] = "Oxidation@M"
    fixture["manifest"].write_text(json.dumps(fixture["report"]))
    with pytest.raises(ValueError):
        external_helpers.prepare_ground_truth(
            str(fixture["mgf"]), target_hdf=fixture["hdf"], reference_repair=fixture["manifest"]
        )


def test_repair_cannot_authorize_other_pair_or_unclaimed_chemistry(repaired_reference_pair, tmp_path):
    fixture = repaired_reference_pair
    other_hdf = tmp_path / "other.hdf"
    other_mgf = tmp_path / "other.mgf"
    other_hdf.write_bytes(fixture["hdf"].read_bytes())
    other_mgf.write_bytes(fixture["mgf"].read_bytes())
    for mgf in (fixture["mgf"], other_mgf):
        with pytest.raises(ValueError):
            external_helpers.prepare_ground_truth(str(mgf), target_hdf=other_hdf, reference_repair=fixture["manifest"])


class TestInvalidReferencesFailScoring:
    """Invalid reference chemistry requires repair before metric calculation."""

    def test_unparseable_ground_truth_requires_regeneration(self, tmp_path) -> None:
        mgf_content = textwrap.dedent("""\
            BEGIN IONS
            SEQ=[+invalid_mod]ACDE
            PEPMASS=500.0
            CHARGE=2+
            END IONS
        """)
        mgf_path = tmp_path / "bad_gt.mgf"
        mgf_path.write_text(mgf_content)

        with pytest.raises(ValueError, match="Unparseable MGF reference rows.*regenerate the MGF"):
            prepare_ground_truth(str(mgf_path))


class TestH8CountMismatchRaises:
    """Regression test for H8: prediction/GT count mismatch must raise, not silently skip."""

    def test_process_file_pair_raises_on_count_mismatch(self, tmp_path) -> None:
        """process_file_pair raises ValueError when prediction count != GT count.

        Before the fix the mismatch was only logged and None was returned,
        allowing partial (incomplete) results to appear as if they were correct.
        """
        mgf_content = textwrap.dedent("""\
            BEGIN IONS
            SEQ=ACDE
            PEPMASS=500.0
            CHARGE=2+
            END IONS

            BEGIN IONS
            SEQ=PEPTIDE
            PEPMASS=700.0
            CHARGE=2+
            END IONS
        """)
        mgf_path = tmp_path / "gt.mgf"
        mgf_path.write_text(mgf_content)

        pred_path = tmp_path / "preds.csv"
        pred_path.write_text("")

        def mock_loader(_path: str):
            """Return 3 predictions for a 2-entry GT file."""
            return LoadedPredictions(
                sequences=["ACDE", "PEPTIDE", "EXTRA"],
                mods=["", "", ""],
                mod_sites=["", "", ""],
                confidence=None,
                index_addressed=True,
            )

        with pytest.raises(ValueError, match="Sequence count mismatch"):
            process_file_pair(str(pred_path), str(mgf_path), mock_loader)


class TestH8MissingMgfRaises:
    """Regression test for H8: missing MGF file must raise FileNotFoundError."""

    def test_process_prediction_folder_raises_on_missing_mgf(self, tmp_path) -> None:
        """process_prediction_folder raises FileNotFoundError when the MGF for a prediction file is absent.

        Before the fix, a missing MGF would cause a cryptic downstream error or
        silent data loss; after the fix it raises immediately with an informative message.
        """
        pred_dir = tmp_path / "preds"
        pred_dir.mkdir()
        mgf_dir = tmp_path / "mgf"
        mgf_dir.mkdir()

        (pred_dir / "myspecies.csv").write_text("")

        def mock_loader(_path: str):
            return LoadedPredictions(
                sequences=["ACDE"],
                mods=[""],
                mod_sites=[""],
                confidence=None,
                index_addressed=False,
            )

        with pytest.raises(FileNotFoundError, match="MGF file not found"):
            process_prediction_folder(
                str(pred_dir),
                str(mgf_dir),
                str(tmp_path / "out.csv"),
                ".csv",
                mock_loader,
            )
