from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.metrics import MassPrecisionRecallBatched
from experiments.benchmark import subset_predictions
from experiments.benchmark.registry import ModelSpec
from experiments.benchmark.score_alphanovo_subset import compute_prediction_metrics, prepare_alphanovo_pair
from experiments.benchmark.subset_predictions import (
    ADAPTERS,
    CANONICAL_NINE_SPECIES,
    subset_prediction_cell,
)
from external_model_evals.eval_casanovo_predictions import _load_casanovo_predictions_helper
from external_model_evals.external_model_helpers import prepare_file_pair


def _model(name: str, output_format: str = "csv") -> ModelSpec:
    return ModelSpec(name=name, kind="competitor", tier=1, output_format=output_format, score_sub=None, checkpoint=None)


def _manifest(species: str = "Apis-mellifera") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "species": [species] * 3,
            "mgf_row": [0, 1, 2],
            "hdf_row": [0, pd.NA, 1],
            "hdf_spec_idx": [0, pd.NA, 1],
            "title": ["controller scan=101", "controller scan=102", "controller scan=103"],
            "scan": [101, 102, 103],
            "charge": [2, 2, 2],
            "precursor_mz": [500.0, 600.0, 700.0],
            "retained": [True, False, True],
        }
    )


def _audit(frame: pd.DataFrame) -> pd.Series:
    assert len(frame) == 1
    return frame.iloc[0]


def test_dispatch_table_has_an_explicit_adapter_for_every_model():
    assert set(ADAPTERS) == {
        "AlphaNovo",
        "AdaNovo",
        "Casanovo",
        "ContraNovo",
        "InstaNovo",
        "InstaNovo+",
        "InstaNovo-P",
        "ModaNovo",
        "PiHelixNovo",
        "PiHelixNovo2",
        "PiPrimeNovo",
        "RefineNovo",
        "RNoVA",
    }


def test_alphanovo_maps_hdf_rows_and_keeps_beams_grouped(tmp_path: Path):
    source = tmp_path / "source"
    prediction = source / "Apis-mellifera" / "Apis-mellifera_predictions.csv"
    prediction.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "spec_idx": [20, 10, 10],
            "beam_rank": [0, 1, 0],
            "peptide_prediction": ["LAST", "FIRST-B1", "FIRST-B0"],
        }
    ).to_csv(prediction, index=False)
    destination = tmp_path / "destination"

    manifest = _manifest()
    manifest["hdf_spec_idx"] = [10, pd.NA, 20]
    audit = _audit(subset_prediction_cell(_model("AlphaNovo", "alphanovo"), source, destination, manifest))

    output = destination / "Apis-mellifera" / "Apis-mellifera_predictions.csv"
    frame = pd.read_csv(output)
    assert frame[["spec_idx", "beam_rank"]].to_numpy().tolist() == [[0, 0], [0, 1], [1, 0]]
    assert frame["peptide_prediction"].tolist() == ["FIRST-B0", "FIRST-B1", "LAST"]
    assert audit[["source_rows", "retained_rows", "written_rows", "missing_rows", "status"]].tolist() == [
        2,
        2,
        2,
        0,
        "complete",
    ]


@pytest.fixture
def alphanovo_charge_manifest() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "species": ["Apis-mellifera"] * 6,
            "mgf_row": list(range(6)),
            "hdf_row": list(range(6)),
            "hdf_spec_idx": [90, 20, 70, 10, 40, 60],
            "title": [f"controller scan={index}" for index in range(101, 107)],
            "scan": list(range(101, 107)),
            "sequence": ["A", "R", "D", "N", "E", "G"],
            "charge": [2, 0, 3, 0, 2, 4],
            "precursor_mz": [500.0] * 6,
            "retained": [True, True, False, False, True, True],
        }
    )


@pytest.mark.parametrize("retain_unknown", [True, False])
def test_alphanovo_subsets_dense_native_ids_and_preserves_unknown_charge_denominator(
    tmp_path: Path,
    alphanovo_charge_manifest: pd.DataFrame,
    *,
    retain_unknown: bool,
):
    manifest = alphanovo_charge_manifest
    manifest.loc[1, "retained"] = retain_unknown
    original_manifest = manifest.copy(deep=True)
    source = tmp_path / "source"
    prediction = source / "Apis-mellifera" / "Apis-mellifera_predictions.csv"
    prediction.parent.mkdir(parents=True)
    alphabet = Alphabet()
    source_peptides = ["G", "R", "N", "D", "A", "E"]
    pd.DataFrame(
        {
            "spec_idx": [3, 0, 2, 1, 0, 2],
            "beam_rank": [0, 1, 1, 0, 0, 0],
            "peptide_prediction": [alphabet.encode(peptide, "", "") for peptide in source_peptides],
            "score": [0.9] * 6,
        }
    ).to_csv(prediction, index=False)
    destination = tmp_path / "destination"

    audit = _audit(subset_prediction_cell(_model("AlphaNovo", "alphanovo"), source, destination, manifest))

    output = destination / "Apis-mellifera" / "Apis-mellifera_predictions.csv"
    frame = pd.read_csv(output)
    assert frame[["spec_idx", "beam_rank"]].to_numpy().tolist() == [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0]]
    assert frame["peptide_prediction"].tolist() == [
        str(alphabet.encode(peptide, "", "")) for peptide in ["A", "R", "E", "N", "G"]
    ]
    pd.testing.assert_frame_equal(manifest, original_manifest)
    assert manifest.loc[manifest["charge"].eq(0), "retained"].tolist() == [retain_unknown, False]
    assert audit[["source_rows", "retained_rows", "written_rows", "missing_rows"]].tolist() == [
        4,
        3 + retain_unknown,
        3,
        int(retain_unknown),
    ]

    retained = manifest.loc[manifest["retained"]]
    target_hdf = tmp_path / "target.hdf"
    with h5py.File(target_hdf, "w") as handle:
        group = handle.create_group("library/precursor_df")
        for name, values in {
            "sequence": retained["sequence"].tolist(),
            "mods": [""] * len(retained),
            "mod_sites": [""] * len(retained),
        }.items():
            group.create_dataset(name, data=values, dtype=h5py.string_dtype("utf-8"))
        group["precursor_mz"] = retained["precursor_mz"].to_numpy()
        group["charge"] = retained["charge"].to_numpy()
        group["charge_observed"] = retained["charge"].to_numpy()
        group["spec_idx"] = np.arange(len(retained))

    pair = prepare_alphanovo_pair(output, target_hdf, alphabet)
    metrics = compute_prediction_metrics(pair)
    assert pair.targets.shape[0] == pair.predictions.shape[0] == len(retained)
    assert pair.charge.tolist() == retained["charge"].tolist()
    assert metrics["test/mass_precision_recall_batched_pep_recall"] == pytest.approx(3 / len(retained))
    if retain_unknown:
        assert np.isnan(pair.confidence[1].item())


@pytest.mark.parametrize("charge", [pd.NA, "unknown", -1, 1.5, np.inf])
def test_alphanovo_rejects_invalid_acquisition_charge(tmp_path: Path, charge):
    source = tmp_path / "source.csv"
    pd.DataFrame({"spec_idx": [0], "beam_rank": [0]}).to_csv(source, index=False)
    manifest = _manifest()
    manifest["charge"] = manifest["charge"].astype(object)
    manifest.loc[0, "charge"] = charge
    output = tmp_path / "output.csv"

    with pytest.raises(ValueError, match="explicit nonnegative integral acquisition charges"):
        subset_predictions.subset_alphanovo(source, output, manifest)

    assert not output.exists()


def test_alphanovo_requires_explicit_acquisition_charge(tmp_path: Path):
    source = tmp_path / "source.csv"
    pd.DataFrame({"spec_idx": [0], "beam_rank": [0]}).to_csv(source, index=False)

    with pytest.raises(ValueError, match="missing acquisition charge"):
        subset_predictions.subset_alphanovo(source, tmp_path / "output.csv", _manifest().drop(columns="charge"))


@pytest.mark.parametrize("invalid_index", [4, 40])
def test_alphanovo_rejects_non_native_ids_after_charge_filtering(
    tmp_path: Path,
    alphanovo_charge_manifest: pd.DataFrame,
    invalid_index: int,
):
    source = tmp_path / "source.csv"
    pd.DataFrame({"spec_idx": [invalid_index], "beam_rank": [0]}).to_csv(source, index=False)

    with pytest.raises(ValueError, match="absent from manifest native HDF indices"):
        subset_predictions.subset_alphanovo(source, tmp_path / "output.csv", alphanovo_charge_manifest)


def test_alphanovo_rejects_duplicate_hdf_identity_after_charge_filtering(
    tmp_path: Path,
    alphanovo_charge_manifest: pd.DataFrame,
):
    source = tmp_path / "source.csv"
    pd.DataFrame({"spec_idx": [0], "beam_rank": [0]}).to_csv(source, index=False)
    alphanovo_charge_manifest.loc[4, "hdf_spec_idx"] = 90

    with pytest.raises(ValueError, match="ambiguous manifest hdf_spec_idx"):
        subset_predictions.subset_alphanovo(source, tmp_path / "output.csv", alphanovo_charge_manifest)


@pytest.mark.parametrize("last_hdf_row", [4, 6])
def test_alphanovo_rejects_ambiguous_hdf_order_when_mapping_native_charge_subset(
    tmp_path: Path,
    alphanovo_charge_manifest: pd.DataFrame,
    last_hdf_row: int,
):
    source = tmp_path / "source.csv"
    pd.DataFrame({"spec_idx": [0], "beam_rank": [0]}).to_csv(source, index=False)
    alphanovo_charge_manifest.loc[5, "hdf_row"] = last_hdf_row

    with pytest.raises(ValueError, match="HDF rows must be dense zero-based spectrum positions"):
        subset_predictions.subset_alphanovo(source, tmp_path / "output.csv", alphanovo_charge_manifest)


@pytest.mark.parametrize("model_name", ["AdaNovo", "Casanovo"])
def test_mztab_subsets_charge_known_source_ordinals_without_losing_unavailable_references(
    tmp_path: Path, alphanovo_charge_manifest: pd.DataFrame, model_name: str
):
    source = tmp_path / "source"
    source.mkdir()
    (source / "Apis-mellifera.mztab").write_text(
        "PSH\tsequence\tspectra_ref\n"
        "PSM\tA\tms_run[1]:index=0\n"
        "PSM\tD\tms_run[1]:index=1\n"
        "PSM\tE\tms_run[1]:index=2\n"
        "PSM\tG\tms_run[1]:index=3\n"
    )
    original = alphanovo_charge_manifest.copy(deep=True)

    audit = _audit(
        subset_prediction_cell(_model(model_name, "mztab"), source, tmp_path / "out", alphanovo_charge_manifest)
    )

    _, header, rows = subset_predictions._read_mztab(tmp_path / "out/Apis-mellifera.mztab")
    assert [row[header.index("sequence")] for row in rows] == ["A", "E", "G"]
    assert [row[header.index("spectra_ref")] for row in rows] == [f"ms_run[1]:index={index}" for index in range(3)]
    assert audit[["source_rows", "retained_rows", "written_rows", "missing_rows"]].tolist() == [4, 4, 3, 1]
    pd.testing.assert_frame_equal(alphanovo_charge_manifest, original)


@pytest.mark.parametrize("model_name", ["AdaNovo", "Casanovo"])
def test_mztab_subset_keeps_all_unavailable_target_spectra_in_coverage_audit(
    tmp_path: Path, alphanovo_charge_manifest: pd.DataFrame, model_name: str
):
    source = tmp_path / "source"
    source.mkdir()
    alphanovo_charge_manifest["retained"] = alphanovo_charge_manifest["charge"].eq(0)
    (source / "Apis-mellifera.mztab").write_text(
        "PSH\tsequence\tspectra_ref\n"
        + "".join(f"PSM\t{peptide}\tms_run[1]:index={index}\n" for index, peptide in enumerate(["A", "D", "E", "G"]))
    )

    audit = _audit(
        subset_prediction_cell(_model(model_name, "mztab"), source, tmp_path / "out", alphanovo_charge_manifest)
    )

    _, header, predictions = subset_predictions._read_mztab(tmp_path / "out/Apis-mellifera.mztab")
    assert header == ["PSH", "sequence", "spectra_ref"]
    assert predictions == []
    assert audit[["source_rows", "retained_rows", "written_rows", "missing_rows"]].tolist() == [4, 2, 0, 2]
    assert alphanovo_charge_manifest.loc[alphanovo_charge_manifest["retained"], "charge"].tolist() == [0, 0]


@pytest.mark.parametrize(("model_name", "extension"), [("PiPrimeNovo", "tsv"), ("RefineNovo", "csv")])
@pytest.mark.parametrize("retain_known", [True, False])
def test_positional_subsets_use_only_native_charge_known_spectra(
    tmp_path: Path,
    alphanovo_charge_manifest: pd.DataFrame,
    model_name: str,
    extension: str,
    *,
    retain_known: bool,
):
    source = tmp_path / "source"
    source.mkdir()
    separator = "\t" if extension == "tsv" else ","
    if not retain_known:
        alphanovo_charge_manifest.loc[alphanovo_charge_manifest["charge"].gt(0), "retained"] = False
    alphanovo_charge_manifest.loc[2, ["hdf_row", "hdf_spec_idx"]] = pd.NA
    pd.DataFrame({"title": [f"Index={index}" for index in range(4)], "prediction": ["A", "D", "E", "G"]}).to_csv(
        source / f"Apis-mellifera.{extension}", sep=separator, index=False
    )

    audit = _audit(
        subset_prediction_cell(_model(model_name, extension), source, tmp_path / "out", alphanovo_charge_manifest)
    )

    frame = pd.read_csv(tmp_path / "out" / f"Apis-mellifera.{extension}", sep=separator)
    assert frame["prediction"].tolist() == (["A", "E", "G"] if retain_known else [])
    assert frame["title"].tolist() == (["Index=0", "Index=1", "Index=2"] if retain_known else [])
    assert audit[["retained_rows", "written_rows", "missing_rows"]].tolist() == [
        1 + 3 * retain_known,
        3 * retain_known,
        1,
    ]


@pytest.mark.parametrize("model_name", ["InstaNovo", "InstaNovo+", "InstaNovo-P"])
def test_instanovo_subset_maps_shuffled_native_charge_known_identifiers(
    tmp_path: Path, alphanovo_charge_manifest: pd.DataFrame, model_name: str
):
    source = tmp_path / "source"
    source.mkdir()
    pd.DataFrame(
        {
            "scan_number": [3, 1, 0, 2],
            "spectrum_id": [f"Apis-mellifera:{index}" for index in [3, 1, 0, 2]],
            "prediction_id": list(range(4)),
            "predictions": ["G", "D", "A", "E"],
        }
    ).to_csv(source / "Apis-mellifera.csv", index=False)

    audit = _audit(subset_prediction_cell(_model(model_name), source, tmp_path / "out", alphanovo_charge_manifest))

    frame = pd.read_csv(tmp_path / "out/Apis-mellifera.csv")
    assert frame["predictions"].tolist() == ["A", "E", "G"]
    assert frame["scan_number"].tolist() == frame["prediction_id"].tolist() == [0, 1, 2]
    assert frame["spectrum_id"].tolist() == [f"Apis-mellifera:{index}" for index in range(3)]
    assert audit[["retained_rows", "written_rows", "missing_rows"]].tolist() == [4, 3, 1]


def test_contranovo_subset_joins_the_dense_titles_from_charge_known_native_staging(
    tmp_path: Path, alphanovo_charge_manifest: pd.DataFrame
):
    source = tmp_path / "source"
    source.mkdir()
    pd.DataFrame(
        {"spectrum_id": [f"Index={index}" for index in [3, 1, 0, 2]], "prediction": ["G", "D", "A", "E"]}
    ).to_csv(source / "Apis-mellifera.csv", index=False)

    audit = _audit(subset_prediction_cell(_model("ContraNovo"), source, tmp_path / "out", alphanovo_charge_manifest))

    frame = pd.read_csv(tmp_path / "out/Apis-mellifera.csv")
    assert frame["prediction"].tolist() == ["A", "E", "G"]
    assert frame["spectrum_id"].tolist() == ["Index=0", "Index=1", "Index=2"]
    assert audit[["retained_rows", "written_rows", "missing_rows"]].tolist() == [4, 3, 1]


@pytest.mark.parametrize("model_name", ["PiHelixNovo", "PiHelixNovo2"])
def test_helix_converted_subset_uses_charge_known_positions(
    tmp_path: Path, alphanovo_charge_manifest: pd.DataFrame, model_name: str
):
    source = tmp_path / "source"
    source.mkdir()
    score_column = "log_probs" if model_name == "PiHelixNovo" else "score"
    pd.DataFrame(
        {"title": [f"Index={index}" for index in range(4)], "prediction": ["A", "D", "E", "G"], score_column: 0.9}
    ).to_csv(source / "Apis-mellifera.csv", index=False)

    audit = _audit(subset_prediction_cell(_model(model_name), source, tmp_path / "out", alphanovo_charge_manifest))

    frame = pd.read_csv(tmp_path / "out/Apis-mellifera.csv")
    assert frame["prediction"].tolist() == ["A", "E", "G"]
    assert frame["title"].tolist() == ["Index=0", "Index=1", "Index=2"]
    assert audit[["retained_rows", "written_rows", "missing_rows"]].tolist() == [4, 3, 1]


@pytest.mark.parametrize("retain_unknown", [True, False])
def test_modanovo_derived_predictions_score_against_the_full_target_reference(
    tmp_path: Path, alphanovo_charge_manifest: pd.DataFrame, *, retain_unknown: bool
):
    manifest = alphanovo_charge_manifest
    manifest.loc[1, "retained"] = retain_unknown
    original = manifest.copy(deep=True)
    source = tmp_path / "source"
    source.mkdir()
    known = manifest.loc[manifest["charge"].gt(0)]
    header = "PSH\tsequence\tPSM_ID\tspectra_ref\topt_title\tcharge\texp_mass_to_charge\tidx\tsearch_engine_score[1]\n"
    lines = [
        f"PSM\t{row.sequence}\t{index}\tApis-mellifera.mgf\tIndex={index}\t{row.charge}\t{row.precursor_mz}\t{index}\t0.9\n"
        for index, row in enumerate(known.itertuples())
    ]
    (source / "Apis-mellifera.mztab").write_text(header + "".join(lines))

    audit = _audit(subset_prediction_cell(_model("ModaNovo", "mztab"), source, tmp_path / "out", manifest))

    prediction_path = tmp_path / "out/Apis-mellifera.mztab"
    _, columns, predictions = subset_predictions._read_mztab(prediction_path)
    retained = manifest.loc[manifest["retained"]]
    target_titles = (
        ["Index=0", "Index=1", "Index=2"]
        if retain_unknown
        else ["controller scan=101", "controller scan=105", "controller scan=106"]
    )
    assert [prediction[columns.index("opt_title")] for prediction in predictions] == target_titles
    assert [prediction[columns.index("idx")] for prediction in predictions] == ["0", "1", "2"]
    target_mgf = tmp_path / "Apis-mellifera.mgf"
    target_mgf.write_text(
        "".join(
            f"BEGIN IONS\nTITLE={row.title}\nSCANS={index}\nPEPMASS={row.precursor_mz}\nCHARGE={row.charge}+\n"
            f"RTINSECONDS=1\nSEQ={row.sequence}\n100 10\nEND IONS\n"
            for index, row in enumerate(retained.itertuples())
        )
    )

    pair = prepare_file_pair(str(prediction_path), str(target_mgf), _load_casanovo_predictions_helper)
    metric = MassPrecisionRecallBatched(pair.alphabet)
    metric.update(pair.predictions, pair.targets)
    assert len(pair.predictions) == len(pair.targets) == len(retained)
    assert pair.charge.tolist() == retained["charge"].tolist()
    assert metric.compute()["pep_recall"].item() == pytest.approx(3 / len(retained))
    if retain_unknown:
        assert np.isnan(pair.confidence[1].item())
    assert audit[["retained_rows", "written_rows", "missing_rows"]].tolist() == [
        3 + retain_unknown,
        3,
        int(retain_unknown),
    ]
    pd.testing.assert_frame_equal(manifest, original)


@pytest.mark.parametrize("charge", [pd.NA, "unknown", -1, 1.5, np.inf])
def test_competitor_subsetting_requires_valid_acquisition_charges(tmp_path: Path, charge):
    source = tmp_path / "source"
    source.mkdir()
    manifest = _manifest()
    manifest["charge"] = manifest["charge"].astype(object)
    manifest.loc[1, "charge"] = charge

    with pytest.raises(ValueError, match="explicit nonnegative integral acquisition charges"):
        subset_prediction_cell(_model("Casanovo", "mztab"), source, tmp_path / "out", manifest)

    assert not (tmp_path / "out").exists()


def test_competitor_subsetting_requires_explicit_acquisition_charge(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()

    with pytest.raises(ValueError, match="missing acquisition charge"):
        subset_prediction_cell(
            _model("Casanovo", "mztab"), source, tmp_path / "out", _manifest().drop(columns="charge")
        )


def test_mztab_rewrites_indices_without_inserting_missing_predictions(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "Apis-mellifera.mztab").write_text(
        "MTD\tmzTab-version\t1.0.0\n"
        "PSH\tsequence\tspectra_ref\tsearch_engine_score[1]\n"
        "PSM\tLAST\tms_run[1]:index=2\t0.8\n"
    )
    destination = tmp_path / "destination"

    audit = _audit(subset_prediction_cell(_model("Casanovo", "mztab"), source, destination, _manifest()))

    text = (destination / "Apis-mellifera.mztab").read_text()
    assert "index=1" in text
    assert "index=2" not in text
    assert "FIRST" not in text
    assert audit[["written_rows", "missing_rows", "status"]].tolist() == [1, 1, "partial"]


def test_mztab_duplicate_index_is_ambiguous(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "Apis-mellifera.mztab").write_text(
        "PSH\tsequence\tspectra_ref\nPSM\tONE\tms_run[1]:index=0\nPSM\tTWO\tms_run[1]:index=0\n"
    )

    with pytest.raises(ValueError, match="ambiguous"):
        subset_prediction_cell(_model("AdaNovo", "mztab"), source, tmp_path / "out", _manifest())


def test_modanovo_subsets_by_title_when_a_source_prediction_is_missing(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "Apis-mellifera.mztab").write_text(
        "PSH\tsequence\tPSM_ID\tspectra_ref\topt_title\tcharge\texp_mass_to_charge\tidx\n"
        "PSM\tFIRST\t101\tApis-mellifera.mgf\tcontroller scan=101\t2\t500.0\t0\n"
        "PSM\tLAST\t103\tApis-mellifera.mgf\tcontroller scan=101\t2\t700.0\t1\n"
    )

    manifest = _manifest()
    manifest.loc[2, "title"] = "controller scan=101"
    audit = _audit(subset_prediction_cell(_model("ModaNovo", "mztab"), source, tmp_path / "out", manifest))

    _, header, rows = subset_predictions._read_mztab(tmp_path / "out" / "Apis-mellifera.mztab")
    columns = {name: index for index, name in enumerate(header)}
    assert [row[columns["sequence"]] for row in rows] == ["FIRST", "LAST"]
    assert [row[columns["idx"]] for row in rows] == ["0", "1"]
    assert [row[columns["spectra_ref"]] for row in rows] == ["Apis-mellifera.mgf"] * 2
    assert [row[columns["PSM_ID"]] for row in rows] == ["101", "103"]
    assert [row[columns["opt_title"]] for row in rows] == ["controller scan=101", "controller scan=101"]
    assert audit[["source_rows", "retained_rows", "written_rows", "status"]].tolist() == [2, 2, 2, "complete"]


def test_modanovo_requires_dense_zero_based_idx(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "Apis-mellifera.mztab").write_text(
        "PSH\tsequence\tspectra_ref\topt_title\tcharge\texp_mass_to_charge\tidx\n"
        "PSM\tFIRST\tApis-mellifera.mgf\tcontroller scan=101\t2\t500.0\t0\n"
        "PSM\tDUPLICATE\tApis-mellifera.mgf\tcontroller scan=102\t2\t600.0\t0\n"
    )

    with pytest.raises(ValueError, match="dense zero-based prediction row order"):
        subset_prediction_cell(_model("ModaNovo", "mztab"), source, tmp_path / "out", _manifest())


def test_instanovo_joins_scan_number_and_rewrites_dense_scan(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    pd.DataFrame(
        {
            "scan_number": [2],
            "spectrum_id": ["Apis-mellifera:2"],
            "prediction_id": [0],
            "predictions": ["LAST"],
        }
    ).to_csv(source / "Apis-mellifera.csv", index=False)

    audit = _audit(subset_prediction_cell(_model("InstaNovo"), source, tmp_path / "out", _manifest()))

    frame = pd.read_csv(tmp_path / "out" / "Apis-mellifera.csv")
    assert frame["scan_number"].tolist() == [1]
    assert frame["spectrum_id"].tolist() == ["Apis-mellifera:1"]
    assert frame["prediction_id"].tolist() == [0]
    assert frame["predictions"].tolist() == ["LAST"]
    assert audit[["written_rows", "missing_rows", "status"]].tolist() == [1, 1, "partial"]


@pytest.mark.parametrize(
    ("spectrum_id", "prediction_id", "message"),
    [
        ("Apis-mellifera:1", 0, "spectrum_id.*scan_number"),
        ("Apis-mellifera:2", 7, "prediction_id.*row"),
    ],
)
def test_instanovo_validates_identifier_contract(
    tmp_path: Path,
    spectrum_id: str,
    prediction_id: int,
    message: str,
):
    source = tmp_path / "source"
    source.mkdir()
    pd.DataFrame(
        {
            "scan_number": [2],
            "spectrum_id": [spectrum_id],
            "prediction_id": [prediction_id],
            "predictions": ["LAST"],
        }
    ).to_csv(source / "Apis-mellifera.csv", index=False)

    with pytest.raises(ValueError, match=message):
        subset_prediction_cell(_model("InstaNovo"), source, tmp_path / "out", _manifest())


@pytest.mark.parametrize("relationship", ["same", "destination_nested", "source_nested"])
def test_preflight_rejects_overlapping_source_and_destination(tmp_path: Path, relationship: str):
    if relationship == "same":
        source = destination = tmp_path / "cell"
    elif relationship == "destination_nested":
        source = tmp_path / "cell"
        destination = source / "derived"
    else:
        destination = tmp_path / "cell"
        source = destination / "source"
    source.mkdir(parents=True, exist_ok=True)
    prediction = source / "Apis-mellifera.mztab"
    prediction.write_text("PSH\tsequence\tspectra_ref\nPSM\tLAST\tms_run[1]:index=2\n")
    original = prediction.read_bytes()

    with pytest.raises(ValueError, match="overlap"):
        subset_prediction_cell(_model("Casanovo", "mztab"), source, destination, _manifest())

    assert prediction.read_bytes() == original


def test_preflight_rejects_stale_destination_before_writing_any_species(tmp_path: Path):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    for species in ("Apis-mellifera", "Vigna-mungo"):
        (source / f"{species}.mztab").write_text("PSH\tsequence\tspectra_ref\nPSM\tLAST\tms_run[1]:index=2\n")
    stale = destination / "Vigna-mungo.mztab"
    stale.write_text("stale complete output\n")
    manifest = pd.concat([_manifest("Apis-mellifera"), _manifest("Vigna-mungo")], ignore_index=True)

    with pytest.raises(ValueError, match="clean destination"):
        subset_prediction_cell(_model("Casanovo", "mztab"), source, destination, manifest)

    assert not (destination / "Apis-mellifera.mztab").exists()
    assert stale.read_text() == "stale complete output\n"


@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
def test_preflight_rejects_destination_alias_to_source(tmp_path: Path, link_kind: str):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    prediction = source / "Apis-mellifera.mztab"
    prediction.write_text("PSH\tsequence\tspectra_ref\nPSM\tLAST\tms_run[1]:index=2\n")
    alias = destination / "stale.mztab"
    if link_kind == "symlink":
        alias.symlink_to(prediction)
    else:
        alias.hardlink_to(prediction)

    with pytest.raises(ValueError, match="clean destination"):
        subset_prediction_cell(_model("Casanovo", "mztab"), source, destination, _manifest())


def test_scan_bearing_csv_title_raises_when_manifest_scan_is_ambiguous(tmp_path: Path):
    manifest = _manifest()
    manifest.loc[2, "scan"] = 101
    source = tmp_path / "source"
    source.mkdir()
    pd.DataFrame({"spectrum_id": ["other scan=101"], "prediction": ["X"]}).to_csv(
        source / "Apis-mellifera.csv", index=False
    )

    with pytest.raises(ValueError, match="ambiguous"):
        subset_prediction_cell(_model("ContraNovo"), source, tmp_path / "out", manifest)


def test_scan_bearing_csv_uses_exact_rowwise_alignment_when_titles_repeat(tmp_path: Path):
    manifest = _manifest()
    manifest.loc[2, "title"] = "controller scan=101"
    manifest.loc[2, "scan"] = 101
    source = tmp_path / "source"
    source.mkdir()
    pd.DataFrame(
        {
            "spectrum_id": manifest["title"],
            "prediction": ["FIRST", "DROP", "LAST"],
        }
    ).to_csv(source / "Apis-mellifera.csv", index=False)

    audit = _audit(subset_prediction_cell(_model("ContraNovo"), source, tmp_path / "out", manifest))

    frame = pd.read_csv(tmp_path / "out" / "Apis-mellifera.csv")
    assert frame["prediction"].tolist() == ["FIRST", "LAST"]
    assert frame["spectrum_id"].tolist() == ["controller scan=0", "controller scan=1"]
    assert audit[["source_rows", "written_rows", "status"]].tolist() == [3, 2, "complete"]


def test_scan_bearing_csv_prefers_unique_full_title_when_scans_collide(tmp_path: Path):
    manifest = _manifest()
    manifest.loc[2, "scan"] = 101
    source = tmp_path / "source"
    source.mkdir()
    pd.DataFrame(
        {"spectrum_id": ["controller scan=101", "controller scan=103"], "prediction": ["FIRST", "LAST"]}
    ).to_csv(source / "Apis-mellifera.csv", index=False)

    subset_prediction_cell(_model("ContraNovo"), source, tmp_path / "out", manifest)

    assert pd.read_csv(tmp_path / "out" / "Apis-mellifera.csv")["prediction"].tolist() == ["FIRST", "LAST"]


@pytest.mark.parametrize(("model_name", "extension"), [("PiPrimeNovo", "tsv"), ("RefineNovo", "csv")])
def test_file_order_adapters_select_retained_positions(tmp_path: Path, model_name: str, extension: str):
    source = tmp_path / "source"
    source.mkdir()
    separator = "\t" if extension == "tsv" else ","
    identifier = "label" if extension == "tsv" else "title"
    pd.DataFrame(
        {
            identifier: [f"Index={index},SourceFile=Apis-mellifera" for index in range(3)],
            "prediction": ["FIRST", "DROP", "LAST"],
            "score": [1.0, 0.5, 0.8],
        }
    ).to_csv(source / f"Apis-mellifera.{extension}", sep=separator, index=False)

    audit = _audit(subset_prediction_cell(_model(model_name, extension), source, tmp_path / "out", _manifest()))

    frame = pd.read_csv(tmp_path / "out" / f"Apis-mellifera.{extension}", sep=separator)
    assert frame["prediction"].tolist() == ["FIRST", "LAST"]
    assert frame[identifier].tolist() == [
        "Index=0,SourceFile=Apis-mellifera",
        "Index=1,SourceFile=Apis-mellifera",
    ]
    assert audit["status"] == "complete"


def test_pihelix_subsets_complete_converted_csv(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    pd.DataFrame(
        {
            "title": ["controller scan=101", "controller scan=102", "controller scan=103"],
            "prediction": ["FIRST", "DROP", "LAST"],
            "score": [0.9, 0.8, 0.7],
        }
    ).to_csv(source / "Apis-mellifera.csv", index=False)

    subset_prediction_cell(_model("PiHelixNovo"), source, tmp_path / "out", _manifest())

    frame = pd.read_csv(tmp_path / "out" / "Apis-mellifera.csv")
    assert frame["prediction"].tolist() == ["FIRST", "LAST"]


@pytest.mark.parametrize(
    ("model_name", "title_column", "score_column"),
    [("PiHelixNovo", "title", "log_probs"), ("PiHelixNovo2", "title", "score"), ("ContraNovo", "spectrum_id", "score")],
)
@pytest.mark.parametrize("positions", [[0, 1, 2], [2, 0, 1]])
@pytest.mark.parametrize("titles_manifest_unique", [True, False])
def test_converted_csv_maps_dense_indices_instead_of_source_order(
    tmp_path: Path,
    model_name: str,
    title_column: str,
    score_column: str,
    positions: list[int],
    *,
    titles_manifest_unique: bool,
):
    source = tmp_path / "source"
    source.mkdir()
    peptides = ["FIRST", "DROP", "LAST"]
    scores = [0.9, 0.8, 0.7]
    pd.DataFrame(
        {
            title_column: [f"Index={position},SourceFile=Apis-mellifera" for position in positions],
            "prediction": [peptides[position] for position in positions],
            score_column: [scores[position] for position in positions],
        }
    ).to_csv(source / "Apis-mellifera.csv", index=False)

    manifest = _manifest()
    if not titles_manifest_unique:
        manifest.loc[2, "title"] = manifest.loc[0, "title"]
    audit = _audit(subset_prediction_cell(_model(model_name), source, tmp_path / "out", manifest))

    frame = pd.read_csv(tmp_path / "out/Apis-mellifera.csv")
    assert frame["prediction"].tolist() == ["FIRST", "LAST"]
    assert frame[score_column].tolist() == [0.9, 0.7]
    assert frame[title_column].tolist() == [
        "Index=0,SourceFile=Apis-mellifera",
        "Index=1,SourceFile=Apis-mellifera",
    ]
    assert audit[["source_rows", "written_rows", "missing_rows", "status"]].tolist() == [3, 2, 0, "complete"]


@pytest.mark.parametrize(
    ("titles", "message"),
    [
        (["Index=0,SourceFile=A", "Index=0,SourceFile=B", "Index=2,SourceFile=C"], "ambiguous native MGF Index"),
        (["Index=0", "Index=2"], "cover every native MGF position"),
        (["Index=0", "Index=1", "Index=3"], "cover every native MGF position"),
        (["Index=0", "other scan=102", "Index=2"], "Index for every native spectrum"),
        (["Index=0", "Index=1.5", "Index=2"], "Index for every native spectrum"),
        (["Index=0", "Index=1", "Index=-1"], "Index for every native spectrum"),
    ],
)
def test_converted_csv_rejects_incomplete_or_ambiguous_dense_indices(tmp_path: Path, titles: list[str], message: str):
    source = tmp_path / "source"
    source.mkdir()
    pd.DataFrame({"title": titles, "prediction": ["PEPTIDE"] * len(titles), "score": 0.9}).to_csv(
        source / "Apis-mellifera.csv", index=False
    )

    with pytest.raises(ValueError, match=message):
        subset_prediction_cell(_model("PiHelixNovo2"), source, tmp_path / "out", _manifest())

    assert not (tmp_path / "out/Apis-mellifera.csv").exists()


def test_pihelix_uses_converted_csv_when_native_artifacts_are_also_present(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "Apis-mellifera_denovo.txt").write_text(
        "Index=0,SourceFile=Apis-mellifera\tFIRST\t0.9\n"
        "Index=1,SourceFile=Apis-mellifera\tDROP\t0.8\n"
        "Index=2,SourceFile=Apis-mellifera\tLAST\t0.7\n"
    )
    pd.DataFrame(
        {
            "title": ["controller scan=101", "controller scan=102", "controller scan=103"],
            "prediction": ["CSV-FIRST", "CSV-DROP", "CSV-LAST"],
            "score": [0.9, 0.8, 0.7],
        }
    ).to_csv(source / "Apis-mellifera.csv", index=False)
    pd.DataFrame(
        {
            "title": ["controller scan=101", "controller scan=102", "controller scan=103"],
            "prediction": ["OTHER-FIRST", "OTHER-DROP", "OTHER-LAST"],
            "score": [0.9, 0.8, 0.7],
        }
    ).to_csv(source / "Other-species.csv", index=False)
    manifest = pd.concat([_manifest(), _manifest("Other-species")], ignore_index=True)

    audit = subset_prediction_cell(_model("PiHelixNovo"), source, tmp_path / "out", manifest)

    assert set(audit.loc[audit["status"].eq("complete"), "species"]) == {"Apis-mellifera", "Other-species"}
    assert pd.read_csv(tmp_path / "out" / "Apis-mellifera.csv")["prediction"].tolist() == ["CSV-FIRST", "CSV-LAST"]
    assert pd.read_csv(tmp_path / "out" / "Other-species.csv")["prediction"].tolist() == [
        "OTHER-FIRST",
        "OTHER-LAST",
    ]


def test_modanovo_missing_retained_title_marks_partial_and_writes_safe_rows(tmp_path: Path):
    manifest = pd.DataFrame(
        {
            "species": ["Vigna-mungo"] * 3,
            "mgf_row": [0, 1, 2],
            "hdf_row": [0, 1, 2],
            "hdf_spec_idx": [0, 1, 2],
            "title": ["scan=1", "scan=2", "scan=3"],
            "scan": [1, 2, 3],
            "charge": [2, 2, 2],
            "precursor_mz": [500.0, 600.0, 700.0],
            "retained": [True, False, True],
        }
    )
    source = tmp_path / "source"
    source.mkdir()
    (source / "Vigna-mungo.mztab").write_text(
        "PSH\tsequence\tspectra_ref\topt_title\tcharge\texp_mass_to_charge\tidx\n"
        "PSM\tFIRST\tVigna-mungo.mgf\tscan=1\t2\t500.0\t0\n"
    )

    audit = _audit(subset_prediction_cell(_model("ModaNovo", "mztab"), source, tmp_path / "out", manifest))

    assert audit[["written_rows", "missing_rows", "status"]].tolist() == [1, 1, "partial"]
    assert (tmp_path / "out" / "Vigna-mungo.mztab").exists()


def test_rnova_supports_any_species_set_and_requires_exact_positional_counts(tmp_path: Path):
    manifest = _manifest()
    source = tmp_path / "source"
    source.mkdir()
    pd.DataFrame({"sequence": ["FIRST", "DROP", "LAST"]}).to_csv(source / "Apis-mellifera.csv", index=False)

    audit = subset_prediction_cell(_model("RNoVA"), source, tmp_path / "out", manifest)

    assert len(audit) == 1
    assert audit.iloc[0]["status"] == "complete"
    assert (tmp_path / "out" / "Apis-mellifera.csv").exists()


def test_rnova_marks_wrong_count_unavailable_while_writing_safe_species(tmp_path: Path):
    species = sorted(CANONICAL_NINE_SPECIES)
    manifest = pd.concat([_manifest(name) for name in species], ignore_index=True)
    source = tmp_path / "source"
    source.mkdir()
    pd.DataFrame({"sequence": ["FIRST", "DROP", "LAST"]}).to_csv(source / f"{species[0]}.csv", index=False)
    pd.DataFrame({"sequence": ["TRUNCATED"]}).to_csv(source / f"{species[1]}.csv", index=False)

    audit = subset_prediction_cell(_model("RNoVA"), source, tmp_path / "out", manifest).set_index("species")

    assert audit.loc[species[0], "status"] == "complete"
    assert audit.loc[species[1], "status"] == "unavailable"
    assert (tmp_path / "out" / f"{species[0]}.csv").exists()
    assert not (tmp_path / "out" / f"{species[1]}.csv").exists()


def test_rnova_never_reads_backup_directory(tmp_path: Path):
    manifest = pd.concat([_manifest(species) for species in sorted(CANONICAL_NINE_SPECIES)], ignore_index=True)
    source = tmp_path / "RNoVA_b128_backup"
    source.mkdir()

    with pytest.raises(ValueError, match="backup"):
        subset_prediction_cell(_model("RNoVA"), source, tmp_path / "out", manifest)


@pytest.mark.parametrize("link_kind", ["directory", "candidate"])
def test_rnova_rejects_symlinks_resolving_into_backup(tmp_path: Path, link_kind: str):
    manifest = pd.concat([_manifest(species) for species in sorted(CANONICAL_NINE_SPECIES)], ignore_index=True)
    backup = tmp_path / "RNoVA_b128_backup"
    backup.mkdir()
    if link_kind == "directory":
        source = tmp_path / "innocent_source"
        source.symlink_to(backup, target_is_directory=True)
    else:
        source = tmp_path / "innocent_source"
        source.mkdir()
        target = backup / f"{sorted(CANONICAL_NINE_SPECIES)[0]}.csv"
        pd.DataFrame({"sequence": ["FIRST", "DROP", "LAST"]}).to_csv(target, index=False)
        (source / target.name).symlink_to(target)

    with pytest.raises(ValueError, match="backup"):
        subset_prediction_cell(_model("RNoVA"), source, tmp_path / "out", manifest)
