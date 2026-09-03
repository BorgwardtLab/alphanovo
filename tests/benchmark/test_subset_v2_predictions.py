from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from experiments.benchmark import subset_v2_predictions
from experiments.benchmark.registry import ModelSpec
from experiments.benchmark.subset_v2_predictions import (
    ADAPTERS,
    CANONICAL_NINE_SPECIES,
    subset_prediction_cell,
)


def _model(name: str, output_format: str = "csv") -> ModelSpec:
    return ModelSpec(name, "competitor", 1, output_format, None, None, None)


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
    assert audit["source_sha256"] == hashlib.sha256(prediction.read_bytes()).hexdigest()
    assert audit["output_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()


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

    _, header, rows = subset_v2_predictions._read_mztab(tmp_path / "out" / "Apis-mellifera.mztab")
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

    with pytest.raises(ValueError, match="aliases source"):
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


def test_pihelix_uses_headerless_native_text_without_dropping_first_row(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "Apis-mellifera_denovo.txt").write_text(
        "Index=0,SourceFile=Apis-mellifera\tFIRST\t0.9\n"
        "Index=1,SourceFile=Apis-mellifera\tDROP\t0.8\n"
        "Index=2,SourceFile=Apis-mellifera\tLAST\t0.7\n"
    )

    subset_prediction_cell(_model("PiHelixNovo"), source, tmp_path / "out", _manifest())

    frame = pd.read_csv(tmp_path / "out" / "Apis-mellifera.csv")
    assert frame["prediction"].tolist() == ["FIRST", "LAST"]
    assert frame["title"].tolist() == [
        "Index=0,SourceFile=Apis-mellifera",
        "Index=1,SourceFile=Apis-mellifera",
    ]


def test_pihelix_falls_back_to_complete_converted_csv(tmp_path: Path):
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


def test_pihelix_prefers_native_per_species_without_hiding_other_converted_species(tmp_path: Path):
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
    assert pd.read_csv(tmp_path / "out" / "Apis-mellifera.csv")["prediction"].tolist() == ["FIRST", "LAST"]
    assert pd.read_csv(tmp_path / "out" / "Other-species.csv")["prediction"].tolist() == [
        "OTHER-FIRST",
        "OTHER-LAST",
    ]


def test_pihelix2_subsets_native_eleven_field_rows(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    rows = [f"scan={index + 10}\tF\t0.1\tR\t0.2\tF2\t0.3\tR2\t0.4\tP{index}\t0.9" for index in range(3)]
    (source / "Apis-mellifera_denovo.txt").write_text("\n".join(rows) + "\n")

    subset_prediction_cell(_model("PiHelixNovo2"), source, tmp_path / "out", _manifest())

    frame = pd.read_csv(tmp_path / "out" / "Apis-mellifera.csv")
    assert frame[["title", "prediction"]].to_numpy().tolist() == [["scan=0", "P0"], ["scan=1", "P2"]]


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
