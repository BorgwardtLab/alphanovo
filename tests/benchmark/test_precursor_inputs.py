import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from alphabase.spectral_library.flat import SpecLibFlat
from typer.testing import CliRunner

from alphanovo.dataset.collate import Collator
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.model.alphanovo import AlphaNovo
from experiments.benchmark.precursor_inputs import app, stage_hdf, validate_hdf, validate_reference_hdf


@pytest.fixture
def acquisition_hdf(tmp_path: Path) -> Path:
    path = tmp_path / "spectra.hdf"
    with h5py.File(path, "w") as handle:
        group = handle.create_group("library/precursor_df")
        group["precursor_mz"] = [999.0]
        group["precursor_mz_observed"] = [500.2]
        group["charge_observed"] = [2.0]
        group["charge"] = [2]
    return path


def test_theoretical_mass_cannot_override_valid_acquisition_input(acquisition_hdf: Path) -> None:
    assert CliRunner().invoke(app, ["validate", str(acquisition_hdf)]).exit_code == 0


@pytest.mark.parametrize("field", ["precursor_mz_observed", "charge_observed"])
def test_missing_acquisition_field_refuses_search_field_fallback(acquisition_hdf: Path, field: str) -> None:
    with h5py.File(acquisition_hdf, "r+") as handle:
        del handle[f"library/precursor_df/{field}"]
    with pytest.raises(ValueError, match="missing acquisition fields"):
        validate_hdf(acquisition_hdf)


def test_search_assigned_charge_is_rejected_before_native_inference(acquisition_hdf: Path) -> None:
    with h5py.File(acquisition_hdf, "r+") as handle:
        handle["library/precursor_df/charge"][:] = [3]
    with pytest.raises(ValueError, match="model charge differs from acquisition charge"):
        validate_hdf(acquisition_hdf)


def test_all_unavailable_source_does_not_run_native_inference(acquisition_hdf: Path, tmp_path: Path) -> None:
    with h5py.File(acquisition_hdf, "r+") as handle:
        handle["library/precursor_df/charge_observed"][:] = [0]
        handle["library/precursor_df/charge"][:] = [0]
    destination = tmp_path / "native.hdf"
    with pytest.raises(ValueError, match="no known acquisition charge"):
        stage_hdf(acquisition_hdf, destination)
    assert not destination.exists()


@pytest.fixture
def window_reference(tmp_path: Path) -> Path:
    path = tmp_path / "window_reference.hdf"
    with h5py.File(path, "w") as handle:
        precursor = handle.create_group("library/precursor_df")
        for name, values in {
            "precursor_mz_observed": [500.2, 600.3, 700.4],
            "charge_observed": [2, 0, 3],
            "charge": [2, 0, 3],
            "isolation_window_target_mz": [500.0, np.nan, 700.0],
            "isolation_window_lower_offset": [0.5, np.nan, 0.5],
            "isolation_window_upper_offset": [0.75, np.nan, 0.75],
        }.items():
            precursor[name] = values
    return path


def test_window_reference_validation_preserves_unknown_charge_denominator(window_reference):
    counts = validate_reference_hdf(window_reference, precursor_match_mode="window")

    assert counts == {"reference_spectra": 3, "native_spectra": 2, "unavailable_spectra": 1}


@pytest.mark.parametrize(
    "field", ["isolation_window_target_mz", "isolation_window_lower_offset", "isolation_window_upper_offset"]
)
def test_window_reference_requires_every_acquisition_window_field(window_reference, field):
    with h5py.File(window_reference, "r+") as handle:
        del handle[f"library/precursor_df/{field}"]

    with pytest.raises(ValueError, match="missing acquisition isolation-window fields"):
        validate_reference_hdf(window_reference, precursor_match_mode="window")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("isolation_window_target_mz", np.nan),
        ("isolation_window_lower_offset", -1),
        ("isolation_window_upper_offset", np.inf),
        ("isolation_window_lower_offset", 501),
    ],
)
def test_window_reference_rejects_invalid_windows_for_known_charge(window_reference, field, value):
    with h5py.File(window_reference, "r+") as handle:
        handle[f"library/precursor_df/{field}"][0] = value

    with pytest.raises(ValueError, match="known-charge spectra lack valid acquisition isolation windows"):
        validate_reference_hdf(window_reference, precursor_match_mode="window")


def test_reference_validation_uses_the_explicit_decoding_condition(acquisition_hdf):
    counts = validate_reference_hdf(acquisition_hdf, precursor_match_mode="ppm")
    assert counts["native_spectra"] == 1

    with pytest.raises(ValueError, match="missing acquisition isolation-window fields"):
        validate_reference_hdf(acquisition_hdf, precursor_match_mode="window")


@pytest.mark.parametrize("charge", [0, -1, 2.5, np.nan, np.inf])
def test_unknown_or_invalid_acquisition_charge_cannot_use_search_charge(acquisition_hdf: Path, charge: float) -> None:
    with h5py.File(acquisition_hdf, "r+") as handle:
        handle["library/precursor_df/charge_observed"][:] = [charge]
    with pytest.raises(ValueError, match="invalid observed precursor charge"):
        validate_hdf(acquisition_hdf)


@pytest.fixture
def labelled_hdf(tmp_path: Path) -> Path:
    path = tmp_path / "labelled.hdf"
    library = SpecLibFlat()
    library._precursor_df = pd.DataFrame(
        {
            "sequence": ["PEPTIDE", "A" * 64],
            "mods": ["", "Unknown-Reference-Mod@A"],
            "mod_sites": ["", "1"],
            "nAA": [7, 64],
            "charge": [2, 3],
            "charge_observed": [2, 3],
            "precursor_mz": [999.0, 1999.0],
            "precursor_mz_observed": [500.2, 600.3],
            "rt": [10.0, 20.0],
            "rt_norm": [0.5, 1.0],
            "spec_idx": [41, 9],
            "source_spec_idx": [4, 7],
            "flat_frag_start_idx": [0, 2],
            "flat_frag_stop_idx": [2, 4],
            "sequence_coverage": [1.0, 0.0],
            "score": [1.0, 999.0],
            "proteins": ["REFERENCE_A", "REFERENCE_B"],
        }
    )
    library._fragment_df = pd.DataFrame(
        {"mz": [150.0, 200.0, 175.0, 260.0], "intensity": [10.0, 20.0, 30.0, 40.0], "number": [1, 2, 3, 4]}
    )
    library._protein_df = pd.DataFrame({"sequence": ["SECRET_REFERENCE"]})
    library._fragment_mz_df = pd.DataFrame({"y_z1": [111.1, 222.2]})
    library._fragment_intensity_df = pd.DataFrame({"y_z1": [0.1, 0.2]})
    library.save_hdf(str(path))
    with h5py.File(path, "r+") as handle:
        handle.attrs["reference_peptide"] = "SECRET_REFERENCE"
    return path


def test_unknown_interior_row_is_excluded_only_from_native_input(labelled_hdf: Path, tmp_path: Path) -> None:
    with h5py.File(labelled_hdf, "r+") as handle:
        precursors = handle["library/precursor_df"]
        for name in list(precursors):
            values, dtype = precursors[name][:], precursors[name].dtype
            values = np.insert(values, 1, values[0])
            del precursors[name]
            precursors.create_dataset(name, data=values, dtype=dtype)
        for name in ("charge", "charge_observed"):
            precursors[name][:] = [2, 0, 3]
        precursors["spec_idx"][:] = [41, 50, 9]
        precursors["flat_frag_start_idx"][:] = [0, 2, 4]
        precursors["flat_frag_stop_idx"][:] = [2, 4, 6]
        fragments = handle["library/fragment_df"]
        for name in list(fragments):
            values = fragments[name][:]
            del fragments[name]
            fragments[name] = np.concatenate([values[:2], values[:2] + 1, values[2:]])
    before = labelled_hdf.read_bytes()
    destination = tmp_path / "native.hdf"
    stage_hdf(labelled_hdf, destination)
    validate_hdf(destination)
    with h5py.File(destination, "r") as handle:
        precursors = handle["library/precursor_df"]
        assert precursors["spec_idx"][:].tolist() == [0, 1]
        assert precursors["charge"][:].tolist() == [2, 3]
        assert precursors["flat_frag_start_idx"][:].tolist() == [0, 2]
        assert precursors["flat_frag_stop_idx"][:].tolist() == [2, 4]
        assert precursors["sequence"].asstr()[:].tolist() == ["", ""]
        assert handle["library/fragment_df/mz"][:].tolist() == [150.0, 200.0, 175.0, 260.0]
    receipt = json.loads(destination.with_suffix(".hdf.availability.json").read_text())
    assert receipt["source_rows"] == [0, 2]
    assert receipt["unavailable_rows"] == [1]
    assert labelled_hdf.read_bytes() == before


def test_stage_hdf_preserves_spectra_without_reference_information(labelled_hdf: Path, tmp_path: Path) -> None:
    source_bytes = labelled_hdf.read_bytes()
    output = tmp_path / "inputs" / labelled_hdf.name

    assert stage_hdf(labelled_hdf, output) == output
    assert hashlib.sha256(labelled_hdf.read_bytes()).digest() == hashlib.sha256(source_bytes).digest()
    assert not output.samefile(labelled_hdf)
    with h5py.File(output, "r") as staged, h5py.File(labelled_hdf, "r") as original:
        precursor = staged["library/precursor_df"]
        for name in ("sequence", "mods", "mod_sites"):
            assert precursor[name].asstr()[:].tolist() == ["", ""]
        np.testing.assert_array_equal(precursor["nAA"][:], [0, 0])
        np.testing.assert_array_equal(precursor["spec_idx"][:], [41, 9])
        np.testing.assert_array_equal(precursor["precursor_mz"][:], [500.2, 600.3])
        assert not {"mod_seq_hash", "mod_seq_charge_hash", "proteins", "score", "sequence_coverage"} & set(precursor)
        assert not staged.attrs
        assert set(staged["library/fragment_df"]) == {"mz", "intensity"}
        for name in ("mz", "intensity"):
            np.testing.assert_array_equal(
                staged[f"library/fragment_df/{name}"][:], original[f"library/fragment_df/{name}"][:]
            )
        for name in ("protein_df", "fragment_mz_df", "fragment_intensity_df"):
            assert len(staged[f"library/{name}"]) == 0

    library = SpecLibFlat()
    library.load_hdf(str(output), load_mod_seq=True)
    assert len(library.precursor_df) == 2
    assert library.precursor_df["sequence"].tolist() == ["", ""]


def test_reference_relabelling_cannot_change_native_input_or_remove_spectra(labelled_hdf, tmp_path, alphabet):
    relabelled = tmp_path / "relabelled.hdf"
    shutil.copy2(labelled_hdf, relabelled)
    with h5py.File(relabelled, "r+") as handle:
        precursor = handle["library/precursor_df"]
        for name, values in {
            "sequence": ["K" * 100, "Q"],
            "mods": ["OtherUnknown@K", ""],
            "mod_sites": ["1", ""],
        }.items():
            del precursor[name]
            precursor.create_dataset(name, data=values, dtype=h5py.string_dtype("utf-8"))
        precursor["nAA"][:] = [100, 1]
    original_dataset = InMemoryDataset(str(labelled_hdf), alphabet=alphabet, max_length=8, is_preprocessed=True)
    assert len(original_dataset) == 1
    batches = []
    for index, source in enumerate((labelled_hdf, relabelled)):
        output = stage_hdf(source, tmp_path / f"staged{index}.hdf")
        dataset = InMemoryDataset(str(output), alphabet=alphabet, max_length=8, is_preprocessed=True)
        assert len(dataset) == 2
        batch = Collator(alphabet, max_length=8)([dataset[row] for row in range(len(dataset))])
        torch.testing.assert_close(batch["gt_tokens"], torch.tensor([[alphabet.cls_idx, alphabet.eos_idx]] * 2))
        batches.append(batch)
    for name in ("spectra", "precursors", "spec_idx", "gt_tokens"):
        torch.testing.assert_close(batches[0][name], batches[1][name])

    captured = []
    model = SimpleNamespace(
        prediction_method="greedy",
        inference_step=lambda batch, **_kwargs: captured.append(batch) or SimpleNamespace(gt_tokens=None),
    )
    AlphaNovo.predict_step(model, batches[0])
    assert captured[0]["gt_tokens"] is None
    torch.testing.assert_close(captured[0]["spectra"], batches[0]["spectra"])


def test_stage_refuses_existing_output_without_changing_it(labelled_hdf, tmp_path):
    output = tmp_path / "existing.hdf"
    output.write_bytes(b"existing artifact")
    with pytest.raises(FileExistsError, match="already exists"):
        stage_hdf(labelled_hdf, output)
    assert output.read_bytes() == b"existing artifact"


def test_invalid_fragment_indices_leave_no_partial_stage(labelled_hdf, tmp_path):
    with h5py.File(labelled_hdf, "r+") as handle:
        handle["library/precursor_df/flat_frag_stop_idx"][:] = [2, 99]
    output = tmp_path / "inputs" / "invalid.hdf"
    with pytest.raises(ValueError, match="fragment indices"):
        stage_hdf(labelled_hdf, output)
    assert not output.exists()
    assert not list(output.parent.iterdir())


def test_directory_stage_writes_matching_filenames_and_refuses_existing_destination(labelled_hdf, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    shutil.copy2(labelled_hdf, source / "human.hdf")
    output = tmp_path / "native.inputs"
    runner = CliRunner()
    result = runner.invoke(app, ["stage", str(source), str(output)])
    assert result.exit_code == 0, result.output
    assert sorted(path.name for path in output.iterdir()) == ["human.hdf", "human.hdf.availability.json"]
    assert runner.invoke(app, ["stage", str(source), str(output)]).exit_code != 0
