import itertools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from alphabase.spectral_library.flat import SpecLibFlat
from datasets import DatasetInfo
from pyarrow import ipc

from alphanovo.dataset.arrow_dataset import StreamingDataset
from alphanovo.dataset.fragments import FRAGMENT_FIELD_COLUMNS
from alphanovo.utils.converters.labels import LABEL_COLUMNS, ConversionMode
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS
from scripts.preprocessing.convert_hdf_arrow import arrow_to_hdf, hdf_to_arrow

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts" / "preprocessing"


def _write_stream(path: Path, data: dict[str, Any]) -> None:
    table = pa.Table.from_pydict(data)
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def _write_single_row_arrow_split(
    tmp_path: Path,
    name: str,
    isolation_columns: dict[str, list],
) -> Path:
    split_dir = tmp_path / name / "validation"
    split_dir.mkdir(parents=True)
    _write_stream(
        split_dir / "data-00000-of-00001.arrow",
        {
            "sequence": ["PEPTIDE"],
            "charge": [2],
            "precursor_mz_observed": [500.25],
            "rt": [10.5],
            "rt_norm": [0.1],
            "mods": [""],
            "mod_sites": [""],
            "nAA": [7],
            "spec_idx": [0],
            **isolation_columns,
            "mzs": [[100.0, 200.0]],
            "intensities": [[1.0, 0.5]],
        },
    )
    return split_dir


def _sample_precursor_data() -> dict[str, Any]:
    sequences = ["PEPTIDE", "MPEPTIDE", "ACDK", "FGHSTK", "LM"]
    charges = [2, 3, 2, 1, 4]
    precursor_mzs = [500.25, 600.50, 350.10, 700.75, 200.33]
    rts = [10.5, 20.1, 15.3, 30.0, 5.5]
    rt_norms = [0.1, 0.2, 0.15, 0.3, 0.05]
    mods_list = ["", "Oxidation@M", "", "Phospho@S", ""]
    mod_sites_list = ["", "1", "", "4", ""]
    n_aas = [7, 8, 4, 6, 2]
    spec_idxs = [0, 1, 2, 3, 4]

    peak_counts = [3, 5, 1, 4, 2]
    all_mzs: list[np.ndarray] = []
    all_intensities: list[np.ndarray] = []
    rng = np.random.default_rng(42)

    for n_peaks in peak_counts:
        mzs = np.sort(rng.uniform(100, 2000, size=n_peaks)).astype(np.float32)
        ints = rng.uniform(10, 1000, size=n_peaks).astype(np.float32)
        all_mzs.append(mzs)
        all_intensities.append(ints)

    return {
        "sequences": sequences,
        "charges": charges,
        "precursor_mzs": precursor_mzs,
        "rts": rts,
        "rt_norms": rt_norms,
        "mods_list": mods_list,
        "mod_sites_list": mod_sites_list,
        "n_aas": n_aas,
        "spec_idxs": spec_idxs,
        "all_mzs": all_mzs,
        "all_intensities": all_intensities,
    }


@pytest.fixture
def sample_data() -> dict[str, Any]:
    return _sample_precursor_data()


@pytest.fixture
def peptide_metadata(sample_data):
    spectrum_count = len(sample_data["sequences"])
    return {
        "precursor_mz": [mz + 0.001 for mz in sample_data["precursor_mzs"]],
        "proteins": ["P12345;P67890"] * spectrum_count,
        "genes": ["GENE1;GENE2"] * spectrum_count,
        "sequence_coverage": [0.8] * spectrum_count,
        "sequence_gini": [0.2] * spectrum_count,
        "normalized_count": [0.75] * spectrum_count,
        "mass_accuracy": [0.01] * spectrum_count,
        "pif": [0.9] * spectrum_count,
        "sequence_with_bags": sample_data["sequences"],
        "score": [0.95] * spectrum_count,
        "beam_rank": [0] * spectrum_count,
        "mod_seq_hash": list(range(101, 101 + spectrum_count)),
        "mod_seq_charge_hash": list(range(201, 201 + spectrum_count)),
    }


@pytest.fixture
def spectrum_metadata(sample_data):
    spectrum_count = len(sample_data["sequences"])
    return {
        "source_file": ["acquired.mzML"] * spectrum_count,
        "activation": ["HCD"] * spectrum_count,
        "nce": [27.0] * spectrum_count,
        "isolation_window_target_mz": sample_data["precursor_mzs"],
        "isolation_window_lower_offset": [0.4] * spectrum_count,
        "isolation_window_upper_offset": [0.6] * spectrum_count,
    }


def _build_speclib_hdf(
    hdf_path: Path,
    sample_data: dict[str, Any],
    extra_precursor_cols: dict[str, Any] | None = None,
) -> Path:
    flat_mz = np.concatenate(sample_data["all_mzs"])
    flat_int = np.concatenate(sample_data["all_intensities"])

    starts = []
    stops = []
    offset = 0
    for mzs in sample_data["all_mzs"]:
        starts.append(offset)
        offset += len(mzs)
        stops.append(offset)

    precursor_df = pd.DataFrame(
        {
            "sequence": sample_data["sequences"],
            "charge": sample_data["charges"],
            "precursor_mz_observed": sample_data["precursor_mzs"],
            "rt": sample_data["rts"],
            "rt_norm": sample_data["rt_norms"],
            "mods": sample_data["mods_list"],
            "mod_sites": sample_data["mod_sites_list"],
            "nAA": sample_data["n_aas"],
            "spec_idx": sample_data["spec_idxs"],
            **(extra_precursor_cols or {}),
            "flat_frag_start_idx": starts,
            "flat_frag_stop_idx": stops,
        }
    )

    fragment_df = pd.DataFrame(
        {
            "mz": flat_mz,
            "intensity": flat_int,
        }
    )

    speclib = SpecLibFlat()
    speclib._precursor_df = precursor_df
    speclib._fragment_df = fragment_df
    speclib._protein_df = pd.DataFrame()
    speclib.save_hdf(str(hdf_path))
    return hdf_path


@pytest.fixture
def sample_hdf(tmp_path: Path, sample_data: dict[str, Any]) -> Path:
    return _build_speclib_hdf(tmp_path / "test_speclib.hdf", sample_data)


@pytest.fixture
def sample_hdf_with_isolation_windows(tmp_path: Path, sample_data: dict[str, Any]) -> Path:
    return _build_speclib_hdf(
        tmp_path / "test_speclib_isolation.hdf",
        sample_data,
        extra_precursor_cols={
            "isolation_window_target_mz": [500.26, 450.10, 350.11, 275.50, 200.34],
            "isolation_window_lower_offset": [0.4, 0.45, 0.5, 0.55, 0.6],
            "isolation_window_upper_offset": [0.6, 0.65, 0.7, 0.75, 0.8],
        },
    )


@pytest.fixture
def sample_hdf_with_incomplete_isolation_windows(tmp_path: Path, sample_data: dict[str, Any]) -> Path:
    return _build_speclib_hdf(
        tmp_path / "test_speclib_isolation_incomplete.hdf",
        sample_data,
        extra_precursor_cols={
            "isolation_window_target_mz": [500.26, np.nan, 350.11, np.nan, 200.34],
            "isolation_window_lower_offset": [0.4, np.nan, 0.5, np.nan, 0.6],
            "isolation_window_upper_offset": [0.6, np.nan, 0.7, np.nan, 0.8],
        },
    )


@pytest.fixture
def sample_hdf_with_partial_isolation_window_columns(tmp_path: Path, sample_data: dict[str, Any]) -> Path:
    return _build_speclib_hdf(
        tmp_path / "test_speclib_isolation_partial_columns.hdf",
        sample_data,
        extra_precursor_cols={
            "isolation_window_target_mz": [500.26, 450.10, 350.11, 275.50, 200.34],
            "isolation_window_lower_offset": [0.4, 0.45, 0.5, 0.55, 0.6],
        },
    )


@pytest.fixture
def sample_arrow_split(tmp_path: Path, sample_data: dict[str, Any]) -> Path:
    root = tmp_path / "arrow_dataset"
    split_dir = root / "validation"
    split_dir.mkdir(parents=True)

    shard_data: dict[str, list] = {
        "sequence": sample_data["sequences"],
        "charge": sample_data["charges"],
        "precursor_mz_observed": sample_data["precursor_mzs"],
        "rt": sample_data["rts"],
        "rt_norm": sample_data["rt_norms"],
        "mods": sample_data["mods_list"],
        "mod_sites": sample_data["mod_sites_list"],
        "nAA": sample_data["n_aas"],
        "spec_idx": sample_data["spec_idxs"],
        "mzs": [mzs.tolist() for mzs in sample_data["all_mzs"]],
        "intensities": [ints.tolist() for ints in sample_data["all_intensities"]],
    }

    _write_stream(split_dir / "data-00000-of-00001.arrow", shard_data)

    n = len(sample_data["sequences"])
    dataset_info = DatasetInfo(splits={"validation": {"name": "validation", "num_examples": n, "num_bytes": 0}})
    dataset_info.write_to_directory(str(root))

    dataset_dict = {"splits": {"validation": {"num_examples": n}}}
    (root / "dataset_dict.json").write_text(json.dumps(dataset_dict))

    return split_dir


@pytest.fixture(params=["hdf-to-arrow", "arrow-to-hdf"])
def stored_label_conversion(request, sample_hdf, sample_arrow_split, tmp_path):
    source = sample_hdf if request.param == "hdf-to-arrow" else sample_arrow_split
    output = tmp_path / ("converted_arrow" if request.param == "hdf-to-arrow" else "converted.hdf")

    def convert(**options):
        if request.param == "hdf-to-arrow":
            hdf_to_arrow(source, output, **options)
            with next((output / "validation").glob("*.arrow")).open("rb") as handle:
                return ipc.open_stream(handle).read_all().to_pandas()
        arrow_to_hdf(source, output, **options)
        library = SpecLibFlat()
        library.load_hdf(str(output))
        return library.precursor_df

    def prepare_label(label, *, metadata=None):
        if request.param == "hdf-to-arrow":
            library = SpecLibFlat()
            library.load_hdf(str(source))
            if label is None:
                library._precursor_df = library.precursor_df.drop(columns=list(LABEL_COLUMNS))
            else:
                library.precursor_df.loc[1, list(LABEL_COLUMNS[:3])] = label
            library._precursor_df = library.precursor_df.assign(**(metadata or {}))
            library.save_hdf(str(source))
        else:
            shard = next(source.glob("*.arrow"))
            with shard.open("rb") as handle:
                data = ipc.open_stream(handle).read_all().to_pydict()
            if label is None:
                for column in LABEL_COLUMNS:
                    data.pop(column)
            else:
                for column, value in zip(LABEL_COLUMNS[:3], label, strict=True):
                    data[column][1] = value
            data.update(metadata or {})
            _write_stream(shard, data)
        return convert

    return source, output, prepare_label


@pytest.mark.parametrize("mode", list(ConversionMode))
def test_conversion_mode_applies_annotation_policy(sample_data, peptide_metadata, spectrum_metadata, mode):
    source = pd.DataFrame(
        {
            "sequence": sample_data["sequences"],
            "mods": sample_data["mods_list"],
            "mod_sites": sample_data["mod_sites_list"],
            "nAA": sample_data["n_aas"],
            **peptide_metadata,
            **spectrum_metadata,
        },
        index=range(10, 15),
    )
    source_before = source.copy(deep=True)
    converted = mode.apply_labels(source, source="annotated.hdf")
    pd.testing.assert_frame_equal(source, source_before)
    pd.testing.assert_frame_equal(converted[list(spectrum_metadata)], source[list(spectrum_metadata)])
    if mode == ConversionMode.SPECTRA_ONLY:
        assert set(converted).isdisjoint(peptide_metadata)
        assert converted[list(LABEL_COLUMNS[:3])].eq("").all().all()
        assert converted["nAA"].eq(0).all()
    else:
        pd.testing.assert_frame_equal(converted, source)


@pytest.mark.parametrize("mode", list(ConversionMode))
@pytest.mark.parametrize("annotation_columns", [None, ("proteins",), ()], ids=["all", "partial", "absent"])
def test_stored_metadata_follows_conversion_mode(
    stored_label_conversion, sample_data, peptide_metadata, spectrum_metadata, mode, annotation_columns
):
    source, _, prepare_label = stored_label_conversion
    annotations = {
        column: values
        for column, values in peptide_metadata.items()
        if annotation_columns is None or column in annotation_columns
    }
    label = tuple(sample_data[column][1] for column in ("sequences", "mods_list", "mod_sites_list"))
    convert = prepare_label(label, metadata={**annotations, **spectrum_metadata})
    converted = convert(mode=mode)

    metadata_expected = {
        "charge": sample_data["charges"],
        "precursor_mz_observed": sample_data["precursor_mzs"],
        "rt": sample_data["rts"],
        "rt_norm": sample_data["rt_norms"],
        "spec_idx": sample_data["spec_idxs"],
        **spectrum_metadata,
    }
    pd.testing.assert_frame_equal(
        converted[list(metadata_expected)], pd.DataFrame(metadata_expected), check_dtype=False
    )
    hash_columns = {"mod_seq_hash", "mod_seq_charge_hash"}
    if mode == ConversionMode.SPECTRA_ONLY:
        assert set(converted).isdisjoint(annotations.keys() - hash_columns)
        assert converted[list(LABEL_COLUMNS[:3])].eq("").all().all()
        assert converted["nAA"].eq(0).all()
        for column in annotations.keys() & hash_columns:
            if column in converted:
                assert converted[column].ne(annotations[column]).all()
    else:
        columns_retained = [column for column in annotations if source.suffix != ".hdf" or column not in hash_columns]
        assert set(converted) & (peptide_metadata.keys() - hash_columns) == annotations.keys() - hash_columns
        assert converted[columns_retained].to_dict("list") == {
            column: annotations[column] for column in columns_retained
        }


@pytest.mark.parametrize("mode", list(ConversionMode))
def test_stored_conversion_validates_labels_before_writing(
    stored_label_conversion, converter_integration_label_case, sample_data, mode
):
    _raw_label, label, malformed = converter_integration_label_case
    source, output, prepare_label = stored_label_conversion
    convert = prepare_label(label)
    if malformed and mode == ConversionMode.LABELED:
        with pytest.raises(ValueError, match="Invalid peptide label") as caught:
            convert(mode=mode)
        assert str(source) in str(caught.value)
        assert "index 1" in str(caught.value)
        assert "spec_idx=" in str(caught.value)
        assert not output.exists()
        return
    converted = convert(mode=mode)
    assert output.exists()
    assert len(converted) == 5
    expected = label if mode.preserves_labels and label and label[0].strip() else ("", "", "")
    assert tuple(converted.loc[1, list(LABEL_COLUMNS[:3])]) == expected
    assert converted.loc[1, "nAA"] == len(expected[0])
    if label is None or not mode.preserves_labels:
        assert converted[list(LABEL_COLUMNS[:3])].eq("").all().all()
        assert converted["nAA"].eq(0).all()
    else:
        assert converted.loc[0, "sequence"] == sample_data["sequences"][0]
    assert converted["spec_idx"].tolist() == sample_data["spec_idxs"]
    assert converted["precursor_mz_observed"].tolist() == sample_data["precursor_mzs"]
    assert converted["charge"].tolist() == sample_data["charges"]
    assert converted["rt"].tolist() == sample_data["rts"]


def test_invalid_stored_label_preserves_existing_output(stored_label_conversion):
    _source, output, prepare_label = stored_label_conversion
    convert = prepare_label(("MPEP", "Oxidation@M", "1"))
    convert()
    paths = list(output.rglob("*")) if output.is_dir() else [output]
    original = {path: path.read_bytes() for path in paths if path.is_file()}

    convert = prepare_label(("MPEP", "Unknown@M", "1"))
    with pytest.raises(ValueError, match="Invalid peptide label"):
        convert(overwrite=True)

    assert {path: path.read_bytes() for path in original} == original


def test_tabular_label_policy_preserves_order_or_rejects_invalid_input(converter_label_case):
    _raw_label, annotation, malformed = converter_label_case
    source = pd.DataFrame({"spec_idx": [10, 11], "precursor_mz_observed": [500.0, 600.0]}, index=[4, 2])
    if annotation is not None:
        for column, value in zip(LABEL_COLUMNS[:3], annotation, strict=True):
            source[column] = value
    original = source.copy(deep=True)
    if malformed:
        with pytest.raises(ValueError, match="Invalid peptide label") as caught:
            ConversionMode.LABELED.apply_labels(source, source="annotated.hdf")
        assert "annotated.hdf" in str(caught.value)
        assert "index 0" in str(caught.value)
        assert "spec_idx=" in str(caught.value)
        assert "10" in str(caught.value)
        pd.testing.assert_frame_equal(source, original)
        return
    converted = ConversionMode.LABELED.apply_labels(source, source="annotated.hdf")
    expected = annotation if annotation and annotation[0].strip() else ("", "", "")
    assert converted[list(LABEL_COLUMNS[:3])].to_numpy().tolist() == [list(expected)] * 2
    assert converted["nAA"].tolist() == [len(expected[0])] * 2
    pd.testing.assert_frame_equal(
        converted[["spec_idx", "precursor_mz_observed"]], original[["spec_idx", "precursor_mz_observed"]]
    )
    pd.testing.assert_frame_equal(source, original)


@pytest.mark.parametrize("error_type", [AttributeError, TypeError, RuntimeError])
def test_tabular_label_policy_propagates_unexpected_parser_errors(monkeypatch, error_type):
    def parse_label(*args):
        raise error_type("parser bug")

    monkeypatch.setattr("alphanovo.utils.converters.labels.peptide_annotations", parse_label)
    with pytest.raises(error_type, match="parser bug"):
        ConversionMode.LABELED.apply_labels(pd.DataFrame({"sequence": ["PEPTIDE"]}), source="annotated.hdf")


@pytest.mark.parametrize("mode", list(ConversionMode))
def test_hdf_to_arrow_rejects_hdf_without_observed_precursor_mz(sample_hdf, tmp_path, mode):
    with h5py.File(sample_hdf, "r+") as handle:
        handle["library/precursor_df"].move("precursor_mz_observed", "precursor_mz")
    output = tmp_path / "arrow_output"

    with pytest.raises(ValueError, match=r"test_speclib\.hdf: precursor_mz_observed is required"):
        hdf_to_arrow(sample_hdf, output, mode=mode)

    assert not output.exists()


@pytest.mark.parametrize("mode", list(ConversionMode))
def test_arrow_to_hdf_rejects_shard_without_observed_precursor_mz(tmp_path, mode):
    split_dir = tmp_path / "validation"
    split_dir.mkdir()
    _write_stream(
        split_dir / "data-00000-of-00001.arrow",
        {
            "charge": [2],
            "precursor_mz": [500.25],
            "rt": [10.5],
            "spec_idx": [0],
            "mzs": [[100.0, 200.0]],
            "intensities": [[1.0, 0.5]],
        },
    )
    output = tmp_path / "restored.hdf"

    with pytest.raises(ValueError, match=r"data-00000-of-00001\.arrow: precursor_mz_observed is required"):
        arrow_to_hdf(split_dir, output, mode=mode)

    assert not output.exists()


@pytest.mark.parametrize("mode", list(ConversionMode))
def test_label_modes_preserve_spectra_through_arrow(sample_hdf, tmp_path, mode):
    output = tmp_path / "arrow_modes"
    hdf_to_arrow(sample_hdf, output, mode=mode)
    restored = tmp_path / "restored.hdf"
    arrow_to_hdf(output / "validation", restored, mode=mode)
    source = SpecLibFlat()
    source.load_hdf(str(sample_hdf))
    target = SpecLibFlat()
    target.load_hdf(str(restored))
    pd.testing.assert_frame_equal(source.fragment_df, target.fragment_df)
    labels_derived = (*LABEL_COLUMNS, "mod_seq_hash", "mod_seq_charge_hash")
    metadata = [column for column in source.precursor_df if column not in labels_derived]
    pd.testing.assert_frame_equal(source.precursor_df[metadata], target.precursor_df[metadata])
    if mode == ConversionMode.SPECTRA_ONLY:
        assert target.precursor_df[list(LABEL_COLUMNS[:3])].eq("").all().all()
        assert target.precursor_df["nAA"].eq(0).all()
    else:
        pd.testing.assert_frame_equal(
            source.precursor_df[list(LABEL_COLUMNS)], target.precursor_df[list(LABEL_COLUMNS)]
        )


def test_hdf_to_arrow_produces_loadable_dataset(sample_hdf: Path, sample_data: dict[str, Any], tmp_path: Path) -> None:
    output_dir = tmp_path / "arrow_output"
    hdf_to_arrow(sample_hdf, output_dir, split_name="validation", rows_per_shard=3)

    split_dir = output_dir / "validation"
    assert split_dir.exists()
    shards = sorted(split_dir.glob("data-*.arrow"))
    assert len(shards) == 2

    dataset = StreamingDataset(
        root_dir=split_dir,
        is_preprocessed=True,
        shuffle_buffer_size=100,
        seed=42,
    )

    items = list(itertools.islice(dataset, 10))
    assert len(items) == len(sample_data["sequences"])

    for i, item in enumerate(items):
        assert item["sequence"] == sample_data["sequences"][i]
        assert item["charge"] == sample_data["charges"][i]
        np.testing.assert_allclose(
            item["mzs"],
            sample_data["all_mzs"][i],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            item["intensities"],
            sample_data["all_intensities"][i],
            atol=1e-6,
        )


def test_arrow_to_hdf_produces_loadable_speclib(
    sample_arrow_split: Path, sample_data: dict[str, Any], tmp_path: Path
) -> None:
    hdf_path = tmp_path / "output.hdf"
    arrow_to_hdf(sample_arrow_split, hdf_path)

    assert hdf_path.exists()

    with h5py.File(hdf_path, "r") as f:
        precursor_grp = f["library"]["precursor_df"]
        fragment_grp = f["library"]["fragment_df"]

        n = len(sample_data["sequences"])
        assert precursor_grp["charge"].shape[0] == n

        starts = precursor_grp["flat_frag_start_idx"][:]
        stops = precursor_grp["flat_frag_stop_idx"][:]
        frag_mz = fragment_grp["mz"][:]
        frag_int = fragment_grp["intensity"][:]

        for i in range(n):
            s, e = int(starts[i]), int(stops[i])
            np.testing.assert_allclose(
                frag_mz[s:e].astype(np.float32),
                sample_data["all_mzs"][i],
                atol=1e-6,
            )
            np.testing.assert_allclose(
                frag_int[s:e].astype(np.float32),
                sample_data["all_intensities"][i],
                atol=1e-6,
            )


def test_arrow_to_hdf_preserves_per_fragment_columns(tmp_path: Path) -> None:
    split_dir = tmp_path / "fragment_columns"
    split_dir.mkdir()
    _write_stream(
        split_dir / "data-00000-of-00001.arrow",
        {
            "sequence": ["PEPTIDE", "SECOND"],
            "charge": [2, 3],
            "precursor_mz": [500.25, 600.5],
            "rt": [10.5, 20.0],
            "mods": ["", ""],
            "mod_sites": ["", ""],
            "nAA": [7, 6],
            "spec_idx": [0, 1],
            "mzs": [[100.0, 200.0], [300.0]],
            "intensities": [[1.0, 0.5], [0.25]],
            "fragment_types": [[255, 98], [121]],
            "fragment_charges": [[255, 2], [1]],
            "fragment_numbers": [[255, 2], [3]],
        },
    )
    hdf_path = tmp_path / "fragment_columns.hdf"

    arrow_to_hdf(split_dir, hdf_path)

    with h5py.File(hdf_path, "r") as handle:
        precursor_group = handle["library"]["precursor_df"]
        fragment_group = handle["library"]["fragment_df"]
        assert "fragment_types" not in precursor_group
        np.testing.assert_array_equal(fragment_group["fragment_types"][:], [255, 98, 121])
        np.testing.assert_array_equal(fragment_group["fragment_charges"][:], [255, 2, 1])
        np.testing.assert_array_equal(fragment_group["fragment_numbers"][:], [255, 2, 3])


def test_arrow_to_hdf_rejects_fragment_value_type_drift_without_publishing(tmp_path: Path) -> None:
    split_dir = tmp_path / "fragment_type_drift"
    split_dir.mkdir()
    common_data = {
        "sequence": ["PEPTIDE"],
        "charge": [2],
        "precursor_mz": [500.25],
        "rt": [10.5],
        "mods": [""],
        "mod_sites": [""],
        "nAA": [7],
        "spec_idx": [0],
    }
    first_shard = {
        **common_data,
        "mzs": pa.array([[100.0, 200.0]], type=pa.list_(pa.float32())),
        "intensities": pa.array([[1.0, 0.5]], type=pa.list_(pa.float32())),
    }
    second_shard = {
        **common_data,
        "mzs": pa.array([[300.0, 400.0]], type=pa.list_(pa.float64())),
        "intensities": pa.array([[0.25, 0.125]], type=pa.list_(pa.float32())),
    }
    first_path = split_dir / "data-00000-of-00002.arrow"
    second_path = split_dir / "data-00001-of-00002.arrow"
    _write_stream(first_path, first_shard)
    _write_stream(second_path, second_shard)
    hdf_path = tmp_path / "output" / "fragment_type_drift.hdf"

    with pytest.raises(ValueError) as exc_info:
        arrow_to_hdf(split_dir, hdf_path)

    assert str(exc_info.value) == (
        f"Arrow fragment type differs in {second_path} for column 'mzs': "
        "list<item: double> != list<item: float> from first shard"
    )
    assert not hdf_path.exists()


def test_isolation_window_columns_round_trip_hdf_arrow_hdf(
    sample_hdf_with_isolation_windows: Path,
    tmp_path: Path,
) -> None:
    arrow_dir = tmp_path / "arrow_iso"
    hdf_to_arrow(sample_hdf_with_isolation_windows, arrow_dir, split_name="validation")

    roundtrip_hdf = tmp_path / "roundtrip_iso.hdf"
    arrow_to_hdf(arrow_dir / "validation", roundtrip_hdf)

    with h5py.File(sample_hdf_with_isolation_windows, "r") as orig, h5py.File(roundtrip_hdf, "r") as rt:
        orig_prec = orig["library"]["precursor_df"]
        rt_prec = rt["library"]["precursor_df"]
        for col in ISOLATION_WINDOW_COLUMNS:
            np.testing.assert_allclose(rt_prec[col][:], orig_prec[col][:])


def test_hdf_to_arrow_warns_on_partial_isolation_window_columns(
    sample_hdf_with_partial_isolation_window_columns: Path,
    tmp_path: Path,
    caplog,
) -> None:
    """A 2-of-3 isolation-window schema is warned about and treated as absent, not rejected."""
    arrow_dir = tmp_path / "arrow_partial_iso"
    hdf_to_arrow(sample_hdf_with_partial_isolation_window_columns, arrow_dir)
    assert "Incomplete isolation-window metadata columns" in caplog.text
    with pa.ipc.open_stream(next((arrow_dir / "validation").glob("data-*.arrow"))) as reader:
        assert set(reader.schema.names).isdisjoint(ISOLATION_WINDOW_COLUMNS)


def test_hdf_to_arrow_warns_on_incomplete_isolation_windows(
    sample_hdf_with_incomplete_isolation_windows: Path,
    tmp_path: Path,
    caplog,
) -> None:
    """Isolation-window columns present but missing on some spectra convert with a warning."""
    arrow_dir = tmp_path / "arrow_incomplete_iso"
    hdf_to_arrow(sample_hdf_with_incomplete_isolation_windows, arrow_dir, split_name="validation")
    assert "missing or invalid isolation window" in caplog.text
    assert list((arrow_dir / "validation").glob("data-*.arrow"))


def test_arrow_to_hdf_writes_complete_isolation_window_columns(tmp_path: Path) -> None:
    """Arrow-to-HDF preserves complete isolation-window metadata without needing an HDF round trip."""
    split_dir = _write_single_row_arrow_split(
        tmp_path,
        "arrow_complete_iso",
        {
            "isolation_window_target_mz": [500.1],
            "isolation_window_lower_offset": [0.4],
            "isolation_window_upper_offset": [0.6],
        },
    )

    hdf_path = tmp_path / "complete_iso.hdf"
    arrow_to_hdf(split_dir, hdf_path)

    with h5py.File(hdf_path, "r") as handle:
        precursor = handle["library"]["precursor_df"]
        assert precursor["isolation_window_target_mz"][:].tolist() == [500.1]
        assert precursor["isolation_window_lower_offset"][:].tolist() == [0.4]
        assert precursor["isolation_window_upper_offset"][:].tolist() == [0.6]


@pytest.mark.parametrize("mode", list(ConversionMode))
def test_arrow_to_hdf_omits_fragment_annotations(tmp_path: Path, mode: ConversionMode) -> None:
    """Arrow splits with per-peak fragment annotations convert, and the HDF keeps only the peaks."""
    split_dir = _write_single_row_arrow_split(
        tmp_path,
        "arrow_fragment_annotations",
        {column: [[98, 255]] for column in FRAGMENT_FIELD_COLUMNS},
    )

    hdf_path = tmp_path / "fragment_annotations.hdf"
    arrow_to_hdf(split_dir, hdf_path, mode=mode)

    library = SpecLibFlat()
    library.load_hdf(str(hdf_path))
    assert not set(FRAGMENT_FIELD_COLUMNS) & set(library.precursor_df.columns)
    assert sorted(library.fragment_df.columns) == ["intensity", "mz"]
    assert library.fragment_df["mz"].tolist() == [100.0, 200.0]


def test_arrow_to_hdf_warns_on_partial_isolation_window_columns(tmp_path: Path, caplog) -> None:
    """Arrow sources with a 2-of-3 isolation-window schema convert with a warning."""
    split_dir = _write_single_row_arrow_split(
        tmp_path,
        "arrow_partial_iso",
        {
            "isolation_window_target_mz": [500.1],
            "isolation_window_lower_offset": [0.4],
        },
    )

    hdf_path = tmp_path / "partial_iso.hdf"
    arrow_to_hdf(split_dir, hdf_path)
    assert "Incomplete isolation-window metadata columns" in caplog.text
    with h5py.File(hdf_path, "r") as handle:
        assert set(handle["library"]["precursor_df"]).isdisjoint(ISOLATION_WINDOW_COLUMNS)


def test_arrow_to_hdf_warns_on_all_null_isolation_window_columns(tmp_path: Path, caplog) -> None:
    """All-null isolation-window columns convert with a warning; values are preserved as NaN."""
    split_dir = _write_single_row_arrow_split(
        tmp_path,
        "arrow_null_iso",
        {
            "isolation_window_target_mz": [None],
            "isolation_window_lower_offset": [None],
            "isolation_window_upper_offset": [None],
        },
    )
    hdf_path = tmp_path / "null_iso.hdf"
    arrow_to_hdf(split_dir, hdf_path)
    assert "missing or invalid isolation window" in caplog.text
    with h5py.File(hdf_path, "r") as handle:
        target = handle["library"]["precursor_df"]["isolation_window_target_mz"][:]
    assert np.isnan(target).all()


@pytest.mark.parametrize(
    "isolation_columns",
    [
        {
            "isolation_window_target_mz": ["bad"],
            "isolation_window_lower_offset": ["0.4"],
            "isolation_window_upper_offset": ["0.6"],
        },
        {
            "isolation_window_target_mz": [500.1],
            "isolation_window_lower_offset": [-0.1],
            "isolation_window_upper_offset": [0.6],
        },
        {
            "isolation_window_target_mz": [float("inf")],
            "isolation_window_lower_offset": [0.4],
            "isolation_window_upper_offset": [0.6],
        },
    ],
)
def test_arrow_to_hdf_warns_on_malformed_isolation_window_rows(
    tmp_path: Path,
    isolation_columns: dict[str, list],
    caplog,
) -> None:
    """Malformed isolation-window rows convert with a warning; enforcement is deferred to inference."""
    split_dir = _write_single_row_arrow_split(tmp_path, "arrow_bad_iso", isolation_columns)

    hdf_path = tmp_path / "bad_iso.hdf"
    arrow_to_hdf(split_dir, hdf_path)
    assert "missing or invalid isolation window" in caplog.text
    assert hdf_path.exists()


def test_hdf_arrow_hdf_round_trip(sample_hdf: Path, tmp_path: Path) -> None:
    arrow_dir = tmp_path / "arrow_rt"
    hdf_to_arrow(sample_hdf, arrow_dir, split_name="validation")

    roundtrip_hdf = tmp_path / "roundtrip.hdf"
    arrow_to_hdf(arrow_dir / "validation", roundtrip_hdf)

    with h5py.File(sample_hdf, "r") as orig, h5py.File(roundtrip_hdf, "r") as rt:
        orig_prec = orig["library"]["precursor_df"]
        rt_prec = rt["library"]["precursor_df"]

        skip_cols = {"mod_seq_hash", "mod_seq_charge_hash", "flat_frag_start_idx", "flat_frag_stop_idx"}

        for col in orig_prec:
            if col in skip_cols:
                continue

            orig_vals = orig_prec[col][:]
            rt_vals = rt_prec[col][:]

            if orig_vals.dtype.kind == "f":
                np.testing.assert_allclose(
                    rt_vals.astype(np.float32),
                    orig_vals.astype(np.float32),
                    rtol=1e-5,
                    err_msg=f"Float column '{col}' mismatch",
                )
            elif orig_vals.dtype.kind in ("U", "S", "O"):
                for a, b in zip(orig_vals, rt_vals, strict=True):
                    va = a.decode("utf-8") if isinstance(a, (bytes, bytearray)) else str(a)
                    vb = b.decode("utf-8") if isinstance(b, (bytes, bytearray)) else str(b)
                    assert va == vb, f"String column '{col}' mismatch: {va!r} != {vb!r}"
            else:
                np.testing.assert_array_equal(
                    rt_vals,
                    orig_vals,
                    err_msg=f"Integer column '{col}' mismatch",
                )

        orig_frag = orig["library"]["fragment_df"]
        rt_frag = rt["library"]["fragment_df"]

        orig_starts = orig_prec["flat_frag_start_idx"][:]
        orig_stops = orig_prec["flat_frag_stop_idx"][:]
        rt_starts = rt_prec["flat_frag_start_idx"][:]
        rt_stops = rt_prec["flat_frag_stop_idx"][:]

        for i in range(len(orig_starts)):
            orig_mz = orig_frag["mz"][int(orig_starts[i]) : int(orig_stops[i])]
            rt_mz = rt_frag["mz"][int(rt_starts[i]) : int(rt_stops[i])]
            np.testing.assert_allclose(
                rt_mz.astype(np.float32),
                orig_mz.astype(np.float32),
                atol=1e-6,
                err_msg=f"Fragment mz mismatch at row {i}",
            )

            orig_int = orig_frag["intensity"][int(orig_starts[i]) : int(orig_stops[i])]
            rt_int = rt_frag["intensity"][int(rt_starts[i]) : int(rt_stops[i])]
            np.testing.assert_allclose(
                rt_int.astype(np.float32),
                orig_int.astype(np.float32),
                atol=1e-6,
                err_msg=f"Fragment intensity mismatch at row {i}",
            )


def test_arrow_hdf_arrow_round_trip(sample_arrow_split: Path, sample_data: dict[str, Any], tmp_path: Path) -> None:
    hdf_path = tmp_path / "intermediate.hdf"
    arrow_to_hdf(sample_arrow_split, hdf_path)

    arrow_out = tmp_path / "arrow_rt"
    hdf_to_arrow(hdf_path, arrow_out, split_name="validation")

    dataset = StreamingDataset(
        root_dir=arrow_out / "validation",
        is_preprocessed=True,
        shuffle_buffer_size=100,
        seed=42,
    )
    items = list(itertools.islice(dataset, 10))
    assert len(items) == len(sample_data["sequences"])

    for i, item in enumerate(items):
        assert item["sequence"] == sample_data["sequences"][i]
        np.testing.assert_allclose(
            item["mzs"],
            sample_data["all_mzs"][i],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            item["intensities"],
            sample_data["all_intensities"][i],
            atol=1e-6,
        )


def test_no_overwrite_safety_hdf_to_arrow(sample_hdf: Path, tmp_path: Path) -> None:
    output_dir = tmp_path / "arrow_exists"
    hdf_to_arrow(sample_hdf, output_dir, split_name="validation")

    with pytest.raises(FileExistsError):
        hdf_to_arrow(sample_hdf, output_dir, split_name="validation")


def test_no_overwrite_safety_arrow_to_hdf(sample_arrow_split: Path, tmp_path: Path) -> None:
    hdf_path = tmp_path / "exists.hdf"
    arrow_to_hdf(sample_arrow_split, hdf_path)

    with pytest.raises(FileExistsError):
        arrow_to_hdf(sample_arrow_split, hdf_path)


def test_empty_spectrum_round_trip(tmp_path: Path) -> None:
    hdf_path = tmp_path / "empty_peaks.hdf"

    precursor_df = pd.DataFrame(
        {
            "sequence": ["EMPTY"],
            "charge": [2],
            "precursor_mz_observed": [400.0],
            "rt": [5.0],
            "rt_norm": [0.05],
            "mods": [""],
            "mod_sites": [""],
            "nAA": [5],
            "spec_idx": [0],
            "flat_frag_start_idx": [0],
            "flat_frag_stop_idx": [0],
        }
    )
    fragment_df = pd.DataFrame(
        {
            "mz": np.array([], dtype=np.float32),
            "intensity": np.array([], dtype=np.float32),
        }
    )

    speclib = SpecLibFlat()
    speclib._precursor_df = precursor_df
    speclib._fragment_df = fragment_df
    speclib._protein_df = pd.DataFrame()
    speclib.save_hdf(str(hdf_path))

    arrow_dir = tmp_path / "arrow_empty"
    hdf_to_arrow(hdf_path, arrow_dir, split_name="validation")

    roundtrip_hdf = tmp_path / "roundtrip_empty.hdf"
    arrow_to_hdf(arrow_dir / "validation", roundtrip_hdf)

    with h5py.File(roundtrip_hdf, "r") as f:
        prec = f["library"]["precursor_df"]
        assert prec["charge"].shape[0] == 1
        starts = prec["flat_frag_start_idx"][:]
        stops = prec["flat_frag_stop_idx"][:]
        assert int(starts[0]) == int(stops[0])


@pytest.mark.parametrize("mode", [None, *ConversionMode], ids=["default", "spectra-only", "labeled"])
def test_cli_hdf_to_arrow(sample_hdf: Path, tmp_path: Path, mode) -> None:
    output_dir = tmp_path / "cli_arrow"
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(SCRIPTS_DIR / "convert_hdf_arrow.py"),
            "hdf-to-arrow",
            "--input",
            str(sample_hdf),
            "--output",
            str(output_dir),
            "--split-name",
            "validation",
            "--rows-per-shard",
            "10",
            *([] if mode is None else ["--mode", mode.value]),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, f"CLI failed:\nstdout: {result.stdout}\nstderr: {result.stderr}"
    assert (output_dir / "validation").exists()
    assert list((output_dir / "validation").glob("data-*.arrow"))
    with next((output_dir / "validation").glob("*.arrow")).open("rb") as handle:
        frame = ipc.open_stream(handle).read_all().to_pandas()
    assert frame["sequence"].eq("").all() == (mode == ConversionMode.SPECTRA_ONLY)


@pytest.mark.parametrize("mode", [None, *ConversionMode], ids=["default", "spectra-only", "labeled"])
def test_cli_arrow_to_hdf(sample_arrow_split: Path, tmp_path: Path, mode) -> None:
    hdf_path = tmp_path / "cli_output.hdf"
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(SCRIPTS_DIR / "convert_hdf_arrow.py"),
            "arrow-to-hdf",
            "--input",
            str(sample_arrow_split),
            "--output",
            str(hdf_path),
            *([] if mode is None else ["--mode", mode.value]),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, f"CLI failed:\nstdout: {result.stdout}\nstderr: {result.stderr}"
    assert hdf_path.exists()
    library = SpecLibFlat()
    library.load_hdf(str(hdf_path))
    assert library.precursor_df["sequence"].eq("").all() == (mode == ConversionMode.SPECTRA_ONLY)
