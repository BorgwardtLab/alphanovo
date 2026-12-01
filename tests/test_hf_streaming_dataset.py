import itertools
import traceback
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from datasets import DatasetInfo
from pyarrow import ipc

from alphanovo.dataset.arrow_dataset import StreamingDataset, read_hf_split_num_examples
from alphanovo.dataset.augmentation import AugmentationConfig
from alphanovo.dataset.collate import Collator
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.errors import IsolationWindowMissing
from alphanovo.model.datamodule import DeNovoDataModule
from alphanovo.peptides.errors import UnsupportedPeptideEncodingError
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS


def _write_stream(path: Path, data: dict[str, list]) -> None:
    table = pa.Table.from_pydict(data)
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def _make_hf_split(base_dir: Path, name: str, shards: list[dict[str, list]]) -> Path:
    """Write ``shards`` as Arrow files under ``base_dir/name/train`` with HF split metadata.

    The written ``num_examples`` is the total row count across all shards. Returns the
    split directory.
    """
    root = base_dir / name
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    n_shards = len(shards)
    for i, shard in enumerate(shards):
        _write_stream(split_dir / f"data-{i:05d}-of-{n_shards:05d}.arrow", shard)
    num_examples = sum(len(shard["sequence"]) for shard in shards)
    DatasetInfo(splits={"train": {"name": "train", "num_examples": num_examples, "num_bytes": 0}}).write_to_directory(
        str(root)
    )
    return split_dir


@pytest.fixture(scope="session")
def hf_split_with_metadata(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_hf_split(tmp_path_factory.mktemp("hf_streaming"), "hf_dataset", [_sample_shard_data()])


@pytest.fixture
def hf_split_with_unsupported_target(tmp_path: Path) -> Path:
    data = _sample_shard_data()
    data.update(
        {
            "mods": ["", "Succinyl@Any_N-term"],
            "mod_sites": ["", "0"],
            "source_file": ["first.raw", "second.raw"],
            "spec_idx": [12, 79],
        }
    )
    return _make_hf_split(tmp_path, "hf_encoding_error", [data])


def _sample_shard_data() -> dict[str, list]:
    return {
        "charge": [2, 3],
        "precursor_mz": [500.0, 600.0],
        "precursor_mz_observed": [500.2, 599.8],
        "rt": [10.0, 20.0],
        "rt_norm": [0.1, 0.2],
        "mods": ["", "Oxidation@M"],
        "mod_sites": ["", "1"],
        "sequence": ["PEPTIDE", "MPEPTIDE"],
        "nAA": [7, 8],
        "spec_idx": [0, 1],
        "mzs": [[100.0, 200.0], [300.0, 400.0, 500.0]],
        "intensities": [[10.0, 20.0], [30.0, 40.0, 50.0]],
        "sequence_coverage": [0.5, 0.9],
    }


def _sample_shard_data_with_isolation_windows() -> dict[str, list]:
    data = _sample_shard_data()
    data.update(
        {
            "isolation_window_target_mz": [500.1, None],
            "isolation_window_lower_offset": [0.4, None],
            "isolation_window_upper_offset": [0.6, None],
        }
    )
    return data


@pytest.fixture(scope="session")
def hf_split_with_isolation_windows(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_hf_split(
        tmp_path_factory.mktemp("hf_streaming"),
        "hf_dataset_iso",
        [_sample_shard_data_with_isolation_windows()],
    )


def _sample_shard_data_many(n_rows: int = 10) -> dict[str, list]:
    return {
        "charge": [2 for _ in range(n_rows)],
        "precursor_mz": [500.0 + i for i in range(n_rows)],
        "precursor_mz_observed": [500.25 + i for i in range(n_rows)],
        "rt": [10.0 + i for i in range(n_rows)],
        "rt_norm": [0.1 + i * 0.01 for i in range(n_rows)],
        "mods": ["" for _ in range(n_rows)],
        "mod_sites": ["" for _ in range(n_rows)],
        "sequence": [f"PEPTIDE_{i}" for i in range(n_rows)],
        "nAA": [8 for _ in range(n_rows)],
        "spec_idx": list(range(n_rows)),
        "mzs": [[100.0 + i, 200.0 + i] for i in range(n_rows)],
        "intensities": [[10.0 + i, 20.0 + i] for i in range(n_rows)],
        "sequence_coverage": [0.8 for _ in range(n_rows)],
    }


def _sample_shard_data_precursor_precision() -> dict[str, list]:
    return {
        "charge": [3],
        "precursor_mz_observed": [363.6666],
        "rt": [10.0],
        "rt_norm": [0.1],
        "mods": [""],
        "mod_sites": [""],
        "sequence": [""],
        "nAA": [0],
        "spec_idx": [1560],
        "mzs": [[100.0, 200.0]],
        "intensities": [[10.0, 20.0]],
        "sequence_coverage": [0.5],
    }


@pytest.fixture(scope="session")
def hf_split_with_metadata_many(tmp_path_factory: pytest.TempPathFactory) -> Path:
    data = _sample_shard_data_many(10)
    first_shard = {key: values[:5] for key, values in data.items()}
    second_shard = {key: values[5:] for key, values in data.items()}
    return _make_hf_split(tmp_path_factory.mktemp("hf_streaming"), "hf_dataset_many", [first_shard, second_shard])


def _sample_shard_data_coverage_and_overlength() -> dict[str, list]:
    """Three rows: one below the coverage threshold, one over-length, one kept.

    With ``min_sequence_coverage=0.5`` the low-coverage ``PEPTIDE`` is dropped before the
    max_length check, so only ``MPEPTIDE`` (over-length) and the second ``PEPTIDE`` (kept)
    are considered by the filter.
    """
    return {
        "charge": [2, 3, 2],
        "precursor_mz_observed": [500.0, 600.0, 700.0],
        "rt": [10.0, 20.0, 30.0],
        "rt_norm": [0.1, 0.2, 0.3],
        "mods": ["", "", ""],
        "mod_sites": ["", "", ""],
        "sequence": ["PEPTIDE", "MPEPTIDE", "PEPTIDE"],
        "nAA": [7, 8, 7],
        "spec_idx": [0, 1, 2],
        "mzs": [[100.0, 200.0], [300.0, 400.0], [500.0, 600.0]],
        "intensities": [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]],
        "sequence_coverage": [0.2, 0.9, 0.9],
    }


@pytest.fixture(scope="session")
def hf_split_coverage_and_overlength(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_hf_split(
        tmp_path_factory.mktemp("hf_streaming"), "hf_dataset_cov_len", [_sample_shard_data_coverage_and_overlength()]
    )


def test_hf_streaming_dataset_includes_isolation_window_columns_when_available(
    hf_split_with_isolation_windows: Path,
) -> None:
    dataset = StreamingDataset(
        root_dir=hf_split_with_isolation_windows,
        is_preprocessed=True,
        shuffle_buffer_size=100,
        seed=42,
        load_isolation_windows=True,
    )

    items = list(itertools.islice(dataset, 2))
    assert items[0]["isolation_window_target_mz"] == 500.1
    assert items[0]["isolation_window_lower_offset"] == 0.4
    assert items[0]["isolation_window_upper_offset"] == 0.6
    for col in ISOLATION_WINDOW_COLUMNS:
        assert items[1][col] is None


def test_hf_streaming_dataset_skips_isolation_window_columns_when_disabled(
    hf_split_with_isolation_windows: Path,
) -> None:
    dataset = StreamingDataset(
        root_dir=hf_split_with_isolation_windows,
        is_preprocessed=True,
        shuffle_buffer_size=100,
        seed=42,
        load_isolation_windows=False,
    )

    items = list(itertools.islice(dataset, 2))
    for col in ISOLATION_WINDOW_COLUMNS:
        assert col not in items[0]


def test_hf_streaming_dataset_raises_when_iso_requested_but_absent(hf_split_with_metadata: Path) -> None:
    with pytest.raises(IsolationWindowMissing):
        StreamingDataset(
            root_dir=hf_split_with_metadata,
            is_preprocessed=True,
            shuffle_buffer_size=100,
            seed=42,
            load_isolation_windows=True,
        )


def test_hf_streaming_dataset_yields_expected(hf_split_with_metadata: Path) -> None:
    dataset = StreamingDataset(
        root_dir=hf_split_with_metadata,
        is_preprocessed=True,
        shuffle_buffer_size=100,
        seed=42,
    )

    assert dataset.global_num_examples == 2
    items = list(itertools.islice(dataset, 2))
    assert len(items) == 2

    first = items[0]
    assert first["sequence"] == "PEPTIDE"
    assert np.allclose(first["mzs"], np.array([100.0, 200.0], dtype=np.float32))
    assert np.allclose(first["intensities"], np.array([10.0, 20.0], dtype=np.float32))

    second = items[1]
    assert second["sequence"] == "MPEPTIDE"
    assert np.allclose(second["mzs"], np.array([300.0, 400.0, 500.0], dtype=np.float32))
    assert np.allclose(second["intensities"], np.array([30.0, 40.0, 50.0], dtype=np.float32))


def test_hf_streaming_dataset_sequence_coverage_filter(hf_split_with_metadata: Path) -> None:
    dataset = StreamingDataset(
        root_dir=hf_split_with_metadata,
        is_preprocessed=True,
        min_sequence_coverage=0.7,
        shuffle_buffer_size=100,
        seed=42,
    )

    items = list(dataset)
    assert len(items) == 1
    assert items[0]["sequence"] == "MPEPTIDE"


def test_hf_streaming_dataset_casts_precursor_mz_to_float32(tmp_path: Path) -> None:
    root = tmp_path / "hf_precursor_precision"
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    _write_stream(split_dir / "data-00000-of-00001.arrow", _sample_shard_data_precursor_precision())
    dataset_info = DatasetInfo(splits={"train": {"name": "train", "num_examples": 1, "num_bytes": 0}})
    dataset_info.write_to_directory(str(root))

    dataset = StreamingDataset(
        root_dir=split_dir,
        is_preprocessed=True,
        shuffle_buffer_size=100,
        seed=42,
    )

    item = next(iter(dataset))
    assert float(item["precursor_mz_observed"]) == float(np.float32(363.6666))
    assert float(item["model_precursor_mz"]) == float(np.float32(363.6666))


def test_hf_streaming_dataset_reads_observed_precursor_mz(hf_split_with_metadata: Path) -> None:
    dataset = StreamingDataset(
        root_dir=hf_split_with_metadata,
        is_preprocessed=True,
        shuffle_buffer_size=100,
        seed=42,
    )

    item = next(iter(dataset))
    assert "precursor_mz" not in item
    assert float(item["precursor_mz_observed"]) == float(np.float32(500.2))
    assert float(item["model_precursor_mz"]) == float(np.float32(500.2))


@pytest.mark.parametrize("observed_first", [False, True])
def test_stream_rejects_shard_without_observed_mz(tmp_path, observed_first) -> None:
    psm_only = _sample_shard_data()
    psm_only.pop("precursor_mz_observed")
    shards = [_sample_shard_data(), psm_only] if observed_first else [psm_only, _sample_shard_data()]
    root = _make_hf_split(tmp_path, "mixed", shards)
    shard = "data-00001-of-00002" if observed_first else "data-00000-of-00002"
    with pytest.raises(ValueError, match=rf"{shard}\.arrow: precursor_mz_observed is required"):
        StreamingDataset(root, is_preprocessed=True, shuffle_buffer_size=10, seed=42)


def test_invalid_observed_arrow_precursor_identifies_spectrum(tmp_path) -> None:
    observed = _sample_shard_data()
    observed["precursor_mz_observed"][0] = None
    observed["source_file"] = ["run.raw"] * 2
    root = _make_hf_split(tmp_path, "invalid", [observed])
    dataset = StreamingDataset(root, is_preprocessed=True, shuffle_buffer_size=10, seed=42)
    with pytest.raises(ValueError, match=r"run\.raw, spectrum 0: expected a finite positive precursor m/z"):
        next(iter(dataset))


@pytest.fixture
def hf_split_with_precursor_ms1_peak_mz(tmp_path: Path) -> Path:
    data = _sample_shard_data()
    data["precursor_ms1_peak_mz"] = [499.7, float("nan")]
    return _make_hf_split(tmp_path, "hf_precursor_mono", [data])


@pytest.mark.parametrize(
    ("precursor_input", "precursor_mz_observed_expected"),
    [("ms1_peak", [499.7, 599.8]), ("observed", [500.2, 599.8])],
)
def test_hf_streaming_dataset_uses_precursor_ms1_peak_mz_where_present(
    hf_split_with_precursor_ms1_peak_mz: Path,
    precursor_input: str,
    precursor_mz_observed_expected: list[float],
) -> None:
    dataset = StreamingDataset(
        root_dir=hf_split_with_precursor_ms1_peak_mz,
        is_preprocessed=True,
        shuffle_buffer_size=100,
        seed=42,
        precursor_input=precursor_input,
    )

    items = list(dataset)
    expected = [float(np.float32(value)) for value in precursor_mz_observed_expected]
    assert [float(item["precursor_mz_observed"]) for item in items] == expected
    assert [float(item["model_precursor_mz"]) for item in items] == expected


def test_hf_streaming_dataset_precursor_ms1_peak_mz_requires_column(hf_split_with_metadata: Path) -> None:
    with pytest.raises(ValueError, match="precursor_ms1_peak_mz"):
        StreamingDataset(
            root_dir=hf_split_with_metadata,
            is_preprocessed=True,
            shuffle_buffer_size=100,
            seed=42,
            precursor_input="ms1_peak",
        )


@pytest.fixture
def hf_split_with_instrument_precursor(tmp_path: Path) -> Path:
    """Three rows of one charge: a stored value, no stored value, and a peptide the instrument did not select."""
    data = {name: [*values, values[0]] for name, values in _sample_shard_data().items()}
    data["precursor_mz_observed"] = [500.7, 599.8, 500.7]
    data["precursor_instrument_mono_mz"] = [500.2, float("nan"), 500.2]
    data["precursor_ms1_peak_mz"] = [float("nan"), 599.3, 501.4]
    data["precursor_selected"] = [True, True, False]
    return _make_hf_split(tmp_path, "hf_instrument_precursor", [data])


@pytest.mark.parametrize(
    ("isolation_centre_swap_prob", "precursor_mz_observed_expected"),
    [(0.0, [500.2, 599.8, 501.4]), (1.0, [500.7, 599.8, 501.4])],
)
def test_hf_streaming_dataset_instrument_precursor_input(
    hf_split_with_instrument_precursor: Path,
    isolation_centre_swap_prob: float,
    precursor_mz_observed_expected: list[float],
) -> None:
    dataset = StreamingDataset(
        root_dir=hf_split_with_instrument_precursor,
        is_preprocessed=True,
        shuffle_buffer_size=100,
        seed=42,
        precursor_input="instrument",
        isolation_centre_swap_prob=isolation_centre_swap_prob,
    )

    items = list(dataset)
    expected = [float(np.float32(value)) for value in precursor_mz_observed_expected]
    assert [float(item["precursor_mz_observed"]) for item in items] == expected
    assert [float(item["model_precursor_mz"]) for item in items] == expected


def test_hf_streaming_dataset_isolation_centre_swap_share(hf_split_with_instrument_precursor: Path) -> None:
    dataset = StreamingDataset(
        root_dir=hf_split_with_instrument_precursor,
        is_preprocessed=True,
        shuffle_buffer_size=100,
        seed=42,
        precursor_input="instrument",
        isolation_centre_swap_prob=0.25,
    )

    stored_row = [float(next(iter(dataset))["model_precursor_mz"]) for _ in range(400)]
    swapped = sum(value == float(np.float32(500.7)) for value in stored_row)
    assert set(stored_row) == {float(np.float32(500.2)), float(np.float32(500.7))}
    assert 60 <= swapped <= 140


def test_hf_streaming_dataset_instrument_precursor_requires_columns(hf_split_with_precursor_ms1_peak_mz: Path) -> None:
    with pytest.raises(ValueError, match="precursor_instrument_mono_mz"):
        StreamingDataset(
            root_dir=hf_split_with_precursor_ms1_peak_mz,
            is_preprocessed=True,
            shuffle_buffer_size=100,
            seed=42,
            precursor_input="instrument",
        )


def test_hf_streaming_dataset_isolation_centre_swap_needs_instrument_input(
    hf_split_with_precursor_ms1_peak_mz: Path,
) -> None:
    with pytest.raises(ValueError, match="isolation_centre_swap_prob"):
        StreamingDataset(
            root_dir=hf_split_with_precursor_ms1_peak_mz,
            is_preprocessed=True,
            shuffle_buffer_size=100,
            seed=42,
            precursor_input="ms1_peak",
            isolation_centre_swap_prob=0.25,
        )


def test_datamodule_trains_on_observed_precursors_with_augmentation(hf_split_with_metadata: Path) -> None:
    datamodule = DeNovoDataModule(
        train_paths=str(hf_split_with_metadata),
        dataset_type="streaming",
        preprocessing=PreprocessingConfig(),
        alphabet=Alphabet(),
        is_preprocessed=True,
        n_workers=0,
        hf_shuffle_buffer_size=100,
        precursor_match_mode="ppm",
        precursor_input="observed",
        augmentation_config=AugmentationConfig(enabled=True, isolation_centre_swap_prob=0.25),
    )
    datamodule.setup("fit")

    model_inputs = sorted(float(item["model_precursor_mz"]) for item in datamodule.train_dataset)
    assert model_inputs == [float(np.float32(500.2)), float(np.float32(599.8))]


def test_datamodule_swaps_the_isolation_centre_on_the_training_split_only(
    hf_split_with_instrument_precursor: Path,
) -> None:
    datamodule = DeNovoDataModule(
        train_paths=str(hf_split_with_instrument_precursor),
        valid_paths=str(hf_split_with_instrument_precursor),
        dataset_type="streaming",
        preprocessing=PreprocessingConfig(),
        alphabet=Alphabet(),
        is_preprocessed=True,
        n_workers=0,
        hf_shuffle_buffer_size=100,
        precursor_match_mode="ppm",
        precursor_input="instrument",
        augmentation_config=AugmentationConfig(enabled=True, isolation_centre_swap_prob=1.0),
    )
    datamodule.setup("fit")

    def model_inputs(dataset: StreamingDataset) -> list[float]:
        return sorted(float(item["model_precursor_mz"]) for item in itertools.islice(dataset, 3))

    assert model_inputs(datamodule.train_dataset) == sorted(float(np.float32(value)) for value in (500.7, 599.8, 501.4))
    assert model_inputs(datamodule.valid_dataset) == sorted(float(np.float32(value)) for value in (500.2, 599.8, 501.4))


def test_hf_streaming_dataset_max_length_filter(hf_split_with_metadata: Path, caplog) -> None:
    """Over-length peptides are skipped while streaming and the drop is logged.

    With ``max_length=8`` the budget is ``10`` decoder positions. ``PEPTIDE`` (7 tokens ->
    10 positions) fits; ``MPEPTIDE`` (8 tokens -> 11 positions) does not, so it is skipped
    from the output and reported in the summary as ``1/2``.
    """
    dataset = StreamingDataset(
        root_dir=hf_split_with_metadata,
        is_preprocessed=True,
        shuffle_buffer_size=100,
        seed=42,
        alphabet=Alphabet(),
        max_length=8,
    )

    items = list(dataset)

    assert len(items) == 1
    assert items[0]["sequence"] == "PEPTIDE"
    assert "Filtered 1/2 streamed peptides exceeding max_length=8" in caplog.text


def test_hf_streaming_encoding_error_preserves_source_identity(hf_split_with_unsupported_target, alphabet) -> None:
    dataset = StreamingDataset(
        root_dir=hf_split_with_unsupported_target,
        is_preprocessed=True,
        shuffle_buffer_size=100,
        seed=42,
    )
    items = list(dataset)
    assert [item["source_file"] for item in items] == ["first.raw", "second.raw"]

    with pytest.raises(UnsupportedPeptideEncodingError, match="fixed vocabulary") as caught:
        Collator(alphabet)(items)

    trace = "".join(traceback.format_exception(caught.value))
    assert "batch_idx=1, source_file='second.raw', spec_idx=79" in trace


@pytest.mark.parametrize("sequence", ["AMA", "AMM"])
def test_hf_streaming_dataset_preserves_internal_terminal_annotation(tmp_path: Path, sequence: str) -> None:
    annotation = "Met->Hse@M^Any_C-term"
    data = _sample_shard_data()
    data.update(
        {
            "sequence": [sequence, sequence + "A"],
            "nAA": [len(sequence), len(sequence) + 1],
            "mods": [annotation, annotation],
            "mod_sites": ["2", "2"],
        }
    )
    split_dir = _make_hf_split(tmp_path, "hf_internal_terminal_annotation", [data])
    alphabet = Alphabet()
    dataset = StreamingDataset(
        root_dir=split_dir,
        is_preprocessed=True,
        shuffle_buffer_size=100,
        seed=42,
        alphabet=alphabet,
        max_length=len(sequence) + 1,
    )

    items = list(dataset)

    assert len(items) == 1
    item = items[0]
    assert (item["sequence"], item["mods"], item["mod_sites"]) == (sequence, annotation, "2")
    encoded = alphabet.encode(item["sequence"], item["mods"], item["mod_sites"])
    assert encoded == [alphabet.tok_to_idx[token] for token in ("A", f"[{annotation}]", sequence[-1])]
    assert alphabet.encoded_length(item["sequence"], item["mods"], item["mod_sites"]) == len(encoded)


def test_hf_streaming_dataset_max_length_log_excludes_coverage_filtered(
    hf_split_coverage_and_overlength: Path, caplog
) -> None:
    """The max_length summary counts only peptides that passed the coverage filter.

    This mirrors ``InMemoryDataset``, whose denominator is the post-coverage table. One
    low-coverage row is dropped first, leaving two peptides considered, one of which is
    over-length -> ``1/2`` (not ``1/3``).
    """
    dataset = StreamingDataset(
        root_dir=hf_split_coverage_and_overlength,
        is_preprocessed=True,
        min_sequence_coverage=0.5,
        shuffle_buffer_size=100,
        seed=42,
        alphabet=Alphabet(),
        max_length=8,
    )

    items = list(dataset)

    assert [item["sequence"] for item in items] == ["PEPTIDE"]
    assert "Filtered 1/2 streamed peptides exceeding max_length=8" in caplog.text


def test_read_hf_split_num_examples_reads_dataset_metadata(hf_split_with_metadata: Path) -> None:
    assert read_hf_split_num_examples(hf_split_with_metadata) == 2


def test_read_hf_split_num_examples_requires_dataset_info(tmp_path: Path) -> None:
    split_dir = tmp_path / "train"
    split_dir.mkdir(parents=True)
    _write_stream(split_dir / "data-00000-of-00001.arrow", _sample_shard_data())

    with pytest.raises(FileNotFoundError):
        read_hf_split_num_examples(split_dir)


def test_read_hf_split_num_examples_requires_split_entry(tmp_path: Path) -> None:
    root = tmp_path / "hf_dataset"
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    _write_stream(split_dir / "data-00000-of-00001.arrow", _sample_shard_data())

    dataset_info = DatasetInfo(splits={"validation": {"name": "validation", "num_examples": 1, "num_bytes": 0}})
    dataset_info.write_to_directory(str(root))

    with pytest.raises(KeyError):
        read_hf_split_num_examples(split_dir)


def test_hf_streaming_dataset_set_epoch_changes_shuffle_order(hf_split_with_metadata_many: Path) -> None:
    dataset = StreamingDataset(
        root_dir=hf_split_with_metadata_many,
        is_preprocessed=True,
        shuffle=True,
        shuffle_buffer_size=100,
        seed=123,
    )

    dataset.set_epoch(0)
    epoch0 = [int(item["spec_idx"]) for item in dataset]
    dataset.set_epoch(1)
    epoch1 = [int(item["spec_idx"]) for item in dataset]

    assert sorted(epoch0) == list(range(10))
    assert sorted(epoch1) == list(range(10))
    assert epoch0 != epoch1


def test_hf_streaming_dataset_uses_split_dataset_by_node(
    monkeypatch: pytest.MonkeyPatch, hf_split_with_metadata_many: Path
) -> None:
    monkeypatch.setattr("alphanovo.dataset.arrow_dataset.torch.distributed.is_available", lambda: True)
    monkeypatch.setattr("alphanovo.dataset.arrow_dataset.torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("alphanovo.dataset.arrow_dataset.torch.distributed.get_world_size", lambda: 2)

    per_rank_indices: dict[int, list[int]] = {}
    for rank in (0, 1):
        monkeypatch.setattr("alphanovo.dataset.arrow_dataset.torch.distributed.get_rank", lambda rank=rank: rank)
        dataset = StreamingDataset(
            root_dir=hf_split_with_metadata_many,
            is_preprocessed=True,
            shuffle=False,
            shuffle_buffer_size=100,
            seed=42,
        )
        per_rank_indices[rank] = [int(item["spec_idx"]) for item in dataset]

    rank0 = set(per_rank_indices[0])
    rank1 = set(per_rank_indices[1])
    assert rank0
    assert rank1
    assert rank0.isdisjoint(rank1)
    assert rank0 | rank1 == set(range(10))


def test_hf_streaming_dataset_set_epoch_changes_shuffle_order_after_split_by_node(
    monkeypatch: pytest.MonkeyPatch, hf_split_with_metadata_many: Path
) -> None:
    monkeypatch.setattr("alphanovo.dataset.arrow_dataset.torch.distributed.is_available", lambda: True)
    monkeypatch.setattr("alphanovo.dataset.arrow_dataset.torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("alphanovo.dataset.arrow_dataset.torch.distributed.get_world_size", lambda: 2)
    monkeypatch.setattr("alphanovo.dataset.arrow_dataset.torch.distributed.get_rank", lambda: 0)

    dataset = StreamingDataset(
        root_dir=hf_split_with_metadata_many,
        is_preprocessed=True,
        shuffle=True,
        shuffle_buffer_size=100,
        seed=123,
    )

    dataset.set_epoch(0)
    epoch0 = [int(item["spec_idx"]) for item in dataset]
    dataset.set_epoch(1)
    epoch1 = [int(item["spec_idx"]) for item in dataset]

    assert epoch0
    assert epoch1
    assert epoch0 != epoch1
