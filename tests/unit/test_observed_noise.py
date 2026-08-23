import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from datasets import DatasetInfo
from pyarrow import ipc

from alphanovo.dataset.observed_noise import (
    NOISE_SOURCE_CONTEXT,
    NOISE_SOURCE_OWN,
    NOISE_SOURCE_SAME_PEPTIDE,
    NoisePool,
    ObservedNoiseIndex,
    ObservedNoiseMatchConfig,
    deduplicate_noise_pool,
    sample_noise_pool,
)
from alphanovo.utils.arrow_splits import row_from_table
from scripts.preprocessing.build_observed_noise_dataset import build_observed_noise_dataset


def test_canonical_defaults_match_recorded_pipeline() -> None:
    config = ObservedNoiseMatchConfig()

    assert config.rt_windows == (0.01, 0.025, 0.05)
    assert config.nce_tolerance == 2.0
    assert config.precursor_mz_tolerance == 100.0
    assert config.conflict_tolerance_da == 0.05
    assert config.own_unlabeled_keep_prob == 0.25
    assert config.same_peptide_unlabeled_keep_prob == 1.0
    assert config.context_unlabeled_keep_prob == 1.0
    assert (config.unlabeled_count_scale_min, config.unlabeled_count_scale_max) == (0.6, 1.6)
    assert config.unlabeled_count_scale_sigma == 0.25
    assert (config.min_unlabeled_peaks, config.max_unlabeled_peaks) == (10, 600)
    assert config.noise_dedup_tolerance_da == 0.05
    assert config.noise_sampling_temperature == 0.5
    assert (config.max_same_peptide_donor_attempts, config.max_context_donor_attempts) == (8, 32)


@pytest.fixture
def observed_noise_rows() -> list[dict]:
    return [
        {
            "mod_seq_hash": 10,
            "mod_seq_charge_hash": 100,
            "charge": 2,
            "nce": 25.0,
            "activation": "HCD",
            "metadata_project_name": "project_a",
            "metadata_partition_name": "partition",
            "metadata_raw_name": "raw_a",
            "raw_name": "raw_a",
            "rt_norm": 0.500,
            "precursor_mz": 500.0,
            "precursor_mz_observed": 500.2,
            "rt": 50.0,
            "mods": "",
            "mod_sites": "",
            "sequence": "PEPTIDE",
            "nAA": 7,
            "spec_idx": 1,
            "score": 100.0,
            "mzs": [100.0, 150.0, 200.0, 250.0],
            "intensities": [10.0, 90.0, 30.0, 70.0],
            "fragment_types": [98, 255, 121, 255],
            "fragment_charges": [1, 255, 1, 255],
            "fragment_numbers": [1, 255, 2, 255],
        },
        {
            "mod_seq_hash": 20,
            "mod_seq_charge_hash": 200,
            "charge": 2,
            "nce": 25.0,
            "activation": "HCD",
            "metadata_project_name": "project_a",
            "metadata_partition_name": "partition",
            "metadata_raw_name": "raw_a",
            "raw_name": "raw_a",
            "rt_norm": 0.505,
            "precursor_mz": 520.0,
            "precursor_mz_observed": 520.1,
            "rt": 50.5,
            "mods": "",
            "mod_sites": "",
            "sequence": "OTHER",
            "nAA": 5,
            "spec_idx": 2,
            "score": 90.0,
            "mzs": [100.02, 180.0, 220.0, 300.0],
            "intensities": [100.0, 10.0, 30.0, 60.0],
            "fragment_types": [255, 255, 255, 255],
            "fragment_charges": [255, 255, 255, 255],
            "fragment_numbers": [255, 255, 255, 255],
        },
        {
            "mod_seq_hash": 10,
            "mod_seq_charge_hash": 101,
            "charge": 2,
            "nce": 25.0,
            "activation": "HCD",
            "metadata_project_name": "project_a",
            "metadata_partition_name": "partition",
            "metadata_raw_name": "raw_a",
            "raw_name": "raw_a",
            "rt_norm": 0.506,
            "precursor_mz": 501.0,
            "precursor_mz_observed": 501.0,
            "rt": 50.6,
            "mods": "",
            "mod_sites": "",
            "sequence": "PEPTIDE",
            "nAA": 7,
            "spec_idx": 3,
            "score": 80.0,
            "mzs": [110.0, 210.0],
            "intensities": [20.0, 20.0],
            "fragment_types": [255, 255],
            "fragment_charges": [255, 255],
            "fragment_numbers": [255, 255],
        },
        {
            "mod_seq_hash": 10,
            "mod_seq_charge_hash": 102,
            "charge": 2,
            "nce": 25.0,
            "activation": "HCD",
            "metadata_project_name": "project_a",
            "metadata_partition_name": "partition",
            "metadata_raw_name": "raw_b",
            "raw_name": "raw_b",
            "rt_norm": 0.507,
            "precursor_mz": 502.0,
            "precursor_mz_observed": 502.0,
            "rt": 50.7,
            "mods": "",
            "mod_sites": "",
            "sequence": "PEPTIDE",
            "nAA": 7,
            "spec_idx": 4,
            "score": 70.0,
            "mzs": [230.0, 240.0],
            "intensities": [25.0, 25.0],
            "fragment_types": [255, 255],
            "fragment_charges": [255, 255],
            "fragment_numbers": [255, 255],
        },
    ]


@pytest.fixture
def observed_noise_split(tmp_path: Path, observed_noise_rows: list[dict]) -> Path:
    root = tmp_path / "hf_dataset"
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    table = pa.Table.from_pylist(observed_noise_rows)
    with (split_dir / "data-00000-of-00001.arrow").open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)
    DatasetInfo(
        splits={"train": {"name": "train", "num_examples": len(observed_noise_rows), "num_bytes": 0}}
    ).write_to_directory(str(root))
    return root


def test_observed_noise_index_selects_different_peptide(observed_noise_split: Path) -> None:
    split_dir = observed_noise_split / "train"
    index = ObservedNoiseIndex.from_arrow_split(split_dir)
    with (split_dir / "data-00000-of-00001.arrow").open("rb") as handle:
        table = ipc.open_stream(handle).read_all()
    target_row = row_from_table(table, 0)
    target = index.metadata_from_row(target_row)

    match = index.select_donor(
        target,
        np.random.default_rng(7),
        ObservedNoiseMatchConfig(rt_windows=(0.01,), min_unlabeled_peaks=1),
    )

    assert match is not None
    assert int(index.mod_seq_hashes[match.index_position]) != int(target_row["mod_seq_hash"])
    assert match.match_level.startswith("same_raw_exact_nce")


def test_same_peptide_donor_requires_matching_acquisition_context(observed_noise_split: Path) -> None:
    split_dir = observed_noise_split / "train"
    index = ObservedNoiseIndex.from_arrow_split(split_dir)
    with (split_dir / "data-00000-of-00001.arrow").open("rb") as handle:
        target_row = row_from_table(ipc.open_stream(handle).read_all(), 0)
    target = index.metadata_from_row(target_row)
    config = ObservedNoiseMatchConfig(rt_windows=(0.01,), nce_tolerance=2.0, precursor_mz_tolerance=100.0)

    match = index.select_same_peptide_donor(target, np.random.default_rng(7), config)

    assert match is not None
    assert int(index.mod_seq_hashes[match.index_position]) == target.mod_seq_hash
    assert int(index.charges[match.index_position]) == target.charge
    assert int(index.activation_codes[match.index_position]) == target.activation_code
    assert match.nce_delta <= config.nce_tolerance
    assert match.rt_norm_delta <= config.rt_windows[-1]
    assert match.precursor_mz_delta <= config.precursor_mz_tolerance
    assert match.match_level == "same_peptide_matched:rt<=0.01"

    incompatible_targets = (
        dataclasses.replace(target, charge=3),
        dataclasses.replace(target, activation_code=target.activation_code + 1),
        dataclasses.replace(target, nce=30.0),
        dataclasses.replace(target, rt_norm=0.8),
        dataclasses.replace(target, precursor_mz=800.0),
    )
    for incompatible_target in incompatible_targets:
        assert index.select_same_peptide_donor(incompatible_target, np.random.default_rng(7), config) is None


def test_build_observed_noise_dataset_writes_augmented_split(observed_noise_split: Path, tmp_path: Path) -> None:
    output_root = tmp_path / "observed_noise_out"

    summary = build_observed_noise_dataset(
        observed_noise_split,
        output_root,
        target_sample_modulus=101,
        target_sample_remainder=100,
        target_max_psms_per_mod_seq_charge=2,
        match_config=ObservedNoiseMatchConfig(
            rt_windows=(0.01,),
            min_unlabeled_peaks=1,
            max_unlabeled_peaks=10,
            unlabeled_count_scale_sigma=0.0,
            own_unlabeled_keep_prob=0.0,
        ),
    )

    assert summary["copies_augmented"] == 1
    assert summary["original_rows"] == 4
    assert summary["output_rows"] == 5
    output_shards = sorted((output_root / "train").glob("data-*-of-*.arrow"))
    assert len(output_shards) == 1
    with output_shards[0].open("rb") as handle:
        table = ipc.open_stream(handle).read_all()
    rows = table.to_pylist()
    original_row = next(row for row in rows if row["spec_idx"] == 1 and row["observed_noise_copy"] == -1)
    row = next(row for row in rows if row["spec_idx"] == 1 and row["observed_noise_copy"] == 0)
    assert original_row["observed_noise_match_level"] == "original"
    assert original_row["observed_noise_final_unlabeled_count"] == 2
    assert row["observed_noise_same_peptide_donor_count"] == 1
    assert row["observed_noise_same_peptide_match_levels"] == "same_peptide_matched:rt<=0.01"
    assert "observed_noise_same_peptide_donor_mod_seq_hash" not in row
    assert row["observed_noise_match_level"].startswith("same_peptide")
    assert row["observed_noise_context_donor_count"] == 0
    assert row["observed_noise_final_unlabeled_count"] == 2
    assert row["fragment_types"].count(255) == 2


def test_build_observed_noise_dataset_backfills_context(observed_noise_split: Path, tmp_path: Path) -> None:
    output_root = tmp_path / "observed_noise_context_out"

    summary = build_observed_noise_dataset(
        observed_noise_split,
        output_root,
        target_sample_modulus=101,
        target_sample_remainder=100,
        target_max_psms_per_mod_seq_charge=2,
        match_config=ObservedNoiseMatchConfig(
            rt_windows=(0.01,),
            min_unlabeled_peaks=3,
            max_unlabeled_peaks=3,
            unlabeled_count_scale_sigma=0.0,
            own_unlabeled_keep_prob=0.0,
            same_peptide_unlabeled_keep_prob=0.0,
        ),
    )

    assert summary["copies_augmented"] == 1
    output_shard = next((output_root / "train").glob("data-*-of-*.arrow"))
    with output_shard.open("rb") as handle:
        table = ipc.open_stream(handle).read_all()
    row = next(row for row in table.to_pylist() if row["observed_noise_copy"] == 0)
    assert row["observed_noise_context_donor_count"] == 1
    assert row["observed_noise_context_kept_count"] == 3
    assert row["observed_noise_final_unlabeled_count"] == 3
    assert row["observed_noise_shortfall"] == 0


def test_build_observed_noise_dataset_uses_multiple_same_peptide_psms(
    observed_noise_split: Path,
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "observed_noise_multi_same_out"

    summary = build_observed_noise_dataset(
        observed_noise_split,
        output_root,
        target_sample_modulus=101,
        target_sample_remainder=100,
        target_max_psms_per_mod_seq_charge=2,
        match_config=ObservedNoiseMatchConfig(
            rt_windows=(0.01,),
            min_unlabeled_peaks=4,
            max_unlabeled_peaks=4,
            unlabeled_count_scale_sigma=0.0,
            own_unlabeled_keep_prob=0.0,
        ),
    )

    assert summary["copies_augmented"] == 1
    output_shard = next((output_root / "train").glob("data-*-of-*.arrow"))
    with output_shard.open("rb") as handle:
        table = ipc.open_stream(handle).read_all()
    row = next(row for row in table.to_pylist() if row["observed_noise_copy"] == 0)
    assert row["observed_noise_same_peptide_donor_count"] == 2
    assert row["observed_noise_same_peptide_kept_count"] == 4
    assert row["observed_noise_context_donor_count"] == 0
    assert row["observed_noise_final_unlabeled_count"] == 4


def test_build_observed_noise_dataset_bootstraps_nontryptic_groups_to_five(tmp_path: Path) -> None:
    root = tmp_path / "hf_dataset"
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    rows = [
        _bootstrap_row(11, 101, "PEPTIDE", 1, 50.0),
        _bootstrap_row(22, 202, "PEPTIQ", 2, 90.0),
        _bootstrap_row(22, 202, "PEPTIQ", 3, 80.0),
        _bootstrap_row(33, 303, "ABCDE", 4, 70.0),
        _bootstrap_row(33, 303, "ABCDE", 5, 60.0),
        _bootstrap_row(33, 303, "ABCDE", 6, 50.0),
        _bootstrap_row(33, 303, "ABCDE", 7, 40.0),
        _bootstrap_row(33, 303, "ABCDE", 8, 30.0),
        _bootstrap_row(44, 404, "PEPTIK", 9, 100.0, all_noise=True),
    ]
    row_shards = (rows[:3], rows[3:5], rows[5:7], rows[7:])
    schema = pa.Table.from_pylist(rows).schema
    for shard_idx, shard_rows in enumerate(row_shards):
        table = pa.Table.from_pylist(shard_rows, schema=schema)
        with (
            (split_dir / f"data-{shard_idx:05d}-of-00004.arrow").open("wb") as handle,
            ipc.new_stream(handle, table.schema) as writer,
        ):
            writer.write_table(table)
    DatasetInfo(splits={"train": {"name": "train", "num_examples": len(rows), "num_bytes": 0}}).write_to_directory(
        str(root)
    )

    output_root = tmp_path / "observed_noise"
    summary = build_observed_noise_dataset(
        root,
        output_root,
        match_config=ObservedNoiseMatchConfig(
            rt_windows=(0.01,),
            min_unlabeled_peaks=1,
            max_unlabeled_peaks=1,
            unlabeled_count_scale_sigma=0.0,
            own_unlabeled_keep_prob=0.0,
        ),
    )

    assert summary["original_rows"] == 9
    assert summary["copies_planned"] == 7
    assert summary["copies_augmented"] == 7
    assert summary["output_rows"] == 16
    assert summary["output_shards"] == 4
    assert summary["output_shard_rows_min"] == 4
    assert summary["output_shard_rows_max"] == 4
    assert summary["target_copy_plan"]["augmented_groups"] == 2
    assert summary["target_copy_plan"]["saturated_groups"] == 1
    output_shards = sorted((output_root / "train").glob("data-*-of-*.arrow"))
    assert len(output_shards) == 4
    output_rows = []
    for output_shard in output_shards:
        with output_shard.open("rb") as handle:
            output_table = ipc.open_stream(handle).read_all()
        assert output_table.num_rows == 4
        output_rows.extend(output_table.to_pylist())
    originals = [row for row in output_rows if row["observed_noise_match_level"] == "original"]
    augmented = [row for row in output_rows if row["observed_noise_match_level"] != "original"]

    assert len(originals) == 9
    assert len(augmented) == 7
    assert all("observed_noise_own_kept_count" in row for row in output_rows)
    assert all("observed_noise_self_kept_count" not in row for row in output_rows)
    assert "own_unlabeled_keep_prob" in summary["match_config"]
    assert "self_unlabeled_keep_prob" not in summary["match_config"]
    assert sum(row["mod_seq_charge_hash"] == 101 for row in augmented) == 4
    assert sum(row["mod_seq_charge_hash"] == 202 for row in augmented) == 3
    assert sum(row["mod_seq_charge_hash"] == 303 for row in augmented) == 0
    assert sum(row["mod_seq_charge_hash"] == 404 for row in augmented) == 0


def test_deduplicate_noise_pool_keeps_highest_intensity() -> None:
    pool = NoisePool(
        mzs=np.array([150.03, 150.01, 200.0], dtype=np.float32),
        intensities=np.array([10.0, 20.0, 5.0], dtype=np.float32),
        sources=np.array([NOISE_SOURCE_OWN, NOISE_SOURCE_SAME_PEPTIDE, NOISE_SOURCE_CONTEXT], dtype=np.uint8),
    )

    deduped = deduplicate_noise_pool(pool, tolerance_da=0.05)

    np.testing.assert_allclose(deduped.mzs, np.array([150.01, 200.0], dtype=np.float32))
    np.testing.assert_allclose(deduped.intensities, np.array([20.0, 5.0], dtype=np.float32))
    np.testing.assert_array_equal(
        deduped.sources,
        np.array([NOISE_SOURCE_SAME_PEPTIDE, NOISE_SOURCE_CONTEXT], dtype=np.uint8),
    )


def test_sample_noise_pool_uses_requested_count() -> None:
    pool = NoisePool(
        mzs=np.array([100.0, 200.0, 300.0], dtype=np.float32),
        intensities=np.array([1.0, 10.0, 100.0], dtype=np.float32),
        sources=np.array([NOISE_SOURCE_OWN, NOISE_SOURCE_SAME_PEPTIDE, NOISE_SOURCE_CONTEXT], dtype=np.uint8),
    )

    sampled = sample_noise_pool(pool, 2, np.random.default_rng(1), temperature=0.5)

    assert sampled.size == 2


def _bootstrap_row(
    mod_seq_hash: int,
    mod_seq_charge_hash: int,
    sequence: str,
    spec_idx: int,
    score: float,
    *,
    all_noise: bool = False,
) -> dict:
    fragment_types = [255, 255] if all_noise else [98, 255]
    fragment_charges = [255, 255] if all_noise else [1, 255]
    fragment_numbers = [255, 255] if all_noise else [1, 255]
    return {
        "mod_seq_hash": mod_seq_hash,
        "mod_seq_charge_hash": mod_seq_charge_hash,
        "charge": 2,
        "nce": 25.0,
        "activation": "HCD",
        "metadata_project_name": "project_a",
        "metadata_partition_name": "partition",
        "metadata_raw_name": "raw_a",
        "raw_name": "raw_a",
        "rt_norm": 0.500,
        "precursor_mz": 500.0 + spec_idx,
        "precursor_mz_observed": 500.0 + spec_idx,
        "rt": 50.0,
        "mods": "",
        "mod_sites": "",
        "sequence": sequence,
        "nAA": len(sequence),
        "spec_idx": spec_idx,
        "score": score,
        "mzs": [100.0 + spec_idx, 200.0 + spec_idx],
        "intensities": [10.0, 90.0],
        "fragment_types": fragment_types,
        "fragment_charges": fragment_charges,
        "fragment_numbers": fragment_numbers,
    }


def _build_bootstrap_fixture(root: Path) -> None:
    """Write a four-shard train split whose non-tryptic groups sit below the bootstrap target."""
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    rows = [
        _bootstrap_row(11, 101, "PEPTIDE", 1, 50.0),
        _bootstrap_row(22, 202, "PEPTIQ", 2, 90.0),
        _bootstrap_row(22, 202, "PEPTIQ", 3, 80.0),
        _bootstrap_row(33, 303, "ABCDE", 4, 70.0),
        _bootstrap_row(33, 303, "ABCDE", 5, 60.0),
        _bootstrap_row(33, 303, "ABCDE", 6, 50.0),
        _bootstrap_row(33, 303, "ABCDE", 7, 40.0),
        _bootstrap_row(33, 303, "ABCDE", 8, 30.0),
        _bootstrap_row(44, 404, "PEPTIK", 9, 100.0, all_noise=True),
    ]
    schema = pa.Table.from_pylist(rows).schema
    for shard_idx, shard_rows in enumerate((rows[:3], rows[3:5], rows[5:7], rows[7:])):
        table = pa.Table.from_pylist(shard_rows, schema=schema)
        with (
            (split_dir / f"data-{shard_idx:05d}-of-00004.arrow").open("wb") as handle,
            ipc.new_stream(handle, table.schema) as writer,
        ):
            writer.write_table(table)
    DatasetInfo(splits={"train": {"name": "train", "num_examples": len(rows), "num_bytes": 0}}).write_to_directory(
        str(root)
    )


def _run_bootstrap(root: Path, *, workers: int) -> tuple[dict, Path]:
    output_root = root.parent / f"{root.name}_observed_noise"
    summary = build_observed_noise_dataset(
        root,
        output_root,
        workers=workers,
        match_config=ObservedNoiseMatchConfig(
            rt_windows=(0.01,),
            min_unlabeled_peaks=1,
            max_unlabeled_peaks=1,
            unlabeled_count_scale_sigma=0.0,
            own_unlabeled_keep_prob=0.0,
        ),
    )
    return summary, output_root


def _split_shard_hashes(split_dir: Path) -> list[str]:
    return [hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(split_dir.glob("data-*-of-*.arrow"))]


def test_bootstrap_output_is_identical_across_worker_counts(tmp_path: Path) -> None:
    """Splitting output shards across workers must not change a single generated row.

    Each synthetic copy seeds its own generator from its identity, so the result cannot depend
    on how shards were partitioned.
    """
    serial_root = tmp_path / "serial"
    parallel_root = tmp_path / "parallel"
    _build_bootstrap_fixture(serial_root)
    _build_bootstrap_fixture(parallel_root)

    serial_summary, serial_output = _run_bootstrap(serial_root, workers=1)
    parallel_summary, parallel_output = _run_bootstrap(parallel_root, workers=3)

    assert serial_summary["output_rows"] == parallel_summary["output_rows"]
    assert serial_summary["copies_augmented"] == parallel_summary["copies_augmented"]
    assert _split_shard_hashes(serial_output / "train") == _split_shard_hashes(parallel_output / "train")
