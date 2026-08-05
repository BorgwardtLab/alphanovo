from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from alphabase.peptide.fragment import SERIES_MAPPING, UNANNOTATED_TYPE

from alphanovo.dataset.observed_noise import outside_conflict_window
from alphanovo.dataset.peptdeep_backbone import (
    INTENSITY_BIN_LABELS,
    PEPTDEEP_FRAGMENT_TYPES,
    BackboneDropoutTable,
    PeptDeepBackboneConfig,
    add_peptdeep_backbone_audit_fields,
    load_backbone_dropout_table,
    replace_backbone_with_peptdeep,
    rng_for_synthetic_copy,
)


@pytest.fixture
def synthetic_row_factory():
    def factory(*, mzs: list[float], intensities: list[float], fragment_types: list[int]) -> dict:
        fragment_labels = [
            1 if fragment_type != UNANNOTATED_TYPE else UNANNOTATED_TYPE for fragment_type in fragment_types
        ]
        return {
            "sequence": "PEP",
            "nAA": 3,
            "spec_idx": 123,
            "observed_noise_copy": 0,
            "observed_noise_match_level": "same_peptide",
            "mzs": mzs,
            "intensities": intensities,
            "fragment_types": fragment_types,
            "fragment_charges": fragment_labels,
            "fragment_numbers": fragment_labels,
        }

    return factory


@pytest.fixture
def prediction_matrices_factory():
    def factory(values: dict[tuple[str, int], tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
        intensities = np.zeros((2, len(PEPTDEEP_FRAGMENT_TYPES)), dtype=np.float32)
        mzs = np.full_like(intensities, np.nan)
        for (fragment_type, row_index), (intensity, mz) in values.items():
            column_index = PEPTDEEP_FRAGMENT_TYPES.index(fragment_type)
            intensities[row_index, column_index] = intensity
            mzs[row_index, column_index] = mz
        return intensities, mzs

    return factory


@pytest.fixture
def dropout_table_factory():
    def factory(keep_probability: float) -> BackboneDropoutTable:
        return BackboneDropoutTable(
            keep_probs={
                (fragment_type, label): keep_probability
                for fragment_type in PEPTDEEP_FRAGMENT_TYPES
                for label in INTENSITY_BIN_LABELS
            },
            source=str(Path("dropout.csv")),
        )

    return factory


def test_replace_backbone_caps_count_scales_sum_and_filters_noise(
    synthetic_row_factory,
    prediction_matrices_factory,
    dropout_table_factory,
) -> None:
    row = synthetic_row_factory(
        mzs=[50.0, 100.0, 150.02, 200.0, 300.0],
        intensities=[10.0, 40.0, 20.0, 60.0, 30.0],
        fragment_types=[
            UNANNOTATED_TYPE,
            SERIES_MAPPING["b"],
            UNANNOTATED_TYPE,
            SERIES_MAPPING["y"],
            UNANNOTATED_TYPE,
        ],
    )
    intensity_matrix, mz_matrix = prediction_matrices_factory(
        {
            ("b_z1", 0): (0.9, 150.0),
            ("b_H2O_z1", 0): (0.8, 180.0),
            ("y_z1", 0): (0.7, 220.0),
            ("y_NH3_z2", 1): (0.6, 260.0),
        }
    )

    replaced = replace_backbone_with_peptdeep(
        row,
        intensity_matrix,
        mz_matrix,
        dropout_table_factory(1.0),
        np.random.default_rng(3),
        PeptDeepBackboneConfig(conflict_tolerance_da=0.05, count_sampling_temperature=0.0),
    )

    assert replaced["peptdeep_backbone_status"] == "replaced"
    assert replaced["peptdeep_backbone_predicted_count"] == 4
    assert replaced["peptdeep_backbone_kept_count"] == 2
    assert replaced["peptdeep_backbone_noise_conflict_removed_count"] == 1
    assert len(replaced["mzs"]) == len(replaced["fragment_types"])
    assert replaced["mzs"] == sorted(replaced["mzs"])

    labeled = np.asarray(replaced["fragment_types"]) != UNANNOTATED_TYPE
    intensity_sum = np.asarray(replaced["intensities"], dtype=np.float32)[labeled].sum()
    assert np.isclose(float(intensity_sum), 100.0)
    assert 150.02 not in replaced["mzs"]


def test_copy_specific_rng_gives_different_dropout_masks(
    synthetic_row_factory,
    prediction_matrices_factory,
    dropout_table_factory,
) -> None:
    row = synthetic_row_factory(
        mzs=[100.0, 200.0],
        intensities=[40.0, 60.0],
        fragment_types=[SERIES_MAPPING["b"], SERIES_MAPPING["y"]],
    )
    intensity_matrix, mz_matrix = prediction_matrices_factory(
        {
            ("b_z1", 0): (0.9, 120.0),
            ("b_z2", 0): (0.8, 121.0),
            ("y_z1", 0): (0.7, 220.0),
            ("y_z2", 0): (0.6, 221.0),
        }
    )
    table = dropout_table_factory(0.5)

    first = replace_backbone_with_peptdeep(
        row | {"observed_noise_copy": 0},
        intensity_matrix,
        mz_matrix,
        table,
        rng_for_synthetic_copy(13, 123, 0),
        PeptDeepBackboneConfig(count_sampling_temperature=0.0),
    )
    second = replace_backbone_with_peptdeep(
        row | {"observed_noise_copy": 1},
        intensity_matrix,
        mz_matrix,
        table,
        rng_for_synthetic_copy(13, 123, 1),
        PeptDeepBackboneConfig(count_sampling_temperature=0.0),
    )

    assert first["mzs"] != second["mzs"]


def test_add_peptdeep_backbone_audit_fields_preserves_existing_schema() -> None:
    schema = pa.schema([pa.field("mzs", pa.list_(pa.float32()))])

    extended = add_peptdeep_backbone_audit_fields(schema)

    assert extended.field("mzs").type == pa.list_(pa.float32())
    assert extended.field("peptdeep_backbone_status").type == pa.string()


@pytest.mark.parametrize(
    ("original_intensity", "fragment_type", "prediction_values", "keep_probability", "expected_status"),
    [
        (
            1.0,
            UNANNOTATED_TYPE,
            {("b_z1", 0): (0.5, 100.0)},
            1.0,
            "no_labeled_backbone",
        ),
        (
            0.0,
            SERIES_MAPPING["b"],
            {("b_z1", 0): (0.5, 100.0)},
            1.0,
            "nonpositive_original_backbone",
        ),
        (1.0, SERIES_MAPPING["b"], {}, 1.0, "no_predicted_backbone"),
        (
            1.0,
            SERIES_MAPPING["b"],
            {("b_z1", 0): (0.5, 100.0)},
            0.0,
            "no_kept_backbone",
        ),
    ],
)
def test_replace_backbone_early_statuses(
    synthetic_row_factory,
    prediction_matrices_factory,
    dropout_table_factory,
    original_intensity: float,
    fragment_type: int,
    prediction_values: dict,
    keep_probability: float,
    expected_status: str,
) -> None:
    row = synthetic_row_factory(
        mzs=[100.0],
        intensities=[original_intensity],
        fragment_types=[fragment_type],
    )
    intensity_matrix, mz_matrix = prediction_matrices_factory(prediction_values)

    replaced = replace_backbone_with_peptdeep(
        row,
        intensity_matrix,
        mz_matrix,
        dropout_table_factory(keep_probability),
        np.random.default_rng(1),
        PeptDeepBackboneConfig(),
    )

    assert replaced["peptdeep_backbone_status"] == expected_status


def test_replace_backbone_scale_guard_leaves_row_unchanged(
    synthetic_row_factory,
    prediction_matrices_factory,
    dropout_table_factory,
) -> None:
    row = synthetic_row_factory(
        mzs=[100.0],
        intensities=[100.0],
        fragment_types=[SERIES_MAPPING["b"]],
    )
    intensity_matrix, mz_matrix = prediction_matrices_factory({("b_z1", 0): (0.001, 120.0)})

    replaced = replace_backbone_with_peptdeep(
        row,
        intensity_matrix,
        mz_matrix,
        dropout_table_factory(1.0),
        np.random.default_rng(1),
        PeptDeepBackboneConfig(max_backbone_scale=10.0),
    )

    assert replaced["peptdeep_backbone_status"] == "scale_exceeds_max"
    assert replaced["mzs"] == row["mzs"]
    assert replaced["peptdeep_backbone_scale"] > 10.0


def test_conflict_window_removes_exact_boundary() -> None:
    keep = outside_conflict_window(
        np.asarray([99.0, 98.999], dtype=np.float32),
        np.asarray([100.0], dtype=np.float32),
        1.0,
    )

    np.testing.assert_array_equal(keep, np.asarray([False, True]))


def test_load_backbone_dropout_table_accepts_recommended_keep_prob(tmp_path: Path) -> None:
    path = tmp_path / "dropout.csv"
    pd.DataFrame(
        [
            {"frag_type": fragment_type, "predicted_bin": label, "recommended_keep_prob": 0.5}
            for fragment_type in PEPTDEEP_FRAGMENT_TYPES
            for label in INTENSITY_BIN_LABELS
        ]
    ).to_csv(path, index=False)

    table = load_backbone_dropout_table(path)

    fragment_indices = np.asarray([PEPTDEEP_FRAGMENT_TYPES.index("b_z1")])
    probabilities = table.keep_probabilities_by_indices(fragment_indices, np.asarray([0.1]))
    np.testing.assert_array_equal(probabilities, np.asarray([0.5], dtype=np.float32))


def test_dropout_table_rejects_invalid_probability() -> None:
    with pytest.raises(ValueError, match="Keep probability"):
        BackboneDropoutTable({("b_z1", "<=1e-6"): 1.5}, source="bad.csv")


def test_replace_backbone_replaces_all_six_ion_series(
    synthetic_row_factory,
    prediction_matrices_factory,
    dropout_table_factory,
) -> None:
    row = synthetic_row_factory(
        mzs=[80.0, 100.0, 150.0, 200.0, 250.0],
        intensities=[5.0, 40.0, 15.0, 60.0, 8.0],
        fragment_types=[
            SERIES_MAPPING["c"],
            SERIES_MAPPING["b"],
            UNANNOTATED_TYPE,
            SERIES_MAPPING["y"],
            SERIES_MAPPING["z"],
        ],
    )
    intensity_matrix, mz_matrix = prediction_matrices_factory(
        {
            ("b_z1", 0): (0.9, 120.0),
            ("b_H2O_z1", 1): (0.8, 130.0),
            ("y_z1", 0): (0.7, 220.0),
            ("y_NH3_z2", 1): (0.6, 230.0),
        }
    )

    replaced = replace_backbone_with_peptdeep(
        row,
        intensity_matrix,
        mz_matrix,
        dropout_table_factory(1.0),
        np.random.default_rng(1),
        PeptDeepBackboneConfig(),
    )

    assert replaced["peptdeep_backbone_status"] == "replaced"
    assert replaced["peptdeep_backbone_original_backbone_count"] == 4
    assert replaced["peptdeep_backbone_preserved_other_count"] == 0
    types = np.asarray(replaced["fragment_types"], dtype=np.uint8)
    assert SERIES_MAPPING["c"] not in types
    assert SERIES_MAPPING["z"] not in types
    labeled = np.isin(types, tuple(SERIES_MAPPING.values()))
    assert set(types[labeled]) == {SERIES_MAPPING["b"], SERIES_MAPPING["y"]}
    charges = np.asarray(replaced["fragment_charges"], dtype=np.uint8)
    numbers = np.asarray(replaced["fragment_numbers"], dtype=np.uint8)
    assert set(zip(types[labeled], charges[labeled], numbers[labeled], strict=True)) == {
        (SERIES_MAPPING["b"], 1, 1),
        (SERIES_MAPPING["b"], 1, 2),
        (SERIES_MAPPING["y"], 1, 2),
        (SERIES_MAPPING["y"], 2, 1),
    }


def test_replace_backbone_preserves_unrecognised_labels(
    synthetic_row_factory,
    prediction_matrices_factory,
    dropout_table_factory,
) -> None:
    row = synthetic_row_factory(
        mzs=[100.0, 150.0, 200.0],
        intensities=[40.0, 15.0, 60.0],
        fragment_types=[SERIES_MAPPING["b"], 100, SERIES_MAPPING["y"]],
    )
    intensity_matrix, mz_matrix = prediction_matrices_factory({("b_z1", 0): (0.9, 120.0), ("y_z1", 0): (0.7, 220.0)})

    replaced = replace_backbone_with_peptdeep(
        row,
        intensity_matrix,
        mz_matrix,
        dropout_table_factory(1.0),
        np.random.default_rng(1),
        PeptDeepBackboneConfig(),
    )

    assert replaced["peptdeep_backbone_preserved_other_count"] == 1
    assert 100 in np.asarray(replaced["fragment_types"], dtype=np.uint8)
