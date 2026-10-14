"""Reject corpus or validation drift before comparison training starts."""

from copy import deepcopy

import pytest
from experiments.instanovo_metaptcm.train_resumable import validate_input_counts
from omegaconf import OmegaConf


def test_comparison_input_counts_accept_exact_audited_inputs():
    config = OmegaConf.create({"trial": {"expected_input_rows": {"training": 12, "validation": 3}}})
    receipt = {"training": {"rows": 12}, "validation": {"rows": 3}}
    original_config = OmegaConf.to_container(config)
    original_receipt = deepcopy(receipt)

    assert validate_input_counts(config, receipt) is None
    assert OmegaConf.to_container(config) == original_config
    assert receipt == original_receipt


def test_comparison_input_counts_allow_unconstrained_pilots():
    config = OmegaConf.create({"trial": {"expected_input_rows": None}})

    assert validate_input_counts(config, {}) is None
    assert config.trial.expected_input_rows is None


@pytest.mark.parametrize(
    "expected",
    [
        {},
        {"training": 12},
        {"training": 12, "validation": 3, "test": 2},
        {"training": 0, "validation": 3},
        {"training": 12, "validation": -1},
        {"training": True, "validation": 3},
        {"training": 12, "validation": False},
        {"training": 12.0, "validation": 3},
        {"training": 12, "validation": "3"},
        [12, 3],
        12,
    ],
)
def test_comparison_input_counts_reject_invalid_expected_schema(expected):
    config = OmegaConf.create({"trial": {"expected_input_rows": expected}})
    receipt = {"training": {"rows": 12}, "validation": {"rows": 3}}

    with pytest.raises(ValueError, match="positive integer training and validation counts"):
        validate_input_counts(config, receipt)


@pytest.mark.parametrize(
    ("split", "actual"),
    [
        ("training", 11),
        ("training", 13),
        ("validation", 2),
        ("validation", 4),
        ("training", 12.0),
        ("training", "12"),
        ("validation", True),
    ],
)
def test_comparison_input_counts_reject_audited_count_mismatch(split, actual):
    config = OmegaConf.create({"trial": {"expected_input_rows": {"training": 12, "validation": 3}}})
    receipt = {"training": {"rows": 12}, "validation": {"rows": 3}}
    receipt[split]["rows"] = actual

    with pytest.raises(ValueError, match=f"Comparison {split} row count mismatch"):
        validate_input_counts(config, receipt)
