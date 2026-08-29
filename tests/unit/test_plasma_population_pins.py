"""Defaults that pin every plasma command to the same analysis inputs.

The scientific threshold, donor roster, and finalized DIA cohort directory live in the importable
plasma configuration module.
"""

import importlib
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from experiments.plasma import cohort_dia_search, fasta_match
from experiments.plasma.panels import (
    figure4,
    full_composite,
    panel_style,
    plasma_composite,
    plasma_panel_data,
    unassigned_peptide_report,
)
from experiments.plasma.plasma_config import DIA_COHORT_DIR, DONORS, MIN_RESOLVED_RESIDUES, N_DONORS

BCR_DIR = Path(__file__).resolve().parents[2] / "experiments" / "plasma" / "bcr"


@pytest.fixture(scope="module")
def plasma_bcr_data():
    """The flat `bcr` data module, which is importable only with its own directory on the path."""
    sys.path.insert(0, str(BCR_DIR))
    try:
        yield importlib.import_module("plasma_bcr_data")
    finally:
        sys.path.remove(str(BCR_DIR))


def test_every_default_uses_the_shared_dia_cohort_path(plasma_bcr_data) -> None:
    assert plasma_panel_data.DEFAULT_DATA_ROOT is DIA_COHORT_DIR
    assert plasma_bcr_data.DEFAULT_DIA_CONFIRMED_ROOT is DIA_COHORT_DIR
    assert cohort_dia_search.CANONICAL_COHORT is DIA_COHORT_DIR
    assert cohort_dia_search.DONOR_PATTERN is fasta_match.DONOR_PATTERN


def test_both_sides_name_the_same_bcr_results_root(plasma_bcr_data) -> None:
    assert plasma_panel_data.DEFAULT_BCR_RESULTS_DIR == plasma_bcr_data.RESULTS_DIR


def test_the_scientific_configuration_names_the_decided_population() -> None:
    assert MIN_RESOLVED_RESIDUES == 9
    assert tuple(f"Ind{index}" for index in range(1, 19)) == DONORS
    assert len(DONORS) == N_DONORS


def test_plasma_dia_admission_is_prepared_before_core_cli_stages() -> None:
    config = OmegaConf.load(Path(__file__).resolve().parents[2] / "config/dia_search/dataset/lab_cohort_tryptic.yaml")

    assert "min_resolved_residues" not in config.filter
    assert config.speclib.min_len == MIN_RESOLVED_RESIDUES
    assert cohort_dia_search._resolved_residue_count("PEPTIDEKR") == MIN_RESOLVED_RESIDUES
    assert cohort_dia_search._resolved_residue_count("PEPT[IDE]KR") < MIN_RESOLVED_RESIDUES


def test_the_panel_series_writes_where_the_composites_read() -> None:
    """One directory. Two meant a panel command wrote to one and a composite read the other."""
    for module, parameter in (
        (figure4.render, "out_dir"),
        (full_composite.render, "panel_dir"),
        (plasma_composite.render, "panel_dir"),
    ):
        default = module.__defaults__[list(module.__code__.co_varnames).index(parameter)].default
        assert default == panel_style.DEFAULT_OUT_DIR, f"{module.__qualname__}.{parameter}"
    assert unassigned_peptide_report.DEFAULT_STANDARD_PANEL_DIR == panel_style.DEFAULT_OUT_DIR
    assert unassigned_peptide_report.DEFAULT_PANEL_DIR.parent == panel_style.DEFAULT_OUT_DIR
