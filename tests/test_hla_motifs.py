"""Tests for the HLA motif comparison statistics used by the supplementary logo figure.

The motif code lives in ``experiments/immunopeptidomics/shared`` (``motifs``) and
``experiments/immunopeptidomics/hla_1`` (``plot_motif_logos``) and uses bare
intra-directory imports, so both directories are placed on ``sys.path`` here.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

_EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments" / "immunopeptidomics"
for _dir in (_EXPERIMENTS / "shared", _EXPERIMENTS / "hla_1"):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import motifs  # noqa: E402
import plot_motif_logos  # noqa: E402

A_IDX = motifs.AA_TO_IDX["A"]
C_IDX = motifs.AA_TO_IDX["C"]
I_IDX = motifs.AA_TO_IDX["I"]
L_IDX = motifs.AA_TO_IDX["L"]


@pytest.fixture
def peaked_reference() -> np.ndarray:
    """A peaked 9-position probability matrix (L folded into I) to use as a reference."""
    return motifs.observed_probability_matrix(["ACDEFGHIK", "ACDEFMHIK", "ACDWFGHIK"])


def test_compare_pfms_identical_is_perfect(peaked_reference: np.ndarray) -> None:
    result = motifs.compare_pfms(peaked_reference, peaked_reference)
    assert result["spearman_ic"] == pytest.approx(1.0)
    assert result["jsd_ic"] == pytest.approx(0.0, abs=1e-9)


def test_merge_il_folds_l_into_i() -> None:
    matrix = np.zeros((1, 20))
    matrix[0, L_IDX] = 0.3
    matrix[0, I_IDX] = 0.1
    merged = motifs.merge_il(matrix)
    assert merged[0, L_IDX] == 0.0
    assert merged[0, I_IDX] == pytest.approx(0.4)
    assert matrix[0, L_IDX] == 0.3  # original untouched


def test_compare_pfms_ignores_l_column(peaked_reference: np.ndarray) -> None:
    """The metric is computed over the 19 mass-bearing classes; the L column is dropped."""
    baseline = motifs.compare_pfms(peaked_reference, peaked_reference)
    observed = peaked_reference.copy()
    reference = peaked_reference.copy()
    observed[:, L_IDX] = 0.5  # arbitrary garbage in the structurally-zero L slot
    reference[:, L_IDX] = 0.9
    mutated = motifs.compare_pfms(observed, reference)
    assert mutated["spearman_ic"] == pytest.approx(baseline["spearman_ic"])
    assert mutated["jsd_ic"] == pytest.approx(baseline["jsd_ic"])


def test_observed_probability_matrix_folds_l_into_i() -> None:
    """Leucine-containing peptides must contribute to the I column, not L (catches a dropped merge)."""
    observed = motifs.observed_probability_matrix(["LAAAAAAAA", "LAAAAAAAA"])
    assert observed[0, L_IDX] == 0.0
    assert observed[0, :].argmax() == I_IDX


def test_jsd_is_base_two_distance_in_unit_interval() -> None:
    observed = np.zeros((1, 20))
    reference = np.zeros((1, 20))
    observed[0, A_IDX] = 1.0
    reference[0, C_IDX] = 1.0
    result = motifs.compare_pfms(observed, reference)
    assert result["jsd_ic"] == pytest.approx(1.0)


def test_compare_pfms_position_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="position mismatch"):
        motifs.compare_pfms(np.zeros((9, 20)), np.zeros((8, 20)))


def test_bootstrap_ci_is_deterministic(peaked_reference: np.ndarray) -> None:
    peptides = ["ACDEFGHIK", "ACDEFMHIK", "ACDWFGHIK", "ACDEFGHIK", "WCDEFGHIK"]
    first = motifs.bootstrap_similarity_ci(peptides, peaked_reference, rng=np.random.default_rng(123), n_boot=64)
    second = motifs.bootstrap_similarity_ci(peptides, peaked_reference, rng=np.random.default_rng(123), n_boot=64)
    assert first == second
    assert first["spearman_ic_lo"] <= first["spearman_ic_hi"]


def test_background_null_is_deterministic(peaked_reference: np.ndarray) -> None:
    first = motifs.background_null_sanity(peaked_reference, 200, rng=np.random.default_rng(7), n_null=64)
    second = motifs.background_null_sanity(peaked_reference, 200, rng=np.random.default_rng(7), n_null=64)
    assert first == second
    assert first["null_sd_r"] >= 0.0


def test_peptides_to_index_array_rejects_ragged() -> None:
    with pytest.raises(ValueError, match="ragged"):
        motifs.peptides_to_index_array(["ACDEF", "ACD"])


def test_load_nine_mer_binders_filters_length_and_alphabet(tmp_path: Path) -> None:
    cell_dir = tmp_path / "alphanovo" / "10ms"
    cell_dir.mkdir(parents=True)
    table = (
        "peptide\tallele\tscore\trank\n"
        "ACDEFGHIK\tHLA-A01:01\t0.9\t0.1\n"  # valid 9-mer
        "ACDEFGHI\tHLA-A01:01\t0.9\t0.1\n"  # 8-mer, dropped
        "ACDEFGHIKL\tHLA-A01:01\t0.9\t0.1\n"  # 10-mer, dropped
        "ACDEFGHIX\tHLA-A01:01\t0.9\t0.1\n"  # non-standard residue, dropped
    )
    (cell_dir / "binding_predictions.tsv").write_text(table)
    result = plot_motif_logos.load_nine_mer_binders("10ms", tmp_path)
    assert list(result["peptide"]) == ["ACDEFGHIK"]


def _cell_task(peptides: list[str], reference: np.ndarray, seed: int) -> tuple:
    return ("10ms", "HLA-A01:01", peptides, reference, np.random.SeedSequence(seed), 32, 32, motifs.DEFAULT_PSEUDOCOUNT)


def test_compute_cell_is_deterministic(peaked_reference: np.ndarray) -> None:
    peptides = ["ACDEFGHIK", "ACDEFMHIK", "ACDWFGHIK", "ACDEFGHIK", "WCDEFGHIK"]
    scalar_keys = [k for k in plot_motif_logos.TSV_COLUMNS if k not in ("gradient", "allele")]
    first = plot_motif_logos.compute_cell(_cell_task(peptides, peaked_reference, 5))
    second = plot_motif_logos.compute_cell(_cell_task(peptides, peaked_reference, 5))
    assert {k: first[k] for k in scalar_keys} == {k: second[k] for k in scalar_keys}
    assert first["obs_minus_null"] == pytest.approx(first["spearman_ic"] - first["null_mean_r"])


def test_compute_cell_position_mismatch_raises(peaked_reference: np.ndarray) -> None:
    eight_position_reference = peaked_reference[:8]
    with pytest.raises(ValueError, match="positions"):
        plot_motif_logos.compute_cell(_cell_task(["ACDEFGHIK"], eight_position_reference, 1))
