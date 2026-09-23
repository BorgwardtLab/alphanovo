"""Contract for the NovoBench cross-check.

The comparison is easy to make meaningless, so each test here defends one way it was getting made
meaningless: an unscoped average, a reference silently compared against the wrong cell, a metric
name that no longer exists, a numeric repr the parser has not seen, and NovoBench's "peptide
precision" being our peptide recall.
"""

import json

import pandas as pd
import pytest

from experiments.benchmark.crosscheck_novobench import (
    DEFAULT_REFERENCE,
    compare_to_novobench,
    load_scope_from_metrics,
    normalize_metric_names,
)
from experiments.benchmark.score import SCORING_SCHEMA_VERSION

METRIC = "test/mass_precision_recall_batched_pep_recall"


@pytest.fixture
def reference(tmp_path):
    path = tmp_path / "reference.csv"
    pd.DataFrame(
        {
            "model": ["Casanovo"],
            "dataset": ["nine_v1_leaked"],
            "species": ["saccharomyces_cerevisiae"],
            "metric": [METRIC],
            "value": [0.481],
        }
    ).to_csv(path, index=False)
    return path


@pytest.fixture
def master():
    return pd.DataFrame(
        {
            "model": ["Casanovo", "Casanovo"],
            "dataset": ["nine_v1_leaked", "five_deleaked"],
            "species": ["saccharomyces_cerevisiae", "N_crassa"],
            "metric": [METRIC, METRIC],
            "value": [0.6085, 0.1751],
        }
    )


def test_scope_is_required(master, reference):
    """Scope cannot be defaulted: NovoBench publishes one fold, not an all-cells mean."""
    with pytest.raises(TypeError):
        compare_to_novobench(master, reference)  # type: ignore[call-arg]


def test_scope_selects_one_cell_not_the_mean(master, reference):
    """The compared value must be the scoped cell's, not an average across cells."""
    result = compare_to_novobench(master, reference, dataset="nine_v1_leaked", species="saccharomyces_cerevisiae")
    assert len(result) == 1
    # 0.6085 alone, not (0.6085 + 0.1751) / 2 == 0.3918.
    assert result["ours"].iloc[0] == pytest.approx(0.6085)
    assert result["delta"].iloc[0] == pytest.approx(0.1275, abs=1e-4)


def test_mismatched_reference_scope_is_refused(master, reference):
    """A reference scoped to one cell must not be compared against another."""
    with pytest.raises(ValueError, match="does not match the requested"):
        compare_to_novobench(master, reference, dataset="five_deleaked", species="N_crassa")


def test_absent_scope_raises_instead_of_returning_empty(master, tmp_path):
    """An unmatched scope is a mistake, not an empty report.

    Uses a reference without scope columns, so the reference-scope guard stays inert and the
    master-table lookup is what has to fail.
    """
    unscoped = tmp_path / "unscoped.csv"
    pd.DataFrame({"model": ["Casanovo"], "metric": [METRIC], "value": [0.481]}).to_csv(unscoped, index=False)
    with pytest.raises(ValueError, match="no rows for dataset"):
        compare_to_novobench(master, unscoped, dataset="nine_v1_leaked", species="no_such_species")


def test_legacy_gate_era_names_are_mapped_forward():
    """Removing the confidence gate deleted the `_ungated` duplicates; old artifacts still use them."""
    frame = pd.DataFrame({"metric": ["test/mass_precision_recall_batched_ungated_pep_recall"]})
    assert normalize_metric_names(frame)["metric"].tolist() == [METRIC]


def test_comparison_joins_across_metric_name_generations(master, reference):
    """A gate-era master table must still join to a current reference, not drop the arm."""
    legacy = master.assign(metric="test/mass_precision_recall_batched_ungated_pep_recall")
    result = compare_to_novobench(legacy, reference, dataset="nine_v1_leaked", species="saccharomyces_cerevisiae")
    assert len(result) == 1
    assert result["ours"].iloc[0] == pytest.approx(0.6085)


def test_loader_reads_every_numeric_repr(tmp_path):
    """Torch, numpy and bare reprs all appear in $BENCH/metrics; all three must parse."""
    metrics = tmp_path / "metrics"
    metrics.mkdir()
    (metrics / "Casanovo_nine_v1_leaked.csv").write_text(
        "species,test/mass_precision_recall_batched,test/mass_auc,test/mass_recall_at_fdr\n"
        "saccharomyces_cerevisiae,"
        "\"{'aa_prec': tensor(0.7140), 'pep_recall': tensor(0.6085)}\","
        "0.7738694805877192,"
        "\"{'recall': np.float64(4.1694462975316875e-05), 'threshold': np.float32(0.9389192)}\"\n"
    )
    (metrics / "Casanovo_nine_v1_leaked.csv.provenance.json").write_text(
        json.dumps({"scoring_schema_version": SCORING_SCHEMA_VERSION})
    )

    long = load_scope_from_metrics(metrics, "nine_v1_leaked")
    values = dict(zip(long["metric"], long["value"], strict=True))
    assert values["test/mass_precision_recall_batched_pep_recall"] == pytest.approx(0.6085)
    assert values["test/mass_auc"] == pytest.approx(0.7738694805877192)
    # numpy reprs are the third generation, and the one that broke the first parser.
    assert values["test/mass_recall_at_fdr_recall"] == pytest.approx(4.1694462975316875e-05)
    assert values["test/mass_recall_at_fdr_threshold"] == pytest.approx(0.9389192, abs=1e-6)
    assert long["model"].unique().tolist() == ["Casanovo"]


def test_loader_rejects_stale_scoring_schema(tmp_path):
    metrics = tmp_path / "metrics"
    metrics.mkdir()
    path = metrics / "Casanovo_nine_v1_leaked.csv"
    path.write_text("species,value\nspecies,0.5\n")
    path.with_name(f"{path.name}.provenance.json").write_text(
        json.dumps({"scoring_schema_version": "benchmark-metrics-v2"})
    )

    with pytest.raises(ValueError, match="stale scoring schema"):
        load_scope_from_metrics(metrics, "nine_v1_leaked")


def test_shipped_reference_maps_peptide_precision_onto_recall():
    """NovoBench's "peptide-level precision" divides by all spectra, so it is our pep_recall.

    Mapping it onto our pep_precision would compare different denominators and read low.
    """
    reference = pd.read_csv(DEFAULT_REFERENCE)
    metrics = set(reference["metric"])
    assert METRIC in metrics
    assert "test/mass_precision_recall_batched_pep_precision" not in metrics
    # The reference is a single published fold; it must say so rather than leave scope implied.
    assert set(reference["dataset"]) == {"nine_v1_leaked"}
    assert set(reference["species"]) == {"saccharomyces_cerevisiae"}
    assert not any("ungated" in metric for metric in metrics)


def test_flag_fires_only_above_the_band(master, reference):
    """The band is what separates "differs" from "agrees"; both sides of it must behave."""
    wide = compare_to_novobench(
        master, reference, dataset="nine_v1_leaked", species="saccharomyces_cerevisiae", band=0.5
    )
    narrow = compare_to_novobench(
        master, reference, dataset="nine_v1_leaked", species="saccharomyces_cerevisiae", band=0.01
    )
    assert not wide["flag"].iloc[0]
    assert narrow["flag"].iloc[0]


def test_return_schema_is_stable(master, reference):
    """Callers render these columns; the order and the non-negative delta are the contract."""
    result = compare_to_novobench(master, reference, dataset="nine_v1_leaked", species="saccharomyces_cerevisiae")
    assert list(result.columns) == ["model", "metric", "ours", "novobench", "delta", "flag"]
    assert result["delta"].ge(0).all()


def test_models_absent_from_the_reference_are_excluded(reference):
    """The join is an inner one: our own arms have no NovoBench counterpart to compare against."""
    master = pd.DataFrame(
        {
            "model": ["Casanovo", "AlphaNovo"],
            "dataset": ["nine_v1_leaked", "nine_v1_leaked"],
            "species": ["saccharomyces_cerevisiae", "saccharomyces_cerevisiae"],
            "metric": [METRIC, METRIC],
            "value": [0.6085, 0.90],
        }
    )
    result = compare_to_novobench(master, reference, dataset="nine_v1_leaked", species="saccharomyces_cerevisiae")
    assert result["model"].tolist() == ["Casanovo"]


def test_duplicate_rows_within_one_scope_are_averaged(reference):
    """Averaging within a scope is intended; averaging across scopes is what was removed."""
    master = pd.DataFrame(
        {
            "model": ["Casanovo", "Casanovo"],
            "dataset": ["nine_v1_leaked", "nine_v1_leaked"],
            "species": ["saccharomyces_cerevisiae", "saccharomyces_cerevisiae"],
            "metric": [METRIC, METRIC],
            "value": [0.60, 0.62],
        }
    )
    result = compare_to_novobench(master, reference, dataset="nine_v1_leaked", species="saccharomyces_cerevisiae")
    assert len(result) == 1
    assert result["ours"].iloc[0] == pytest.approx(0.61)
