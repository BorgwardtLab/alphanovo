from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from kaleidoscope.cli import app
from kaleidoscope.search import ExactPeptideSearcher

DATA = Path(__file__).parents[1] / "test_data" / "proteogenomics"


def test_ig_control_maps_real_airr_rows_with_mass_equivalence(tmp_path):
    peptides = tmp_path / "peptides.txt"
    peptides.write_text("AGHFDSYPYS\nDIQMTQSPS\nLSTSVGDRV\nMPEPTIDER\n", encoding="utf-8")
    out = tmp_path / "ig"

    result = CliRunner().invoke(
        app,
        [
            "ig-control",
            "--peptides",
            str(peptides),
            "--target-airr",
            str(DATA / "ig_target_airr.tsv"),
            "--control-airr",
            str(DATA / "ig_control_airr.tsv"),
            "--out-dir",
            str(out),
            "--n-shuffles",
            "8",
            "--seed",
            "7",
        ],
    )

    assert result.exit_code == 0, result.output
    summary = pd.read_csv(out / "ig_peptides.tsv", sep="\t").set_index("peptide")
    assert bool(summary.loc["AGHFDSYPYS", "target_match"])
    assert summary.loc["AGHFDSYPYS", "n_control_repertoires"] == 0
    assert bool(summary.loc["AGHFDSYPYS", "target_specific"])
    assert summary.loc["DIQMTQSPS", "n_control_repertoires"] == 1
    assert not bool(summary.loc["DIQMTQSPS", "target_specific"])
    assert not bool(summary.loc["LSTSVGDRV", "target_match"])
    assert not bool(summary.loc["MPEPTIDER", "target_match"])  # productive TCR rows are not IG evidence

    matches = pd.read_csv(out / "ig_matches.tsv", sep="\t")
    mass_match = matches[matches["peptide"] == "AGHFDSYPYS"].iloc[0]
    assert mass_match["matched_sequence"] == "QHFDSYPYS"
    assert mass_match["match_type"] == "mass-equivalent"
    assert mass_match["locus"] == "IGK"

    null = pd.read_csv(out / "ig_null_summary.tsv", sep="\t").iloc[0]
    assert null["metric"] == "target_specific_peptides"
    assert (null["observed"], null["n_shuffles"]) == (1, 8)
    assert 0 <= null["empirical_fdr"] <= 1
    assert 0 < null["p_value"] <= 1


def test_exact_searcher_preserves_labels_for_colliding_decoys():
    searcher = ExactPeptideSearcher({"first": "ACDEFGHIK", "second": "ACDEFGHIK"})

    assert searcher.matched_peptides("XACDEFGHIKY") == {"first", "second"}
