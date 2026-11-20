import pandas as pd
import pytest

from alphanovo.utils.dia_report import DIAReportPolicy
from experiments.plasma.figures import prepare_figure_data, prepare_pep_distribution, prepare_supplementary_data
from experiments.plasma.figures.compare_pep_distributions import compare_pep_distributions


def test_donor_counts_keep_any_own_and_own_only_repertoire_matches_distinct(tmp_path):
    keys = ["peptide", "plasma_donor"]
    observations = pd.DataFrame(
        [
            ("COMPATIBLE", "Ind1"),
            ("COMPATIBLE", "Ind2"),
            ("PUBLIC_REFERENCE", "Ind2"),
            ("PUBLIC_REFERENCE", "Ind3"),
            ("REPORT_SHARED", "Ind3"),
            ("INFERRED", "Ind1"),
            ("SHARED_REPERTOIRES", "Ind1"),
        ],
        columns=["peptide", "plasma_donor"],
    )
    annotations = pd.DataFrame(
        [
            ("COMPATIBLE", "reference_compatible"),
            ("PUBLIC_REFERENCE", "canonical"),
            ("REPORT_SHARED", "inferred_airr"),
            ("INFERRED", "inferred_airr"),
            ("SHARED_REPERTOIRES", "airr"),
        ],
        columns=["peptide", "provenance"],
    )
    assignments = annotations[["peptide"]].assign(
        alpha_novo_only=~annotations.peptide.isin({"PUBLIC_REFERENCE", "REPORT_SHARED"})
    )
    support = pd.DataFrame(
        [
            ("COMPATIBLE", "Ind1", "direct"),
            ("REPORT_SHARED", "Ind3", "direct"),
            ("INFERRED", "Ind1", "relaxed"),
            ("SHARED_REPERTOIRES", "Ind1", "direct"),
            ("SHARED_REPERTOIRES", "Ind1", "direct"),
            ("SHARED_REPERTOIRES", "Ind2", "relaxed"),
        ],
        columns=["peptide", "airr_donor", "evidence"],
    )
    population = prepare_figure_data._donor_peptide_population(observations, support, annotations, assignments)
    placements = pd.DataFrame(
        [
            ("COMPATIBLE", "Ind1", "direct", "IGK", "31;32"),
            ("COMPATIBLE", "Ind1", "direct", "IGK", "32"),
            ("COMPATIBLE", "Ind1", "direct", "IGH", "32"),
            ("COMPATIBLE", "Ind2", "direct", "IGK", "32"),
            ("SHARED_REPERTOIRES", "Ind1", "direct", "IGK", "32"),
            ("INFERRED", "Ind1", "direct", "IGL", ""),
        ],
        columns=["peptide", "plasma_donor", "view", "locus", "display_positions"],
    )
    eligible, coverage = prepare_figure_data._own_airr_coverage(
        population.loc[population.own_repertoire, keys], placements
    )
    assert set(eligible.loc[eligible.placed, ["peptide", "plasma_donor"]].itertuples(index=False, name=None)) == {
        ("COMPATIBLE", "Ind1"),
        ("SHARED_REPERTOIRES", "Ind1"),
    }
    assert set(eligible.loc[~eligible.placed, "peptide"]) == {"INFERRED", "REPORT_SHARED"}
    assert coverage.set_index(["locus", "display_position"]).donor_peptide_pairs.to_dict() == {
        ("IGK", 31): 1,
        ("IGK", 32): 2,
        ("IGH", 32): 1,
    }
    (tmp_path / "supplementary").mkdir()
    prepare_figure_data._write_donor_counts(population, tmp_path)
    counts = pd.read_csv(tmp_path / "supplementary/ig_private_peptides.tsv", sep="\t").set_index("plasma_donor")
    assert counts.to_dict("list") == {
        "all_private_peptides": [2, 0, 1],
        "private_reference_or_shared_peptides": [0, 0, 1],
        "private_peptides": [2, 0, 0],
        "private_unique_airr_peptides": [1, 0, 0],
        "inferred_private_peptides": [1, 0, 1],
        "public_peptides": [1, 1, 0],
        "private_airr_peptides": [2, 0, 0],
    }
    assert set(population.loc[population.ig, "peptide"]) == {"COMPATIBLE", "INFERRED", "SHARED_REPERTOIRES"}
    assert set(population.loc[population.private_ig_own, "peptide"]) == {"INFERRED", "SHARED_REPERTOIRES"}
    assert set(population.loc[population.private_ig_own_only, "peptide"]) == {"INFERRED"}


def test_framework_associations_count_distinct_records_and_coherent_support(tmp_path):
    directory = tmp_path / "inferred_airr"
    directory.mkdir()
    columns = [
        "peptide",
        "total_non_bagged_support",
        "framework_source",
        "locus",
        "left_framework_region",
        "left_sequence_aa",
        "right_framework_region",
        "right_sequence_aa",
        "left_overlap_length",
        "right_overlap_length",
    ]
    matches = pd.DataFrame(
        [
            ("PEPA", 5, "airr", "IGH", "FR1", "ONE", "FR2", "TWO", 3, 2),
            ("PEPA", 6, "airr", "IGH", "FR1", "ONE", "FR2", "TWO", 4, 2),
            ("PEPA", 5, "ncbi", "IGH", "FR1", "ONE", "FR2", "OTHER", 5, 0),
            ("PEPB", 9, "airr", "IGH", "FR1", "ONE", "FR2", "OTHER", 9, 0),
        ],
        columns=columns,
    )
    matches.to_csv(directory / "03_inferred_airr_framework_matches.tsv", sep="\t", index=False)
    analysis = prepare_figure_data._inferred_support_analysis(tmp_path)
    assert list(analysis.associations.itertuples(index=False, name=None)) == [
        ("PEPA", "airr", "IGH", "FR1", "ONE"),
        ("PEPA", "airr", "IGH", "FR2", "TWO"),
        ("PEPA", "ncbi", "IGH", "FR1", "ONE"),
        ("PEPB", "airr", "IGH", "FR1", "ONE"),
    ]
    copies = analysis.peptide_framework_copies.set_index("peptide")
    assert copies.loc[
        "PEPA", ["framework_support", "distinct_framework_copy_records", "distinct_literal_framework_sequences"]
    ].tolist() == [6, 3, 2]
    assert analysis.framework_sequences.iloc[0][
        ["distinct_peptides", "fwr6_peptides", "fwr9_plus_peptides", "match_groups"]
    ].tolist() == [2, 1, 1, 3]


def test_supplement_donor_evidence_keeps_undetected_matches_and_both_fields():
    observations = pd.DataFrame({"peptide": ["P", "Q"], "plasma_donor": ["Ind1", "Ind1"]})
    direct = pd.DataFrame(
        [
            ("P", "Ind1", "sequence_aa", 3),
            ("P", "Ind1", "sequence_alignment_aa", 2),
            ("P", "Ind2", "sequence_aa", 5),
        ],
        columns=["peptide", "donor", "sequence_field", "supporting_reads"],
    ).assign(match_methods="exact", candidate_targets=1)
    donors = prepare_supplementary_data._donor_evidence(observations, direct).set_index(["peptide", "donor"])
    assert donors.detected_in_plasma.to_dict() == {("P", "Ind1"): True, ("P", "Ind2"): False, ("Q", "Ind1"): True}
    assert donors.loc[
        ("P", "Ind1"), ["sequence_aa_supporting_reads", "sequence_alignment_aa_supporting_reads"]
    ].tolist() == [3, 2]
    assert pd.isna(donors.loc[("Q", "Ind1"), "sequence_aa_supporting_reads"])


def test_prepared_pep_histogram_retains_repeated_hits_and_includes_endpoints(tmp_path):
    rows = [
        (category, sequence + suffix, run, pep)
        for category, suffix in (("canonical", "K"), ("airr", "R"), ("inferred_airr", "A"))
        for sequence, run, pep in (("ACDEFGHI", "A", 0.0), ("ACDEFGHI", "B", 0.0), ("LMNPQRST", "A", 0.01))
    ]
    hits = pd.DataFrame(rows, columns=["provenance", "Stripped.Sequence", "Run", "PEP"])
    report = tmp_path / "report.parquet"
    hits.assign(
        **{"Protein.Ids": "alphanovo_1", "Q.Value": 0.001, "Precursor.Id": hits["Stripped.Sequence"] + "2"}
    ).to_parquet(report)
    assignments = (
        hits[["Stripped.Sequence", "provenance"]].drop_duplicates().rename(columns={"Stripped.Sequence": "peptide"})
    )
    assignments.to_csv(tmp_path / "peptide_provenance.tsv", sep="\t", index=False)
    policy = DIAReportPolicy(global_q_value_max=None, pep_value_max=0.01, min_peptide_length=9)
    output = tmp_path / "pep_distribution"
    prepare_pep_distribution.run(
        {
            "acceptance_policy": policy.to_dict(),
            "projection": {"report_path": str(report)},
            "provenance": {"output_dir": str(tmp_path)},
            "figure_inputs_dir": str(tmp_path),
        }
    )
    exported = pd.read_csv(output / "histogram.tsv", sep="\t")
    for _, category in exported.groupby("category"):
        assert len(category) == 40
        assert category.left.iloc[0] == 0.0
        assert category.right.iloc[-1] == 0.01
        assert category.hits.sum() == 3
        assert category.percent.sum() == pytest.approx(100)
        assert category.hits.iloc[0] == 2
        assert category.hits.iloc[-1] == 1
    summary = pd.read_csv(output / "summary.tsv", sep="\t").set_index("category")
    assert summary.hits.to_dict() == {"canonical": 3, "airr": 3, "inferred_airr": 3}
    assert summary.peptides.tolist() == [2, 2, 2]


@pytest.mark.parametrize(
    ("framework", "direct", "rank_biserial"),
    [
        ((0.001, 0.002), (0.003, 0.004), 1.0),
        ((0.003, 0.004), (0.001, 0.002), -1.0),
        ((0.002, 0.003), (0.002, 0.003), 0.0),
    ],
    ids=["framework_lower", "framework_higher", "equal"],
)
def test_pep_comparison_signs_effect_and_collapses_repeated_peptides(framework, direct, rank_biserial):
    peptides = [("F1", "inferred_airr"), ("F2", "inferred_airr"), ("D1", "airr"), ("D2", "airr")]
    peps = [*framework, *direct]
    hits = pd.DataFrame(
        [
            (peptide, provenance, pep)
            for (peptide, provenance), pep in zip(peptides, peps, strict=True)
            for _ in range(2)
        ],
        columns=["peptide", "provenance", "PEP"],
    )

    results = compare_pep_distributions(hits).set_index("level")

    assert results.rank_biserial.tolist() == [rank_biserial, rank_biserial]
    assert results.loc["observation", ["framework_n", "direct_n"]].tolist() == [4, 4]
    assert results.loc["peptide", ["framework_n", "direct_n"]].tolist() == [2, 2]
