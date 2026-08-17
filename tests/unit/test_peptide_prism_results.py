"""Tests for reusable Peptide-PRISM result handling."""

from pathlib import Path

import pandas as pd

from alphanovo.peptide_prism.aggregation import aggregate, build_breakdown, empirical_fdr_gate
from alphanovo.peptide_prism.parsing import load_identifications


def test_load_identifications_filters_decoys_unknown_and_q_values() -> None:
    psms = pd.DataFrame(
        {
            "Sequence": ["KEEP", "DECOY", "UNKNOWN", "HIGH_Q"],
            "Annotation": ["CDS", "CDS", "Unknown", "UTR5"],
            "Decoy": ["T", "D", "T", "T"],
            "Q": [0.005, 0.001, 0.001, 0.02],
        }
    )

    result = load_identifications(psms, q=0.01)

    assert result[["Sequence", "category"]].to_dict("records") == [{"Sequence": "KEEP", "category": "CDS"}]


def test_aggregate_partitions_repeated_peptides_by_explicit_priority(tmp_path: Path) -> None:
    pd.DataFrame(
        {
            "Sequence": ["SHARED", "UTR_ONLY"],
            "Annotation": ["UTR5", "UTR5"],
            "Decoy": ["T", "T"],
            "Q": [0.001, 0.002],
        }
    ).to_csv(tmp_path / "run_a.pep.csv.gz", index=False)
    pd.DataFrame(
        {
            "Sequence": ["SHARED", "CDS_ONLY"],
            "Annotation": ["CDS", "CDS"],
            "Decoy": ["T", "T"],
            "Q": [0.003, 0.004],
        }
    ).to_csv(tmp_path / "run_b.pep.csv.gz", index=False)

    counts = aggregate(tmp_path, annotation_priority=("CDS", "UTR5"), q=0.01)

    assert dict(zip(counts["annotation"], counts["n_peptides"], strict=True)) == {"CDS": 2, "UTR5": 1}


def test_empirical_fdr_gate_keeps_only_targets_inside_the_last_valid_cutoff() -> None:
    psms = pd.DataFrame(
        {
            "Sequence": ["A", "B", "DECOY", "C"],
            "Annotation": ["UTR5"] * 4,
            "Decoy": ["T", "T", "D", "T"],
            "Q": [0.001, 0.002, 0.003, 0.004],
        }
    )

    result = empirical_fdr_gate(psms, fdr=0.01)

    assert result["Sequence"].tolist() == ["A", "B"]


def test_build_breakdown_separates_variants_from_non_canonical_counts() -> None:
    counts = pd.DataFrame(
        {
            "annotation": ["CDS", "UTR5", "Intronic", "Substitution"],
            "n_peptides": [1000, 30, 12, 5],
        }
    )

    breakdown = build_breakdown(counts)

    assert (breakdown.canonical, breakdown.non_canonical, breakdown.variant, breakdown.total) == (1000, 42, 5, 1047)
    assert breakdown.groups == [
        ("5′ UTR", 30),  # noqa: RUF001
        ("3′ UTR", 0),  # noqa: RUF001
        ("Off-frame", 0),
        ("ncRNA", 0),
        ("Intronic", 12),
        ("Intergenic", 0),
    ]
