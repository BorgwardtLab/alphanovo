import pandas as pd
import pytest
from parse_prism_output import category_counts, load_identifications


@pytest.fixture
def pep_annotation() -> pd.DataFrame:
    """Minimal ``*.pep.csv.gz``-shaped frame using the ``Annotation`` stratum column."""
    return pd.DataFrame(
        {
            "Peptide": ["P1", "P2", "P3", "P4", "P5"],
            "Annotation": ["CDS", "UTR5", "CDS", "Unknown", "CDS"],
            "Decoy": ["T", "B", "D", "T", "T"],
            "Q": [0.005, 0.005, 0.005, 0.005, 0.02],
            "Sequence": ["SEQ1", "SEQ2", "SEQ3", "SEQ4", "SEQ5"],
        }
    )


@pytest.fixture
def pep_category() -> pd.DataFrame:
    """Same shape but using the older ``Category`` stratum column."""
    return pd.DataFrame(
        {
            "Peptide": ["P1", "P2"],
            "Category": ["ncRNA", "Intronic"],
            "Decoy": ["T", "T"],
            "Q": [0.01, 0.005],
            "Sequence": ["SEQ10", "SEQ11"],
        }
    )


def test_load_identifications_filters_decoys_unknown_and_fdr(pep_annotation: pd.DataFrame) -> None:
    ids = load_identifications(pep_annotation, q=0.01)
    # D row (P3) and Unknown row (P4) and Q>q row (P5, Q=0.02) must be dropped.
    # P1 (T, CDS, Q=0.005) and P2 (B, UTR5, Q=0.005) must survive.
    assert set(ids["Peptide"]) == {"P1", "P2"}
    assert set(ids["category"]) == {"CDS", "UTR5"}
    assert ids.loc[ids["Peptide"] == "P1", "category"].iloc[0] == "CDS"
    assert ids.loc[ids["Peptide"] == "P2", "category"].iloc[0] == "UTR5"
    assert ids.index.tolist() == list(range(len(ids)))


def test_load_identifications_uses_category_column_when_no_annotation(pep_category: pd.DataFrame) -> None:
    ids = load_identifications(pep_category, q=0.01)
    assert set(ids["category"]) == {"ncRNA", "Intronic"}


def test_category_counts_counts_distinct_sequence() -> None:
    ids = pd.DataFrame(
        {
            "category": ["CDS", "CDS", "UTR5"],
            "Sequence": ["SEQ1", "SEQ1", "SEQ2"],
        }
    )
    counts = category_counts(ids)
    assert set(counts.columns) == {"category", "n_peptides"}
    cds_row = counts.loc[counts["category"] == "CDS"]
    assert cds_row["n_peptides"].iloc[0] == 1
    utr_row = counts.loc[counts["category"] == "UTR5"]
    assert utr_row["n_peptides"].iloc[0] == 1


def test_category_counts_sorted_by_category() -> None:
    ids = pd.DataFrame(
        {
            "category": ["UTR5", "CDS", "ncRNA"],
            "Sequence": ["A", "B", "C"],
        }
    )
    counts = category_counts(ids)
    assert counts["category"].tolist() == sorted(counts["category"].tolist())
