import pandas as pd
import pytest

from experiments.plasma.figures import prepare_figure_data
from experiments.plasma.provenance import reference_variants


@pytest.fixture
def entries():
    return pd.DataFrame(
        [
            ("sp|P1|A_HUMAN", "P1", "ALB", "canonical", "MKTAYIAKQRQISFVKSHFSRQ"),
            ("sp|P1-2|A_HUMAN", "P1-2", "ALB", "isoform", "MKTAYIAKQRWWWWHFSRQ"),
            ("sp|P2|B_HUMAN", "P2", "IGHV3-23", "canonical", "EVQLLESGGGLVQPGGSLR"),
            ("sp|P3|C_HUMAN", "P3", "HBB", "canonical", "GAFSDGLAHLDNLKGTFATLSELH"),
            ("sp|P4|D_HUMAN", "P4", "HBD", "canonical", "GAFSDGLAHLDNLKGTFSQLSELH"),
        ],
        columns=["identifier", "accession", "gene", "kind", "sequence"],
    )


@pytest.fixture
def humsavar():
    return pd.DataFrame(
        [
            ("P1", 5, "Y", "F", "VAR_1", "LB/B", "rs1"),
            ("P1", 10, "R", "H", "VAR_2", "LP/P", "rs2"),
            ("P2", 5, "L", "V", "VAR_3", "LB/B", "rs3"),
            ("P3", 15, "G", "R", "VAR_4", "LB/B", "rs4"),
            ("P1", 14, "F", "Y", "VAR_5", "LB/B", "-"),
        ],
        columns=["accession", "position", "canonical_residue", "variant_residue", "humsavar_id", "category", "dbsnp"],
    )


def test_recorded_benign_variants_and_predicted_isoform_peptides_are_explained(entries, humsavar):
    assigned_to_reference = {"AFIAKQRQIS", "KQRWWWWHF", "QRWWWWHFS", "TAYLAKQRQ"}
    residual = {"TAFIAKQRQ", "AYIAKQHQISF", "EVQLVESGGGLVQ", "SDGLAHLDNLKR", "QRQISYVKSH"}
    explained = reference_variants.explained_peptides(
        assigned_to_reference, residual, entries, humsavar, predicted={"KQRWWWWHF"}
    )
    assert explained.set_index("peptide").relation.to_dict() == {"TAFIAKQRQ": "variant", "KQRWWWWHF": "isoform"}
    variant = explained.set_index("peptide").loc["TAFIAKQRQ"]
    assert (variant.accession, variant.position, variant.canonical_residue, variant.peptide_residue) == (
        "P1",
        5,
        "Y",
        "F",
    )
    assert (variant.gene, variant.humsavar_id, variant.dbsnp) == ("ALB", "VAR_1", "rs1")


def test_variant_and_isoform_peptides_take_their_own_sector_in_both_rings():
    annotations = pd.DataFrame(
        {"peptide": ["A", "B", "C", "D"], "provenance": ["canonical", "variant_isoform", "inferred_airr", "ncbi_other"]}
    )
    annotations = prepare_figure_data._assign_display_categories(annotations, {"C": "inferred_airr_fr5"})
    assert annotations.inner_category.tolist() == ["canonical", "variant_isoform", "no_direct", "ncbi_other"]
    counts = prepare_figure_data._ring_counts(annotations).set_index(["ring", "category"]).peptides
    assert counts["inner", "variant_isoform"] == counts["outer", "variant_isoform"] == 1
