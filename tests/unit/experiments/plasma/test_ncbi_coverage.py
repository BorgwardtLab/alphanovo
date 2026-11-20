import pandas as pd

from experiments.plasma.provenance.provenance_common import PeptideMappingEvidence
from experiments.plasma.provenance.sequence_relation import scan_fastas


def test_ncbi_scan_keeps_seeded_bag_spans_and_skips_unseeded_patterns(tmp_path):
    peptide = "ACDEFGHIK"
    evidence = {
        peptide: PeptideMappingEvidence((), ("ACDE[FGHI]K", "A[CDEFGHI]K", "[ACDEFGHIK]"), (), "projected_complete")
    }
    reference = tmp_path / "reference.fasta"
    reference.write_text(
        ">seeded\nACDEIHGFKXXACDEIHGFK\n"
        ">seeded_alias\nACDEIHGFKXXACDEIHGFK\n"
        ">unseeded_only\nAIHGFEDCKKIHGFEDCA\n"
        ">wrong_composition\nACDEIHGFR\n"
        ">boundary_left\nACDEI\n>boundary_right\nHGFK\n"
    )
    canonical_path = tmp_path / "canonical.tsv"
    scan_fastas(evidence, [reference], canonical_path, workers=1)
    canonical = pd.read_csv(canonical_path, sep="\t")
    assert set(canonical.accession) == {"seeded", "seeded_alias"}
    assert set(zip(canonical.method, canonical.start, canonical.stop, strict=True)) == {
        ("anchor_bag", 0, 9),
        ("anchor_bag", 11, 20),
    }


def test_ncbi_keeps_literal_il_keys_and_recorded_mass_relations(tmp_path):
    evidence = {
        "ACDILK": PeptideMappingEvidence((), (), (), "projected_complete"),
        "ACDLLK": PeptideMappingEvidence((), (), (), "projected_complete"),
        "ACDNK": PeptideMappingEvidence(("ACDGGK",), (), (), "projected_complete"),
        "PEPNK": PeptideMappingEvidence((), (), (), "projected_complete"),
    }
    sequence = "ACDLLKXACDILKXACDGGKXPEPGGK"
    reference = tmp_path / "reference.fasta"
    reference.write_text(f">target\n{sequence}\n")
    output = tmp_path / "matches.tsv"
    scan_fastas(evidence, [reference], output, workers=1)
    hits = pd.read_csv(output, sep="\t")
    rows = {key: group[["method", "start", "stop"]].to_numpy().tolist() for key, group in hits.groupby("peptide")}
    assert rows == {
        "ACDLLK": [["exact", 0, 6], ["il_equivalent", 7, 13]],
        "ACDILK": [["exact", 7, 13], ["il_equivalent", 0, 6]],
        "ACDNK": [["mass_equivalent", 14, 20]],
    }
