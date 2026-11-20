import csv
import gzip
import hashlib
import json

import pytest

from alphanovo.constants.imgt import REGIONS
from experiments.plasma.provenance import framework_matching as framework
from experiments.plasma.provenance import framework_ncbi as ncbi
from experiments.plasma.provenance.framework_support import framework_support


@pytest.fixture
def overlap_config(tmp_path):
    def configure(*, min_total, min_per_side):
        return framework._OverlapConfig(
            tmp_path / "hits.tsv",
            tmp_path / "evidence.tsv",
            tmp_path / "airr.tsv",
            tmp_path / "output",
            "peptide",
            min_total,
            min_per_side,
            workers=1,
        )

    return configure


def test_framework_matching_does_not_combine_incompatible_source_masks(overlap_config):
    peptide = "ACDEMMMMFGHK"
    pattern = "ACDEMM[MM]FGHK"
    evidence = {
        peptide: framework.PeptideMappingEvidence(
            (peptide,), (pattern,), (peptide,), (peptide,), anchor_bag_representation="projected_complete"
        )
    }
    masks = [
        sum(1 << position for position in (0, 1, 2, 3, 4, 5, 8, 9)),
        sum(1 << position for position in (0, 1, 4, 5, 8, 9, 10, 11)),
    ]
    config = overlap_config(min_total=7, min_per_side=2)
    support = {peptide: {peptide: tuple(masks), pattern: tuple(masks)}}
    ordered, _ = framework._build_query_indexes(config, evidence, (peptide,), support)
    assert framework._ordered_row_candidates(config, ordered, "ACDE", "KHGF") == []

    masks.append(sum(1 << position for position in (0, 1, 2, 4, 5, 8, 9, 10, 11)))
    support = {peptide: {peptide: tuple(masks), pattern: tuple(masks)}}
    ordered, _ = framework._build_query_indexes(config, evidence, (peptide,), support)
    candidates = framework._ordered_row_candidates(config, ordered, "ACDE", "KHGF")
    assert {(item.left_non_bagged_support, item.right_non_bagged_support) for item in candidates} == {(3, 4)}


def test_inferred_ig_requires_five_supported_framework_residues(overlap_config):
    peptide = "ACDEMMMMFGH"
    evidence = {
        peptide: framework.PeptideMappingEvidence(
            (peptide,), (), (peptide,), (peptide,), anchor_bag_representation="projected_complete"
        )
    }
    config = overlap_config(min_total=5, min_per_side=2)
    support = {peptide: {peptide: ((1 << len(peptide)) - 1,)}}
    ordered, _ = framework._build_query_indexes(config, evidence, (peptide,), support)
    candidates = framework._ordered_row_candidates(config, ordered, "ACDEM", "")
    assert {item.evidence_class for item in candidates} == {"single_flank_extension"}
    assert framework._ordered_row_candidates(config, ordered, "ACDE", "") == []
    candidates = framework._ordered_row_candidates(config, ordered, "AC", "HGF")
    assert {(item.left_non_bagged_support, item.right_non_bagged_support) for item in candidates} == {(2, 3)}
    assert framework._ordered_row_candidates(config, ordered, "AC", "HG") == []
    assert framework._ordered_row_candidates(config, ordered, "A", "HGFM") == []


def test_framework_support_links_flank_to_its_peptide(overlap_config):
    peptides = ("ACDEMMMMFGH", "FGHKMMMMACD")
    evidence = {
        peptide: framework.PeptideMappingEvidence((peptide,), (), (peptide,), (peptide,)) for peptide in peptides
    }
    config = overlap_config(min_total=5, min_per_side=2)
    path = config.mass_and_bag_evidence_path
    support, _ = framework_support(path, evidence, workers=1)
    ordered, _bags = framework._build_query_indexes(config, evidence, peptides, support)
    candidates = framework._ordered_row_candidates(config, ordered, "ACDEM", "")
    assert {item.peptide for item in candidates} == {peptides[0]}
    assert {item.left_non_bagged_support for item in candidates} == {5}


def test_ncbi_framework_pairs_use_configured_numbering_paths(tmp_path):
    sequence = ("ACDEFGHIKLMNPQRSTVWY" * 7)[:128]
    sequence_id = hashlib.sha256(sequence.encode("ascii")).hexdigest()
    reference = tmp_path / "reference.fasta"
    reference.write_text(f">antibody_1 immunoglobulin heavy chain\n{sequence}\n")
    accessions = tmp_path / "reference_accessions.tsv.gz"
    with gzip.open(accessions, "wt") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("sequence_id", "accession", "description"))
        writer.writerow((sequence_id, "antibody_1", "immunoglobulin heavy chain"))
    numbering = tmp_path / "numbered_domains.jsonl.gz"
    domain = {
        "sequence_id": sequence_id,
        "domain_id": sequence_id,
        "status": "accepted",
        "domain_class": "antibody",
        "chain_type": "H",
        "locus": "IGH",
        "error": "",
        "query_start": 0,
        "numbered_end_exclusive": 128,
        "numbered_sequence": sequence,
        "alignment": [
            {
                "number": index + 1,
                "coordinate": str(index + 1),
                "insertion": "",
                "residue": residue,
                "target_index": index,
                "region": next(name for name, start, stop in REGIONS if start <= index + 1 <= stop),
            }
            for index, residue in enumerate(sequence)
        ],
    }
    with gzip.open(numbering, "wt") as handle:
        handle.write(json.dumps(domain) + "\n")
    config = {
        "reference_fasta": str(reference),
        "reference_accessions_path": str(accessions),
        "numbering_files": [str(numbering)],
    }
    pairs = ncbi.prepare_ncbi_framework_pairs(config, reference, tmp_path / "pairs")
    with pairs.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [(row["cdr"], row["left_sequence_aa"], row["right_sequence_aa"]) for row in rows] == [
        ("CDR1", sequence[:26], sequence[38:55]),
        ("CDR2", sequence[38:55], sequence[65:104]),
        ("CDR3", sequence[65:104], sequence[117:]),
    ]
    assert all(json.loads(row["source_accessions"]) == ["antibody_1"] for row in rows)
    assert ncbi.ncbi_framework_inputs(config) == [str(reference), str(accessions), str(numbering)]
