"""Source attribution of the Figure 6 noncanonical peptides."""

import gzip

import pandas as pd
import pytest

from experiments.dark_immunopeptidome import source_screen, variant_proteome
from experiments.dark_immunopeptidome.variant_proteome import Genome, Model, Variant

CHROMOSOMES = {
    "chr1": "GGATGGCTTGGTAACCCGGGTAG",
    "chr2": "CCTTATTTCATGG",
    "chrM": "ATGTGAATG",
}


@pytest.fixture
def genome(tmp_path):
    """Write single-line chromosomes with their samtools index."""
    path = tmp_path / "genome.fa"
    text, index = "", []
    for name, sequence in CHROMOSOMES.items():
        text += f">{name}\n"
        index.append(f"{name}\t{len(sequence)}\t{len(text)}\t{len(sequence)}\t{len(sequence) + 1}\n")
        text += f"{sequence}\n"
    path.write_text(text)
    path.with_name("genome.fa.fai").write_text("".join(index))
    return path


@pytest.fixture
def uhgp(tmp_path):
    metadata = tmp_path / "genomes.tsv"
    pd.DataFrame(
        {
            "Genome": ["MGYG1", "MGYG2"],
            "Lineage": ["d__Bacteria;g__Phyllobacterium;s__", "d__Bacteria;g__Escherichia;s__"],
        }
    ).to_csv(metadata, sep="\t", index=False)
    catalogue = tmp_path / "uhgp.faa"
    catalogue.write_text(">MGYG1_1 first\nPEPTNEK\n>MGYG1_2\nAAAA\n>MGYG2_1\nPEPTNEK\n")
    return catalogue, metadata


def test_genus_proteins_keep_only_genomes_of_the_listed_genera(uhgp):
    catalogue, metadata = uhgp
    proteins = source_screen.genus_proteins(catalogue, metadata, ["Phyllobacterium"])
    assert proteins == {"MGYG1_1": "PEPTNEK", "MGYG1_2": "AAAA"}


def test_each_source_is_searched_to_its_own_depth():
    sources = {"bovine": ({"B1": "PEPTNE"}, 0), "bacteria": ({"U1": "MPEPTNE", "U2": "PEPTNE"}, 1)}
    matches = source_screen.source_matches({"PEPTGGE", "WWWWW"}, sources)
    assert matches.to_dict("records") == [
        {"peptide": "PEPTGGE", "source": "bacteria", "spelling": "PEPTNE", "substitutions": 1, "proteins": ("U1", "U2")}
    ]


@pytest.mark.parametrize(
    ("chrom", "strand", "blocks", "variant", "expected"),
    [
        ("chr1", "+", [(2, 14)], Variant("chr1", 6, "C", "A", "wgs"), ("MDW", "substitution")),
        ("chr1", "+", [(2, 14)], Variant("chr1", 10, "G", "A", "wgs"), ("MA", "stop_gain")),
        ("chr1", "+", [(2, 14)], Variant("chr1", 11, "T", "C", "wgs"), ("MAWQPG", "read_through")),
        ("chr1", "+", [(2, 14)], Variant("chr1", 6, "G", "A", "wgs"), "ref_mismatch"),
        ("chr2", "-", [(2, 11)], Variant("chr2", 7, "T", "C", "wgs"), ("ME", "substitution")),
    ],
)
def test_variants_change_the_model_protein_on_either_strand(genome, chrom, strand, blocks, variant, expected):
    model = Model(id="m", source="test", gene="G", chrom=chrom, strand=strand, blocks=blocks)
    model.build(Genome(genome))
    assert model.protein in {"MAW", "MK"}
    assert variant_proteome.apply_variants(model, [variant], Genome(genome)) == expected


def test_genome_matches_use_six_genome_frames_and_three_forward_transcript_frames(genome, tmp_path):
    transcripts = tmp_path / "transcripts.fa.gz"
    with gzip.open(transcripts, "wt") as handle:
        handle.write(">t1\nGGGGGGGGG\n>t2\nCTGATTAAA\n>t3\nATGTGGTGA\n")
    peptides = {"MAW", "MK", "MWM", "GGG", "IIK", "PPP", "MWW"}
    assert variant_proteome.genome_matches(peptides, genome, transcripts) == {"MAW", "MK", "MWM", "GGG", "IIK"}


def test_shuffled_controls_preserve_composition_and_exclude_reference_matches():
    targets = ["PEPTIDEKK", "AGGWWMKRR"]
    proteins = {"P1": "MMPEPTIDEKKAA", "P2": "WWAGGMKRRQQ"}
    settings = {"control_replicates": 4, "control_seed": 7, "control_max_rounds": 10, "max_substitutions": 2}
    controls = variant_proteome.shuffled_controls(targets, proteins, settings, 1)
    assert controls.groupby("target").size().to_dict() == dict.fromkeys(targets, 4)
    assert controls["query"].nunique() == len(controls)
    assert set(controls["query"]).isdisjoint(targets)
    assert all(
        sorted(query) == sorted(target) for query, target in zip(controls["query"], controls.target, strict=True)
    )
    assert variant_proteome.reference_matched(set(controls["query"]), proteins, 2, 1) == set()


def test_shuffled_controls_completed_in_the_last_allowed_round_are_returned():
    settings = {"control_replicates": 3, "control_seed": 1, "control_max_rounds": 1, "max_substitutions": 0}
    controls = variant_proteome.shuffled_controls(["PEPTIDEKK", "AGGWWMKRRQ"], {"P1": "MMAA"}, settings, 1)
    assert controls.groupby("target").size().tolist() == [3, 3]


def test_control_hits_count_matched_controls_per_replicate_and_length():
    controls = pd.DataFrame(
        {
            "target": ["PEPTIDEKK", "PEPTIDEKK", "AGGWWMKRRQ", "AGGWWMKRRQ"],
            "replicate": [0, 1, 0, 1],
            "query": ["KPEPTIDEK", "EPEPTIDKK", "GAGWWMKRRQ", "GGAWWMKRRQ"],
        }
    )
    hits = variant_proteome.control_hits(controls, {"KPEPTIDEK", "GGAWWMKRRQ"})
    assert hits.set_index(["replicate", "length"]).hits.to_dict() == {(0, 9): 1, (0, 10): 0, (1, 9): 0, (1, 10): 1}
