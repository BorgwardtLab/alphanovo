"""Source attribution of the Figure 6 noncanonical peptides."""

import gzip
import subprocess
from dataclasses import dataclass, field
from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from alphanovo.utils.mass_equivalent import MassEquivalentSearchOptions, find_mass_equivalent_matches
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


@pytest.mark.parametrize(
    ("blocks", "variants", "expected"),
    [
        ([(2, 5), (8, 14)], [Variant("chr1", 4, "GGCTT", "G", "wgs")], "spans_block_edge"),
        ([(2, 14)], [Variant("chr1", 9, "GG", "A", "wgs"), Variant("chr1", 10, "G", "C", "wgs")], "overlapping_edits"),
        ([(2, 14)], [Variant("chr1", 7, "T", "C", "wgs")], "unchanged"),
        ([(2, 14)], [Variant("chr1", 2, "A", "G", "wgs")], "start_lost_without_restart"),
        ([(2, 14)], [Variant("chr1", 5, "G", "GA", "wgs")], ("MDLVTRV", "frameshift")),
    ],
)
def test_variants_that_cannot_change_the_protein_report_why(genome, blocks, variants, expected):
    model = Model(id="m", source="test", gene="G", chrom="chr1", strand="+", blocks=blocks)
    model.build(Genome(genome))
    assert variant_proteome.apply_variants(model, variants, Genome(genome)) == expected


@pytest.mark.parametrize(
    ("chrom", "strand", "blocks", "completed"),
    [
        ("chr1", "+", [(2, 11)], [(2, 14)]),
        ("chr2", "-", [(5, 11)], [(2, 11)]),
        ("chr1", "+", [(2, 8)], [(2, 8)]),
    ],
)
def test_bed_models_gain_the_adjacent_stop_only_when_it_is_one(genome, chrom, strand, blocks, completed):
    model = Model(id="m", source="test", gene="", chrom=chrom, strand=strand, blocks=list(blocks))
    model.build(Genome(genome))
    model.published = model.protein
    model.complete_stop(Genome(genome))
    assert model.blocks == completed


@pytest.fixture
def model_references(genome, tmp_path):
    """GENCODE, phase-1 and nuORFdb models of the toy genome with their published translations."""
    attributes = 'gene_name "G1"; transcript_id "{}"; transcript_type "{}";{}'
    canonical = ' tag "Ensembl_canonical";'
    gtf_rows = [
        ("chr1", "CDS", 3, 11, "T1", "protein_coding", canonical),
        ("chr1", "stop_codon", 12, 14, "T1", "protein_coding", canonical),
        ("chr1", "exon", 1, 20, "T1", "protein_coding", canonical),
        ("chr1", "CDS", 3, 11, "T2", "protein_coding", ""),
        ("chr1", "CDS", 3, 11, "T3", "lncRNA", canonical),
    ]
    gtf = tmp_path / "gencode.gtf"
    gtf.write_text(
        "#header\n"
        + "".join(
            f"{chrom}\tHAVANA\t{kind}\t{start}\t{end}\t.\t+\t0\t{attributes.format(transcript, kind_type, tag)}\n"
            for chrom, kind, start, end, transcript, kind_type, tag in gtf_rows
        )
    )
    translations = tmp_path / "translations.fa"
    translations.write_text(">ENSP1|T1|ENSG1\nMAW\n")
    phase1 = tmp_path / "phase1.bed"
    phase1.write_text(
        "\t".join(
            ["chr2", "5", "11", "phase1_a", "0", "-", "5", "11", "0", "1", "6,", "0,", *["."] * 6, "G2", ".", ".", "MK"]
        )
        + "\n"
    )
    nuorf = tmp_path / "nuorf.bed"
    nuorf.write_text(
        "".join(
            f"{chrom}\t2\t11\t{name}\t0\t+\t2\t11\t0\t1\t9,\t0,\n"
            for chrom, name in [("chr1", "nu1"), ("chr1", "nu2"), ("chrX", "nu3"), ("chr1", "nu4")]
        )
    )
    nuorf_proteins = tmp_path / "nuorf.fa"
    nuorf_proteins.write_text(">nu1|x\nMAW*\n>nu2|x\nMKK\n>nu3|x\nMAW\n")
    return {
        "gencode_gtf": gtf,
        "gencode_translations": translations,
        "phase1_bed": phase1,
        "nuorf_bed": nuorf,
        "nuorf_proteins": nuorf_proteins,
    }


def test_models_are_kept_only_when_the_rebuilt_translation_matches_the_published_one(genome, model_references):
    models = {model.id: model for model in variant_proteome.build_models(model_references, Genome(genome))}
    assert sorted(models) == ["T1", "nu1", "phase1_a"]
    assert (models["T1"].blocks, models["T1"].downstream, models["T1"].gene) == ([(2, 14)], [(14, 20)], "G1")
    assert (models["phase1_a"].blocks, models["phase1_a"].gene, models["phase1_a"].protein) == ([(2, 11)], "G2", "MK")
    assert all(model.stop_included for model in models.values())


@dataclass
class FakeBcftools:
    """bcftools replaced at its subprocess boundary; the query step prints ``query_text``."""

    query_text: str = ""
    returncode: int = 0
    stderr: bytes = b""
    steps: list[str] = field(default_factory=list)

    def run(self, arguments: list, **_: object) -> subprocess.CompletedProcess:
        self.steps.append(arguments[1])
        stdout = self.query_text.encode() if arguments[1] == "query" else b""
        return subprocess.CompletedProcess(arguments, self.returncode, stdout=stdout, stderr=self.stderr)


@pytest.fixture
def bcftools(monkeypatch):
    fake = FakeBcftools()
    monkeypatch.setattr(variant_proteome.subprocess, "run", fake.run)
    return fake


def test_loaded_variants_are_zero_based_and_keep_only_plain_alleles(bcftools, tmp_path):
    bcftools.query_text = "chr1\t7\tC\tA\tTLOD=20\nchr1\t8\tT\t*\tTLOD=20\nchr1\t9\tTG\t<DEL>\tTLOD=20\n"
    variants = variant_proteome.load_variants(tmp_path / "line.vcf.gz", "wgs", b"chr1\t1\t23\n", tmp_path, "bcftools")
    assert variants == [Variant("chr1", 6, "C", "A", "wgs")]
    assert bcftools.steps == ["view", "norm", "view", "query"]


def test_a_failing_bcftools_step_stops_with_its_message(bcftools, tmp_path):
    bcftools.returncode, bcftools.stderr = 1, b"index missing"
    with pytest.raises(RuntimeError, match="bcftools view failed with code 1: index missing"):
        variant_proteome.load_variants(tmp_path / "line.vcf.gz", "somatic", b"", tmp_path, "bcftools")


@pytest.mark.parametrize(
    ("unaltered", "hits"),
    [
        ("MKAAGLLLK", [("AANLLK", 1, "AAGGIIK", 2)]),
        ("MKAAGGLLK", []),
    ],
)
def test_scan_reports_substituted_spellings_absent_from_the_unaltered_protein(unaltered, hits):
    automaton = variant_proteome.query_automaton(["AANLLK"], 1)
    assert variant_proteome.scan("MKAAGGLLK", automaton, unaltered) == hits


@pytest.mark.parametrize(
    ("unaltered", "variant", "credited"),
    [
        ("MQAPEPTIDEKF", "MQPEPTIDEKF", {"QPEPTIDEK"}),
        ("MQAAPEPTIDEK", "MQAPEPTIDEK", {"QAPEPTIDEK"}),
        ("MAWKPEPTIDEK", "MAW", set()),
    ],
)
def test_scan_credits_only_windows_across_a_deletion(unaltered, variant, credited):
    """Deleting a residue, also from a repeat, credits only peptides that span the new junction."""
    automaton = variant_proteome.query_automaton(["PEPTIDEKF", "QPEPTIDEK", "QAPEPTIDEK", "APEPTIDEK", "MAW"], 0)
    assert {peptide for peptide, *_ in variant_proteome.scan(variant, automaton, unaltered)} == credited


def test_variant_groups_pair_only_variants_within_one_peptide_span():
    model = Model(id="m", source="test", gene="", chrom="chr1", strand="+", blocks=[(0, 200)])
    near, close, far = (Variant("chr1", position, "A", "C", "wgs") for position in (10, 40, 150))
    assert variant_proteome.variant_groups(model, [near, close, far]) == [
        [near],
        [close],
        [far],
        [near, close],
        [near, close, far],
    ]
    assert variant_proteome.variant_groups(model, [near, far]) == [[near], [far]]


def test_genome_matches_use_six_genome_frames_and_three_forward_transcript_frames(genome, tmp_path):
    transcripts = tmp_path / "transcripts.fa.gz"
    with gzip.open(transcripts, "wt") as handle:
        handle.write(">t1\nGGGGGGGGG\n>t2\nCTGATTAAA\n>t3\nATGTGGTGA\n")
    peptides = {"MAW", "MK", "MWM", "GGG", "IIK", "PPP", "MWW"}
    assert variant_proteome.genome_matches(peptides, genome, transcripts) == {"MAW", "MK", "MWM", "GGG", "IIK"}


@pytest.fixture
def control_settings():
    def build(replicates: int, seed: int, max_rounds: int, max_substitutions: int = 0) -> dict:
        return {
            "control_replicates": replicates,
            "control_seed": seed,
            "control_max_rounds": max_rounds,
            "control_chunk_size": 2,
            "max_substitutions": max_substitutions,
            "extension": {"carbamidomethyl_amines": False},
        }

    return build


def test_shuffled_controls_preserve_composition_and_exclude_reference_matches(control_settings):
    targets = ["PEPTIDEKK", "AGGWWMKRR"]
    proteins = {"P1": "MMPEPTIDEKKAA", "P2": "WWAGGMKRRQQ"}
    settings = control_settings(replicates=4, seed=7, max_rounds=10, max_substitutions=2)
    controls = variant_proteome.shuffled_controls(targets, proteins, settings, 1)
    assert controls.groupby("target").size().to_dict() == dict.fromkeys(targets, 4)
    assert controls["query"].nunique() == len(controls)
    assert set(controls["query"]).isdisjoint(targets)
    assert all(
        sorted(query) == sorted(target) for query, target in zip(controls["query"], controls.target, strict=True)
    )
    screen = MassEquivalentSearchOptions(max_substitutions=2, include_exact=True)
    assert find_mass_equivalent_matches(set(controls["query"]), proteins, options=screen) == set()


def test_shuffled_controls_of_targets_sharing_a_composition_are_unique(control_settings):
    settings = control_settings(replicates=5, seed=3, max_rounds=50)
    controls = variant_proteome.shuffled_controls(["AAGK", "KGAA"], {"P1": "MMMM"}, settings, 1)
    assert controls.groupby("target").size().tolist() == [5, 5]
    assert sorted(controls["query"]) == sorted({"".join(order) for order in permutations("AAGK")} - {"AAGK", "KGAA"})


def test_shuffled_controls_completed_in_the_last_allowed_round_are_returned(control_settings):
    settings = control_settings(replicates=3, seed=1, max_rounds=1)
    controls = variant_proteome.shuffled_controls(["PEPTIDEKK", "AGGWWMKRRQ"], {"P1": "MMAA"}, settings, 1)
    assert controls.groupby("target").size().tolist() == [3, 3]


def test_shuffled_controls_keep_the_valid_draws_in_draw_order(control_settings):
    settings = control_settings(replicates=5, seed=11, max_rounds=1)
    controls = variant_proteome.shuffled_controls(["PEPTIDEKR"], {"P1": "MMMM"}, settings, 1)
    rng = np.random.default_rng(11)
    draws = ["".join(rng.permutation(np.array(list("PEPTIDEKR")))) for _ in range(10)]
    assert controls["query"].tolist() == [query for query in dict.fromkeys(draws) if query != "PEPTIDEKR"][:5]
    assert controls["replicate"].tolist() == [0, 1, 2, 3, 4]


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
