"""Explain unassigned MPNST peptides by cell-line variants, then map the rest to the genome.

SNV explanation. Every coding model, a GENCODE canonical protein-coding CDS, a GENCODE phase-1
Ribo-seq ORF or a nuORFdb ORF, is rebuilt from the genome at its blocks and kept when its
translation equals the published one. A BED model whose blocks end before the stop codon is
completed with the adjacent in-frame stop when there is one. Each line's calls are split into
single alleles, left-aligned against the genome with bcftools and filtered per allele: WGS calls
by tumour log-odds, depth and allele fraction, somatic calls by their PASS filter. Every variant
inside a model is applied alone, with every other variant of the model within one peptide's span,
and once with all variants of the model. A lost stop reads on through the transcript's
downstream exons (GENCODE models) or the genome (BED models) until a stop appears; a lost start
restarts at the next in-frame ATG. A peptide is explained in a line when one of its spellings,
I/L-collapsed and within the configured mass-equivalent substitutions, covers an altered residue
of a variant protein of that line and the line detected the peptide. The simplest explanation,
the fewest variants and then the fewest substitutions, is kept, and only single-variant
explanations count.

Genome mapping. Peptides are matched after I/L collapse, without substitutions, against all six
frames of the genome, with the mitochondrial code on chrM, and the three forward frames of every
GENCODE transcript, translated with the standard code.
"""

import bisect
import gzip
import re
import subprocess
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import ahocorasick
import numpy as np
import pandas as pd
from Bio.SeqIO.FastaIO import SimpleFastaParser
from loguru import logger

from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.dark_immunopeptidome import mpnst_dia

_REFERENCE_PROTEINS: dict[str, str] = {}
_REFERENCE_DEPTH = 0

CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}  # fmt: skip
MITO_OVERRIDES = {"ATA": "M", "TGA": "W", "AGA": "*", "AGG": "*"}
COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")
DOWNSTREAM_NT = 3000
# Two variants closer than this (in CDS bases) can sit in one 14-mer and are also applied together.
COMBINATION_WINDOW_NT = 45
# Padding admits indels anchored just outside a block.
TARGET_PADDING_NT = 50
CALL_SELECTION = {
    "somatic": (["view", "-f", "PASS,."], "DP=%INFO/DP;AF=%INFO/AF"),
    "wgs": (["view", "-i", "INFO/TLOD>=10 && FMT/DP>=10 && FMT/AF>=0.2"], "TLOD=%INFO/TLOD[;DP=%DP;AF=%AF]"),
}
MATCH_COLUMNS = [
    "line",
    "peptide",
    "detected_in_line",
    "substitutions",
    "matched_spelling",
    "position",
    "model",
    "source",
    "gene",
    "variants",
    "consequence",
    "tag",
    "n_variants",
]


def _codon_lookup(codons: dict[str, str]) -> np.ndarray:
    lookup = np.full(27**3, ord("X"), dtype=np.uint8)
    for codon, amino_acid in codons.items():
        first, second, third = (ord(base) - 64 for base in codon)
        lookup[first * 729 + second * 27 + third] = ord(amino_acid)
    return lookup


CODON_LOOKUPS = {False: _codon_lookup(CODON_TABLE), True: _codon_lookup(CODON_TABLE | MITO_OVERRIDES)}


def translate_frame(sequence: str, *, mito: bool = False) -> str:
    """Translate every complete codon from the first base, writing stops as ``*``.

    Parameters
    ----------
    sequence : str
        Nucleotide sequence; codons with a base outside A, C, G and T translate to ``X``.
    mito : bool
        Use the vertebrate mitochondrial code.

    Returns
    -------
    str
        One residue per complete codon.

    Example
    -------
    >>> from experiments.dark_immunopeptidome.variant_proteome import translate_frame
    >>> translate_frame("ATGTGAANTAT"), translate_frame("ATGTGA", mito=True)
    ('M*X', 'MW')
    """
    raw = np.frombuffer(sequence.upper().encode("ascii"), dtype=np.uint8)
    codons = raw[: len(raw) // 3 * 3].astype(np.int32).reshape(-1, 3)
    letters = (codons >= 65) & (codons <= 90)
    codons = np.where(letters, codons - 64, 0)
    protein = CODON_LOOKUPS[mito][codons[:, 0] * 729 + codons[:, 1] * 27 + codons[:, 2]]
    protein[~letters.all(axis=1)] = ord("X")
    return protein.tobytes().decode("ascii")


def translate(cds: str, *, mito: bool = False) -> str:
    """Translate from the first base to the first stop; the stop is not included."""
    return translate_frame(cds, mito=mito).split("*", 1)[0]


def has_stop(cds: str, *, mito: bool = False) -> bool:
    """Whether translation of ``cds`` from its first base meets a stop codon."""
    return "*" in translate_frame(cds, mito=mito)


def reverse_complement(sequence: str) -> str:
    """Reverse complement, keeping ambiguous bases."""
    return sequence.translate(COMPLEMENT)[::-1]


def read_fasta_records(path: Path) -> Iterator[tuple[str, str]]:
    """First header token and sequence of each record of a plain or gzipped FASTA."""
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as handle:
        for title, sequence in SimpleFastaParser(handle):
            yield title.split()[0], sequence


class Genome:
    """Random access to an uncompressed FASTA through its samtools ``.fai`` index."""

    def __init__(self, path: Path) -> None:
        self.path = path
        columns = ["name", "length", "offset", "bases", "width"]
        index = pd.read_csv(f"{path}.fai", sep="\t", header=None, names=columns, usecols=range(5))
        self.index = index.set_index("name").to_dict("index")
        self.handle = path.open("rb")

    def fetch(self, chrom: str, start: int, end: int) -> str:
        """Upper-case forward-strand sequence of ``[start, end)`` in zero-based coordinates."""
        entry = self.index[chrom]
        start, end = max(start, 0), min(end, entry["length"])
        if end <= start:
            return ""
        first = entry["offset"] + (start // entry["bases"]) * entry["width"] + start % entry["bases"]
        last = entry["offset"] + ((end - 1) // entry["bases"]) * entry["width"] + (end - 1) % entry["bases"] + 1
        self.handle.seek(first)
        return self.handle.read(last - first).replace(b"\n", b"").replace(b"\r", b"").decode().upper()


@dataclass
class Model:
    """A coding model: ordered genomic blocks whose concatenation, read on ``strand``, is the CDS.

    ``downstream`` holds the transcript's exon pieces after the CDS, used when a stop is lost;
    BED models have none and read on into contiguous genomic sequence instead.
    """

    id: str
    source: str
    gene: str
    chrom: str
    strand: str
    blocks: list[tuple[int, int]]
    downstream: list[tuple[int, int]] = field(default_factory=list)
    published: str | None = None
    forward: str = ""
    cds: str = ""
    protein: str = ""
    stop_included: bool = False
    tail: str | None = None

    @property
    def mito(self) -> bool:
        """Whether the model is translated with the mitochondrial code."""
        return self.chrom == "chrM"

    def build(self, genome: Genome) -> None:
        """Fetch the blocks and translate the CDS."""
        self.forward = "".join(genome.fetch(self.chrom, a, b) for a, b in self.blocks)
        self.cds = reverse_complement(self.forward) if self.strand == "-" else self.forward
        self.protein = translate(self.cds, mito=self.mito)
        self.stop_included = has_stop(self.cds, mito=self.mito)

    def complete_stop(self, genome: Genome) -> None:
        """Extend the blocks by the adjacent in-frame codon when it is a stop the BED left out."""
        if self.published is None or sum(b - a for a, b in self.blocks) != 3 * len(self.published):
            return
        if self.strand == "+":
            end = self.blocks[-1][1]
            codon = genome.fetch(self.chrom, end, end + 3)
        else:
            start = self.blocks[0][0]
            codon = reverse_complement(genome.fetch(self.chrom, start - 3, start))
        if len(codon) == 3 and has_stop(codon, mito=self.mito):
            if self.strand == "+":
                self.blocks[-1] = (self.blocks[-1][0], self.blocks[-1][1] + 3)
            else:
                self.blocks[0] = (self.blocks[0][0] - 3, self.blocks[0][1])

    def genomic_to_forward(self, position: int) -> int | None:
        """Index of a zero-based genomic position in the forward-strand block concatenation."""
        offset = 0
        for a, b in self.blocks:
            if a <= position < b:
                return offset + position - a
            offset += b - a
        return None

    def read_on(self, genome: Genome) -> str:
        """Sequence in reading direction after the last block: spliced downstream exons, then genome."""
        if self.tail is None:
            spliced = "".join(genome.fetch(self.chrom, a, b) for a, b in self.downstream)
            if self.strand == "-":
                spliced = reverse_complement(spliced)
                edge = self.downstream[0][0] if self.downstream else self.blocks[0][0]
                beyond = reverse_complement(genome.fetch(self.chrom, edge - DOWNSTREAM_NT, edge))
            else:
                edge = self.downstream[-1][1] if self.downstream else self.blocks[-1][1]
                beyond = genome.fetch(self.chrom, edge, edge + DOWNSTREAM_NT)
            self.tail = spliced + beyond
        return self.tail


@dataclass(frozen=True)
class Variant:
    """One left-aligned allele in zero-based genomic coordinates."""

    chrom: str
    pos: int
    ref: str
    alt: str
    tag: str

    @property
    def label(self) -> str:
        """One-based ``chrom:posREF>ALT`` label."""
        return f"{self.chrom}:{self.pos + 1}{self.ref}>{self.alt}"


def read_bed12(
    path: Path, source: str, gene_column: int | None = None, protein_column: int | None = None
) -> list[Model]:
    """Models from a BED12 file of ORFs; ``protein_column`` names a column with the published translation."""
    models = []
    with path.open() as handle:
        for line in handle:
            if line.startswith(("#", "track", "browser")):
                continue
            fields = line.rstrip("\n").split("\t")
            chrom, start = fields[0], int(fields[1])
            sizes = [int(x) for x in fields[10].rstrip(",").split(",")]
            starts = [int(x) for x in fields[11].rstrip(",").split(",")]
            blocks = [(start + s, start + s + size) for s, size in zip(starts, sizes, strict=True)]
            gene = fields[gene_column] if gene_column is not None else ""
            model = Model(fields[3], source, gene, chrom, fields[5], blocks)
            if protein_column is not None:
                model.published = fields[protein_column]
            models.append(model)
    return models


def read_gencode_canonical(gtf: Path) -> list[Model]:
    """Canonical protein-coding CDS models from a GENCODE GTF, stop codon and downstream exons attached."""
    cds: dict[str, list[tuple[int, int]]] = defaultdict(list)
    exons: dict[str, list[tuple[int, int]]] = defaultdict(list)
    meta: dict[str, tuple[str, str, str]] = {}
    attribute = re.compile(r'(\S+) "([^"]*)"')
    with gtf.open() as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if fields[2] not in ("CDS", "stop_codon", "exon") or "Ensembl_canonical" not in fields[8]:
                continue
            attributes = dict(attribute.findall(fields[8]))
            if attributes.get("transcript_type") != "protein_coding":
                continue
            transcript = attributes["transcript_id"]
            block = (int(fields[3]) - 1, int(fields[4]))
            (exons if fields[2] == "exon" else cds)[transcript].append(block)
            meta[transcript] = (fields[0], fields[6], attributes.get("gene_name", ""))
    models = []
    for transcript, blocks in cds.items():
        chrom, strand, gene = meta[transcript]
        merged = _merge_blocks(sorted(blocks))
        cds_start, cds_end = merged[0][0], merged[-1][1]
        downstream = []
        for a, b in _merge_blocks(sorted(exons[transcript])):
            if strand == "+" and b > cds_end:
                downstream.append((max(a, cds_end), b))
            elif strand == "-" and a < cds_start:
                downstream.append((a, min(b, cds_start)))
        models.append(Model(transcript, "gencode_canonical", gene, chrom, strand, merged, downstream))
    return models


def _merge_blocks(blocks: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for a, b in blocks:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def build_models(references: dict[str, Path], genome: Genome) -> list[Model]:
    """All coding models, stop-completed, rebuilt from the genome and checked against their published translations.

    Parameters
    ----------
    references : dict of str to Path
        ``gencode_gtf``, ``gencode_translations`` (headers ``protein|transcript|...``),
        ``phase1_bed`` (BED12 with gene and protein columns), ``nuorf_bed`` and ``nuorf_proteins``
        (headers ``model|...``).
    genome : Genome
        The genome the models are rebuilt from.

    Returns
    -------
    list of Model
        Models whose rebuilt translation equals the published one.
    """
    models = (
        read_gencode_canonical(references["gencode_gtf"])
        + read_bed12(references["phase1_bed"], "gencode_phase1", gene_column=18, protein_column=21)
        + read_bed12(references["nuorf_bed"], "nuORFdb")
    )
    published = {
        "gencode_canonical": {
            name.split("|")[1]: sequence for name, sequence in read_fasta_records(references["gencode_translations"])
        },
        "nuORFdb": {
            name.split("|")[0]: sequence for name, sequence in read_fasta_records(references["nuorf_proteins"])
        },
    }
    kept, dropped, without_stop = [], defaultdict(int), defaultdict(int)
    for model in models:
        if model.chrom not in genome.index:
            dropped[f"{model.source} (contig not in genome)"] += 1
            continue
        if model.published is None:
            model.published = published[model.source].get(model.id)
        if model.published is None:
            dropped[f"{model.source} (no published translation)"] += 1
            continue
        model.published = model.published.rstrip("*")
        model.complete_stop(genome)
        model.build(genome)
        if model.published != model.protein:
            dropped[f"{model.source} (rebuilt translation differs)"] += 1
            continue
        if not model.stop_included:
            without_stop[model.source] += 1
        kept.append(model)
    logger.info(
        "{} coding models kept; dropped {}; kept without a stop {}", len(kept), dict(dropped), dict(without_stop)
    )
    return kept


def _targets(models: list[Model]) -> bytes:
    """Merged, padded one-based intervals of all model blocks, as a bcftools targets file."""
    by_chrom: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for model in models:
        by_chrom[model.chrom].extend((max(a - TARGET_PADDING_NT, 0), b + TARGET_PADDING_NT) for a, b in model.blocks)
    lines = [
        f"{chrom}\t{a + 1}\t{b}\n" for chrom in sorted(by_chrom) for a, b in _merge_blocks(sorted(by_chrom[chrom]))
    ]
    return "".join(lines).encode()


def _bcftools(bcftools: Path, arguments: list, data: bytes) -> bytes:
    result = subprocess.run([bcftools, *arguments], input=data, capture_output=True, check=False)  # noqa: S603
    message = result.stderr.decode(errors="replace").strip()
    if result.returncode:
        raise RuntimeError(f"bcftools {arguments[0]} failed with code {result.returncode}: {message}")
    if message:
        logger.info("bcftools {}: {}", arguments[0], message)
    return result.stdout


def load_variants(vcf: Path, tag: str, targets: bytes, genome: Path, bcftools: Path) -> list[Variant]:
    """Single-allele variants inside ``targets``: split, left-aligned against the genome, then filtered per allele.

    Parameters
    ----------
    vcf : Path
        Variant calls of one line.
    tag : str
        ``wgs`` or ``somatic``, selecting the per-allele filter.
    targets : bytes
        One-based ``chrom start end`` intervals to read.
    genome : Path
        Indexed genome FASTA used for left-alignment.
    bcftools : Path
        bcftools executable.

    Returns
    -------
    list of Variant
        Alleles with unambiguous reference and alternative bases.
    """
    selection, detail = CALL_SELECTION[tag]
    data = _bcftools(bcftools, ["view", "-T", "-", "-Ou", vcf], targets)
    data = _bcftools(bcftools, ["norm", "-m", "-any", "-f", genome, "--check-ref", "w", "-Ou", "-"], data)
    data = _bcftools(bcftools, [*selection, "-Ou", "-"], data)
    text = _bcftools(bcftools, ["query", "-f", f"%CHROM\t%POS\t%REF\t%ALT\t{detail}\n", "-"], data).decode()
    variants = []
    for line in text.splitlines():
        chrom, pos, ref, alt, _ = line.split("\t", 4)
        if re.fullmatch(r"[ACGTN]+", ref) and re.fullmatch(r"[ACGT]+", alt):
            variants.append(Variant(chrom, int(pos) - 1, ref.upper(), alt.upper(), tag))
    logger.info("{}: {} alleles inside model targets ({})", tag, len(variants), vcf.name)
    return variants


def _edits(model: Model, variants: list[Variant]) -> list[tuple[int, int, str]] | str:
    """Forward-strand edits for ``variants`` or the reason they cannot be applied to this model."""
    edits = []
    for variant in variants:
        positions = [model.genomic_to_forward(variant.pos + i) for i in range(len(variant.ref))]
        first = positions[0]
        if first is None or positions != list(range(first, first + len(positions))):
            return "spans_block_edge"
        if model.forward[first : first + len(variant.ref)] != variant.ref:
            return "ref_mismatch"
        edits.append((first, first + len(variant.ref), variant.alt))
    edits.sort()
    if any(edits[i][0] < edits[i - 1][1] for i in range(1, len(edits))):
        return "overlapping_edits"
    return edits


def _translate_model(sequence: str, model: Model, genome: Genome) -> tuple[str, bool]:
    """Translate an edited CDS; read on past the blocks when the model's stop was lost."""
    protein = translate(sequence, mito=model.mito)
    if has_stop(sequence, mito=model.mito) or not model.stop_included:
        return protein, False
    return translate(sequence + model.read_on(genome), mito=model.mito), True


def _consequence(shift: int, *, read_on: bool, shortened: bool) -> str:
    if shift % 3:
        return "frameshift"
    if shift:
        return "inframe_indel"
    if read_on:
        return "read_through"
    if shortened:
        return "stop_gain"
    return "substitution"


def apply_variants(model: Model, variants: list[Variant], genome: Genome) -> tuple[str, str] | str:
    """Protein and consequence of ``variants`` applied to ``model``, or the reason nothing was produced."""
    edits = _edits(model, variants)
    if isinstance(edits, str):
        return edits
    mutated = model.forward
    for start, end, alt in reversed(edits):
        mutated = mutated[:start] + alt + mutated[end:]
    if model.strand == "-":
        mutated = reverse_complement(mutated)
    shift = len(mutated) - len(model.cds)
    start_lost = model.cds.startswith("ATG") and not mutated.startswith("ATG")
    if start_lost:
        restart = next((i for i in range(0, len(mutated) - 2, 3) if mutated[i : i + 3] == "ATG"), None)
        if restart is None:
            return "start_lost_without_restart"
        mutated = mutated[restart:]
    protein, read_on = _translate_model(mutated, model, genome)
    if not protein or protein == model.protein:
        return "unchanged"
    if start_lost:
        return protein, "start_loss"
    return protein, _consequence(shift, read_on=read_on, shortened=len(protein) < len(model.protein))


def changed_span(reference: str, variant: str) -> tuple[int, int]:
    """Half-open index range of ``variant`` that differs from ``reference``."""
    start = 0
    while start < min(len(reference), len(variant)) and reference[start] == variant[start]:
        start += 1
    end_reference, end_variant = len(reference), len(variant)
    while end_reference > start and end_variant > start and reference[end_reference - 1] == variant[end_variant - 1]:
        end_reference -= 1
        end_variant -= 1
    return start, max(end_variant, start + 1)


def query_automaton(peptides: list[str], max_substitutions: int) -> ahocorasick.Automaton:
    """Aho-Corasick automaton over every I/L-collapsed spelling of the peptides within ``max_substitutions``.

    Each word maps to ``(spelling, {peptide: depth})``: the peptides that reach it and the fewest
    substitutions needed.
    """
    swaps = build_swap_table()
    spellings: dict[str, dict[str, int]] = defaultdict(dict)
    for peptide in peptides:
        query = normalize_peptide_sequence(peptide)
        frontier, seen = {query}, {query}
        spellings[query][peptide] = 0
        for depth in range(1, max_substitutions + 1):
            frontier = set().union(*(generate_variants(v, swaps) for v in frontier)) - seen
            seen |= frontier
            for spelling in frontier:
                spellings[spelling].setdefault(peptide, depth)
    automaton = ahocorasick.Automaton()
    for spelling, reached in spellings.items():
        automaton.add_word(spelling, (spelling, reached))
    automaton.make_automaton()
    logger.info("{} peptides expand to {} spellings", len(peptides), len(spellings))
    return automaton


def scan(protein: str, automaton: ahocorasick.Automaton, span: tuple[int, int]) -> list[tuple[str, int, str, int]]:
    """``(peptide, depth, spelling, start)`` for every matching window that covers ``span``."""
    hits = []
    for end, (spelling, reached) in automaton.iter(normalize_peptide_sequence(protein)):
        start = end - len(spelling) + 1
        if start < span[1] and end + 1 > span[0]:
            hits.extend((peptide, depth, spelling, start) for peptide, depth in reached.items())
    return hits


def _overlapping(model: Model, index: dict[str, tuple[list[int], list[Variant]]]) -> list[Variant]:
    if model.chrom not in index:
        return []
    positions, variants = index[model.chrom]
    found = []
    for a, b in model.blocks:
        low = bisect.bisect_left(positions, a - TARGET_PADDING_NT)
        high = bisect.bisect_right(positions, b)
        found.extend(v for v in variants[low:high] if v.pos < b and v.pos + len(v.ref) > a)
    return found


def variant_groups(model: Model, variants: list[Variant]) -> list[list[Variant]]:
    """Singles, pairs within one peptide's span of CDS, and all variants of the model together."""
    groups = [[v] for v in variants]
    positions = {v: model.genomic_to_forward(v.pos) for v in variants}
    for a, b in combinations(variants, 2):
        first, second = positions[a], positions[b]
        if first is not None and second is not None and abs(first - second) <= COMBINATION_WINDOW_NT:
            groups.append([a, b])
    if len(variants) > 2:
        groups.append(list(variants))
    return groups


def _line_variants(calls: dict[str, Path], targets: bytes, genome: Path, bcftools: Path) -> list[Variant]:
    """Somatic calls first, then the WGS alleles they do not already contain."""
    variants = load_variants(calls["somatic"], "somatic", targets, genome, bcftools) if "somatic" in calls else []
    seen = {(v.chrom, v.pos, v.ref, v.alt) for v in variants}
    wgs = load_variants(calls["wgs"], "wgs", targets, genome, bcftools)
    return variants + [v for v in wgs if (v.chrom, v.pos, v.ref, v.alt) not in seen]


def _line_matches(
    line: str, models: list[Model], variants: list[Variant], genome: Genome, automaton: ahocorasick.Automaton
) -> list[tuple]:
    by_chrom: dict[str, list[Variant]] = defaultdict(list)
    for variant in sorted(variants, key=lambda v: v.pos):
        by_chrom[variant.chrom].append(variant)
    index = {chrom: ([v.pos for v in chrom_variants], chrom_variants) for chrom, chrom_variants in by_chrom.items()}
    rows, skipped = [], defaultdict(int)
    for model in models:
        for group in variant_groups(model, _overlapping(model, index)):
            result = apply_variants(model, group, genome)
            if isinstance(result, str):
                skipped[result] += 1
                continue
            protein, consequence = result
            label = ",".join(v.label for v in group)
            tag = "somatic" if any(v.tag == "somatic" for v in group) else "wgs"
            rows.extend(
                (
                    line,
                    peptide,
                    depth,
                    spelling,
                    position,
                    model.id,
                    model.source,
                    model.gene,
                    label,
                    consequence,
                    tag,
                    len(group),
                )
                for peptide, depth, spelling, position in scan(protein, automaton, changed_span(model.protein, protein))
            )
    logger.info("{}: {} variant matches; attempts skipped: {}", line, len(rows), dict(skipped))
    return rows


def snv_matches(
    detections: pd.DataFrame,
    calls: dict[str, dict[str, Path]],
    references: dict[str, Path],
    bcftools: Path,
    max_substitutions: int,
) -> pd.DataFrame:
    """The simplest single-variant explanation of each peptide in each line that detected it.

    Parameters
    ----------
    detections : pd.DataFrame
        ``peptide`` (I/L-normalised) and one boolean column per cell line.
    calls : dict of str to dict of str to Path
        Per line, the ``wgs`` VCF and optionally a ``somatic`` VCF.
    references : dict of str to Path
        ``genome`` (with ``.fai``) and the model references of :func:`build_models`.
    bcftools : Path
        bcftools executable.
    max_substitutions : int
        Mass-equivalent substitutions allowed between a peptide and the variant protein.

    Returns
    -------
    pd.DataFrame
        One row per explained peptide and line, with the matching model and variant.
    """
    genome = Genome(references["genome"])
    models = build_models(references, genome)
    targets = _targets(models)
    automaton = query_automaton(list(detections["peptide"]), max_substitutions)
    rows = []
    for line, line_calls in calls.items():
        variants = _line_variants(line_calls, targets, references["genome"], bcftools)
        rows.extend(_line_matches(line, models, variants, genome, automaton))
    columns = [column for column in MATCH_COLUMNS if column != "detected_in_line"]
    matches = pd.DataFrame(rows, columns=columns)
    detected = detections.melt(id_vars="peptide", var_name="line", value_name="detected_in_line")
    matches = matches.merge(detected, on=["line", "peptide"], validate="many_to_one")[MATCH_COLUMNS]
    simplest = matches.sort_values(["peptide", "line", "n_variants", "substitutions", "model"]).drop_duplicates(
        ["peptide", "line"]
    )
    return simplest[simplest["n_variants"].eq(1) & simplest["detected_in_line"]].reset_index(drop=True)


def genome_matches(peptides: set[str], genome: Path, transcripts: Path) -> set[str]:
    """Peptides encoded in a genome frame or a forward transcript frame, after I/L collapse.

    Parameters
    ----------
    peptides : set of str
        I/L-normalised peptides.
    genome : Path
        Genome FASTA, scanned in six frames with the mitochondrial code on ``chrM``.
    transcripts : Path
        Transcript FASTA, plain or gzipped, scanned in three forward frames.

    Returns
    -------
    set of str
        The matched peptides.
    """
    automaton = ahocorasick.Automaton()
    for peptide in peptides:
        automaton.add_word(peptide, peptide)
    automaton.make_automaton()
    found: set[str] = set()
    for path, strands in ((genome, ("+", "-")), (transcripts, ("+",))):
        for name, sequence in read_fasta_records(path):
            mito = path == genome and name == "chrM"
            for strand in strands:
                oriented = sequence if strand == "+" else reverse_complement(sequence)
                for frame in range(3):
                    protein = normalize_peptide_sequence(translate_frame(oriented[frame:], mito=mito))
                    found.update(peptide for _, peptide in automaton.iter(protein))
        logger.info("{}: {} of {} peptides matched so far", path.name, len(found), len(peptides))
    return found


def _screen_chunk(queries: tuple[str, ...]) -> set[str]:
    return set(mpnst_dia.earliest_matches(set(queries), _REFERENCE_PROTEINS, _REFERENCE_DEPTH).peptide)


def reference_matched(queries: set[str], proteins: dict[str, str], max_substitutions: int, workers: int) -> set[str]:
    """Queries that a reference protein explains within the substitution depth.

    Parameters
    ----------
    queries : set of str
        I/L-normalised sequences to screen.
    proteins : dict of str to str
        Reference proteins, as :func:`phase1_orfs.canonical_sequences` returns them.
    max_substitutions : int
        Deepest mass-equivalent substitution count searched.
    workers : int
        Processes screening chunks in parallel; the proteins are inherited by fork.

    Returns
    -------
    set of str
        The explained queries.
    """
    global _REFERENCE_PROTEINS, _REFERENCE_DEPTH
    _REFERENCE_PROTEINS, _REFERENCE_DEPTH = proteins, max_substitutions
    ordered = sorted(queries)
    chunks = [tuple(ordered[start :: workers * 4]) for start in range(workers * 4)]
    chunks = [chunk for chunk in chunks if chunk]
    if workers == 1:
        return set().union(*(_screen_chunk(chunk) for chunk in chunks)) if chunks else set()
    with get_context("fork").Pool(workers) as pool:
        return set().union(*pool.map(_screen_chunk, chunks)) if chunks else set()


def shuffled_controls(targets: list[str], proteins: dict[str, str], settings: dict, workers: int) -> pd.DataFrame:
    """Draw reference-excluded shuffled controls, one set of replicates per target.

    Every residue is permuted, so length and composition are preserved and neither terminus is
    held fixed. A draw that spells a target, repeats a draw of the same target or is explained by
    a reference protein within the substitution depth is redrawn, so each target keeps the
    requested replicate count.

    Parameters
    ----------
    targets : list of str
        I/L-normalised target peptides.
    proteins : dict of str to str
        Reference proteins the controls are screened against.
    settings : dict
        ``control_replicates``, ``control_seed``, ``control_max_rounds`` and
        ``max_substitutions``.
    workers : int
        Processes used by :func:`reference_matched`.

    Returns
    -------
    pandas.DataFrame
        ``target``, ``replicate`` and ``query`` of every retained control.
    """
    replicates, depth = settings["control_replicates"], settings["max_substitutions"]
    rng = np.random.default_rng(settings["control_seed"])
    residues = {target: np.array(list(target)) for target in targets}
    excluded, kept = set(targets), {target: [] for target in targets}
    for round_number in range(settings["control_max_rounds"]):
        pending = {target: replicates - len(queries) for target, queries in kept.items()}
        pending = {target: missing for target, missing in pending.items() if missing}
        if not pending:
            logger.info("Controls complete after {} rounds", round_number)
            return pd.DataFrame(
                [
                    {"target": target, "replicate": replicate, "query": query}
                    for target, queries in kept.items()
                    for replicate, query in enumerate(queries)
                ]
            )
        drawn = {
            target: {"".join(rng.permutation(residues[target])) for _ in range(missing + max(5, missing // 10))}
            - excluded
            for target, missing in pending.items()
        }
        matched = reference_matched(set().union(*drawn.values()), proteins, depth, workers)
        excluded |= matched
        for target, queries in drawn.items():
            kept[target].extend(sorted(queries - matched)[: pending[target]])
            excluded |= set(kept[target])
        logger.info(
            "Round {}: {} draws screened, {} reference-explained, {} targets still short",
            round_number,
            sum(len(queries) for queries in drawn.values()),
            len(matched),
            sum(1 for target, queries in kept.items() if len(queries) < replicates),
        )
    short = sorted(target for target, queries in kept.items() if len(queries) < replicates)
    raise ValueError(f"controls incomplete for {len(short)} targets after the allowed rounds: {short[:5]}")


def control_hits(controls: pd.DataFrame, matched: set[str]) -> pd.DataFrame:
    """Matched controls per replicate, with the target length for per-length summaries."""
    hits = controls.assign(length=controls.target.str.len(), hit=controls["query"].isin(matched))
    return hits.groupby(["replicate", "length"]).hit.sum().reset_index(name="hits")
