"""Splice-aware ORFs from personalized transcripts, composed back to the genome."""

from __future__ import annotations

import re
from dataclasses import dataclass

from alphanovo.proteogenomics.coordinate_map import CoordinateMap, RefPos
from alphanovo.proteogenomics.orf import Orf, OrfLocus, revcomp
from alphanovo.proteogenomics.translate import iter_orfs, translate_frame

_TX = re.compile(r'transcript_id "([^"]+)"')


@dataclass(frozen=True)
class Exon:
    transcript_id: str
    chrom: str
    start: int
    end: int
    strand: str


def read_exons(path: str) -> dict[str, list[Exon]]:
    """Read exon features from a GTF, keyed by transcript_id and sorted by genomic start."""
    out: dict[str, list[Exon]] = {}
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] != "exon":
                continue
            m = _TX.search(f[8])
            if not m:
                continue
            ex = Exon(m.group(1), f[0], int(f[3]) - 1, int(f[4]), f[6])
            out.setdefault(ex.transcript_id, []).append(ex)
    for tx_exons in out.values():
        tx_exons.sort(key=lambda e: e.start)
    return out


class _TranscriptMap:
    """Resolve transcript-axis positions through the genome coordinate map.

    Satisfies ``coordinate_map.SupportsRefLookup`` (only ``personalized_to_ref`` is
    used). ``genome_positions[i]`` is the personalized-genome position of transcript
    nucleotide ``i``, in 5'->3' transcript order for both strands.
    """

    def __init__(self, genome_positions: list[int], genome_map: CoordinateMap) -> None:
        self._gp = genome_positions
        self._gmap = genome_map

    def personalized_to_ref(self, tx_pos: int) -> RefPos:
        return self._gmap.personalized_to_ref(self._gp[tx_pos])


def build_transcript_orfs(
    exons_by_tx: dict[str, list[Exon]],
    personalized: dict[str, tuple[str, CoordinateMap]],
    min_len: int,
) -> list[Orf]:
    """Splice personalized exons per transcript, translate 3 frames on the transcript axis.

    The transcript axis is always read 5'->3', so the locus carries ``strand="+"``
    (the resolver indexes ``gpos`` directly, no genome-axis ``chrom_len-1-p`` flip) and
    the true genomic strand is stored in ``extra["genomic_strand"]`` for reporting.
    For ``-`` transcripts the spliced bases are reverse-complemented, and ``gpos`` is
    reversed in lock-step so ``tx_seq[i]`` stays aligned to ``gpos[i]``.

    Parameters
    ----------
    exons_by_tx : dict[str, list[Exon]]
        Exons keyed by transcript_id, sorted ascending by start.
    personalized : dict[str, tuple[str, CoordinateMap]]
        Per-chromosome ``(personalized_seq, genome_coord_map)`` from Task 3.
    min_len : int
        Minimum ORF length in amino acids.

    Returns
    -------
    list[Orf]
        ORFs on the transcript track resolvable to genome coordinates.
    """
    orfs: list[Orf] = []
    for tx_id, exons in exons_by_tx.items():
        chrom = exons[0].chrom
        strand = exons[0].strand
        if chrom not in personalized:
            continue
        seq, gmap = personalized[chrom]
        # collect exon bases + personalized-genome positions in ascending genome order.
        # Exon coordinates are REFERENCE (GTF) positions; map each through ref_to_personalized
        # so the personalized sequence is indexed by personalized positions (an upstream indel
        # shifts them) and gpos holds personalized indices for _TranscriptMap. Reference bases
        # deleted in this donor have no personalized index and are skipped.
        bases: list[str] = []
        gpos: list[int] = []
        for ex in exons:  # exons already sorted ascending by start in read_exons
            for ref_p in range(ex.start, ex.end):
                pp = gmap.ref_to_personalized(ref_p)
                if pp is None:
                    continue
                bases.append(seq[pp])
                gpos.append(pp)
        if strand == "+":
            tx_seq = "".join(bases)
        else:
            # revcomp reverses the sequence, so reverse gpos to keep tx_seq[i] <-> gpos[i]
            tx_seq = revcomp("".join(bases))
            gpos.reverse()
        tmap = _TranscriptMap(gpos, gmap)
        for frame in (0, 1, 2):
            aa = translate_frame(tx_seq, frame)
            locus = OrfLocus(
                "transcript",
                "+",
                frame,
                len(tx_seq),
                tmap,
                is_decoy=False,
                extra={"transcript_id": tx_id, "genomic_strand": strand},
            )
            for aa_offset, orf in iter_orfs(aa, min_len):
                orfs.append(Orf(orf, aa_offset, locus))
    return orfs
