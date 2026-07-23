"""Splice-aware ORFs from personalized transcripts, composed back to the genome."""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, replace

from kaleidoscope.coordinate_map import CoordinateMap, RefPos
from kaleidoscope.orf import Orf, OrfLocus, revcomp
from kaleidoscope.translate import iter_orfs, translate_frame

_TX = re.compile(r'transcript_id "([^"]+)"')


@dataclass(frozen=True)
class Exon:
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
            tx_id = m.group(1)
            out.setdefault(tx_id, []).append(Exon(f[0], int(f[3]) - 1, int(f[4]), f[6]))
    for tx_exons in out.values():
        tx_exons.sort(key=lambda e: e.start)
    return out


class _TranscriptMap:
    """Resolve transcript-axis positions through the genome coordinate map.

    Satisfies ``coordinate_map.SupportsRefLookup`` (only ``personalized_to_ref`` is
    used). ``genome_positions[i]`` is the personalized-genome position of transcript
    nucleotide ``i``, in 5'->3' transcript order for both strands.
    """

    def __init__(
        self,
        genome_positions: list[int],
        genome_map: CoordinateMap,
        deletion_spans_by_position: dict[int, tuple[tuple[str, int, int], ...]],
    ) -> None:
        self._gp = genome_positions
        self._gmap = genome_map
        self._deletion_spans_by_position = deletion_spans_by_position

    def personalized_to_ref(self, tx_pos: int) -> RefPos:
        genome_pos = self._gp[tx_pos]
        ref_pos = self._gmap.personalized_to_ref(genome_pos)
        return replace(
            ref_pos,
            deletion_spans=self._deletion_spans_by_position.get(genome_pos, ()),
        )


def _transcript_deletion_spans(
    exons: list[Exon],
    genome_positions: list[int],
    genome_map: CoordinateMap,
) -> dict[int, tuple[tuple[str, int, int], ...]]:
    relevant = {
        deletion_span for exon in exons for deletion_span in genome_map.deletion_spans_overlapping(exon.start, exon.end)
    }
    by_position: dict[int, list[tuple[str, int, int]]] = {}
    for deletion_span in sorted(relevant, key=lambda span: (span[1], span[2], span[0])):
        boundary = genome_map.ref_boundary_to_personalized(deletion_span[2])
        index = bisect.bisect_left(genome_positions, boundary)
        if index < len(genome_positions):
            by_position.setdefault(genome_positions[index], []).append(deletion_span)
    return {genome_pos: tuple(spans) for genome_pos, spans in by_position.items()}


def build_transcript_orfs(
    exons_by_tx: dict[str, list[Exon]],
    personalized: dict[str, tuple[str, CoordinateMap]],
    min_len: int,
    *,
    include_decoys: bool = False,
) -> list[Orf]:
    """Splice personalized exons and translate transcript targets and decoys.

    The transcript axis is always read 5'->3', so the locus carries ``strand="+"``
    and stores the true genomic strand separately for reporting. Personalized
    insertions whose event positions fall inside an exon are retained. If requested,
    each spliced transcript is also reversed (without complementing) before
    translation to provide a composition-preserving transcript-shaped decoy.

    Parameters
    ----------
    exons_by_tx : dict[str, list[Exon]]
        Exons keyed by transcript_id, sorted ascending by start.
    personalized : dict[str, tuple[str, CoordinateMap]]
        Per-chromosome ``(personalized_seq, genome_coord_map)``.
    min_len : int
        Minimum ORF length in amino acids.
    include_decoys : bool, optional
        Also translate reversed transcript sequences. The default is ``False``.

    Returns
    -------
    list[Orf]
        ORFs on the transcript track resolvable to genome coordinates.
    """
    orfs: list[Orf] = []
    for exons in exons_by_tx.values():
        chrom = exons[0].chrom
        strand = exons[0].strand
        if chrom not in personalized:
            continue
        seq, gmap = personalized[chrom]
        # Exon coordinates are reference half-open intervals. Mapping both boundaries
        # to the personalized axis preserves every inserted base inside the interval,
        # including insertions at the start and excluding insertions at the end.
        bases: list[str] = []
        gpos: list[int] = []
        for ex in exons:
            p_start = gmap.ref_boundary_to_personalized(ex.start)
            p_end = gmap.ref_boundary_to_personalized(ex.end)
            bases.append(seq[p_start:p_end])
            gpos.extend(range(p_start, p_end))
        deletion_spans = _transcript_deletion_spans(exons, gpos, gmap)

        if strand == "+":
            tx_seq = "".join(bases)
        else:
            # revcomp reverses the sequence, so reverse gpos to keep tx_seq[i] <-> gpos[i]
            tx_seq = revcomp("".join(bases))
            gpos.reverse()

        def add_orfs(sequence: str, positions: list[int], *, is_decoy: bool) -> None:
            tmap = _TranscriptMap(positions, gmap, deletion_spans)
            for frame in (0, 1, 2):
                aa = translate_frame(sequence, frame)
                locus = OrfLocus(
                    "transcript",
                    "+",
                    frame,
                    len(sequence),
                    tmap,
                    is_decoy=is_decoy,
                    genomic_strand=strand,
                )
                for aa_offset, orf in iter_orfs(aa, min_len):
                    orfs.append(Orf(orf, aa_offset, locus))

        add_orfs(tx_seq, gpos, is_decoy=False)
        if include_decoys:
            add_orfs(tx_seq[::-1], gpos[::-1], is_decoy=True)
    return orfs
