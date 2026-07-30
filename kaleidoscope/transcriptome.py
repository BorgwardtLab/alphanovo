"""Splice-aware ORFs from personalized transcripts, composed back to the genome."""

import bisect
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace

from kaleidoscope.coordinate_map import CoordinateMap, RefPos, SupportsRefLookup
from kaleidoscope.orf import Orf, OrfLocus, revcomp
from kaleidoscope.translate import is_mitochondrial_contig, iter_orfs, translate_frame
from kaleidoscope.variant_paths import (
    PositionMap,
    SequenceVariant,
    enumerate_variant_paths,
)
from kaleidoscope.variants import SmallVariant

_TX = re.compile(r'transcript_id "([^"]+)"')


@dataclass(frozen=True)
class Exon:
    chrom: str
    start: int
    end: int
    strand: str


def read_exons(path: str) -> dict[str, list[Exon]]:  # noqa: C901
    """Read and validate exon features keyed by transcript ID."""
    out: dict[str, list[Exon]] = {}
    transcript_axes: dict[str, tuple[str, str]] = {}
    seen: dict[str, set[Exon]] = {}
    with open(path) as fh:
        for line_number, line in enumerate(fh, start=1):
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[2] != "exon":
                continue
            match = _TX.search(fields[8])
            if not match:
                raise ValueError(f"GTF exon at line {line_number} has no transcript_id")
            transcript_id = match.group(1)
            chrom, strand = fields[0], fields[6]
            if strand not in {"+", "-"}:
                raise ValueError(f"GTF exon at line {line_number} has invalid strand {strand!r}")
            try:
                start, end = int(fields[3]) - 1, int(fields[4])
            except ValueError as error:
                raise ValueError(f"GTF exon at line {line_number} has invalid coordinates") from error
            if start < 0 or end <= start:
                raise ValueError(f"GTF exon at line {line_number} has invalid coordinates")
            axis = (chrom, strand)
            previous_axis = transcript_axes.setdefault(transcript_id, axis)
            if previous_axis != axis:
                raise ValueError(
                    f"transcript {transcript_id!r} spans multiple contigs or strands: {previous_axis} and {axis}"
                )
            exon = Exon(chrom, start, end, strand)
            if exon not in seen.setdefault(transcript_id, set()):
                seen[transcript_id].add(exon)
                out.setdefault(transcript_id, []).append(exon)
    for transcript_exons in out.values():
        transcript_exons.sort(key=lambda exon: exon.start)
    return out


def validate_exons_against_reference(
    exons_by_transcript: dict[str, list[Exon]],
    reference: dict[str, str],
) -> None:
    """Validate that the GTF contributes bounded transcripts to the reference."""
    overlapping = False
    for transcript_id, exons in exons_by_transcript.items():
        for exon in exons:
            sequence = reference.get(exon.chrom)
            if sequence is None:
                continue
            overlapping = True
            if exon.end > len(sequence):
                raise ValueError(
                    f"transcript {transcript_id!r} exon {exon.chrom}:{exon.start}-{exon.end} "
                    f"exceeds reference contig length {len(sequence)}"
                )
    if not overlapping:
        raise ValueError("annotation GTF has no exon contigs present in the reference FASTA")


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


def _sequence_orfs(  # noqa: PLR0913
    sequence: str,
    coordinate_map: SupportsRefLookup,
    genomic_strand: str,
    min_len: int,
    *,
    is_decoy: bool,
    axis_start: int = 0,
    mitochondrial: bool = False,
) -> list[Orf]:
    orfs: list[Orf] = []
    for frame in (0, 1, 2):
        aa = translate_frame(sequence, frame, mitochondrial=mitochondrial)
        locus = OrfLocus(
            "transcript",
            "+",
            (axis_start + frame) % 3,
            len(sequence),
            coordinate_map,
            is_decoy=is_decoy,
            genomic_strand=genomic_strand,
            local_frame=frame,
        )
        for aa_offset, orf in iter_orfs(aa, min_len):
            orfs.append(Orf(orf, aa_offset, locus))
    return orfs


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

        transcript_map = _TranscriptMap(gpos, gmap, deletion_spans)
        orfs.extend(
            _sequence_orfs(
                tx_seq,
                transcript_map,
                strand,
                min_len,
                is_decoy=False,
                mitochondrial=is_mitochondrial_contig(chrom),
            )
        )
        if include_decoys:
            decoy_map = _TranscriptMap(gpos[::-1], gmap, deletion_spans)
            orfs.extend(
                _sequence_orfs(
                    tx_seq[::-1],
                    decoy_map,
                    strand,
                    min_len,
                    is_decoy=True,
                    mitochondrial=is_mitochondrial_contig(chrom),
                )
            )
    return orfs


def _reference_transcript(exons: list[Exon], reference: dict[str, str]) -> tuple[str, tuple[RefPos, ...], str]:
    chrom = exons[0].chrom
    strand = exons[0].strand
    sequence = "".join(reference[chrom][exon.start : exon.end] for exon in exons)
    positions = tuple(
        RefPos(chrom, position, None, is_inserted=False) for exon in exons for position in range(exon.start, exon.end)
    )
    if strand == "-":
        return revcomp(sequence), positions[::-1], strand
    return sequence, positions, strand


def _project_variant_to_transcript(
    variant: SmallVariant,
    exons: list[Exon],
    transcript_length: int,
) -> SequenceVariant | None:
    offset = 0
    plus_axis_pos: int | None = None
    ref_end = variant.pos + len(variant.ref)
    for exon in exons:
        if variant.ref:
            contained = exon.start <= variant.pos and ref_end <= exon.end
        else:
            contained = exon.start <= variant.pos < exon.end
        if contained:
            plus_axis_pos = offset + variant.pos - exon.start
            break
        offset += exon.end - exon.start
    if plus_axis_pos is None:
        return None

    strand = exons[0].strand
    if strand == "+":
        axis_pos = plus_axis_pos
        ref = variant.ref
        alt = variant.alt
    else:
        axis_pos = transcript_length - plus_axis_pos - len(variant.ref)
        ref = revcomp(variant.ref)
        alt = revcomp(variant.alt)
    return SequenceVariant(
        pos=axis_pos,
        ref=ref,
        alt=alt,
        event_id=variant.event_id,
        chrom=exons[0].chrom,
        ref_start=variant.pos,
        ref_end=ref_end,
        event_pos=variant.pos,
    )


def iter_variant_transcript_orfs(  # noqa: PLR0913 (pre-indexed positions avoid rebuilding them per batch)
    exons_by_tx: dict[str, list[Exon]],
    reference: dict[str, str],
    variants_by_chrom: dict[str, list[SmallVariant]],
    variant_positions_by_chrom: dict[str, list[int]],
    min_len: int,
    flank: int,
) -> Iterator[tuple[str, list[Orf]]]:
    """Yield target and reversed-decoy transcript ORFs for every local variant branch.

    Variants are projected into 5'-to-3' spliced-transcript coordinates. Each ALT event
    independently branches from REF within a peptide-sized local path, including combinations
    across exon junctions. Intronic variants and records whose REF span crosses an exon boundary
    do not alter the spliced transcript track; they remain searchable on the genome track.

    Parameters
    ----------
    exons_by_tx : dict[str, list[Exon]]
        Exons keyed by transcript ID.
    reference : dict[str, str]
        Reference chromosome sequences.
    variants_by_chrom : dict[str, list[SmallVariant]]
        Sequence-resolved variants keyed by chromosome.
    variant_positions_by_chrom : dict[str, list[int]]
        Sorted variant positions keyed by chromosome.
    min_len : int
        Minimum translated ORF length.
    flank : int
        Maximum nucleotide context needed on either side of an ALT event.

    Yields
    ------
    tuple[str, list[Orf]]
        Owning variant ID and all target/decoy ORFs for one local branch.
    """
    for exons in exons_by_tx.values():
        if not exons:
            continue
        chrom = exons[0].chrom
        chrom_variants = variants_by_chrom.get(chrom, [])
        if chrom not in reference or not chrom_variants:
            continue
        tx_start = exons[0].start
        tx_end = exons[-1].end
        variant_positions = variant_positions_by_chrom[chrom]
        first = bisect.bisect_left(variant_positions, tx_start)
        last = bisect.bisect_left(variant_positions, tx_end)
        sequence, positions, strand = _reference_transcript(exons, reference)
        projected = [
            tx_variant
            for variant in chrom_variants[first:last]
            if (tx_variant := _project_variant_to_transcript(variant, exons, len(sequence))) is not None
        ]
        if not projected:
            continue
        for path in enumerate_variant_paths(
            sequence,
            projected,
            flank,
            positions.__getitem__,
        ):
            target_orfs = _sequence_orfs(
                path.sequence,
                path.coordinate_map,
                strand,
                min_len,
                axis_start=path.axis_start,
                is_decoy=False,
                mitochondrial=is_mitochondrial_contig(chrom),
            )
            decoy_map = PositionMap(path.coordinate_map.positions[::-1])
            decoy_orfs = _sequence_orfs(
                path.sequence[::-1],
                decoy_map,
                strand,
                min_len,
                axis_start=max(0, path.axis_length - path.axis_start - len(path.sequence)),
                is_decoy=True,
                mitochondrial=is_mitochondrial_contig(chrom),
            )
            yield path.anchor_id, target_orfs + decoy_orfs
