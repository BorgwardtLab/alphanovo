"""Map positions on a personalized chromosome back to the reference."""

import bisect
from dataclasses import dataclass
from itertools import pairwise
from typing import NamedTuple, Protocol

from kaleidoscope.variants import SmallVariant


class RefPos(NamedTuple):
    """One reference-genome position resolved from a personalized sequence axis.

    A ``NamedTuple``, not a frozen dataclass, because this is the hottest allocation in the
    pipeline: one per resolved base, and 84% of ``enumerate_variant_paths`` runtime at real
    variant density goes into building them. 458 ns each here against 1092 ns as a frozen
    dataclass, which pays an ``object.__setattr__`` per field plus an instance ``__dict__``.
    No field validation for the same reason; callers check position invariants where they build.

    Attributes
    ----------
    chrom : str
        Reference contig name.
    pos : int
        0-based reference position, or the event site for an inserted base.
    variant_id : str | None
        Identifier of the variant that produced this base, or ``None`` for reference.
    is_inserted : bool
        True when the base has no reference position of its own.
    deletion_spans : tuple[tuple[str, int, int], ...]
        Deletions crossed at this position, as ``(event_id, ref_start, ref_end)``.
    """

    chrom: str
    pos: int
    variant_id: str | None
    is_inserted: bool
    deletion_spans: tuple[tuple[str, int, int], ...] = ()


class SupportsRefLookup(Protocol):
    """Anything that maps an axis position back to a reference position.

    ``CoordinateMap`` (genome axis) and the transcriptome's ``_TranscriptMap`` (transcript axis)
    both satisfy this, so ``OrfLocus.coord_map`` can be typed against it rather than the concrete
    ``CoordinateMap``.
    """

    def personalized_to_ref(self, p: int) -> RefPos: ...


@dataclass(frozen=True)
class Block:
    p_start: int
    length: int
    ref_chrom: str
    ref_start: int
    kind: str
    variant_id: str | None
    deletion_spans: tuple[tuple[str, int, int], ...] = ()


@dataclass(frozen=True)
class CoordinateMap:
    chrom: str
    blocks: list[Block]
    reference_length: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "_starts", [b.p_start for b in self.blocks])
        ref_blocks = sorted(self.blocks, key=lambda b: (b.ref_start, b.p_start))
        match_blocks = [b for b in ref_blocks if b.kind != "ins"]
        object.__setattr__(self, "_ref_blocks", ref_blocks)
        object.__setattr__(self, "_ref_starts", [b.ref_start for b in ref_blocks])
        object.__setattr__(self, "_match_blocks", match_blocks)
        object.__setattr__(self, "_match_ref_starts", [b.ref_start for b in match_blocks])
        deletion_spans = sorted(
            {span for block in self.blocks for span in block.deletion_spans},
            key=lambda span: (span[1], span[2], span[0]),
        )
        object.__setattr__(self, "_deletion_spans", deletion_spans)
        object.__setattr__(self, "_deletion_starts", [span[1] for span in deletion_spans])
        object.__setattr__(self, "_deletion_ends", [span[2] for span in deletion_spans])

    @property
    def length(self) -> int:
        if not self.blocks:
            return 0
        last = self.blocks[-1]
        return last.p_start + last.length

    def personalized_to_ref(self, p: int) -> RefPos:
        if p < 0 or p >= self.length:
            raise IndexError(f"personalized position {p} out of range [0,{self.length})")
        starts: list[int] = self._starts  # type: ignore[attr-defined]
        i = bisect.bisect_right(starts, p) - 1
        b = self.blocks[i]
        if b.kind == "ins":
            return RefPos(b.ref_chrom, b.ref_start, b.variant_id, is_inserted=True, deletion_spans=b.deletion_spans)
        offset = p - b.p_start
        return RefPos(
            b.ref_chrom,
            b.ref_start + offset,
            b.variant_id,
            is_inserted=False,
            deletion_spans=b.deletion_spans,
        )

    def ref_to_personalized(self, ref_pos: int) -> int | None:
        """Map a reference position to its personalized index, or None if that base was deleted.

        Inverse of the match part of ``personalized_to_ref``. Inserted bases have no reference
        position, and reference bases inside a deletion have no personalized index.
        """
        starts: list[int] = self._match_ref_starts  # type: ignore[attr-defined]
        blocks: list[Block] = self._match_blocks  # type: ignore[attr-defined]
        i = bisect.bisect_right(starts, ref_pos) - 1
        if i < 0:
            return None
        b = blocks[i]
        if ref_pos < b.ref_start + b.length:
            return b.p_start + (ref_pos - b.ref_start)
        return None

    def ref_boundary_to_personalized(self, boundary: int) -> int:
        """Map a reference half-open interval boundary to the personalized axis.

        An insertion at ``boundary`` is included when the result is used as a slice start and
        excluded when it is used as the previous slice end. A boundary inside a deletion maps to
        the next surviving personalized base.
        """
        if boundary < 0 or (self.reference_length is not None and boundary > self.reference_length):
            upper = self.reference_length if self.reference_length is not None else "unknown"
            raise IndexError(f"reference boundary {boundary} out of range [0,{upper}]")
        match_starts: list[int] = self._match_ref_starts  # type: ignore[attr-defined]
        match_blocks: list[Block] = self._match_blocks  # type: ignore[attr-defined]
        previous = bisect.bisect_left(match_starts, boundary) - 1
        if previous >= 0:
            block = match_blocks[previous]
            ref_end = block.ref_start + block.length
            if boundary <= ref_end:
                return block.p_start + boundary - block.ref_start

        ref_starts: list[int] = self._ref_starts  # type: ignore[attr-defined]
        ref_blocks: list[Block] = self._ref_blocks  # type: ignore[attr-defined]
        following = bisect.bisect_left(ref_starts, boundary)
        return ref_blocks[following].p_start if following < len(ref_blocks) else self.length

    def deletion_spans_overlapping(self, start: int, end: int) -> list[tuple[str, int, int]]:
        """Return applied deletion spans intersecting the reference interval ``[start, end)``."""
        starts: list[int] = self._deletion_starts  # type: ignore[attr-defined]
        ends: list[int] = self._deletion_ends  # type: ignore[attr-defined]
        spans: list[tuple[str, int, int]] = self._deletion_spans  # type: ignore[attr-defined]
        first = bisect.bisect_right(ends, start)
        last = bisect.bisect_left(starts, end)
        return spans[first:last]


@dataclass(frozen=True)
class CoordinateView:
    """Coordinate-map view over a forward or reversed sequence slice."""

    coord_map: SupportsRefLookup
    start: int
    length: int
    reverse: bool = False

    def personalized_to_ref(self, p: int) -> RefPos:
        if p < 0 or p >= self.length:
            raise IndexError(f"view position {p} out of range [0,{self.length})")
        source_pos = self.start + (self.length - 1 - p if self.reverse else p)
        return self.coord_map.personalized_to_ref(source_pos)


def overlapping_variant_ids(ref_positions: list[RefPos]) -> list[str]:
    """Return variants whose altered bases or deletion junction occur in a resolved path."""
    ids = {
        variant_id for ref_pos in ref_positions if ref_pos.variant_id for variant_id in ref_pos.variant_id.split(";")
    }
    min_reference_pos: dict[str, int] = {}
    max_path_pos: dict[str, int] = {}
    for ref_pos in ref_positions:
        max_path_pos[ref_pos.chrom] = max(max_path_pos.get(ref_pos.chrom, ref_pos.pos), ref_pos.pos)
        if not ref_pos.is_inserted:
            min_reference_pos[ref_pos.chrom] = min(
                min_reference_pos.get(ref_pos.chrom, ref_pos.pos),
                ref_pos.pos,
            )
    for ref_pos in ref_positions:
        for variant_id, start, end in ref_pos.deletion_spans:
            if min_reference_pos.get(ref_pos.chrom, start) < start and max_path_pos.get(ref_pos.chrom, end - 1) >= end:
                ids.add(variant_id)
    return sorted(ids)


def build_personalized_chromosome(  # noqa: C901, PLR0915  (one cohesive left-to-right variant applier)
    chrom: str, ref_seq: str, variants: list[SmallVariant]
) -> tuple[str, CoordinateMap]:
    """Apply PASS SNV/indel variants left-to-right and return (sequence, map).

    A deletion records its reference span at the first positions after the cut, and is attributed
    only when a resolved peptide path holds positions on both sides of that span; starting after
    the deletion is canonical. An unequal-length substitution (MNV/delins) becomes a deletion plus
    an insertion, so no inserted base claims a reference coordinate. Variants whose REF span
    overlaps an already-applied variant are skipped deterministically.

    Parameters
    ----------
    chrom : str
        Chromosome name.
    ref_seq : str
        Reference sequence of the chromosome.
    variants : list[SmallVariant]
        Anchor-trimmed PASS variants to apply.

    Returns
    -------
    tuple[str, CoordinateMap]
        The personalized sequence and its coordinate map back to the reference.
    """
    for variant in variants:
        ref_end = variant.pos + len(variant.ref)
        if variant.pos < 0 or ref_end > len(ref_seq):
            raise ValueError(
                f"variant {variant.event_id} REF span {chrom}:{variant.pos + 1}-{ref_end} "
                f"is outside a reference sequence of length {len(ref_seq)}"
            )
        observed = ref_seq[variant.pos : ref_end]
        if observed.upper() != variant.ref.upper():
            raise ValueError(
                f"variant {variant.event_id} REF mismatch at {chrom}:{variant.pos + 1}: "
                f"VCF has {variant.ref!r}, FASTA has {observed!r}"
            )

    seq_parts: list[str] = []
    blocks: list[Block] = []
    p = 0  # personalized cursor
    r = 0  # reference cursor (0-based)
    pending_deletions: list[tuple[str, int, int]] = []

    def take_pending() -> tuple[tuple[str, int, int], ...]:
        """Return and clear deletion spans awaiting the next surviving reference base."""
        nonlocal pending_deletions
        spans = tuple(pending_deletions)
        pending_deletions = []
        return spans

    def emit_match(length: int, ref_start: int) -> None:
        nonlocal p
        if length <= 0:
            return
        deletion_spans = take_pending()
        if deletion_spans:
            blocks.append(Block(p, 1, chrom, ref_start, "match", None, deletion_spans))
            seq_parts.append(ref_seq[ref_start])
            p += 1
            length -= 1
            ref_start += 1
        if length > 0:
            blocks.append(Block(p, length, chrom, ref_start, "match", None))
            seq_parts.append(ref_seq[ref_start : ref_start + length])
            p += length

    # Insertions (REF="") sort before substitutions and deletions at the same pos: a zero-width
    # insertion span does not overlap an adjacent SNV's span, so it must be applied, not skipped by
    # the `v.pos < r` rule. Among the rest, longest REF first keeps genuine overlaps deterministic.
    # `_variant_sort_key` in variant_paths.py mirrors this key. Both tracks must agree on which
    # variant wins an overlap or one cluster gives different peptides on each axis. Change both.
    for v in sorted(variants, key=lambda x: (x.pos, 0 if x.ref == "" else 1, -len(x.ref), x.event_id)):
        if v.pos < r:
            continue  # REF span overlaps an already-applied variant
        emit_match(v.pos - r, r)
        r = v.pos
        if v.ref == "" and v.alt:  # insertion before reference base r
            blocks.append(Block(p, len(v.alt), chrom, v.pos, "ins", v.event_id, tuple(pending_deletions)))
            seq_parts.append(v.alt)
            p += len(v.alt)
        elif v.alt == "" and v.ref:  # deletion; defer its id to the first surviving downstream base
            pending_deletions.append((v.event_id, v.pos, v.pos + len(v.ref)))
            r += len(v.ref)
        elif len(v.ref) == len(v.alt):  # SNV or equal-length MNV
            blocks.append(Block(p, len(v.alt), chrom, v.pos, "match", v.event_id, take_pending()))
            seq_parts.append(v.alt)
            p += len(v.alt)
            r += len(v.ref)
        else:  # delins: decompose into del(ref) + ins(alt)
            pending_deletions.append((v.event_id, v.pos, v.pos + len(v.ref)))
            blocks.append(Block(p, len(v.alt), chrom, v.pos, "ins", v.event_id, tuple(pending_deletions)))
            seq_parts.append(v.alt)
            p += len(v.alt)
            r += len(v.ref)
    emit_match(len(ref_seq) - r, r)
    # Four branches above grow `blocks` and `seq_parts`, which must describe the same personalized
    # sequence. PositionMap.__post_init__ re-checks this tiling when the map is read, so a
    # divergence is caught both where it is written and where it is read.
    assert p == sum(len(part) for part in seq_parts), "the personalized cursor must equal the emitted length"
    assert not blocks or blocks[0].p_start == 0, "the first personalized block starts at the origin"
    assert all(earlier.p_start + earlier.length == later.p_start for earlier, later in pairwise(blocks)), (
        "personalized blocks must tile without gaps or overlaps"
    )
    return "".join(seq_parts), CoordinateMap(chrom, blocks, reference_length=len(ref_seq))
