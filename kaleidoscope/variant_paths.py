"""Local reference/ALT path enumeration around sequence variants.

Branching REF/ALT at every variant across a genome is exponential, so Kaleidoscope enumerates
only the stretch of sequence that can reach one peptide.  Each non-reference path belongs to its
first altered variant and branches on downstream until the peptide flank is filled.  That yields
the same peptides as whole-chromosome pseudohaplotypes without building them.
"""

import bisect
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import NamedTuple

from loguru import logger

from kaleidoscope.coordinate_map import RefPos, SupportsRefLookup
from kaleidoscope.variants import SmallVariant, variant_sort_key

PATHS_PER_ANCHOR_MAX = 4096
"""Fixed ceiling on the paths one anchor variant may emit.

An anchor with ``k`` reachable downstream variants emits ``2**k`` paths.  4096 is ``2**12``, and
twelve variants inside a 120 bp flank is one per 10 bp, a density no germline callset reaches, so
only pathological clusters hit the ceiling.  One such cluster can cost more than a whole
chromosome, so a hit is logged, and ``kaleidoscope.work_units`` caps its cost estimate at the same
constant so scheduling tracks the work actually done.
"""


@dataclass(frozen=True)
class SequenceVariant:
    """A sequence-axis variant retaining its reference-genome event coordinates."""

    pos: int
    ref: str
    alt: str
    event_id: str
    chrom: str
    ref_start: int
    ref_end: int
    event_pos: int


class _Segment(NamedTuple):
    """One run of consecutive path positions that all resolve the same way.

    ``positions`` is ``None`` on an unaltered reference run, built on demand as
    ``position_at(ref_start + offset * step)``; ``step`` is ``-1`` on a reversed map.  Otherwise it
    is prebuilt: substituted bases, inserted bases, and the one base carrying a pending deletion
    span, all rare enough to build eagerly.
    """

    path_start: int
    length: int
    ref_start: int
    step: int
    positions: tuple[RefPos, ...] | None


@dataclass(frozen=True)
class PositionMap(SupportsRefLookup):
    """Lazy position map for a short locally enumerated sequence path.

    Mirrors ``CoordinateMap.personalized_to_ref``: bisect the segment starts, build only the
    ``RefPos`` asked for.  A path is ~250 bases in a few segments and only matched peptides get
    resolved, so a ``RefPos`` per base was 84% of enumeration runtime and nearly all of it wasted.
    """

    segments: tuple[_Segment, ...]
    position_at: Callable[[int], RefPos]
    length: int

    def __post_init__(self) -> None:
        starts: list[int] = []
        covered = 0
        for segment in self.segments:
            assert segment.length > 0, "a path segment must cover at least one position"
            assert segment.step in (1, -1), "a path segment must advance one reference base at a time"
            assert segment.path_start == covered, "path segments must tile the path with no gap or overlap"
            starts.append(segment.path_start)
            covered += segment.length
        assert covered == self.length, "path segments must cover exactly the declared path length"
        object.__setattr__(self, "_starts", starts)

    def personalized_to_ref(self, p: int) -> RefPos:
        if p < 0 or p >= self.length:
            raise IndexError(f"path position {p} out of range [0,{self.length})")
        starts: list[int] = self._starts  # type: ignore[attr-defined]
        segment = self.segments[bisect.bisect_right(starts, p) - 1]
        offset = p - segment.path_start
        assert offset >= 0, "bisect selected a segment starting after the queried position"
        assert offset < segment.length, "queried position falls outside the selected segment"
        if segment.positions is not None:
            return segment.positions[offset]
        return self.position_at(segment.ref_start + offset * segment.step)

    def reversed(self) -> "PositionMap":
        """Return the map for this path read back to front, for the reversed decoy track."""
        total = self.length
        flipped = PositionMap(
            tuple(
                _Segment(
                    total - segment.path_start - segment.length,
                    segment.length,
                    segment.ref_start + (segment.length - 1) * segment.step,
                    -segment.step,
                    None if segment.positions is None else segment.positions[::-1],
                )
                for segment in self.segments[::-1]
            ),
            self.position_at,
            total,
        )
        assert flipped.length == total, "reversal must preserve the path length"
        assert len(flipped.segments) == len(self.segments), "reversal must preserve the segment count"
        return flipped


@dataclass(frozen=True)
class VariantPath:
    """One local non-reference path and the variant that owns it."""

    sequence: str
    coordinate_map: PositionMap
    anchor_id: str
    axis_start: int
    axis_length: int

    def reversed_axis(self) -> tuple[str, PositionMap, int]:
        """Return this path read back to front, as its decoy counterpart is translated.

        A decoy occupies exactly the genomic coordinates of the target it mirrors, traversed
        antiparallel, so only the residue order differs and the amino-acid composition is
        preserved. Reversing also flips the path's offset on the full axis: a path starting
        ``axis_start`` bases from the left of a length-``axis_length`` axis starts
        ``axis_length - axis_start - len(sequence)`` bases from the right.

        Returns
        -------
        tuple[str, PositionMap, int]
            The reversed sequence, its reversed coordinate map, and its start on the full axis.
        """
        flipped_start = max(0, self.axis_length - self.axis_start - len(self.sequence))
        return self.sequence[::-1], self.coordinate_map.reversed(), flipped_start


@dataclass(frozen=True)
class _Axis:
    """Enumeration inputs shared by every path of one call."""

    reference: str
    ordered: list[SequenceVariant]
    position_at: Callable[[int], RefPos]
    alt_bound: int


class _PathBuilder:
    """Mutable accumulator for one in-progress path.

    Holds the sequence as fragments and the positions as segments, so forking at a REF/ALT branch
    copies a handful of list slots instead of a few hundred.
    """

    __slots__ = ("length", "parts", "pending", "segments")

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.segments: list[_Segment] = []
        self.length = 0
        self.pending: tuple[tuple[str, int, int], ...] = ()

    def copy(self) -> "_PathBuilder":
        """Fork this path at a branch point, sharing nothing mutable."""
        assert self.length >= len(self.segments), "every segment must cover at least one position"
        assert len(self.parts) <= self.length, "every emitted fragment must be non-empty"
        fork = _PathBuilder()
        fork.parts = self.parts.copy()
        fork.segments = self.segments.copy()
        fork.length = self.length
        fork.pending = self.pending
        return fork

    def append_reference(self, axis: _Axis, start: int, end: int) -> None:
        """Emit unaltered reference bases ``[start, end)`` as one lazily resolved segment.

        Only the first base takes deletion spans left pending upstream.  ``overlapping_variant_ids``
        and the deliverables' coordinate segments read that junction marker, so it is built here.
        """
        assert start >= 0, "a reference run cannot start before the axis"
        assert end <= len(axis.reference), "a reference run cannot end past the axis"
        if start >= end:
            return
        self.parts.append(axis.reference[start:end])
        path_start = self.length
        self.length += end - start
        if self.pending:
            junction = axis.position_at(start)
            junction = junction._replace(deletion_spans=junction.deletion_spans + self.pending)
            self.segments.append(_Segment(path_start, 1, 0, 1, (junction,)))
            self.pending = ()
            path_start += 1
            start += 1
        if start < end:
            self.segments.append(_Segment(path_start, end - start, start, 1, None))

    def apply_variant(self, axis: _Axis, variant: SequenceVariant) -> int:
        """Emit ``variant``'s ALT bases and return the reference cursor just past its REF span."""
        ref_end = variant.pos + len(variant.ref)
        assert variant.pos >= 0, "a variant cannot start before the axis"
        assert ref_end <= len(axis.reference), "a variant cannot end past the axis"
        if len(variant.ref) == len(variant.alt):
            self._substitute(axis, variant)
            return ref_end
        if variant.ref:
            self.pending += ((variant.event_id, variant.ref_start, variant.ref_end),)
        if variant.alt:
            inserted = RefPos(
                variant.chrom,
                variant.event_pos,
                variant.event_id,
                is_inserted=True,
                deletion_spans=self.pending,
            )
            self.parts.append(variant.alt)
            self.segments.append(_Segment(self.length, len(variant.alt), 0, 1, (inserted,) * len(variant.alt)))
            self.length += len(variant.alt)
        return ref_end

    def _substitute(self, axis: _Axis, variant: SequenceVariant) -> None:
        """Emit an equal-length REF->ALT substitution as an explicit segment."""
        assert len(variant.ref) == len(variant.alt), "a substitution must preserve length"
        assert variant.pos + len(variant.alt) <= len(axis.reference), "a substitution cannot run past the axis"
        if not variant.alt:
            return
        mapped = [
            _with_variant_id(axis.position_at(variant.pos + offset), variant.event_id)
            for offset in range(len(variant.alt))
        ]
        if self.pending:
            mapped[0] = mapped[0]._replace(deletion_spans=mapped[0].deletion_spans + self.pending)
            self.pending = ()
        self.parts.append(variant.alt)
        self.segments.append(_Segment(self.length, len(mapped), 0, 1, tuple(mapped)))
        self.length += len(mapped)


class _Frame(NamedTuple):
    """One REF/ALT branch the worklist has yet to visit."""

    next_index: int
    cursor: int
    remaining: int
    axis_delta: int
    builder: _PathBuilder


def genome_sequence_variants(chrom: str, variants: list[SmallVariant]) -> list[SequenceVariant]:
    """Convert genomic ``SmallVariant`` records to generic sequence-axis variants."""
    return [
        SequenceVariant(
            pos=variant.pos,
            ref=variant.ref,
            alt=variant.alt,
            event_id=variant.event_id,
            chrom=chrom,
            ref_start=variant.pos,
            ref_end=variant.pos + len(variant.ref),
            event_pos=variant.pos,
        )
        for variant in variants
    ]


def _next_index_after_alt(ordered: list[SequenceVariant], selected_index: int) -> int:
    """Skip insertion alternatives made impossible by one selected ALT branch."""
    assert 0 <= selected_index < len(ordered)
    selected = ordered[selected_index]
    next_index = selected_index + 1
    if selected.ref:
        return next_index
    while next_index < len(ordered) and ordered[next_index].pos == selected.pos and ordered[next_index].ref == "":
        next_index += 1
    return next_index


def _with_variant_id(position: RefPos, variant_id: str) -> RefPos:
    ids = [part for part in (position.variant_id or "").split(";") if part]
    if variant_id not in ids:
        ids.append(variant_id)
    return position._replace(variant_id=";".join(ids))


def _validate_variants(reference: str, ordered: list[SequenceVariant]) -> None:
    """Reject variants outside the axis or disagreeing with it, before any branching."""
    previous_key = (-1, 0, 0, "")
    for variant in ordered:
        key = variant_sort_key(variant)
        assert key >= previous_key, "variants must reach validation already sorted"
        previous_key = key
        end = variant.pos + len(variant.ref)
        if variant.pos < 0 or end > len(reference):
            raise ValueError(
                f"variant {variant.event_id} span {variant.pos}:{end} is outside a sequence of length {len(reference)}"
            )
        observed = reference[variant.pos : end]
        if observed.upper() != variant.ref.upper():
            raise ValueError(
                f"variant {variant.event_id} REF mismatch on sequence axis at {variant.pos}: "
                f"expected {variant.ref!r}, observed {observed!r}"
            )
    assert previous_key[0] <= len(reference), "no validated variant may start past the axis"


def _reachable(
    ordered: list[SequenceVariant], next_index: int, cursor: int, remaining: int, reference_length: int
) -> SequenceVariant | None:
    """Return the variant this branch must split on, or ``None`` when the path ends here."""
    assert next_index >= 0, "a variant index cannot be negative"
    assert cursor >= 0, "a cursor cannot precede the axis"
    if remaining <= 0 or cursor >= reference_length or next_index >= len(ordered):
        return None
    downstream = ordered[next_index]
    return downstream if downstream.pos - cursor < remaining else None


def _finish_path(axis: _Axis, builder: _PathBuilder, anchor_id: str, start: int, axis_delta: int) -> VariantPath:
    """Freeze one completed builder into an emitted path."""
    sequence = "".join(builder.parts)
    axis_length = len(axis.reference) + axis_delta
    assert len(sequence) == builder.length, "emitted bases must match the mapped position count"
    assert axis_length >= 0, "a personalized axis length cannot be negative"
    return VariantPath(
        sequence,
        PositionMap(tuple(builder.segments), axis.position_at, builder.length),
        anchor_id,
        start,
        axis_length,
    )


def _anchor_paths(axis: _Axis, anchor_index: int, flank: int) -> Iterator[VariantPath]:
    """Yield every path owned by one anchor, REF branch before ALT branch at every split.

    A LIFO worklist replaces recursion.  Pushing ALT before REF pops REF first, matching the
    recursive pre-order walk, and bounds the loop: each pass emits a path or splits one frame in
    two, so it runs at most ``2 * PATHS_PER_ANCHOR_MAX`` times however dense the cluster.
    """
    assert flank >= 1, "flank must admit at least one emitted base"
    assert anchor_index >= 0, "an anchor index cannot be negative"
    assert anchor_index < len(axis.ordered), "an anchor index must address a sorted variant"
    ordered = axis.ordered
    anchor = ordered[anchor_index]
    start = max(0, anchor.pos - flank)
    length_bound = 2 * flank + len(anchor.alt) + axis.alt_bound
    root = _PathBuilder()
    root.append_reference(axis, start, anchor.pos)
    cursor = root.apply_variant(axis, anchor)
    stack = [
        _Frame(
            _next_index_after_alt(ordered, anchor_index),
            cursor,
            flank,
            len(anchor.alt) - len(anchor.ref),
            root,
        )
    ]
    emitted = 0
    while stack:
        next_index, cursor, remaining, axis_delta, builder = stack.pop()
        while next_index < len(ordered) and ordered[next_index].pos < cursor:
            next_index += 1
        downstream = _reachable(ordered, next_index, cursor, remaining, len(axis.reference))
        if downstream is None:
            builder.append_reference(axis, cursor, min(len(axis.reference), cursor + remaining))
            assert builder.length <= length_bound, "an emitted path outgrew its flank budget"
            yield _finish_path(axis, builder, anchor.event_id, start, axis_delta)
            emitted += 1
            if emitted == PATHS_PER_ANCHOR_MAX:
                logger.warning(
                    "variant path enumeration hit the {}-path ceiling for anchor {} on {}; "
                    "{} unexplored REF/ALT branches were dropped",
                    PATHS_PER_ANCHOR_MAX,
                    anchor.event_id,
                    anchor.chrom,
                    len(stack),
                )
                return
            continue
        builder.append_reference(axis, cursor, downstream.pos)
        branch_remaining = remaining - (downstream.pos - cursor)
        alt = builder.copy()
        alt_cursor = alt.apply_variant(axis, downstream)
        stack.append(
            _Frame(
                _next_index_after_alt(ordered, next_index),
                alt_cursor,
                branch_remaining - len(downstream.alt),
                axis_delta + len(downstream.alt) - len(downstream.ref),
                alt,
            )
        )
        stack.append(_Frame(next_index + 1, downstream.pos, branch_remaining, axis_delta, builder))


def enumerate_variant_paths(  # noqa: PLR0913 (public search-axis signature; C901/PLR0915 no longer apply)
    reference: str,
    variants: list[SequenceVariant],
    flank: int,
    position_at: Callable[[int], RefPos],
    *,
    owned_start: int = 0,
    owned_end: int | None = None,
) -> Iterator[VariantPath]:
    """Yield every locally distinct non-reference path needed for peptide search.

    Each path forces one anchor variant to ALT and picks REF or ALT for every downstream variant
    within ``flank`` bases.  Earlier variants stay REF, so a peptide with several ALT events is
    emitted once, under its first.  Overlapping variants become alternative branches, never
    stacked on a span another ALT used.  No anchor emits more than ``PATHS_PER_ANCHOR_MAX`` paths.

    Parameters
    ----------
    reference : str
        Sequence on the axis being searched (chromosome or spliced transcript).
    variants : list[SequenceVariant]
        Variants projected onto that sequence axis.
    flank : int
        Reference/path bases retained on each side of the owning ALT event.
    position_at : Callable[[int], RefPos]
        Map one unchanged sequence-axis position to the reference genome.  Called lazily, once per
        position a caller resolves, not once per path base.
    owned_start, owned_end : int, optional
        Half-open sequence-axis range whose variants may own paths.  Branches may run past it, so
        results do not depend on worker window boundaries.

    Yields
    ------
    VariantPath
        A short target path with exact per-base reference and variant provenance.
    """
    axis_end = len(reference) if owned_end is None else owned_end
    assert flank >= 1, "flank must admit at least one emitted base"
    assert owned_start >= 0, "an owned range cannot start before the axis"
    assert owned_start <= axis_end, "an owned range cannot end before it starts"
    ordered = sorted(variants, key=variant_sort_key)
    _validate_variants(reference, ordered)
    axis = _Axis(reference, ordered, position_at, max((len(v.alt) for v in ordered), default=0))
    for anchor_index, anchor in enumerate(ordered):
        owns_terminal_insertion = anchor.pos == len(reference) == axis_end and not anchor.ref
        if owned_start <= anchor.pos < axis_end or owns_terminal_insertion:
            yield from _anchor_paths(axis, anchor_index, flank)
