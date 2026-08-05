"""Local reference/ALT path enumeration around sequence variants.

Peptide-PRISM branches independently at every variant.  Materializing every whole-genome
branch would be exponential, so Kaleidoscope enumerates only the part of each path that can
contribute to one queried peptide.  Every non-reference path is owned by its first altered
variant; downstream variants branch independently until the maximum peptide flank has been
emitted.  Identical full-genome peptide realizations are therefore preserved without building
whole-chromosome pseudohaplotypes.
"""

import bisect
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import NamedTuple

from loguru import logger

from kaleidoscope.coordinate_map import RefPos, SupportsRefLookup
from kaleidoscope.variants import SmallVariant

PATHS_PER_ANCHOR_MAX = 4096
"""Fixed ceiling on the paths one anchor variant may emit.

An anchor with ``k`` downstream variants reachable inside its flank window branches REF/ALT at
every one of them and therefore emits ``2**k`` paths.  4096 is ``2**12``: twelve mutually
reachable variants inside a 120 bp flank is one variant per 10 bp, a density no germline callset
produces, so the ceiling only bites on pathological clusters.  Those clusters are the search's
long tail — a single one can outweigh a whole chromosome — so the ceiling is enforced loudly
rather than silently, and ``kaleidoscope.parallel`` saturates its cost estimate at the same
constant to keep scheduling monotone in the work actually performed.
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

    ``positions`` is ``None`` for an unaltered reference run, whose ``RefPos`` values are rebuilt
    on demand as ``position_at(ref_start + offset * step)``; ``step`` is ``-1`` on a reversed map.
    Otherwise ``positions`` holds already-built values for substituted bases, inserted bases, and
    the single base that carries a pending deletion span — all rare enough to materialize eagerly.
    """

    path_start: int
    length: int
    ref_start: int
    step: int
    positions: tuple[RefPos, ...] | None


@dataclass(frozen=True)
class PositionMap(SupportsRefLookup):
    """Lazy position map for a short locally enumerated sequence path.

    Mirrors ``CoordinateMap.personalized_to_ref``: bisect a list of segment starts, then build the
    one ``RefPos`` actually asked for.  A path spans ~250 bases in a handful of segments and search
    resolves coordinates only for matched peptides, so materializing a ``RefPos`` per base — 84% of
    enumeration runtime before this representation — was almost entirely discarded work.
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
        """Return the map for this path read back to front, as the reversed decoy track needs."""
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


@dataclass(frozen=True)
class _Axis:
    """The immutable enumeration inputs shared by every path of one call."""

    reference: str
    ordered: list[SequenceVariant]
    position_at: Callable[[int], RefPos]
    alt_bound: int


class _PathBuilder:
    """Mutable accumulator for one in-progress path.

    Keeps the sequence as whole fragments rather than characters and the positions as compact
    segments rather than one ``RefPos`` per base, so forking at a REF/ALT branch point copies a
    handful of list slots instead of a few hundred.
    """

    __slots__ = ("length", "parts", "pending", "segments")

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.segments: list[_Segment] = []
        self.length = 0
        self.pending: tuple[tuple[str, int, int], ...] = ()

    def copy(self) -> "_PathBuilder":
        """Fork this path at a branch point, sharing nothing mutable with the original."""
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

        Only the first emitted base takes the deletion spans still pending from an upstream
        deletion; ``overlapping_variant_ids`` and the deliverables' coordinate segments both read
        that junction marker, so the asymmetry is load bearing and the base is materialized here.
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
    """One REF/ALT branch still owed a visit by the traversal worklist."""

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


def _variant_sort_key(variant: SequenceVariant) -> tuple[int, int, int, str]:
    return (variant.pos, 0 if variant.ref == "" else 1, -len(variant.ref), variant.event_id)


def _with_variant_id(position: RefPos, variant_id: str) -> RefPos:
    ids = [part for part in (position.variant_id or "").split(";") if part]
    if variant_id not in ids:
        ids.append(variant_id)
    return position._replace(variant_id=";".join(ids))


def _validate_variants(reference: str, ordered: list[SequenceVariant]) -> None:
    """Reject variants that fall outside the axis or disagree with it, before any branching."""
    previous_key = (-1, 0, 0, "")
    for variant in ordered:
        key = _variant_sort_key(variant)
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

    An explicit LIFO worklist replaces recursion.  Pushing the ALT frame before the REF frame pops
    REF first, which reproduces the recursive pre-order walk exactly while bounding both the stack
    and the loop: every iteration either emits a path or splits one frame into two, so the loop
    runs at most ``2 * PATHS_PER_ANCHOR_MAX`` times regardless of how dense the variant cluster is.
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
    stack = [_Frame(anchor_index + 1, cursor, flank, len(anchor.alt) - len(anchor.ref), root)]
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
                next_index + 1,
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

    Each path forces one anchor variant to ALT and independently chooses REF or ALT for every
    downstream variant reachable within ``flank`` emitted bases.  Earlier variants stay on REF;
    a peptide containing more than one ALT event is consequently emitted once, under its first
    altered event.  Overlapping variants form alternative branches but are never applied on top
    of a reference span already consumed by another ALT.  No anchor emits more than
    ``PATHS_PER_ANCHOR_MAX`` paths.

    Parameters
    ----------
    reference : str
        Sequence on the axis being searched (chromosome or spliced transcript).
    variants : list[SequenceVariant]
        Variants projected onto that sequence axis.
    flank : int
        Reference/path bases retained on each side of the owning ALT event.
    position_at : Callable[[int], RefPos]
        Resolve one unchanged sequence-axis position to the reference genome.  Called lazily, once
        per position a caller actually resolves, not once per path base.
    owned_start, owned_end : int, optional
        Half-open sequence-axis range whose variants may own emitted paths.  Downstream branches
        can extend beyond this range, which keeps results invariant to worker window boundaries.

    Yields
    ------
    VariantPath
        A short target path with exact per-base reference and variant provenance.
    """
    axis_end = len(reference) if owned_end is None else owned_end
    assert flank >= 1, "flank must admit at least one emitted base"
    assert owned_start >= 0, "an owned range cannot start before the axis"
    assert owned_start <= axis_end, "an owned range cannot end before it starts"
    ordered = sorted(variants, key=_variant_sort_key)
    _validate_variants(reference, ordered)
    axis = _Axis(reference, ordered, position_at, max((len(v.alt) for v in ordered), default=0))
    for anchor_index, anchor in enumerate(ordered):
        owns_terminal_insertion = anchor.pos == len(reference) == axis_end and not anchor.ref
        if owned_start <= anchor.pos < axis_end or owns_terminal_insertion:
            yield from _anchor_paths(axis, anchor_index, flank)
