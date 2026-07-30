"""Local reference/ALT path enumeration around sequence variants.

Peptide-PRISM branches independently at every variant.  Materializing every whole-genome
branch would be exponential, so Kaleidoscope enumerates only the part of each path that can
contribute to one queried peptide.  Every non-reference path is owned by its first altered
variant; downstream variants branch independently until the maximum peptide flank has been
emitted.  Identical full-genome peptide realizations are therefore preserved without building
whole-chromosome pseudohaplotypes.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

from kaleidoscope.coordinate_map import RefPos, SupportsRefLookup
from kaleidoscope.variants import SmallVariant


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


@dataclass(frozen=True)
class PositionMap(SupportsRefLookup):
    """Direct position map for a short locally enumerated sequence path."""

    positions: tuple[RefPos, ...]

    def personalized_to_ref(self, p: int) -> RefPos:
        if p < 0 or p >= len(self.positions):
            raise IndexError(f"path position {p} out of range [0,{len(self.positions)})")
        return self.positions[p]


@dataclass(frozen=True)
class VariantPath:
    """One local non-reference path and the variant that owns it."""

    sequence: str
    coordinate_map: PositionMap
    anchor_id: str
    axis_start: int
    axis_length: int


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
    return replace(position, variant_id=";".join(ids))


def enumerate_variant_paths(  # noqa: C901, PLR0913, PLR0915  (bounded sequence-DAG traversal)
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
    of a reference span already consumed by another ALT.

    Parameters
    ----------
    reference : str
        Sequence on the axis being searched (chromosome or spliced transcript).
    variants : list[SequenceVariant]
        Variants projected onto that sequence axis.
    flank : int
        Reference/path bases retained on each side of the owning ALT event.
    position_at : Callable[[int], RefPos]
        Resolve one unchanged sequence-axis position to the reference genome.
    owned_start, owned_end : int, optional
        Half-open sequence-axis range whose variants may own emitted paths.  Downstream branches
        can extend beyond this range, which keeps results invariant to worker window boundaries.

    Yields
    ------
    VariantPath
        A short target path with exact per-base reference and variant provenance.
    """
    if flank < 1:
        return
    ordered = sorted(variants, key=_variant_sort_key)
    axis_end = len(reference) if owned_end is None else owned_end
    for variant in ordered:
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

    def append_reference(
        chars: list[str],
        positions: list[RefPos],
        start: int,
        end: int,
        pending: tuple[tuple[str, int, int], ...],
    ) -> tuple[tuple[str, int, int], ...]:
        if start >= end:
            return pending
        chars.extend(reference[start:end])
        first = position_at(start)
        if pending:
            first = replace(first, deletion_spans=first.deletion_spans + pending)
            pending = ()
        positions.append(first)
        positions.extend(position_at(index) for index in range(start + 1, end))
        return pending

    def apply_variant(
        current: SequenceVariant,
        chars: list[str],
        positions: list[RefPos],
        pending: tuple[tuple[str, int, int], ...],
    ) -> tuple[int, tuple[tuple[str, int, int], ...]]:
        ref_end = current.pos + len(current.ref)
        if len(current.ref) == len(current.alt):
            chars.extend(current.alt)
            mapped = [
                _with_variant_id(position_at(current.pos + offset), current.event_id)
                for offset in range(len(current.alt))
            ]
            if mapped and pending:
                mapped[0] = replace(mapped[0], deletion_spans=mapped[0].deletion_spans + pending)
                pending = ()
            positions.extend(mapped)
        else:
            deletion_span: tuple[tuple[str, int, int], ...] = ()
            if current.ref:
                deletion_span = ((current.event_id, current.ref_start, current.ref_end),)
                pending += deletion_span
            if current.alt:
                chars.extend(current.alt)
                inserted = RefPos(
                    current.chrom,
                    current.event_pos,
                    current.event_id,
                    is_inserted=True,
                    deletion_spans=pending,
                )
                positions.extend(inserted for _ in current.alt)
        return ref_end, pending

    def traverse(  # noqa: PLR0913
        anchor_index: int,
        next_index: int,
        cursor: int,
        remaining: int,
        axis_delta: int,
        chars: list[str],
        positions: list[RefPos],
        pending: tuple[tuple[str, int, int], ...],
    ) -> Iterator[VariantPath]:
        while next_index < len(ordered) and ordered[next_index].pos < cursor:
            next_index += 1
        if remaining <= 0 or cursor >= len(reference):
            yield VariantPath(
                "".join(chars),
                PositionMap(tuple(positions)),
                ordered[anchor_index].event_id,
                start,
                len(reference) + axis_delta,
            )
            return
        if next_index >= len(ordered):
            finish = min(len(reference), cursor + remaining)
            append_reference(chars, positions, cursor, finish, pending)
            yield VariantPath(
                "".join(chars),
                PositionMap(tuple(positions)),
                ordered[anchor_index].event_id,
                start,
                len(reference) + axis_delta,
            )
            return

        downstream = ordered[next_index]
        gap = downstream.pos - cursor
        if gap >= remaining:
            finish = cursor + remaining
            append_reference(chars, positions, cursor, finish, pending)
            yield VariantPath(
                "".join(chars),
                PositionMap(tuple(positions)),
                ordered[anchor_index].event_id,
                start,
                len(reference) + axis_delta,
            )
            return

        base_chars = chars.copy()
        base_positions = positions.copy()
        branch_pending = append_reference(base_chars, base_positions, cursor, downstream.pos, pending)
        branch_remaining = remaining - gap

        yield from traverse(
            anchor_index,
            next_index + 1,
            downstream.pos,
            branch_remaining,
            axis_delta,
            base_chars.copy(),
            base_positions.copy(),
            branch_pending,
        )

        alt_chars = base_chars.copy()
        alt_positions = base_positions.copy()
        alt_cursor, alt_pending = apply_variant(downstream, alt_chars, alt_positions, branch_pending)
        yield from traverse(
            anchor_index,
            next_index + 1,
            alt_cursor,
            branch_remaining - len(downstream.alt),
            axis_delta + len(downstream.alt) - len(downstream.ref),
            alt_chars,
            alt_positions,
            alt_pending,
        )

    for anchor_index, anchor in enumerate(ordered):
        owns_terminal_insertion = anchor.pos == len(reference) == axis_end and not anchor.ref
        if not (owned_start <= anchor.pos < axis_end or owns_terminal_insertion):
            continue
        start = max(0, anchor.pos - flank)
        chars: list[str] = []
        positions: list[RefPos] = []
        pending = append_reference(chars, positions, start, anchor.pos, ())
        cursor, pending = apply_variant(anchor, chars, positions, pending)
        yield from traverse(
            anchor_index,
            anchor_index + 1,
            cursor,
            flank,
            len(anchor.alt) - len(anchor.ref),
            chars,
            positions,
            pending,
        )
