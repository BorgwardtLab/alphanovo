"""Map positions on a per-donor personalized chromosome back to the reference."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Protocol

from alphanovo.proteogenomics.variants import SmallVariant


@dataclass(frozen=True)
class RefPos:
    chrom: str
    pos: int
    variant_id: str | None
    is_inserted: bool


class SupportsRefLookup(Protocol):
    """Anything that maps an axis position back to a reference position.

    Both ``CoordinateMap`` (genome axis) and the transcriptome's ``_TranscriptMap``
    (transcript axis) satisfy this, so ``OrfLocus.coord_map`` can be typed against it
    instead of the concrete ``CoordinateMap`` — keeps ``ty`` honest without duck-typing.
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


@dataclass(frozen=True)
class CoordinateMap:
    chrom: str
    blocks: list[Block]

    def __post_init__(self) -> None:
        object.__setattr__(self, "_starts", [b.p_start for b in self.blocks])
        match_blocks = sorted((b for b in self.blocks if b.kind == "match"), key=lambda b: b.ref_start)
        object.__setattr__(self, "_match_blocks", match_blocks)
        object.__setattr__(self, "_match_ref_starts", [b.ref_start for b in match_blocks])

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
            return RefPos(b.ref_chrom, -1, b.variant_id, is_inserted=True)
        offset = p - b.p_start
        return RefPos(b.ref_chrom, b.ref_start + offset, b.variant_id, is_inserted=False)

    def ref_to_personalized(self, ref_pos: int) -> int | None:
        """Map a reference position to its personalized index, or None if that base was deleted.

        Inverse of the match portion of ``personalized_to_ref``: inserted bases have no reference
        position and reference bases inside a deletion have no personalized index (returns None).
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


def build_personalized_chromosome(  # noqa: C901  (one cohesive left-to-right variant applier)
    chrom: str, ref_seq: str, variants: list[SmallVariant]
) -> tuple[str, CoordinateMap]:
    """Apply PASS SNV/indel variants left-to-right and return (sequence, map).

    A deletion attaches its ``variant_id`` to the first reference base downstream
    of the cut, so a peptide whose codons span the frameshift junction resolves to
    that variant id (otherwise indel-derived peptides look reference-recoverable).
    An unequal-length substitution (MNV/delins) is modelled as deletion + insertion
    so no inserted base falsely claims a reference coordinate. Variants whose REF
    span overlaps an already-applied variant are skipped deterministically.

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
    seq_parts: list[str] = []
    blocks: list[Block] = []
    p = 0  # personalized cursor
    r = 0  # reference cursor (0-based)
    pending_del_vids: list[str] = []  # deletion ids awaiting attribution to the next surviving base

    def take_pending(own: str | None) -> str | None:
        """Combine any deferred deletion ids with this block's own id, then clear the deferral."""
        nonlocal pending_del_vids
        if not pending_del_vids:
            return own
        ids = [*pending_del_vids, *([own] if own else [])]
        pending_del_vids = []
        return ";".join(ids)

    def emit_match(length: int, ref_start: int) -> None:
        nonlocal p
        if length <= 0:
            return
        first_id = take_pending(None)
        if first_id is not None:
            blocks.append(Block(p, 1, chrom, ref_start, "match", first_id))
            seq_parts.append(ref_seq[ref_start])
            p += 1
            length -= 1
            ref_start += 1
        if length > 0:
            blocks.append(Block(p, length, chrom, ref_start, "match", None))
            seq_parts.append(ref_seq[ref_start : ref_start + length])
            p += length

    # Insertions (REF="") sort before substitutions/deletions at the same pos: a zero-width
    # insertion span does not overlap an adjacent SNV's span, so it must be applied (not skipped
    # by the `v.pos < r` overlap rule). Among non-insertions, longer REF (deletions) first keeps
    # genuine REF-span overlaps deterministic.
    for v in sorted(variants, key=lambda x: (x.pos, 0 if x.ref == "" else 1, -len(x.ref), x.vid)):
        if v.pos < r:
            continue  # REF span overlaps an already-applied variant
        emit_match(v.pos - r, r)
        r = v.pos
        if v.ref == "" and v.alt:  # insertion after the r-1 anchor
            blocks.append(Block(p, len(v.alt), chrom, -1, "ins", take_pending(v.vid)))
            seq_parts.append(v.alt)
            p += len(v.alt)
        elif v.alt == "" and v.ref:  # deletion; defer its id to the first surviving downstream base
            pending_del_vids.append(v.vid)
            r += len(v.ref)
        elif len(v.ref) == len(v.alt):  # SNV or equal-length MNV
            blocks.append(Block(p, len(v.alt), chrom, v.pos, "match", take_pending(v.vid)))
            seq_parts.append(v.alt)
            p += len(v.alt)
            r += len(v.ref)
        else:  # delins: decompose into del(ref) + ins(alt)
            blocks.append(Block(p, len(v.alt), chrom, -1, "ins", take_pending(v.vid)))
            seq_parts.append(v.alt)
            p += len(v.alt)
            r += len(v.ref)
    emit_match(len(ref_seq) - r, r)
    return "".join(seq_parts), CoordinateMap(chrom, blocks)
