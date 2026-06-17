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


def build_personalized_chromosome(chrom: str, ref_seq: str, variants: list[SmallVariant]) -> tuple[str, CoordinateMap]:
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
    pending_del_vid: str | None = None

    def emit_match(length: int, ref_start: int) -> None:
        nonlocal p, pending_del_vid
        if length <= 0:
            return
        if pending_del_vid is not None:
            blocks.append(Block(p, 1, chrom, ref_start, "match", pending_del_vid))
            seq_parts.append(ref_seq[ref_start])
            p += 1
            pending_del_vid = None
            length -= 1
            ref_start += 1
        if length > 0:
            blocks.append(Block(p, length, chrom, ref_start, "match", None))
            seq_parts.append(ref_seq[ref_start : ref_start + length])
            p += length

    for v in sorted(variants, key=lambda x: (x.pos, -len(x.ref), x.vid)):
        if v.pos < r:
            continue  # REF span overlaps an already-applied variant
        emit_match(v.pos - r, r)
        r = v.pos
        if v.ref == "" and v.alt:  # insertion after the r-1 anchor
            blocks.append(Block(p, len(v.alt), chrom, -1, "ins", v.vid))
            seq_parts.append(v.alt)
            p += len(v.alt)
        elif v.alt == "" and v.ref:  # deletion; mark the downstream junction base
            pending_del_vid = v.vid
            r += len(v.ref)
        elif len(v.ref) == len(v.alt):  # SNV or equal-length MNV
            blocks.append(Block(p, len(v.alt), chrom, v.pos, "match", v.vid))
            seq_parts.append(v.alt)
            p += len(v.alt)
            r += len(v.ref)
        else:  # delins: decompose into del(ref) + ins(alt)
            blocks.append(Block(p, len(v.alt), chrom, -1, "ins", v.vid))
            seq_parts.append(v.alt)
            p += len(v.alt)
            r += len(v.ref)
    emit_match(len(ref_seq) - r, r)
    return "".join(seq_parts), CoordinateMap(chrom, blocks)
