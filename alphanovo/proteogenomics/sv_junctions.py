"""Build breakpoint-spanning ORFs from Manta structural variants."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from loguru import logger

from alphanovo.proteogenomics.coordinate_map import Block, CoordinateMap
from alphanovo.proteogenomics.orf import Orf, revcomp, six_frame_orfs

# Full VCF 4.x BND ALT: optional bases, bracket, mate chrom:pos, bracket, optional bases.
_BND = re.compile(r"^([ACGTNacgtn]*)([\[\]])([^\[\]:]+):(\d+)([\[\]])([ACGTNacgtn]*)$")


@dataclass(frozen=True)
class StructuralVariant:
    chrom: str
    pos: int
    sv_id: str
    svtype: str
    end: int | None
    alt: str
    mate_chrom: str | None
    mate_pos: int | None
    mate_bracket: str | None = None  # "[" or "]" (BND)
    mate_prefix: bool | None = None  # True if this record's base precedes the bracket (t[p[ / t]p])
    ins_seq: str | None = None  # SVINSSEQ for INS


def _info(info: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for kv in info.split(";"):
        if "=" in kv:
            k, v = kv.split("=", 1)
            out[k] = v
    return out


def read_manta_svs(path: str) -> list[StructuralVariant]:
    """Read PASS structural variants from a Manta VCF, parsing BND orientation and SVINSSEQ."""
    out: list[StructuralVariant] = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if f[6] != "PASS":
                continue
            info = _info(f[7])
            svtype = info.get("SVTYPE", "")
            end = int(info["END"]) - 1 if "END" in info else None
            mate_chrom = mate_pos = mate_bracket = mate_prefix = None
            if svtype == "BND":
                m = _BND.match(f[4])
                if m:
                    pre, b1, mate_chrom, mpos, _b2, suf = m.groups()
                    mate_pos = int(mpos) - 1
                    mate_bracket = b1
                    mate_prefix = bool(pre) and not suf
            out.append(
                StructuralVariant(
                    f[0],
                    int(f[1]) - 1,
                    f[2],
                    svtype,
                    end,
                    f[4],
                    mate_chrom,
                    mate_pos,
                    mate_bracket,
                    mate_prefix,
                    info.get("SVINSSEQ"),
                )
            )
    return out


_Part = tuple[str, list[tuple[str, int]]]  # (sub-sequence, per-base [(chrom, ref_pos)]; ref_pos -1 = inserted)


def _window(seq: str, chrom: str, start: int, length: int, *, rc: bool = False) -> _Part:
    """A clamped reference window and its per-base coordinates; rc reverse-complements."""
    s = max(0, start)
    sub = seq[s : s + length]
    pos = [(chrom, p) for p in range(s, s + len(sub))]
    if rc:
        sub = revcomp(sub)
        pos.reverse()
    return sub, pos


def _map_from_positions(positions: list[tuple[str, int]]) -> CoordinateMap:
    """One block per junction base so resolve handles multi-chrom and reversed windows exactly."""
    blocks = [Block(i, 1, c, p, "ins" if p < 0 else "match", None) for i, (c, p) in enumerate(positions)]
    return CoordinateMap(positions[0][0] if positions else "", blocks)


def _junction_parts(sv: StructuralVariant, ref: dict[str, str], window: int) -> tuple[_Part, _Part] | None:
    """Return (left, right) parts whose concatenation is the novel breakpoint sequence, or None to skip."""
    seq = ref.get(sv.chrom, "")
    if sv.svtype == "DEL" and sv.end is not None:
        return _window(seq, sv.chrom, sv.pos - window + 1, window), _window(seq, sv.chrom, sv.end + 1, window)
    if sv.svtype == "DUP" and sv.end is not None:
        # Tandem head-to-tail: end of the duplicated span joined to its start. Symbolic-SV anchor
        # convention (same as the DEL branch): POS is the base before the event, so the duplicated
        # span is [pos+1, end] and the second copy starts at pos+1 (not pos).
        return _window(seq, sv.chrom, sv.end - window + 1, window), _window(seq, sv.chrom, sv.pos + 1, window)
    if sv.svtype == "INS":
        if not sv.ins_seq:
            logger.warning("INS {} has no SVINSSEQ; skipping (no inserted sequence to search)", sv.sv_id)
            return None
        left = _window(seq, sv.chrom, sv.pos - window + 1, window)
        ins = (sv.ins_seq.upper(), [(sv.chrom, -1)] * len(sv.ins_seq))
        right = _window(seq, sv.chrom, sv.pos + 1, window)
        return (left[0] + ins[0], left[1] + ins[1]), right
    if sv.svtype == "BND" and sv.mate_chrom is not None and sv.mate_pos is not None:
        mseq = ref.get(sv.mate_chrom, "")
        if sv.mate_prefix:  # t[p[ / t]p]: local base is the left flank
            left = _window(seq, sv.chrom, sv.pos - window + 1, window)
            right = (
                _window(mseq, sv.mate_chrom, sv.mate_pos, window)
                if sv.mate_bracket == "["
                else _window(mseq, sv.mate_chrom, sv.mate_pos - window + 1, window, rc=True)
            )
        else:  # ]p]t / [p[t: local base is the right flank
            right = _window(seq, sv.chrom, sv.pos, window)
            left = (
                _window(mseq, sv.mate_chrom, sv.mate_pos - window + 1, window)
                if sv.mate_bracket == "]"
                else _window(mseq, sv.mate_chrom, sv.mate_pos, window, rc=True)
            )
        return left, right
    return None


def build_junction_orfs(svs: list[StructuralVariant], ref: dict[str, str], window: int, min_len: int) -> list[Orf]:
    """Build six-frame ORFs over each SV's novel junction contig (track ``"junction"``)."""
    orfs: list[Orf] = []
    for sv in svs:
        parts = _junction_parts(sv, ref, window)
        if parts is None:
            continue
        (left_seq, left_pos), (right_seq, right_pos) = parts
        junction = left_seq + right_seq
        positions = left_pos + right_pos
        cmap = _map_from_positions(positions)
        extra = {
            "sv_id": sv.sv_id,
            "svtype": sv.svtype,
            "left": left_pos[0] if left_pos else None,
            "right": right_pos[-1] if right_pos else None,
        }
        orfs.extend(
            Orf(orf.seq, orf.aa_offset, replace(orf.locus, track="junction", extra=extra))
            for orf in six_frame_orfs(sv.chrom, junction, cmap, min_len)
        )
    return orfs
