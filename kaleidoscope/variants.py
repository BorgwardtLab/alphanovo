"""Read PASS small variants (SNV/indel) from a Mutect2 VCF into anchor-trimmed records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from loguru import logger


@dataclass(frozen=True)
class SmallVariant:
    pos: int
    ref: str
    alt: str
    vid: str


def _trim(pos1: int, ref: str, alt: str) -> tuple[int, str, str]:
    """Return (0-based pos, ref, alt) with the shared leading anchor base removed."""
    if len(ref) >= 1 and len(alt) >= 1 and ref[0] == alt[0] and (len(ref) > 1 or len(alt) > 1):
        # indel: drop shared anchor base; the deleted/inserted span starts one base after POS
        return (pos1 - 1) + 1, ref[1:], alt[1:]
    return pos1 - 1, ref, alt


def read_small_variants(path: str) -> dict[str, list[SmallVariant]]:
    """Read PASS SNV/indel records from a Mutect2 VCF, keyed by chrom and sorted by pos.

    Parameters
    ----------
    path : str
        Path to an uncompressed Mutect2 ``.vcf`` file.

    Returns
    -------
    dict[str, list[SmallVariant]]
        Anchor-trimmed PASS variants keyed by chromosome, sorted by 0-based ``pos``.
    """
    vcf_path = Path(path)
    if vcf_path.suffix.lower() != ".vcf":
        raise ValueError(f"variant input must be an uncompressed .vcf file: {path}")
    with vcf_path.open("rb") as fh:
        if fh.read(2) == b"\x1f\x8b":
            raise ValueError(f"variant input must be uncompressed: {path}")
    out: dict[str, list[SmallVariant]] = {}
    with vcf_path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            chrom, pos1, vid, ref, alt_field, _qual, filt = f[0], int(f[1]), f[2], f[3], f[4], f[5], f[6]
            if filt != "PASS":
                continue
            alts = alt_field.split(",")
            if len(alts) > 1:
                logger.warning("multiallelic {} at {}:{}; keeping first ALT {}", vid, chrom, pos1, alts[0])
            alt = alts[0]
            pos0, r, a = _trim(pos1, ref, alt)
            out.setdefault(chrom, []).append(SmallVariant(pos0, r, a, vid))
    for variants in out.values():
        variants.sort(key=lambda v: v.pos)
    return out
