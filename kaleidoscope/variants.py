"""Read PASS small variants (SNV/indel) from a Mutect2 VCF into anchor-trimmed records."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

GERMLINE_CANDIDATE_CONTRACT = {
    "source_limitation": "unfiltered tumor-only Mutect2 without matched normal or population resource",
    "minimum_depth": 10,
    "minimum_alt_depth": 5,
    "minimum_tlod": 10,
    "minimum_alt_reads_per_strand": 1,
    "minimum_alt_median_base_quality": 30,
    "minimum_alt_median_mapping_quality": 30,
    "minimum_median_read_position": 10,
    "heterozygous_balance": "0.3 <= AF <= 0.7 and reference AD >= 5",
    "homozygous_alt_balance": "AF >= 0.9, alternate AD >= 10, and reference AD <= 1",
    "tandem_repeats": "excluded",
    "interpretation": "high-confidence germline-like candidate; not confirmed germline",
}

VARIANT_PREPARATION_COUNT_FIELDS = frozenset(
    {
        "somatic_input_records",
        "somatic_retained_alleles",
        "germline_candidate_input_records",
        "germline_candidate_retained_alleles",
        "combined_unique_alleles",
        "combined_somatic_alleles",
        "combined_germline_candidate_alleles",
        "combined_both_sources",
    }
)


@dataclass(frozen=True)
class SmallVariant:
    """One normalized small-variant allele with stable and display identities."""

    pos: int
    ref: str
    alt: str
    event_id: str
    display_id: str | None = None

    def __post_init__(self) -> None:
        if self.display_id is None:
            object.__setattr__(self, "display_id", self.event_id)


class _SortableVariant(Protocol):
    pos: int
    ref: str
    event_id: str


def variant_sort_key(variant: _SortableVariant) -> tuple[int, int, int, str]:
    """Return the canonical structural ordering for a normalized variant.

    Parameters
    ----------
    variant : _SortableVariant
        Variant-like record with position, REF allele, and stable event identity.

    Returns
    -------
    tuple[int, int, int, str]
        Position, insertion priority, descending REF length, and stable identity.
    """
    return (variant.pos, 0 if variant.ref == "" else 1, -len(variant.ref), variant.event_id)


def normalize_allele(pos: int, ref: str, alt: str) -> tuple[int, str, str]:
    """Trim shared bases to give a minimal zero-based allele.

    Parameters
    ----------
    pos : int
        Zero-based position of the VCF REF allele.
    ref, alt : str
        Literal reference and alternate alleles.

    Returns
    -------
    tuple[int, str, str]
        Minimal position, REF and ALT. An insertion ends with an empty REF, a
        deletion with an empty ALT.
    """
    while ref and alt and ref[-1] == alt[-1]:
        ref = ref[:-1]
        alt = alt[:-1]
    while ref and alt and ref[0] == alt[0]:
        pos += 1
        ref = ref[1:]
        alt = alt[1:]
    return pos, ref, alt


def _is_literal_allele(allele: str) -> bool:
    return bool(allele) and set(allele) <= {"A", "C", "G", "T"}


def _event_id(chrom: str, pos: int, ref: str, alt: str) -> str:
    payload = json.dumps([chrom, pos, ref, alt], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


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
    if vcf_path.resolve(strict=True).suffix.lower() != ".vcf":
        raise ValueError(f"variant input must be an uncompressed .vcf file: {path}")
    with vcf_path.open("rb") as fh:
        if fh.read(2) == b"\x1f\x8b":
            raise ValueError(f"variant input must be uncompressed: {path}")
    out: dict[str, list[SmallVariant]] = {}
    seen_events: set[str] = set()
    with vcf_path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            chrom, pos1, vid, ref, alt_field, _qual, filt = f[0], int(f[1]), f[2], f[3], f[4], f[5], f[6]
            if filt != "PASS":
                continue
            alts = alt_field.upper().split(",")
            if len(alts) != 1:
                raise ValueError(f"multiallelic record {vid} at {chrom}:{pos1} is not supported")
            ref = ref.upper()
            alt = alts[0]
            if not _is_literal_allele(ref) or not _is_literal_allele(alt):
                raise ValueError(f"non-literal allele in record {vid} at {chrom}:{pos1}: {ref}>{alt}")
            pos0, r, a = normalize_allele(pos1 - 1, ref, alt)
            event_id = _event_id(chrom, pos0, r, a)
            if event_id in seen_events:
                raise ValueError(f"duplicate normalized variant allele at {chrom}:{pos1}: {ref}>{alt}")
            seen_events.add(event_id)
            display_id = vid if vid not in {"", "."} else f"{chrom}:{pos0 + 1}:{r or '-'}>{a or '-'}"
            out.setdefault(chrom, []).append(SmallVariant(pos0, r, a, event_id, display_id))
    for variants in out.values():
        variants.sort(key=variant_sort_key)
    return out
