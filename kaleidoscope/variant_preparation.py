"""Prepare reference-validated small variants inside one Kaleidoscope run."""

import hashlib
import math
import os
from collections import Counter
from pathlib import Path

from kaleidoscope.variants import (
    GERMLINE_CANDIDATE_CONTRACT,
    VARIANT_PREPARATION_COUNT_FIELDS,
    normalize_allele,
)

_SOMATIC = 1
_GERMLINE = 2
_SOURCE_LABEL = {_SOMATIC: "somatic", _GERMLINE: "germline_candidate", 3: "both"}
_LITERAL_BASES = frozenset("ACGT")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reference_chromosome(value: str, reference: dict[str, str]) -> str | None:
    chrom = value.strip()
    if chrom in reference:
        return chrom
    bare = chrom.removeprefix("chr")
    aliases = {bare, f"chr{bare}"}
    if bare == "M":
        aliases.update({"MT", "chrM"})
    elif bare == "MT":
        aliases.update({"M", "chrM"})
    matches = aliases & reference.keys()
    if len(matches) > 1:
        raise ValueError(f"VCF contig {chrom!r} has ambiguous reference aliases: {sorted(matches)}")
    return next(iter(matches), None)


def _validate_source(  # noqa: C901
    path: Path,
    sample: str,
    *,
    source_name: str,
    require_header_sample: bool,
) -> dict[str, object]:
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            raise ValueError(f"variant source is empty: {source_name}")
        handle.seek(-1, os.SEEK_END)
        if handle.read(1) != b"\n":
            raise ValueError(f"variant source is truncated or lacks a terminal newline: {source_name}")
    if not source_name.startswith(f"{sample}."):
        raise ValueError(f"variant source filename must identify sample {sample!r}: {source_name}")
    tumor_samples: list[str] = []
    column_samples: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("##tumor_sample="):
                tumor_samples.append(line.rstrip("\n").partition("=")[2])
            elif line.startswith("#CHROM"):
                column_samples = line.rstrip("\n").split("\t")[9:]
            elif not line.startswith("#"):
                break
    if require_header_sample and (tumor_samples != [sample] or column_samples != [sample]):
        raise ValueError(f"tumor-only VCF headers do not identify sample {sample!r}")
    generic_tumor = {"tumor"}
    if tumor_samples and any(value != sample and value.lower() not in generic_tumor for value in tumor_samples):
        raise ValueError(f"VCF tumor_sample header does not identify sample {sample!r}")
    if column_samples and (
        len(column_samples) != 1 or (column_samples[0] != sample and column_samples[0].lower() not in generic_tumor)
    ):
        raise ValueError(f"VCF sample column does not identify sample {sample!r}")
    return {
        "filename": source_name,
        "tumor_sample_headers": tumor_samples,
        "sample_columns": column_samples,
    }


def _info_fields(value: str) -> dict[str, str | bool]:
    fields: dict[str, str | bool] = {}
    for item in value.split(";"):
        key, separator, field_value = item.partition("=")
        fields[key] = field_value if separator else True
    return fields


def _sample_fields(format_value: str, sample_value: str) -> dict[str, str]:
    return dict(zip(format_value.split(":"), sample_value.split(":"), strict=False))


def _metric_list(fields: dict[str, str | bool], name: str) -> list[float]:
    value = fields[name]
    if not isinstance(value, str):
        raise TypeError(f"{name} has no numeric value")
    metrics = [float(item) for item in value.split(",")]
    if not all(math.isfinite(metric) for metric in metrics):
        raise ValueError(f"{name} contains a non-finite value")
    return metrics


def _germline_candidate_passes(fields: list[str], counts: Counter[str]) -> bool:  # noqa: PLR0911
    if len(fields) < 10 or "," in fields[4]:
        counts["germline_candidate_non_biallelic"] += 1
        return False
    info = _info_fields(fields[7])
    sample = _sample_fields(fields[8], fields[9])
    try:
        allele_depths = [int(value) for value in sample["AD"].split(",")]
        allele_fraction = float(sample["AF"])
        if not math.isfinite(allele_fraction):
            raise ValueError("AF contains a non-finite value")  # noqa: TRY301
        depth = int(sample.get("DP", str(info.get("DP", "0"))))
        tumor_log_odds = _metric_list(info, "TLOD")[0]
        strand_counts = [int(value) for value in sample["SB"].split(",")]
        median_base_qualities = _metric_list(info, "MBQ")
        median_mapping_qualities = _metric_list(info, "MMQ")
        median_position = _metric_list(info, "MPOS")[0]
    except (KeyError, TypeError, ValueError):
        counts["germline_candidate_unparseable"] += 1
        return False
    if depth < 10 or len(allele_depths) != 2 or allele_depths[1] < 5:
        counts["germline_candidate_depth_filter"] += 1
        return False
    if tumor_log_odds < 10:
        counts["germline_candidate_likelihood_filter"] += 1
        return False
    if len(strand_counts) != 4 or min(strand_counts[2:]) < 1:
        counts["germline_candidate_strand_filter"] += 1
        return False
    if (
        len(median_base_qualities) != 2
        or len(median_mapping_qualities) != 2
        or median_base_qualities[1] < 30
        or median_mapping_qualities[1] < 30
        or median_position < 10
    ):
        counts["germline_candidate_quality_filter"] += 1
        return False
    heterozygous = 0.3 <= allele_fraction <= 0.7 and allele_depths[0] >= 5
    homozygous_alt = allele_fraction >= 0.9 and allele_depths[1] >= 10 and allele_depths[0] <= 1
    if not (heterozygous or homozygous_alt):
        counts["germline_candidate_balance_filter"] += 1
        return False
    if "STR" in info:
        counts["germline_candidate_tandem_repeat_filter"] += 1
        return False
    counts[f"germline_candidate_{'heterozygous' if heterozygous else 'homozygous_alt'}"] += 1
    return True


def _add_source(  # noqa: C901
    path: Path,
    source: int,
    reference: dict[str, str],
    variants: dict[tuple[str, int, str, str], int],
    counts: Counter[str],
) -> None:
    label = _SOURCE_LABEL[source]
    resolved_contigs: dict[str, str | None] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            counts[f"{label}_input_records"] += 1
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 8:
                raise ValueError(f"malformed VCF record in {path}: {line.rstrip()!r}")
            if source == _SOMATIC and fields[6] != "PASS":
                counts["somatic_non_pass"] += 1
                continue
            if source == _GERMLINE and not _germline_candidate_passes(fields, counts):
                continue
            raw_chrom = fields[0]
            if raw_chrom not in resolved_contigs:
                resolved_contigs[raw_chrom] = _reference_chromosome(raw_chrom, reference)
            chrom = resolved_contigs[raw_chrom]
            if chrom is None:
                counts[f"{label}_unknown_contig"] += 1
                continue
            sequence = reference[chrom]
            ref = fields[3].upper()
            for alt in fields[4].upper().split(","):
                if not ref or not alt or set(ref) - _LITERAL_BASES or set(alt) - _LITERAL_BASES:
                    counts[f"{label}_non_literal_allele"] += 1
                    continue
                pos = int(fields[1]) - 1
                if pos < 0 or sequence[pos : pos + len(ref)].upper() != ref:
                    raise ValueError(f"VCF REF allele does not match the reference FASTA at {fields[0]}:{fields[1]}")
                pos, normalized_ref, normalized_alt = normalize_allele(pos, ref, alt)
                if normalized_ref == normalized_alt:
                    counts[f"{label}_identity_allele"] += 1
                    continue
                key = (chrom, pos, normalized_ref, normalized_alt)
                previous = variants.get(key, 0)
                variants[key] = previous | source
                counts[f"{label}_retained_alleles"] += 1
                if previous:
                    counts[f"{label}_duplicate_alleles"] += 1


def _vcf_allele(
    chrom: str,
    pos: int,
    ref: str,
    alt: str,
    reference: dict[str, str],
) -> tuple[int, str, str]:
    if ref and alt:
        return pos + 1, ref, alt
    sequence = reference[chrom]
    if pos > 0:
        anchor = sequence[pos - 1]
        return pos, anchor + ref, anchor + alt
    anchor_index = len(ref)
    if anchor_index >= len(sequence):
        raise ValueError(f"variant at the start of {chrom!r} cannot be represented with a VCF anchor")
    anchor = sequence[anchor_index]
    return 1, ref + anchor, alt + anchor


def _write_vcf(
    path: Path,
    reference: dict[str, str],
    variants: dict[tuple[str, int, str, str], int],
) -> None:
    contig_order = {chrom: index for index, chrom in enumerate(reference)}
    ordered = sorted(variants, key=lambda key: (contig_order[key[0]], key[1], key[2], key[3]))
    with path.open("w", encoding="utf-8") as handle:
        handle.write("##fileformat=VCFv4.2\n")
        handle.write('##FILTER=<ID=PASS,Description="Selected input allele">\n')
        handle.write(
            '##INFO=<ID=SRC,Number=1,Type=String,Description="Input evidence: somatic, germline_candidate, or both">\n'
        )
        for chrom, sequence in reference.items():
            handle.write(f"##contig=<ID={chrom},length={len(sequence)}>\n")
        handle.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        for chrom, pos, ref, alt in ordered:
            source = _SOURCE_LABEL[variants[(chrom, pos, ref, alt)]]
            vcf_pos, vcf_ref, vcf_alt = _vcf_allele(chrom, pos, ref, alt, reference)
            handle.write(f"{chrom}\t{vcf_pos}\t.\t{vcf_ref}\t{vcf_alt}\t.\tPASS\tSRC={source}\n")
        handle.flush()
        os.fsync(handle.fileno())


def prepare_variants(  # noqa: PLR0913
    sample: str,
    somatic_vcf: Path,
    germline_candidate_vcf: Path | None,
    reference: dict[str, str],
    output_vcf: Path,
    *,
    somatic_name: str,
    germline_candidate_name: str | None,
    input_identities: dict[str, object],
) -> dict[str, object]:
    """Prepare one normalized small-variant input inside run scratch.

    Parameters
    ----------
    sample : str
        Variant-source sample identifier encoded by the VCF filename and headers.
    somatic_vcf : pathlib.Path
        Snapshot-bound curated somatic VCF; only PASS literal alleles are retained.
    germline_candidate_vcf : pathlib.Path or None
        Optional snapshot-bound tumor-only VCF filtered by the germline-candidate contract.
    reference : dict[str, str]
        Snapshot-bound uppercase reference sequences.
    output_vcf : pathlib.Path
        Hidden scratch VCF consumed by the mapping run.
    somatic_name, germline_candidate_name : str or None
        Original source filenames used for sample-identity validation.
    input_identities : dict[str, object]
        Content identities already bound by the caller's open snapshots.

    Returns
    -------
    dict[str, object]
        Source identities, filtering contract, counts, and prepared-content identity.
    """
    if (germline_candidate_vcf is None) != (germline_candidate_name is None):
        raise ValueError("germline candidate path and source name must be supplied together")
    source_samples = {
        "somatic": _validate_source(
            somatic_vcf,
            sample,
            source_name=somatic_name,
            require_header_sample=False,
        ),
        "germline_candidate": (
            _validate_source(
                germline_candidate_vcf,
                sample,
                source_name=germline_candidate_name,
                require_header_sample=True,
            )
            if germline_candidate_vcf is not None and germline_candidate_name is not None
            else None
        ),
    }
    variants: dict[tuple[str, int, str, str], int] = {}
    counts: Counter[str] = Counter()
    _add_source(somatic_vcf, _SOMATIC, reference, variants, counts)
    if germline_candidate_vcf is not None:
        _add_source(germline_candidate_vcf, _GERMLINE, reference, variants, counts)
    counts["combined_unique_alleles"] = len(variants)
    counts["combined_somatic_alleles"] = sum(source & _SOMATIC != 0 for source in variants.values())
    counts["combined_germline_candidate_alleles"] = sum(source & _GERMLINE != 0 for source in variants.values())
    counts["combined_both_sources"] = sum(source == (_SOMATIC | _GERMLINE) for source in variants.values())
    for key in VARIANT_PREPARATION_COUNT_FIELDS:
        counts[key] += 0
    if counts["somatic_input_records"] == 0:
        raise ValueError("curated somatic VCF contains no variant records")
    if counts["somatic_retained_alleles"] == 0:
        raise ValueError("curated somatic VCF retained no usable alleles")
    output_vcf.parent.mkdir(parents=True, exist_ok=True)
    _write_vcf(output_vcf, reference, variants)
    return {
        "sample": sample,
        "inputs": input_identities,
        "source_sample_identity": source_samples,
        "germline_candidate_contract": dict(GERMLINE_CANDIDATE_CONTRACT),
        "counts": dict(sorted(counts.items())),
        "prepared_vcf": {
            "sha256": _sha256(output_vcf),
            "size": output_vcf.stat().st_size,
        },
    }
