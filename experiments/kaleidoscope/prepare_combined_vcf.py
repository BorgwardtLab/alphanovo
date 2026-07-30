"""Build one normalized PASS VCF from curated somatic and raw germline-candidate inputs."""

import fcntl
import hashlib
import json
import math
import os
import shutil
import uuid
from collections import Counter
from pathlib import Path

import typer
from loguru import logger

from alphanovo.utils.fasta_mapping import parse_fasta
from kaleidoscope.variants import (
    GERMLINE_CANDIDATE_CONTRACT,
    VARIANT_PREPARATION_COUNT_FIELDS,
    normalize_allele,
)

app = typer.Typer(add_completion=False)
_SOMATIC = 1
_GERMLINE = 2
_SOURCE_LABEL = {_SOMATIC: "somatic", _GERMLINE: "germline_candidate", 3: "both"}
_LITERAL_BASES = frozenset("ACGT")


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


def _require_complete_vcf(path: Path) -> None:
    with path.open("rb") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            raise ValueError(f"variant source is empty: {path}")
        handle.seek(-1, 2)
        if handle.read(1) != b"\n":
            raise ValueError(f"variant source is truncated or lacks a terminal newline: {path}")


def _validate_source_sample(path: Path, sample: str, *, require_header_sample: bool) -> dict[str, object]:
    _require_complete_vcf(path)
    if not path.name.startswith(f"{sample}."):
        raise ValueError(f"variant source filename must identify sample {sample!r}: {path.name}")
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
        "filename": path.name,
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
            chrom = _reference_chromosome(fields[0], reference)
            if chrom is None:
                counts[f"{label}_unknown_contig"] += 1
                continue
            sequence = reference[chrom]
            ref = fields[3].upper()
            alternatives = fields[4].upper().split(",")
            for alt in alternatives:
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _content_identity(path: Path) -> dict[str, object]:
    resolved = path.resolve(strict=True)
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "sha256": _sha256(resolved),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _point_current(root: Path, generation: Path) -> None:
    pointer = root / f".current-{uuid.uuid4().hex}"
    pointer.symlink_to(generation.name, target_is_directory=True)
    os.replace(pointer, root / "current")
    _fsync_directory(root)


def _replace_public_link(path: Path, target: Path) -> None:
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.link"
    temporary.symlink_to(target)
    try:
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _is_public_link(path: Path, target: Path) -> bool:
    return path.is_symlink() and Path(os.readlink(path)) == target


def _publish_preparation(
    generation: Path,
    out_vcf: Path,
    summary_json: Path,
    root: Path,
) -> None:
    vcf_target = root / "current" / "variants.vcf"
    summary_target = root / "current" / "preparation.json"
    lock_path = root / "publish.lock"
    with lock_path.open("a+b") as publisher:
        fcntl.flock(publisher, fcntl.LOCK_EX)
        try:
            vcf_managed = _is_public_link(out_vcf, vcf_target)
            summary_managed = _is_public_link(summary_json, summary_target)
            if vcf_managed != summary_managed:
                try:
                    current_generation = (root / "current").resolve(strict=True)
                except OSError as error:
                    raise ValueError("partially managed preparation outputs have no complete generation") from error
                if not all(
                    (current_generation / filename).is_file() for filename in ("variants.vcf", "preparation.json")
                ):
                    raise ValueError("partially managed preparation outputs have no complete generation")
                if not vcf_managed:
                    _replace_public_link(out_vcf, vcf_target)
                if not summary_managed:
                    _replace_public_link(summary_json, summary_target)
                vcf_managed = True
                summary_managed = True
            if not vcf_managed and out_vcf.exists() and summary_json.exists():
                imported = root / f"generation-imported-{uuid.uuid4().hex}"
                imported.mkdir()
                shutil.copy2(out_vcf, imported / "variants.vcf")
                shutil.copy2(summary_json, imported / "preparation.json")
                _fsync_file(imported / "variants.vcf")
                _fsync_file(imported / "preparation.json")
                _fsync_directory(imported)
                _point_current(root, imported)
                _replace_public_link(out_vcf, vcf_target)
                _replace_public_link(summary_json, summary_target)
                vcf_managed = True
            if not vcf_managed:
                _point_current(root, generation)
                _replace_public_link(out_vcf, vcf_target)
                _replace_public_link(summary_json, summary_target)
                return
            _point_current(root, generation)
        finally:
            fcntl.flock(publisher, fcntl.LOCK_UN)


@app.command()
def main(  # noqa: C901, PLR0913, PLR0915
    sample: str = typer.Option(..., help="Stable cell-line identifier."),
    somatic_vcf: Path = typer.Option(..., exists=True, dir_okay=False, help="Curated somatic PASS VCF."),
    out_vcf: Path = typer.Option(..., dir_okay=False, help="Output uncompressed combined VCF."),
    ref_fasta: Path = typer.Option(..., exists=True, dir_okay=False, help="Reference FASTA."),
    germline_vcf: Path | None = typer.Option(
        None,
        exists=True,
        dir_okay=False,
        help="Optional raw tumor-only VCF used to select high-confidence germline-like candidates.",
    ),
    summary_json: Path | None = typer.Option(None, dir_okay=False, help="Preparation audit JSON."),
) -> None:
    """Build one reference-validated biallelic PASS VCF.

    The optional ``germline_vcf`` files in the source bundle are unfiltered tumor-only Mutect2
    candidates without a matched normal or population resource. They cannot establish true
    germline status. This command conservatively retains balanced, well-supported candidates and
    labels them ``germline_candidate`` so downstream reporting does not overstate their origin.
    """
    if summary_json is None:
        summary_json = out_vcf.with_suffix(".preparation.json")
    out_vcf = out_vcf.absolute()
    summary_json = summary_json.absolute()
    destinations = {out_vcf.resolve(), summary_json.resolve()}
    if len(destinations) != 2:
        raise ValueError("out_vcf and summary_json must be distinct paths")
    inputs = {somatic_vcf.resolve(), ref_fasta.resolve()}
    if germline_vcf is not None:
        inputs.add(germline_vcf.resolve())
    if destinations & inputs:
        raise ValueError("preparation outputs must not alias an input file")
    source_sample_identity = {
        "somatic": _validate_source_sample(somatic_vcf, sample, require_header_sample=False),
        "germline_candidate": (
            _validate_source_sample(germline_vcf, sample, require_header_sample=True)
            if germline_vcf is not None
            else None
        ),
    }
    input_identities = {
        "somatic_vcf": _content_identity(somatic_vcf),
        "germline_candidate_vcf": _content_identity(germline_vcf) if germline_vcf is not None else None,
        "reference_fasta": _content_identity(ref_fasta),
    }
    out_vcf.parent.mkdir(parents=True, exist_ok=True)
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    reference = parse_fasta(ref_fasta)
    variants: dict[tuple[str, int, str, str], int] = {}
    counts: Counter[str] = Counter()
    _add_source(somatic_vcf, _SOMATIC, reference, variants, counts)
    if germline_vcf is not None:
        _add_source(germline_vcf, _GERMLINE, reference, variants, counts)
    observed_input_identities = {
        "somatic_vcf": _content_identity(somatic_vcf),
        "germline_candidate_vcf": _content_identity(germline_vcf) if germline_vcf is not None else None,
        "reference_fasta": _content_identity(ref_fasta),
    }
    if observed_input_identities != input_identities:
        raise ValueError("preparation input changed while it was being processed")
    observed_source_sample_identity = {
        "somatic": _validate_source_sample(somatic_vcf, sample, require_header_sample=False),
        "germline_candidate": (
            _validate_source_sample(germline_vcf, sample, require_header_sample=True)
            if germline_vcf is not None
            else None
        ),
    }
    if observed_source_sample_identity != source_sample_identity:
        raise ValueError("variant source sample identity changed while it was being processed")
    counts["combined_unique_alleles"] = len(variants)
    counts["combined_somatic_alleles"] = sum(source & _SOMATIC != 0 for source in variants.values())
    if counts["somatic_input_records"] == 0:
        raise ValueError("curated somatic VCF contains no variant records")
    if counts["somatic_retained_alleles"] == 0:
        raise ValueError(
            "curated somatic VCF retained no usable alleles: "
            + json.dumps(dict(sorted(counts.items())), sort_keys=True)
        )
    counts["combined_germline_candidate_alleles"] = sum(source & _GERMLINE != 0 for source in variants.values())
    counts["combined_both_sources"] = sum(source == (_SOMATIC | _GERMLINE) for source in variants.values())
    for key in VARIANT_PREPARATION_COUNT_FIELDS:
        counts[key] += 0

    root = out_vcf.parent / f".{out_vcf.name}.preparations"
    root.mkdir(exist_ok=True)
    generation = root / f"generation-{uuid.uuid4().hex}"
    generation.mkdir()
    staged_vcf = generation / "variants.vcf"
    staged_summary = generation / "preparation.json"
    summary = {
        "version": 3,
        "sample": sample,
        "inputs": input_identities,
        "source_sample_identity": source_sample_identity,
        "public_output_vcf": str(out_vcf),
        "output_vcf": str(staged_vcf),
        "germline_candidate_contract": dict(GERMLINE_CANDIDATE_CONTRACT),
        "counts": dict(sorted(counts.items())),
    }
    published = False
    try:
        _write_vcf(staged_vcf, reference, variants)
        _fsync_file(staged_vcf)
        summary["output_vcf_identity"] = {
            "sha256": _sha256(staged_vcf),
            "size": staged_vcf.stat().st_size,
        }
        staged_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        _fsync_file(staged_summary)
        _fsync_directory(generation)
        _publish_preparation(generation, out_vcf, summary_json, root)
        published = True
    finally:
        current = root / "current"
        if (
            not published
            and generation.exists()
            and (not current.is_symlink() or current.resolve(strict=False) != generation)
        ):
            shutil.rmtree(generation)
    logger.info("{}: wrote {} unique alleles to {}", sample, len(variants), out_vcf)


if __name__ == "__main__":
    app()
