"""End-to-end per-sample proteogenomic mapping CLI."""

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.data import canonicalize_predictions, prediction_completion_path
from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.mass_equivalent import parse_modified_peptide
from kaleidoscope.annotate import GtfIndex
from kaleidoscope.competition import (
    build_competition_table,
    calibrate_competition_table,
    cast_psm_result_schema,
    statistical_control_contract,
)
from kaleidoscope.deliverables import (
    add_mapping_ids,
    annotate_psm_locations,
    build_psm_mapping_links,
    category_public_personal,
    category_summary,
    collapse_match_modes,
    mapping_location_summary,
    mapping_summary,
    peptide_candidates,
)
from kaleidoscope.ig import map_airr_peptides_with_selection
from kaleidoscope.parallel import default_workers, map_peptides
from kaleidoscope.search import PeptideSearcher, normalize_il
from kaleidoscope.transcriptome import read_exons, validate_exons_against_reference
from kaleidoscope.variants import (
    GERMLINE_CANDIDATE_CONTRACT,
    VARIANT_PREPARATION_COUNT_FIELDS,
    SmallVariant,
    read_small_variants,
)

app = typer.Typer(add_completion=False)


@app.callback()
def _main() -> None:
    """Kaleidoscope proteogenomic mapping pipeline."""


_GENERATION_LOCK = ".kaleidoscope-reader.lock"


def _managed_generation(out: Path, generation_marker: str) -> Path:
    """Resolve and validate a managed output-generation symlink."""
    target = Path(os.readlink(out))
    expected_prefix = f".{out.name}.generation-"
    if target.is_absolute() or target.parent != Path(".") or not target.name.startswith(expected_prefix):
        raise ValueError(f"output symlink is not a managed Kaleidoscope generation: {out}")
    generation = out.parent / target
    marker = generation / generation_marker
    reader_lock = generation / _GENERATION_LOCK
    if (
        generation.is_symlink()
        or not generation.is_dir()
        or not marker.is_file()
        or marker.is_symlink()
        or not reader_lock.is_file()
        or reader_lock.is_symlink()
    ):
        raise ValueError(f"managed output generation is incomplete or invalid: {generation}")
    return generation


def validate_output_path(out: Path, *, generation_marker: str) -> None:
    """Validate that an output path supports safe generation replacement.

    Parameters
    ----------
    out : pathlib.Path
        Output path to validate. Existing managed outputs are symlinks to
        immutable sibling generation directories.
    generation_marker : str
        File that identifies a complete output generation.

    Raises
    ------
    ValueError
        If ``out`` is unsafe to replace, including a non-directory, unmanaged
        symlink, current working directory or its ancestor, or legacy direct
        output directory.
    """
    resolved_out = out.parent.resolve() / out.name
    working_dir = Path.cwd().resolve()
    if resolved_out == working_dir or resolved_out in working_dir.parents:
        raise ValueError(f"output path must not be the working directory or one of its ancestors: {out}")
    if out.is_symlink():
        _managed_generation(out, generation_marker)
        return
    if out.exists() and not out.is_dir():
        raise ValueError(f"output path must be a directory or absent, not a file: {out}")
    if not out.exists() or not any(out.iterdir()):
        return
    marker = out / generation_marker
    if not marker.is_file() or marker.is_symlink():
        raise ValueError(f"existing non-empty output directory lacks generation marker {generation_marker!r}: {out}")
    raise ValueError(
        f"existing output uses the legacy direct-directory layout and cannot be atomically replaced: {out}"
    )


@contextmanager
def generation_reader(out: Path, *, generation_marker: str) -> Iterator[Path]:
    """Hold a shared lease on one immutable output generation.

    Parameters
    ----------
    out : pathlib.Path
        Public managed output path, or a legacy direct directory.
    generation_marker : str
        File identifying a complete generation.

    Yields
    ------
    pathlib.Path
        Stable generation directory. A concurrent publisher retains it until
        this context exits.
    """
    if not out.is_symlink():
        yield out.resolve(strict=True)
        return
    while True:
        generation = _managed_generation(out, generation_marker)
        try:
            handle = (generation / _GENERATION_LOCK).open("rb")
        except FileNotFoundError:
            continue
        fcntl.flock(handle, fcntl.LOCK_SH)
        try:
            if out.is_symlink() and _managed_generation(out, generation_marker) == generation:
                yield generation
                return
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()


def _cleanup_generation(generation: Path, *, generation_marker: str) -> None:
    """Remove an obsolete generation only when no supported reader holds it."""
    marker = generation / generation_marker
    reader_lock = generation / _GENERATION_LOCK
    if (
        generation.is_symlink()
        or not generation.is_dir()
        or not marker.is_file()
        or marker.is_symlink()
        or not reader_lock.is_file()
        or reader_lock.is_symlink()
    ):
        logger.warning("retaining unrecognized obsolete output generation {}", generation)
        return
    with reader_lock.open("rb") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.info("retaining output generation while a reader is active: {}", generation)
            return
        try:
            shutil.rmtree(generation)
        except OSError as error:
            logger.warning(
                "published new generation but could not remove prior generation {}: {}",
                generation,
                error,
            )


def _fsync_directory(path: Path) -> None:
    """Flush directory-entry changes for a published generation pointer."""
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_generation(staged: Path, out: Path, *, generation_marker: str) -> None:  # noqa: C901
    """Atomically point an output path at a complete staged generation.

    The public output path is a symlink to an immutable sibling directory.
    Replacing that symlink is one atomic filesystem operation. Readers using
    :func:`generation_reader` observe one complete generation and hold a shared
    lease that prevents its cleanup until they finish. Publishers for the same
    output path are serialized by a persistent sibling lock file.

    Parameters
    ----------
    staged : pathlib.Path
        Complete sibling directory ready for publication.
    out : pathlib.Path
        Managed generation pointer to create or replace.
    generation_marker : str
        File that must identify both the staged and any existing output
        generation.

    Raises
    ------
    ValueError
        If the staged or destination directory is unsafe to publish.
    """
    staged_marker = staged / generation_marker
    if staged.is_symlink() or not staged.is_dir() or not staged_marker.is_file() or staged_marker.is_symlink():
        raise ValueError(f"staged output lacks generation marker {generation_marker!r}: {staged}")

    publish_lock = out.parent / f".{out.name}.kaleidoscope-publisher.lock"
    descriptor = os.open(publish_lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "a+b") as publisher:
        fcntl.flock(publisher, fcntl.LOCK_EX)
        try:
            validate_output_path(out, generation_marker=generation_marker)
            if out.exists() and not out.is_symlink():
                out.rmdir()

            reader_lock = staged / _GENERATION_LOCK
            if reader_lock.exists() or reader_lock.is_symlink():
                raise ValueError(f"staged output contains reserved generation lock path: {reader_lock}")
            with reader_lock.open("xb") as handle:
                handle.flush()
                os.fsync(handle.fileno())
            for artifact in staged.iterdir():
                if artifact == reader_lock:
                    continue
                if artifact.is_symlink() or not artifact.is_file():
                    raise ValueError(f"staged output contains a non-file artifact: {artifact}")
                with artifact.open("rb") as handle:
                    os.fsync(handle.fileno())
            _fsync_directory(staged)

            nonce = uuid.uuid4().hex
            generation = out.parent / f".{out.name}.generation-{nonce}"
            pointer = out.parent / f".{out.name}.pointer-{nonce}"
            published = False
            try:
                staged.rename(generation)
                pointer.symlink_to(generation.name, target_is_directory=True)
                os.replace(pointer, out)
                published = True
                _fsync_directory(out.parent)
            except OSError:
                if pointer.is_symlink():
                    pointer.unlink()
                if not published and generation.is_dir():
                    shutil.rmtree(generation)
                raise

            current_generation = _managed_generation(out, generation_marker)
            for obsolete in out.parent.glob(f".{out.name}.generation-*"):
                if obsolete != current_generation:
                    _cleanup_generation(obsolete, generation_marker=generation_marker)
        finally:
            fcntl.flock(publisher, fcntl.LOCK_UN)


def file_identity(path: str | Path | None) -> dict[str, object] | None:
    """Return a stable local-file identity for a run input.

    Parameters
    ----------
    path : str or pathlib.Path or None
        Input file. ``None`` records that the optional track was not searched.

    Returns
    -------
    dict[str, object] or None
        Resolved path, byte length, and nanosecond modification time, or ``None``.
    """
    if path is None:
        return None
    resolved = Path(path).resolve(strict=True)
    stat = resolved.stat()
    return {"path": str(resolved), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def content_file_identity(path: str | Path | None) -> dict[str, object] | None:
    """Return resolved content identity for an optional file.

    Parameters
    ----------
    path : str, pathlib.Path, or None
        File to identify.

    Returns
    -------
    dict[str, object] or None
        Absolute path, size, nanosecond modification time, and SHA-256 digest.
    """
    identity = file_identity(path)
    if identity is None:
        return None
    identity["sha256"] = _sha256_file(Path(identity["path"]))
    return identity


def _read_prediction_rows(source: str | BinaryIO) -> pd.DataFrame:
    columns = pd.read_csv(source, nrows=0).columns
    required = ("spec_idx", "peptide_prediction_detokenized_unmodified", "score")
    missing = set(required) - set(columns)
    if missing:
        raise ValueError(f"predictions CSV is missing required columns: {sorted(missing)}")
    optional = (
        "beam_rank",
        "peptide_prediction_detokenized",
        "sequence_with_bags",
        "fragment_resolved_sequence",
        "score_population_complete",
    )
    usecols = [*required, *(column for column in optional if column in columns)]
    if not isinstance(source, str):
        source.seek(0)
    raw = pd.read_csv(source, usecols=usecols)
    raw["score"] = pd.to_numeric(raw["score"], errors="raise")
    scores = raw["score"].to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        n_invalid = int((~np.isfinite(scores)).sum())
        raise ValueError(
            f"prediction score column contains {n_invalid} non-finite score value(s); scores must be finite"
        )
    spec_idx = pd.to_numeric(raw["spec_idx"], errors="raise")
    spec_values = spec_idx.to_numpy(dtype=float)
    int64 = np.iinfo(np.int64)
    if (
        not np.isfinite(spec_values).all()
        or not np.equal(spec_values, np.floor(spec_values)).all()
        or (spec_idx < int64.min).any()
        or (spec_idx > int64.max).any()
    ):
        raise ValueError("prediction spec_idx values must be finite integer-valued int64 identifiers")
    raw["spec_idx"] = spec_idx.astype("int64")
    return raw


def _prediction_snapshot(path: str | Path) -> tuple[pd.DataFrame, dict[str, object]]:
    resolved = Path(path).resolve(strict=True)
    with resolved.open("rb") as handle:
        before = os.fstat(handle.fileno())
        expected_digest = _sha256_handle(handle)
        raw = _read_prediction_rows(handle)
        after = os.fstat(handle.fileno())
        observed_digest = _sha256_handle(handle)
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or observed_digest != expected_digest:
        raise ValueError("prediction input changed while it was being read")
    return raw, {
        "path": str(resolved),
        "size": before.st_size,
        "mtime_ns": before.st_mtime_ns,
        "sha256": expected_digest,
    }


def _sha256_handle(handle: BinaryIO) -> str:
    digest = hashlib.sha256()
    handle.seek(0)
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    handle.seek(0)
    return digest.hexdigest()


@contextmanager
def _content_file_snapshot(path: str | Path | None) -> Iterator[tuple[str | None, dict[str, object] | None]]:
    """Bind a parser path and identity to one open, unchanged input inode."""
    if path is None:
        yield None, None
        return
    resolved = Path(path).resolve(strict=True)
    if resolved.suffix.lower() == ".gz":
        raise ValueError("Kaleidoscope run inputs must be uncompressed for snapshot-bound parsing")
    handle = resolved.open("rb")
    before = os.fstat(handle.fileno())
    expected_digest = _sha256_handle(handle)
    identity: dict[str, object] = {
        "path": str(resolved),
        "size": before.st_size,
        "mtime_ns": before.st_mtime_ns,
        "sha256": expected_digest,
    }
    try:
        yield f"/proc/self/fd/{handle.fileno()}", identity
    finally:
        after = os.fstat(handle.fileno())
        observed_digest = _sha256_handle(handle)
        handle.close()
        if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) != (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        ) or observed_digest != expected_digest:
            raise ValueError(f"run input changed while it was being processed: {resolved}")


def _validate_rank_zero_rows(raw: pd.DataFrame) -> None:
    if "beam_rank" in raw:
        raw["beam_rank"] = pd.to_numeric(raw["beam_rank"], errors="raise")
        rank_zero = raw.loc[raw["beam_rank"].eq(0)]
        if rank_zero["spec_idx"].duplicated().any():
            raise ValueError("predictions contain multiple beam_rank=0 rows for one spec_idx")
        missing_rank_zero = set(raw["spec_idx"]) - set(rank_zero["spec_idx"])
        if missing_rank_zero:
            raise ValueError(f"{len(missing_rank_zero)} spectrum/spectra have no beam_rank=0 prediction")
    elif raw["spec_idx"].duplicated().any():
        raise ValueError("predictions without beam_rank must contain exactly one row per spec_idx")
    else:
        logger.warning("prediction input has no beam_rank column; treating each unique spec_idx row as rank zero")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_identity(path: Path) -> dict[str, int | str]:
    return {"sha256": _sha256_file(path), "size": path.stat().st_size}


def _is_content_identity(value: object) -> bool:
    if not isinstance(value, dict) or set(value) != {"path", "sha256", "size", "mtime_ns"}:
        return False
    digest = value["sha256"]
    return (
        isinstance(value["path"], str)
        and Path(value["path"]).is_absolute()
        and isinstance(digest, str)
        and len(digest) == 64
        and all(character in "0123456789abcdef" for character in digest)
        and isinstance(value["size"], int)
        and not isinstance(value["size"], bool)
        and value["size"] >= 0
        and isinstance(value["mtime_ns"], int)
        and not isinstance(value["mtime_ns"], bool)
    )


def _is_source_sample_identity(
    value: object,
    sample: str,
    content_identity: object,
    *,
    require_header_sample: bool,
) -> bool:
    if (
        not isinstance(value, dict)
        or set(value) != {"filename", "tumor_sample_headers", "sample_columns"}
        or not isinstance(value["filename"], str)
        or not isinstance(value["tumor_sample_headers"], list)
        or not all(isinstance(item, str) and item for item in value["tumor_sample_headers"])
        or not isinstance(value["sample_columns"], list)
        or not all(isinstance(item, str) and item for item in value["sample_columns"])
        or not _is_content_identity(content_identity)
    ):
        return False
    assert isinstance(content_identity, dict)
    tumor_samples = value["tumor_sample_headers"]
    column_samples = value["sample_columns"]
    return (
        value["filename"] == Path(content_identity["path"]).name
        and value["filename"].startswith(f"{sample}.")
        and all(identifier == sample or identifier.lower() == "tumor" for identifier in tumor_samples)
        and (
            not column_samples
            or (len(column_samples) == 1 and (column_samples[0] == sample or column_samples[0].lower() == "tumor"))
        )
        and (not require_header_sample or (tumor_samples == [sample] and column_samples == [sample]))
    )


def variant_preparation_identity(  # noqa: C901, PLR0912
    marker_path: str | Path | None,
    variant_vcf: str | Path | None,
    ref_fasta: str | Path | None,
    expected_sample: str | None,
    *,
    verify_digest: bool = True,
) -> dict[str, object] | None:
    """Validate and identify a prepared small-variant input.

    Parameters
    ----------
    marker_path : str or pathlib.Path or None
        JSON completion marker published after the prepared VCF.
    variant_vcf : str or pathlib.Path or None
        Prepared VCF consumed by the run.
    ref_fasta : str or pathlib.Path or None
        Reference FASTA consumed by the run, or ``None`` when revalidating a
        marker already bound to a completed run.
    expected_sample : str or None
        Variant-source sample identity expected by the run manifest.
    verify_digest : bool, optional
        Recompute the VCF SHA-256 digest. Cohort readers may disable this after
        binding both unchanged file identities to a completed run.

    Returns
    -------
    dict[str, object] or None
        Marker file identity plus its validated preparation contract.
    """
    if marker_path is None:
        if expected_sample is not None:
            raise ValueError("variant sample identity requires a preparation marker")
        return None
    if not isinstance(expected_sample, str) or not expected_sample:
        raise ValueError("variant preparation marker requires an expected variant sample")
    if variant_vcf is None:
        raise ValueError("variant preparation marker requires a small-variant VCF")
    marker = Path(marker_path).resolve(strict=True)
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError("variant preparation marker is not valid JSON") from error
    required = {
        "version",
        "sample",
        "inputs",
        "output_vcf",
        "public_output_vcf",
        "output_vcf_identity",
        "germline_candidate_contract",
        "counts",
        "source_sample_identity",
    }
    if not isinstance(payload, dict) or not required <= set(payload) or payload["version"] != 3:
        raise ValueError("variant preparation marker has an unsupported schema")
    inputs = payload["inputs"]
    output_identity = payload["output_vcf_identity"]
    contract = payload["germline_candidate_contract"]
    counts = payload["counts"]
    source_sample_identity = payload["source_sample_identity"]
    if (
        not isinstance(payload["sample"], str)
        or not payload["sample"]
        or not isinstance(inputs, dict)
        or set(inputs) != {"somatic_vcf", "germline_candidate_vcf", "reference_fasta"}
        or not _is_content_identity(inputs["somatic_vcf"])
        or (inputs["germline_candidate_vcf"] is not None and not _is_content_identity(inputs["germline_candidate_vcf"]))
        or not _is_content_identity(inputs["reference_fasta"])
        or not isinstance(payload["public_output_vcf"], str)
        or not Path(payload["public_output_vcf"]).is_absolute()
        or not isinstance(payload["output_vcf"], str)
        or not Path(payload["output_vcf"]).is_absolute()
        or not isinstance(output_identity, dict)
        or set(output_identity) != {"sha256", "size"}
        or not isinstance(output_identity["sha256"], str)
        or len(output_identity["sha256"]) != 64
        or any(character not in "0123456789abcdef" for character in output_identity["sha256"])
        or not isinstance(output_identity["size"], int)
        or isinstance(output_identity["size"], bool)
        or output_identity["size"] < 0
        or contract != GERMLINE_CANDIDATE_CONTRACT
        or not isinstance(source_sample_identity, dict)
        or set(source_sample_identity) != {"somatic", "germline_candidate"}
        or not _is_source_sample_identity(
            source_sample_identity["somatic"],
            payload["sample"],
            inputs["somatic_vcf"],
            require_header_sample=False,
        )
        or ((inputs["germline_candidate_vcf"] is None) != (source_sample_identity["germline_candidate"] is None))
        or (
            inputs["germline_candidate_vcf"] is not None
            and not _is_source_sample_identity(
                source_sample_identity["germline_candidate"],
                payload["sample"],
                inputs["germline_candidate_vcf"],
                require_header_sample=True,
            )
        )
        or not isinstance(counts, dict)
        or not set(counts) >= VARIANT_PREPARATION_COUNT_FIELDS
        or any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in counts.values())
    ):
        raise ValueError("variant preparation marker has an unsupported schema")

    prepared_vcf = Path(payload["output_vcf"]).resolve(strict=True)
    marker_reference = inputs["reference_fasta"]
    assert isinstance(marker_reference, dict)
    if payload["sample"] != expected_sample:
        raise ValueError("variant preparation marker sample does not match the expected variant sample")
    if counts["combined_unique_alleles"] != counts["combined_somatic_alleles"] + counts[
        "combined_germline_candidate_alleles"
    ] - counts["combined_both_sources"] or counts["combined_both_sources"] > min(
        counts["combined_somatic_alleles"], counts["combined_germline_candidate_alleles"]
    ):
        raise ValueError("variant preparation marker contains inconsistent allele counts")
    if prepared_vcf != marker.parent / "variants.vcf":
        raise ValueError("variant preparation marker does not identify its generation VCF")
    if Path(payload["public_output_vcf"]).absolute() != Path(variant_vcf).absolute():
        raise ValueError("variant preparation marker does not identify the supplied VCF path")
    if ref_fasta is not None:
        reference_identity = content_file_identity(ref_fasta)
        assert reference_identity is not None
        if reference_identity != marker_reference:
            raise ValueError("variant preparation marker reference does not match the supplied FASTA")
    if prepared_vcf.stat().st_size != output_identity["size"]:
        raise ValueError("prepared VCF size does not match its completion marker")
    if verify_digest and _sha256_file(prepared_vcf) != output_identity["sha256"]:
        raise ValueError("prepared VCF digest does not match its completion marker")

    identity = file_identity(marker)
    assert identity is not None
    identity["validation"] = payload
    return identity


def _score_population_complete(
    path: str | Path,
    raw: pd.DataFrame,
    snapshot: dict[str, object],
) -> tuple[bool, dict[str, object]]:
    completion_path = prediction_completion_path(Path(path))
    actual = {
        "sha256": snapshot["sha256"],
        "size": snapshot["size"],
        "row_count": len(raw),
        "rank_zero_count": (int(raw["beam_rank"].eq(0).sum()) if "beam_rank" in raw else len(raw)),
        "spec_idx_count": int(raw["spec_idx"].nunique()),
    }
    evidence: dict[str, object] = {
        **actual,
        "completion_path": str(completion_path.resolve()),
        "completion_verified": False,
    }
    try:
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        evidence["verification_error"] = f"completion sidecar unavailable: {error}"
    else:
        required = {
            "version",
            "sha256",
            "size",
            "row_count",
            "rank_zero_count",
            "spec_idx_count",
            "expected_spec_idx_count",
            "inference_batches_complete",
            "source_files",
            "score_population_complete",
        }
        valid_shape = (
            isinstance(completion, dict)
            and set(completion) == required
            and completion["version"] == 2
            and isinstance(completion["sha256"], str)
            and all(
                type(completion[field]) is int
                for field in (
                    "size",
                    "row_count",
                    "rank_zero_count",
                    "spec_idx_count",
                    "expected_spec_idx_count",
                )
            )
            and completion["expected_spec_idx_count"] > 0
            and isinstance(completion["inference_batches_complete"], bool)
            and isinstance(completion["source_files"], list)
            and bool(completion["source_files"])
            and all(_is_content_identity(identity) for identity in completion["source_files"])
            and isinstance(completion["score_population_complete"], bool)
        )
        marker_complete = False
        if "score_population_complete" in raw:
            marker = raw["score_population_complete"].astype(str).str.strip().str.lower()
            marker_complete = bool(marker.isin(("true", "1")).all())
        if not valid_shape:
            evidence["verification_error"] = "completion sidecar has an invalid schema"
        else:
            evidence["expected_spec_idx_count"] = completion["expected_spec_idx_count"]
            evidence["inference_batches_complete"] = completion["inference_batches_complete"]
            evidence["source_files"] = completion["source_files"]
            if any(completion[field] != value for field, value in actual.items()):
                evidence["verification_error"] = "completion sidecar does not match prediction content"
            elif (
                completion["rank_zero_count"] != completion["expected_spec_idx_count"]
                or completion["spec_idx_count"] != completion["expected_spec_idx_count"]
            ):
                evidence["verification_error"] = "prediction output does not cover the expected source spectra"
            elif (
                not completion["inference_batches_complete"]
                or not completion["score_population_complete"]
                or not marker_complete
            ):
                evidence["verification_error"] = "inference declared an incomplete score population"
            else:
                evidence["completion_verified"] = True
                return True, evidence
    logger.warning(
        "score-population completeness is unverified ({}); FDR requires every rank-zero, "
        "length-eligible prediction without score prefiltering",
        evidence["verification_error"],
    )
    return False, evidence


def prediction_file_identity(path: str | Path) -> dict[str, object]:
    """Return content and completion identity for an inference prediction CSV.

    Parameters
    ----------
    path : str or pathlib.Path
        Prediction CSV.

    Returns
    -------
    dict[str, object]
        Local file identity plus digest, row counts, and completion verification.
    """
    raw, snapshot = _prediction_snapshot(path)
    _validate_rank_zero_rows(raw)
    _complete, integrity = _score_population_complete(path, raw, snapshot)
    identity = {name: snapshot[name] for name in ("path", "size", "mtime_ns")}
    identity["integrity"] = integrity
    return identity


def _format_psm_sequences(rank_zero: pd.DataFrame, min_len: int, max_len: int) -> pd.DataFrame:
    rank_zero = rank_zero.rename(columns={"peptide_prediction_detokenized_unmodified": "Sequence"})
    if rank_zero["Sequence"].isna().any() or not rank_zero["Sequence"].map(lambda value: isinstance(value, str)).all():
        raise ValueError("rank-zero peptide sequences must be non-null strings")
    rank_zero["Sequence"] = rank_zero["Sequence"].map(normalize_il)
    invalid_sequences = ~rank_zero["Sequence"].str.fullmatch(r"[ACDEFGHIKMNPQRSTVWY]+")
    unsupported_n = int(invalid_sequences.sum())
    if unsupported_n:
        logger.warning("excluded {} rank-zero predictions with unsupported peptide residues", unsupported_n)
    eligible_lengths = rank_zero["Sequence"].str.len().between(min_len, max_len)
    rank_zero = rank_zero.loc[~invalid_sequences & eligible_lengths].copy()
    if "peptide_prediction_detokenized" in rank_zero:
        modified = rank_zero["peptide_prediction_detokenized"]
        if modified.isna().any() or not modified.map(lambda value: isinstance(value, str)).all():
            raise ValueError("rank-zero modified peptide sequences must be non-null strings")
        protected_residues: list[tuple[str, ...]] = []
        for spec_idx, sequence, modified_sequence in zip(
            rank_zero["spec_idx"],
            rank_zero["Sequence"],
            modified,
            strict=True,
        ):
            reconstructed, modified_residues = parse_modified_peptide(modified_sequence)
            normalized_reconstructed = normalize_il(reconstructed)
            if normalized_reconstructed != sequence:
                raise ValueError(
                    "modified peptide reconstruction does not match unmodified prediction "
                    f"for spec_idx={spec_idx}: reconstructed={normalized_reconstructed!r}, "
                    f"unmodified={sequence!r}"
                )
            protected_residues.append(tuple(sorted(normalize_il(residue) for residue in modified_residues)))
        rank_zero["ProtectedResidues"] = protected_residues
    else:
        rank_zero["ProtectedResidues"] = [()] * len(rank_zero)

    if "sequence_with_bags" in rank_zero:
        bags = rank_zero["sequence_with_bags"].astype("string")
        rank_zero["Pattern"] = (
            bags.where(bags.notna() & bags.str.len().gt(0), rank_zero["Sequence"])
            .map(normalize_il, na_action="ignore")
            .astype(str)
        )
    else:
        rank_zero["Pattern"] = rank_zero["Sequence"]
    if "fragment_resolved_sequence" in rank_zero:
        fragments = rank_zero["fragment_resolved_sequence"].astype("string")
        rank_zero["FragmentSequence"] = fragments.where(
            fragments.notna() & fragments.str.len().gt(0),
            rank_zero["Sequence"],
        ).map(normalize_il)
    else:
        rank_zero["FragmentSequence"] = rank_zero["Sequence"]
    invalid_fragments = ~rank_zero["FragmentSequence"].str.fullmatch(r"[ACDEFGHIKMNPQRSTVWY]+")
    if invalid_fragments.any():
        invalid = sorted(rank_zero.loc[invalid_fragments, "FragmentSequence"].unique())
        raise ValueError(f"fragment-resolved sequences contain unsupported residues: {invalid}")
    rank_zero["Score"] = rank_zero["score"].astype(float)
    result = rank_zero[
        ["spec_idx", "Sequence", "FragmentSequence", "Pattern", "ProtectedResidues", "Score"]
    ].reset_index(drop=True)
    result.attrs["unsupported_sequence_psms"] = unsupported_n
    return result


def load_psms(path: str, min_len: int, max_len: int) -> pd.DataFrame:
    """Load one rank-zero, length-eligible prediction per spectrum.

    Raw AlphaNovo scores are retained without clipping. FDR calibration is
    enabled only when the row marker and atomically published completion
    sidecar both match the CSV digest and expected row/spectrum counts.
    """
    raw, prediction_snapshot = _prediction_snapshot(path)
    raw_n = len(raw)
    _validate_rank_zero_rows(raw)
    population_complete, prediction_integrity = _score_population_complete(path, raw, prediction_snapshot)
    rank_zero = canonicalize_predictions(raw, beam_zero_only=True)
    rank0_n = len(rank_zero)
    result = _format_psm_sequences(rank_zero, min_len, max_len)
    result.attrs.update(
        {
            "raw_prediction_rows": raw_n,
            "rank0_psms": rank0_n,
            "score_population_complete": population_complete,
            "prediction_integrity": prediction_integrity,
            "prediction_identity": {name: prediction_snapshot[name] for name in ("path", "size", "mtime_ns")},
        }
    )
    return result


def search_inputs(
    psms: pd.DataFrame,
) -> tuple[
    dict[str, tuple[str, ...]],
    dict[tuple[str, str], float],
    dict[tuple[str, str], tuple[str, ...]],
    dict[tuple[str, str], frozenset[str]],
]:
    """Build lossless source, score, fragment, and modification matcher inputs."""
    pair_scores = psms.groupby(["Pattern", "Sequence"], sort=True)["Score"].max()
    queries: dict[str, tuple[str, ...]] = {}
    for pattern, scores in pair_scores.groupby(level="Pattern", sort=True):
        queries[pattern] = tuple(scores.index.get_level_values("Sequence"))
    fragment_column = "FragmentSequence" if "FragmentSequence" in psms else "Sequence"
    fragment_sequences: dict[tuple[str, str], tuple[str, ...]] = (
        psms.groupby(["Pattern", "Sequence"], sort=True)[fragment_column]
        .agg(lambda values: tuple(sorted(set(values))))
        .to_dict()
    )
    protected_residues: dict[tuple[str, str], frozenset[str]]
    if "ProtectedResidues" in psms:
        protected_residues = {
            (str(pattern), str(sequence)): frozenset(residue for row_residues in values for residue in row_residues)
            for (pattern, sequence), values in psms.groupby(
                ["Pattern", "Sequence"],
                sort=True,
            )["ProtectedResidues"]
        }
    else:
        protected_residues = {pair: frozenset() for pair in pair_scores.index}
    query_scores: dict[tuple[str, str], float] = pair_scores.to_dict()
    return queries, query_scores, fragment_sequences, protected_residues


def _attach_variant_display_ids(
    provenance: pd.DataFrame,
    variants: dict[str, list[SmallVariant]],
) -> None:
    """Attach raw VCF display IDs without using them as event identity."""
    display_by_event = {
        variant.event_id: variant.display_id for chrom_variants in variants.values() for variant in chrom_variants
    }
    encoded = {
        event_ids: json.dumps(
            [display_by_event[event_id] for event_id in event_ids.split(";") if event_id],
            separators=(",", ":"),
        )
        for event_ids in provenance["variant_ids"].unique()
    }
    provenance["variant_display_ids"] = provenance["variant_ids"].map(encoded)


def _append_search_metrics(
    summary: pd.DataFrame,
    search_summary: dict[str, int],
    bag_min_seed: int,
) -> pd.DataFrame:
    """Append search diagnostics to the mapping summary."""
    settings = summary.loc[0, ["q_cutoff"]].to_dict()
    tuning_rows = [
        {"metric": "bag_min_seed", "count": bag_min_seed, **settings},
        *[{"metric": metric, "count": value, **settings} for metric, value in search_summary.items()],
    ]
    return pd.concat([summary, pd.DataFrame(tuning_rows)], ignore_index=True)


def _run_manifest(  # noqa: PLR0913
    sample: str,
    inputs: dict[str, object],
    search: dict[str, str | int],
    search_summary: dict[str, object],
    q_cutoff: float,
    *,
    score_population_complete: bool,
) -> dict[str, object]:
    """Build the machine-readable run manifest."""
    return {
        "version": 1,
        "sample": sample,
        "inputs": inputs,
        "search": search,
        "search_summary": search_summary,
        "statistical_control": statistical_control_contract(
            q_cutoff,
            score_population_complete=score_population_complete,
        ),
        "outputs": {},
    }


def run_pipeline(  # noqa: C901, PLR0912, PLR0913, PLR0915
    predictions: str,
    ref_fasta: str,
    gtf: str,
    mutect2_vcf: str | None,
    out_dir: str,
    *,
    sample: str,
    variant_preparation: str | None = None,
    variant_sample: str | None = None,
    ig_airr: str | None = None,
    ig_min_len: int = 9,
    min_len: int = 8,
    max_len: int = 40,
    q_cutoff: float = 0.01,
    window_size: int = 20_000_000,
    n_workers: int | None = None,
    bag_min_seed: int = 6,
) -> Path:
    """Run spectrum-level proteogenomic mapping and write auditable outputs.

    Genomic and AIRR target/decoy competitions are calibrated separately. Each
    ``spec_idx`` contributes at most one row to one calibration pool; unresolved
    realization sets remain composite, and target/decoy collisions are rejected.

    Parameters
    ----------
    predictions : str
        AlphaNovo predictions CSV with stable spectrum identifiers.
    ref_fasta : str
        Reference genome FASTA.
    gtf : str
        Annotation GTF.
    mutect2_vcf : str | None
        Optional sample small-variant VCF.
    out_dir : str
        Output generation directory.
    sample : str
        Stable sample label.
    variant_preparation : str | None
        Optional completion marker that cryptographically binds a prepared VCF
        and its filtering contract to this run.
    variant_sample : str | None
        Variant-source sample identity recorded by the preparation marker.
    ig_airr : str | None
        Optional productive IGH/IGK/IGL AIRR TSV.
    ig_min_len : int
        Minimum AIRR source peptide and realized target/reverse-decoy sequence
        length. Values below nine are rejected because shorter repertoire
        matches are composition-dominated under the validated cohort null.
    min_len, max_len : int
        Source peptide length bounds for genomic search.
    q_cutoff : float
        Inclusive spectrum-level Q-value cutoff.
    window_size : int
        Genomic bases per parallel work unit.
    n_workers : int | None
        Worker count; ``None`` uses the scheduler or local CPU count.
    bag_min_seed : int
        Minimum anchor for additional bag-order search.

    Returns
    -------
    pathlib.Path
        Published output directory.
    """
    if (
        not isinstance(min_len, int)
        or isinstance(min_len, bool)
        or not isinstance(max_len, int)
        or isinstance(max_len, bool)
        or min_len < 1
        or max_len < min_len
    ):
        raise ValueError("min_len and max_len must be integers satisfying 1 <= min_len <= max_len")
    if ig_airr is not None and (ig_min_len < 9 or ig_min_len > max_len):
        raise ValueError("ig_min_len must be at least 9 and no greater than max_len")
    out = Path(out_dir)
    validate_output_path(out, generation_marker="run_manifest.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    if mutect2_vcf is not None and variant_preparation is None:
        raise ValueError("small-variant input requires a validated variant preparation marker")
    preparation_identity = variant_preparation_identity(
        variant_preparation,
        mutect2_vcf,
        ref_fasta,
        variant_sample,
    )
    if preparation_identity is not None:
        validation = preparation_identity["validation"]
        assert isinstance(validation, dict)
        mutect2_vcf = str(validation["output_vcf"])
    psms = load_psms(predictions, min_len, max_len)
    raw_n = int(psms.attrs["raw_prediction_rows"])
    rank0_n = int(psms.attrs["rank0_psms"])
    unsupported_n = int(psms.attrs["unsupported_sequence_psms"])
    score_population_complete = bool(psms.attrs["score_population_complete"])
    prediction_identity = psms.attrs["prediction_identity"]
    prediction_identity["integrity"] = psms.attrs["prediction_integrity"]
    airr_search_summary: dict[str, int] | None = None
    airr_input_selection: dict[str, int] | None = None
    with ExitStack() as snapshots:
        ref_source, ref_identity = snapshots.enter_context(_content_file_snapshot(ref_fasta))
        gtf_source, gtf_identity = snapshots.enter_context(_content_file_snapshot(gtf))
        variant_source, variant_identity = snapshots.enter_context(_content_file_snapshot(mutect2_vcf))
        airr_source, airr_identity = snapshots.enter_context(_content_file_snapshot(ig_airr))
        assert ref_source is not None
        assert ref_identity is not None
        assert gtf_source is not None
        assert gtf_identity is not None
        if preparation_identity is not None:
            marker_inputs = validation["inputs"]
            marker_output = validation["output_vcf_identity"]
            assert isinstance(marker_inputs, dict)
            assert isinstance(marker_output, dict)
            if ref_identity != marker_inputs["reference_fasta"]:
                raise ValueError("reference FASTA changed after variant preparation validation")
            if variant_identity is None or any(
                variant_identity[name] != marker_output[name] for name in ("sha256", "size")
            ):
                raise ValueError("prepared VCF changed after variant preparation validation")
        input_contract = {
            "predictions": prediction_identity,
            "ref_fasta": ref_identity,
            "gtf": gtf_identity,
            "mutect2_vcf": variant_identity,
            "variant_preparation": preparation_identity,
            "ig_airr": airr_identity,
        }
        workers = n_workers or default_workers()
        logger.info("loading reference + annotation")
        ref = {chrom: sequence.upper() for chrom, sequence in parse_fasta(ref_source).items()}
        gtf_idx = GtfIndex.from_file(gtf_source)
        exons = read_exons(gtf_source)
        validate_exons_against_reference(exons, ref)
        small = read_small_variants(variant_source) if variant_source is not None else {}
        queries, query_scores, fragment_sequences, protected_residues = search_inputs(psms)
        searcher = PeptideSearcher(
            queries,
            fragment_sequences=fragment_sequences,
            protected_residues=protected_residues,
            bag_min_seed=bag_min_seed,
        )

        logger.info("searching {} patterns across the genome with {} workers", len(queries), workers)
        provenance, realizations = map_peptides(
            ref,
            small,
            exons,
            gtf_idx,
            searcher,
            query_scores,
            sample=sample,
            min_len=min_len,
            max_len=max_len,
            window_size=window_size,
            n_workers=workers,
        )
        if airr_source is not None:
            logger.info("searching optional AIRR target-decoy track at source and realized length >= {}", ig_min_len)
            airr_psms = psms.loc[psms["Sequence"].str.len().ge(max(min_len, ig_min_len))]
            airr_queries, airr_scores, airr_fragments, airr_protected_residues = search_inputs(airr_psms)
            airr_searcher = PeptideSearcher(
                airr_queries,
                fragment_sequences=airr_fragments,
                protected_residues=airr_protected_residues,
                bag_min_seed=bag_min_seed,
            )
            airr_provenance, airr_realizations, airr_input_selection = map_airr_peptides_with_selection(
                airr_source,
                airr_searcher,
                airr_scores,
                sample,
                min_len=ig_min_len,
            )
            airr_search_summary = asdict(airr_searcher.summary)
            provenance = collapse_match_modes(pd.concat([provenance, airr_provenance], ignore_index=True))
            realizations = collapse_match_modes(pd.concat([realizations, airr_realizations], ignore_index=True))

    _attach_variant_display_ids(provenance, small)
    provenance = add_mapping_ids(provenance)
    competitions, compatible = build_competition_table(
        psms.drop(columns="ProtectedResidues"),
        realizations,
    )
    psm_results = calibrate_competition_table(
        competitions,
        q_cutoff,
        score_population_complete=score_population_complete,
    )
    psm_mappings = build_psm_mapping_links(compatible, provenance)
    psm_results = annotate_psm_locations(psm_results, psm_mappings, provenance)
    psm_results.insert(0, "sample", sample)
    psm_results = cast_psm_result_schema(psm_results)

    summary = mapping_summary(
        psm_results,
        raw_n=raw_n,
        rank0_n=rank0_n,
        q_cutoff=q_cutoff,
    )
    summary.loc[len(summary)] = ("unsupported_sequence_psms", unsupported_n, q_cutoff)
    summary = pd.concat(
        [
            summary,
            mapping_location_summary(psm_results, psm_mappings, provenance, q_cutoff),
        ],
        ignore_index=True,
    )
    search_contract: dict[str, str | int] = {
        "source_sequence_search": "exact after I/L canonicalization",
        "fragment_sequence_search": "exact spectrum-selected realization before bag seed gating",
        "mass_equivalent_search": "at most one substitution across the full peptide",
        "mass_equivalent_substitution_budget": 1,
        "bag_order_search": "threshold controlled",
        "bag_min_seed": bag_min_seed,
        "min_len": min_len,
        "ig_min_len": ig_min_len,
        "max_len": max_len,
    }
    genomic_search_summary = asdict(searcher.summary)
    summary = _append_search_metrics(summary, genomic_search_summary, bag_min_seed)
    if airr_input_selection is not None and airr_search_summary is not None:
        settings = summary.loc[0, ["q_cutoff"]].to_dict()
        airr_metrics = {
            **{f"airr_input_{name}": value for name, value in airr_input_selection.items() if name != "version"},
            **{f"airr_search_{name}": value for name, value in airr_search_summary.items()},
        }
        summary = pd.concat(
            [
                summary,
                pd.DataFrame(
                    [{"metric": metric, "count": value, **settings} for metric, value in airr_metrics.items()]
                ),
            ],
            ignore_index=True,
        )
    search_summary: dict[str, object] = {
        "genomic": genomic_search_summary,
        "airr": airr_search_summary,
        "airr_input_selection": airr_input_selection,
    }
    run_manifest = _run_manifest(
        sample,
        input_contract,
        search_contract,
        search_summary,
        q_cutoff,
        score_population_complete=score_population_complete,
    )
    staged = Path(tempfile.mkdtemp(prefix=f".{out.name}.tmp-", dir=out.parent))
    try:
        parquet_outputs = {
            "psm_results.parquet": psm_results,
            "psm_mappings.parquet": psm_mappings,
            "provenance.parquet": provenance,
        }
        for filename, table in parquet_outputs.items():
            table.to_parquet(staged / filename, index=False)
        csv_outputs = {
            "peptide_candidates.csv": peptide_candidates(psm_results),
            "mapping_summary.csv": summary,
            "category_split.csv": category_public_personal(psm_results),
            "category_summary.csv": category_summary(psm_results, psm_mappings, provenance),
        }
        for filename, table in csv_outputs.items():
            table.to_csv(staged / filename, index=False)
        artifact_names = sorted((*parquet_outputs, *csv_outputs))
        run_manifest["outputs"] = {filename: _artifact_identity(staged / filename) for filename in artifact_names}
        (staged / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n")
        publish_generation(staged, out, generation_marker="run_manifest.json")
    except BaseException:
        if staged.exists():
            shutil.rmtree(staged)
        raise
    logger.info(
        "wrote {} spectrum competitions ({} accepted) and {} target mappings to {}",
        len(psm_results),
        int(psm_results["accepted"].sum()),
        len(provenance),
        out,
    )
    return out


@app.command("run")
def run_cmd(  # noqa: PLR0913
    sample: str = typer.Option(..., help="stable sample label written to mapping outputs"),
    predictions: str = typer.Option(...),
    ref_fasta: str = typer.Option(...),
    gtf: str = typer.Option(...),
    mutect2_vcf: str | None = typer.Option(None, help="optional uncompressed sample Mutect2 .vcf"),
    variant_preparation: str | None = typer.Option(
        None,
        help="optional JSON completion marker for a prepared small-variant VCF",
    ),
    variant_sample: str | None = typer.Option(
        None,
        help="variant-source sample identity expected in the preparation marker",
    ),
    ig_airr: str | None = typer.Option(None, help="optional sample AIRR TSV for IG assignment"),
    ig_min_len: int = typer.Option(9, min=9, help="minimum AIRR source and realized target/decoy length"),
    out_dir: str = typer.Option(...),
    min_len: int = typer.Option(8),
    max_len: int = typer.Option(40),
    q_cutoff: float = typer.Option(0.01),
    window_size: int = typer.Option(20_000_000),
    n_workers: int = typer.Option(0, help="0 = $SLURM_CPUS_PER_TASK or all local CPUs"),
    bag_min_seed: int = typer.Option(
        6,
        min=3,
        help="minimum exact anchor for extra bag-order search; source and selected-fragment exact searches are retained",
    ),
) -> None:
    run_pipeline(
        predictions,
        ref_fasta,
        gtf,
        mutect2_vcf,
        out_dir,
        sample=sample,
        variant_preparation=variant_preparation,
        variant_sample=variant_sample,
        ig_airr=ig_airr,
        ig_min_len=ig_min_len,
        min_len=min_len,
        max_len=max_len,
        q_cutoff=q_cutoff,
        window_size=window_size,
        n_workers=n_workers or None,
        bag_min_seed=bag_min_seed,
    )


def main() -> None:
    """Run the Kaleidoscope command-line interface."""
    app()


if __name__ == "__main__":
    main()
