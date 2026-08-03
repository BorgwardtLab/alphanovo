"""End-to-end per-sample proteogenomic mapping CLI."""

import fcntl
import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import BinaryIO, cast

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.data import canonicalize_predictions, prediction_completion_path
from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.mass_equivalent import parse_modified_peptide
from kaleidoscope.annotate import GtfIndex
from kaleidoscope.competition import (
    AIRR_NULL_REPLICATES,
    AIRR_NULL_SCORE_DTYPES,
    AIRR_NULL_SEED,
    airr_null_summary_metrics,
    build_competition_table,
    calibrate_competition_table,
    cast_psm_result_schema,
    compatible_realizations,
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
from kaleidoscope.fdr import CALIBRATION_ALPHA, MIN_CALIBRATION_DECOYS, MIN_CALIBRATION_TARGETS
from kaleidoscope.ig import (
    AirrRecord,
    airr_null_realizations,
    build_airr_null_plan,
    map_airr_records,
    read_airr_with_selection,
)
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
_STAGING_LOCK = ".kaleidoscope-staging.lock"


def _managed_generation(out: Path, generation_marker: str) -> Path:
    """Resolve and validate a managed output-generation symlink."""
    target = Path(os.readlink(out))
    expected_prefix = f".{out.name}.generation-"
    suffix = target.name.removeprefix(expected_prefix)
    if (
        target.is_absolute()
        or target.parent != Path(".")
        or not target.name.startswith(expected_prefix)
        or len(suffix) != 32
        or any(character not in "0123456789abcdef" for character in suffix)
    ):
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


def _generation_candidates(out: Path) -> Iterator[Path]:
    """Yield only UUID-named generations belonging to one exact output name."""
    prefix = f".{out.name}.generation-"
    for candidate in out.parent.iterdir():
        if not candidate.name.startswith(prefix):
            continue
        suffix = candidate.name.removeprefix(prefix)
        if len(suffix) == 32 and all(character in "0123456789abcdef" for character in suffix):
            yield candidate


@contextmanager
def _recalibration_reader(out: Path) -> Iterator[Path]:
    """Lease one source and reap it only after a competing publication wins."""
    source_generation: Path | None = None
    try:
        with generation_reader(out, generation_marker="run_manifest.json") as source:
            source_generation = source
            yield source
    finally:
        if source_generation is not None:
            try:
                current_generation = _managed_generation(out, "run_manifest.json")
            except (OSError, ValueError):
                current_generation = source_generation
            if current_generation != source_generation:
                _cleanup_generation(source_generation, generation_marker="run_manifest.json")


def _cleanup_abandoned_stages(out: Path, *, active_stage: Path) -> None:
    """Remove crashed writers' UUID stages while holding the publisher lock."""
    prefix = f".{out.name}.tmp-"
    for candidate in out.parent.iterdir():
        suffix = candidate.name.removeprefix(prefix)
        if (
            candidate.name == active_stage.name
            or not candidate.name.startswith(prefix)
            or len(suffix) != 32
            or any(character not in "0123456789abcdef" for character in suffix)
        ):
            continue
        if candidate.is_symlink() or not candidate.is_dir():
            logger.warning("retaining unrecognized abandoned output stage {}", candidate)
            continue
        lock_paths = (candidate / _STAGING_LOCK, candidate / _GENERATION_LOCK)
        present_locks = [path for path in lock_paths if path.exists() or path.is_symlink()]
        if len(present_locks) > 1:
            logger.warning("retaining abandoned output stage with conflicting locks {}", candidate)
            continue
        if not present_locks:
            try:
                shutil.rmtree(candidate)
            except OSError as error:
                logger.warning("could not remove abandoned output stage {}: {}", candidate, error)
            continue
        owner_lock = present_locks[0]
        if owner_lock.is_symlink() or not owner_lock.is_file():
            logger.warning("retaining abandoned output stage with an invalid lock {}", candidate)
            continue
        with owner_lock.open("rb") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            try:
                shutil.rmtree(candidate)
            except OSError as error:
                logger.warning("could not remove abandoned output stage {}: {}", candidate, error)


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


@contextmanager
def _publisher_guard(out: Path) -> Iterator[None]:
    """Serialize stage lifecycle and publication for one public output."""
    out.parent.mkdir(parents=True, exist_ok=True)
    publish_lock = out.parent / f".{out.name}.kaleidoscope-publisher.lock"
    descriptor = os.open(publish_lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "a+b") as publisher:
        fcntl.flock(publisher, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(publisher, fcntl.LOCK_UN)


@contextmanager
def generation_stage(out: Path) -> Iterator[Path]:
    """Create an owner-leased sibling stage for atomic publication.

    Parameters
    ----------
    out : pathlib.Path
        Public managed output path whose sibling stage is being built.

    Yields
    ------
    pathlib.Path
        Empty stage directory. The lease remains exclusive until the context
        exits, including while :func:`publish_generation` renames the stage.
    """
    staged = out.parent / f".{out.name}.tmp-{uuid.uuid4().hex}"
    owner: BinaryIO | None = None
    with _publisher_guard(out):
        try:
            staged.mkdir(mode=0o700)
            owner = (staged / _STAGING_LOCK).open("x+b")
            fcntl.flock(owner, fcntl.LOCK_EX)
            owner.flush()
            os.fsync(owner.fileno())
        except BaseException:
            if owner is not None:
                owner.close()
            if staged.exists():
                shutil.rmtree(staged)
            raise
    assert owner is not None
    try:
        yield staged
    finally:
        fcntl.flock(owner, fcntl.LOCK_UN)
        owner.close()
        with _publisher_guard(out):
            if staged.exists():
                shutil.rmtree(staged)


def publish_generation(  # noqa: C901, PLR0912
    staged: Path,
    out: Path,
    *,
    generation_marker: str,
    expected_generation: Path | None = None,
) -> None:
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
    expected_generation : pathlib.Path or None, default=None
        Existing managed generation that must still be current when the
        publication lock is acquired.

    Raises
    ------
    ValueError
        If the staged or destination directory is unsafe to publish.
    """
    with _publisher_guard(out):
        staged_marker = staged / generation_marker
        if staged.is_symlink() or not staged.is_dir() or not staged_marker.is_file() or staged_marker.is_symlink():
            raise ValueError(f"staged output lacks generation marker {generation_marker!r}: {staged}")
        _cleanup_abandoned_stages(out, active_stage=staged)
        validate_output_path(out, generation_marker=generation_marker)
        if expected_generation is not None and (
            not out.is_symlink() or _managed_generation(out, generation_marker) != expected_generation
        ):
            raise RuntimeError(f"output generation changed during recalibration: {out}")
        if out.exists() and not out.is_symlink():
            out.rmdir()

        reader_lock = staged / _GENERATION_LOCK
        if reader_lock.exists() or reader_lock.is_symlink():
            raise ValueError(f"staged output contains reserved generation lock path: {reader_lock}")
        staging_lock = staged / _STAGING_LOCK
        if staging_lock.exists() or staging_lock.is_symlink():
            if staging_lock.is_symlink() or not staging_lock.is_file():
                raise ValueError(f"staged output contains an invalid staging lock path: {staging_lock}")
            staging_lock.rename(reader_lock)
        else:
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
            _fsync_directory(out.parent)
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
        for obsolete in _generation_candidates(out):
            if obsolete != current_generation:
                _cleanup_generation(obsolete, generation_marker=generation_marker)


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


def _empty_airr_null_scores() -> pd.DataFrame:
    return pd.DataFrame({column: pd.Series(dtype=dtype) for column, dtype in AIRR_NULL_SCORE_DTYPES.items()})


def _build_airr_null_scores(  # noqa: PLR0913
    records: list[AirrRecord],
    searcher: PeptideSearcher,
    psms: pd.DataFrame,
    competitions: pd.DataFrame,
    compatible: pd.DataFrame,
    sample: str,
    *,
    min_len: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    airr_targets = competitions.loc[
        competitions["competition_state"].eq("target") & competitions["calibration_pool"].eq("airr")
    ]
    target_counts = airr_targets["Sequence"].str.len().value_counts().sort_index()
    tested_lengths = sorted(int(length) for length in target_counts.index)
    source_sequences = tuple(sorted({normalize_il(record.sequence) for record in records}))
    permutable_source_sequences = sum(len(set(sequence)) >= 2 for sequence in source_sequences)
    blocked_spec_idx = set(
        compatible.loc[
            compatible["is_decoy"] | (~compatible["is_decoy"] & compatible["category"].eq("CDS")),
            "spec_idx",
        ]
    )
    eligible_psms = psms.loc[psms["Sequence"].str.len().ge(min_len) & ~psms["spec_idx"].isin(blocked_spec_idx)]
    summary: dict[str, object] = {
        "version": 2,
        "seed": AIRR_NULL_SEED,
        "replicates": AIRR_NULL_REPLICATES,
        "source_records": len(records),
        "distinct_source_sequences": len(source_sequences),
        "permutable_source_sequences": permutable_source_sequences,
        "eligible_spectra": len(eligible_psms),
        "replicates_searched": 0,
        "target_counts_by_length": {str(int(length)): int(count) for length, count in target_counts.items()},
        "tested_lengths": tested_lengths,
        "null_matches_by_length": {},
    }
    if not tested_lengths:
        return _empty_airr_null_scores(), summary
    null_plan = build_airr_null_plan(records)
    chunks: list[pd.DataFrame] = []
    matches_by_length: dict[int, int] = {}
    for replicate in range(AIRR_NULL_REPLICATES):
        null_realizations = airr_null_realizations(
            null_plan,
            searcher,
            replicate=replicate,
            seed=AIRR_NULL_SEED,
            min_len=min_len,
        )
        if not null_realizations.empty:
            null_compatible = compatible_realizations(eligible_psms, null_realizations)
            matched = null_compatible[["spec_idx", "Sequence", "Score"]].drop_duplicates("spec_idx").copy()
            if not matched.empty:
                matched.insert(0, "null_replicate", replicate)
                matched.insert(0, "sample", sample)
                chunks.append(matched)
                for length, count in matched["Sequence"].str.len().value_counts().items():
                    normalized_length = int(length)
                    matches_by_length[normalized_length] = matches_by_length.get(normalized_length, 0) + int(count)
        completed_replicates = replicate + 1
        if completed_replicates % 200 == 0 or completed_replicates == AIRR_NULL_REPLICATES:
            logger.info(
                "AIRR null progress: {}/{} fixed replicates; tested-length matches {}",
                completed_replicates,
                AIRR_NULL_REPLICATES,
                {length: matches_by_length.get(length, 0) for length in tested_lengths},
            )

    null_scores = pd.concat(chunks, ignore_index=True) if chunks else _empty_airr_null_scores()
    null_scores = null_scores.astype(AIRR_NULL_SCORE_DTYPES)
    null_scores = null_scores.sort_values(
        ["null_replicate", "spec_idx"],
        kind="stable",
    ).reset_index(drop=True)
    if null_scores.duplicated(["null_replicate", "spec_idx"]).any():
        raise RuntimeError("AIRR null search emitted duplicate spectrum matches within a replicate")

    reported_lengths = sorted(set(tested_lengths) | set(matches_by_length))
    summary.update(
        {
            "replicates_searched": AIRR_NULL_REPLICATES,
            "null_matches_by_length": {str(length): matches_by_length.get(length, 0) for length in reported_lengths},
        }
    )
    return null_scores, summary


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
        "version": 2,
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


_PARQUET_OUTPUT_NAMES = (
    "psm_results.parquet",
    "psm_mappings.parquet",
    "provenance.parquet",
    "airr_null_scores.parquet",
)
_CSV_OUTPUT_NAMES = (
    "peptide_candidates.csv",
    "mapping_summary.csv",
    "category_split.csv",
    "category_summary.csv",
)
_RUN_ARTIFACT_NAMES = frozenset((*_PARQUET_OUTPUT_NAMES, *_CSV_OUTPUT_NAMES))
_LEGACY_AIRR_NULL_MIN_MATCHES = 100


def _copy_verified_file(
    source: Path,
    destination: Path,
    expected_identity: dict[str, object],
) -> None:
    """Copy one regular artifact while preserving its bound byte identity."""
    if source.is_symlink() or not source.is_file() or _artifact_identity(source) != expected_identity:
        raise ValueError(f"preserved output changed after manifest verification: {source}")
    shutil.copy2(source, destination, follow_symlinks=False)
    if _artifact_identity(destination) != expected_identity:
        destination.unlink()
        raise ValueError(f"preserved output changed while it was copied: {source}")


def _publish_run_generation(  # noqa: PLR0913
    out: Path,
    *,
    psm_results: pd.DataFrame,
    psm_mappings: pd.DataFrame | Path,
    provenance: pd.DataFrame | Path,
    airr_null_scores: pd.DataFrame | Path,
    summary: pd.DataFrame,
    run_manifest: dict[str, object],
    preserved_identities: dict[str, dict[str, object]] | None = None,
    expected_generation: Path | None = None,
) -> None:
    """Write and atomically publish one complete run generation."""
    with generation_stage(out) as staged:
        parquet_outputs: dict[str, pd.DataFrame | Path] = {
            "psm_results.parquet": psm_results,
            "psm_mappings.parquet": psm_mappings,
            "provenance.parquet": provenance,
            "airr_null_scores.parquet": airr_null_scores,
        }
        for filename, payload in parquet_outputs.items():
            destination = staged / filename
            if isinstance(payload, Path):
                if preserved_identities is None or filename not in preserved_identities:
                    raise ValueError(f"preserved output lacks a bound identity: {filename}")
                _copy_verified_file(payload, destination, preserved_identities[filename])
            else:
                payload.to_parquet(destination, index=False)
        csv_outputs = {
            "peptide_candidates.csv": peptide_candidates(psm_results),
            "mapping_summary.csv": summary,
            "category_split.csv": category_public_personal(psm_results),
            "category_summary.csv": category_summary(
                psm_results,
                pd.read_parquet(psm_mappings) if isinstance(psm_mappings, Path) else psm_mappings,
                pd.read_parquet(provenance) if isinstance(provenance, Path) else provenance,
            ),
        }
        for filename, table in csv_outputs.items():
            table.to_csv(staged / filename, index=False)
        published_manifest = {**run_manifest}
        published_manifest["outputs"] = {
            filename: _artifact_identity(staged / filename) for filename in sorted(_RUN_ARTIFACT_NAMES)
        }
        (staged / "run_manifest.json").write_text(json.dumps(published_manifest, indent=2) + "\n")
        publish_generation(
            staged,
            out,
            generation_marker="run_manifest.json",
            expected_generation=expected_generation,
        )


def _verified_run_manifest(source: Path) -> dict[str, object]:
    """Load a run manifest after verifying every bound output artifact."""
    manifest_path = source / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required = {"version", "sample", "inputs", "search", "search_summary", "statistical_control", "outputs"}
    if not isinstance(manifest, dict) or set(manifest) != required or manifest.get("version") != 2:
        raise ValueError("run manifest has an unsupported schema")
    sample = manifest.get("sample")
    if not isinstance(sample, str) or not sample:
        raise ValueError("run manifest sample must be a non-empty string")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict) or set(outputs) != _RUN_ARTIFACT_NAMES:
        raise ValueError("run manifest output contract is incomplete")
    for filename, identity in outputs.items():
        artifact = source / filename
        if artifact.is_symlink() or not artifact.is_file() or identity != _artifact_identity(artifact):
            raise ValueError(f"published output does not match its run manifest: {filename}")
    return cast("dict[str, object]", manifest)


def _summary_count(summary: pd.DataFrame, metric: str) -> int:
    rows = summary.loc[summary["metric"].eq(metric), "count"]
    if len(rows) != 1:
        raise ValueError(f"mapping summary must contain exactly one {metric!r} row")
    value = pd.to_numeric(rows, errors="raise").iloc[0]
    if not np.isfinite(value) or int(value) != value or value < 0:
        raise ValueError(f"mapping summary metric {metric!r} must be a non-negative integer")
    return int(value)


def _legacy_statistical_control_contract(
    q_cutoff: float,
    *,
    score_population_complete: bool,
) -> dict[str, object]:
    """Build the one supported pre-sparse AIRR calibration contract."""
    return {
        "version": 8,
        "unit": "one rank-zero, supported-residue, length-valid AlphaNovo prediction per spec_idx",
        "candidate": "one composite unresolved realization set",
        "reported_score": "raw AlphaNovo score",
        "calibration_score": "raw AlphaNovo score",
        "target_decoy_collision": "no-call",
        "mixed_target_pool_routing": "CDS target to genomic; otherwise AIRR target to airr; retain every origin",
        "cross_pool_decoy": "no-call",
        "calibration_pools": ["genomic", "airr"],
        "pooling": "separate",
        "calibration_grouping": "pool and peptide length",
        "genomic_calibration": "CDS-anchored ECDF mixture against genomic decoys",
        "airr_calibration": "empirical target FDR against independent composition-preserving AIRR null repertoires",
        "airr_null_policy": {
            "seed": AIRR_NULL_SEED,
            "replicates": AIRR_NULL_REPLICATES,
            "minimum_matches_per_length": _LEGACY_AIRR_NULL_MIN_MATCHES,
        },
        "minimum_targets": MIN_CALIBRATION_TARGETS,
        "minimum_decoys": MIN_CALIBRATION_DECOYS,
        "minimum_target_decoy_auc_exclusive": 0.5,
        "target_decoy_alpha": CALIBRATION_ALPHA,
        "genomic_anchor_reference": "requires at least one CDS decoy and positive target-minus-decoy count",
        "genomic_uncertainty_method": "family-wise Bonferroni-DKW bands evaluated at every observed score",
        "genomic_mixture_target_fraction": "lower confidence bound",
        "finite_null_correction": "one null match before projection to one target search space",
        "invalid_calibration": "Q=NA and rejected",
        "incomplete_score_population": "Q=NA and rejected",
        "acceptance_rule": "target and calibration_valid and Q <= q_cutoff",
        "q_cutoff": q_cutoff,
        "post_calibration_score_gate": False,
        "score_population_complete": score_population_complete,
    }


def _validated_recalibration_statistical_control(
    value: object,
    q_cutoff: float,
) -> dict[str, object]:
    """Require an exact compatible legacy or current statistical contract."""
    if not isinstance(value, dict):
        raise TypeError("run manifest statistical control must be an object")
    contract = cast("dict[str, object]", value)
    complete = contract.get("score_population_complete")
    if not isinstance(complete, bool):
        raise TypeError("run manifest score population completeness marker must be boolean")
    version = contract.get("version")
    if version == 8:
        expected = _legacy_statistical_control_contract(
            q_cutoff,
            score_population_complete=complete,
        )
    elif version == 9:
        expected = statistical_control_contract(
            q_cutoff,
            score_population_complete=complete,
        )
    else:
        raise ValueError("run manifest has an unsupported statistical control version")
    if contract != expected:
        raise ValueError("run manifest statistical control disagrees with the supported contract")
    return contract


def _validated_recalibration_search(value: object, *, airr_assayed: bool) -> dict[str, object]:
    """Require the search semantics used by compatible stored PSM tables."""
    if not isinstance(value, dict):
        raise TypeError("run manifest search contract must be an object")
    contract = cast("dict[str, object]", value)
    required = {
        "source_sequence_search",
        "fragment_sequence_search",
        "mass_equivalent_search",
        "mass_equivalent_substitution_budget",
        "bag_order_search",
        "bag_min_seed",
        "min_len",
        "ig_min_len",
        "max_len",
    }
    if set(contract) != required:
        raise ValueError("run manifest search contract has unexpected or missing fields")
    if (
        contract["source_sequence_search"] != "exact after I/L canonicalization"
        or contract["fragment_sequence_search"] != "exact spectrum-selected realization before bag seed gating"
        or contract["mass_equivalent_search"] != "at most one substitution across the full peptide"
        or contract["mass_equivalent_substitution_budget"] != 1
        or contract["bag_order_search"] != "threshold controlled"
    ):
        raise ValueError("run manifest has unsupported search semantics")
    bounds = (contract["bag_min_seed"], contract["min_len"], contract["ig_min_len"], contract["max_len"])
    if any(isinstance(bound, bool) or not isinstance(bound, int) for bound in bounds):
        raise TypeError("run manifest search bounds must be integers")
    bag_min_seed, min_len, ig_min_len, max_len = cast("tuple[int, int, int, int]", bounds)
    if (
        bag_min_seed < 3
        or min_len < 1
        or max_len < min_len
        or ig_min_len < 9
        or (airr_assayed and ig_min_len > max_len)
    ):
        raise ValueError("run manifest has invalid search bounds")
    return contract


def _summary_q_cutoff(summary: pd.DataFrame) -> float:
    values = pd.to_numeric(summary["q_cutoff"], errors="raise").to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all() or not np.all(values == values[0]):
        raise ValueError("mapping summary must contain one finite q_cutoff")
    return float(values[0])


def _manifest_length_counts(value: object, *, field: str) -> dict[int, int]:
    if not isinstance(value, dict):
        raise TypeError(f"AIRR null {field} must be an object")
    counts: dict[int, int] = {}
    for raw_length, count in value.items():
        if (
            not isinstance(raw_length, str)
            or not raw_length.isdecimal()
            or str(int(raw_length)) != raw_length
            or not isinstance(count, int)
            or isinstance(count, bool)
            or count < 0
        ):
            raise ValueError(f"AIRR null {field} contains an invalid length count")
        counts[int(raw_length)] = count
    return counts


def _manifest_length_list(value: object, *, field: str) -> list[int]:
    if (
        not isinstance(value, list)
        or any(not isinstance(length, int) or isinstance(length, bool) or length < 1 for length in value)
        or value != sorted(set(value))
    ):
        raise ValueError(f"AIRR null {field} must be sorted unique positive integers")
    return cast("list[int]", value)


def _validated_airr_input_selection(value: object) -> dict[str, int]:
    """Validate the AIRR row-selection audit used by a fixed null."""
    required = {
        "version",
        "input_rows",
        "excluded_nonproductive",
        "excluded_non_ig_locus",
        "excluded_empty_or_stop_sequence",
        "excluded_missing_junction",
        "excluded_inconsistent_junction",
        "excluded_missing_vj_calls",
        "excluded_missing_record_id",
        "retained_records",
    }
    if not isinstance(value, dict) or set(value) != required or value.get("version") != 2:
        raise ValueError("run manifest has an invalid AIRR input-selection summary")
    summary = cast("dict[str, int]", value)
    count_fields = required - {"version"}
    if any(
        not isinstance(summary[field], int) or isinstance(summary[field], bool) or summary[field] < 0
        for field in count_fields
    ):
        raise ValueError("AIRR input-selection counts must be non-negative integers")
    if summary["input_rows"] != summary["retained_records"] + sum(
        summary[field] for field in count_fields - {"input_rows", "retained_records"}
    ):
        raise ValueError("AIRR input-selection counts are inconsistent")
    return summary


def _sparse_airr_null_summary(  # noqa: C901, PLR0912, PLR0913, PLR0915
    sample: str,
    psm_results: pd.DataFrame,
    psm_mappings: pd.DataFrame,
    provenance: pd.DataFrame,
    null_scores: pd.DataFrame,
    prior_summary: object,
    *,
    airr_assayed: bool,
    ig_min_len: int,
    expected_source_records: int | None,
) -> dict[str, object] | None:
    """Upgrade a completed fixed-null search to the sparse-calibration schema."""
    observed_dtypes = {column: str(dtype) for column, dtype in null_scores.dtypes.items()}
    if list(null_scores.columns) != list(AIRR_NULL_SCORE_DTYPES) or observed_dtypes != AIRR_NULL_SCORE_DTYPES:
        raise ValueError("AIRR null scores have an invalid schema")
    if (
        null_scores["null_replicate"].lt(0).any()
        or null_scores["null_replicate"].ge(AIRR_NULL_REPLICATES).any()
        or null_scores["spec_idx"].lt(0).any()
        or null_scores.duplicated(["null_replicate", "spec_idx"]).any()
        or null_scores["Sequence"].isna().any()
        or not all(isinstance(value, str) and bool(value) for value in null_scores["Sequence"])
        or not np.isfinite(null_scores["Score"].to_numpy(dtype=float)).all()
    ):
        raise ValueError("AIRR null scores contain invalid replicate, spectrum, sequence, or score values")
    if not null_scores.empty and set(null_scores["sample"]) != {sample}:
        raise ValueError("AIRR null score sample does not match the run manifest")
    airr_targets = psm_results.loc[
        psm_results["competition_state"].eq("target") & psm_results["calibration_pool"].eq("airr")
    ]
    target_counts = {
        int(length): int(count) for length, count in airr_targets["Sequence"].str.len().value_counts().items()
    }
    if not airr_assayed:
        if prior_summary is not None or target_counts or not null_scores.empty:
            raise ValueError("run without an AIRR assay contains AIRR targets or null evidence")
        return None
    if prior_summary is None:
        raise ValueError("AIRR-assayed run is missing its AIRR null summary")
    if expected_source_records is None:
        raise ValueError("AIRR-assayed run is missing its retained-record count")
    if not isinstance(prior_summary, dict):
        raise TypeError("AIRR null summary must be an object")
    version = prior_summary.get("version")
    if version not in {1, 2}:
        raise ValueError("AIRR null summary has an unsupported schema version")
    base_fields = {
        "version",
        "seed",
        "replicates",
        "source_records",
        "distinct_source_sequences",
        "permutable_source_sequences",
        "eligible_spectra",
        "replicates_searched",
        "target_counts_by_length",
        "tested_lengths",
        "null_matches_by_length",
    }
    expected_fields = (
        base_fields | {"minimum_matches_per_length", "supported_lengths", "unsupported_lengths"}
        if version == 1
        else base_fields
    )
    if set(prior_summary) != expected_fields:
        raise ValueError("AIRR null summary has unexpected or missing fields")
    if (
        prior_summary.get("seed") != AIRR_NULL_SEED
        or prior_summary.get("replicates") != AIRR_NULL_REPLICATES
        or (version == 1 and prior_summary.get("minimum_matches_per_length") != _LEGACY_AIRR_NULL_MIN_MATCHES)
    ):
        raise ValueError("AIRR null summary has an unsupported fixed-null policy")
    count_fields = (
        "source_records",
        "distinct_source_sequences",
        "permutable_source_sequences",
        "eligible_spectra",
        "replicates_searched",
    )
    counts: dict[str, int] = {}
    for field in count_fields:
        value = prior_summary.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"AIRR null summary {field} must be a non-negative integer")
        counts[field] = value
    if (
        not counts["source_records"] >= counts["distinct_source_sequences"] >= counts["permutable_source_sequences"]
        or counts["source_records"] != expected_source_records
    ):
        raise ValueError("AIRR null source counts are inconsistent")
    if target_counts and (
        counts["permutable_source_sequences"] == 0
        or counts["distinct_source_sequences"] != counts["permutable_source_sequences"]
    ):
        raise ValueError("AIRR null search lacks a nonempty canonical equal-cardinality source")

    required_mapping_columns = {"spec_idx", "mapping_id"}
    required_provenance_columns = {"mapping_id", "category"}
    if (
        not required_mapping_columns.issubset(psm_mappings)
        or not required_provenance_columns.issubset(provenance)
        or provenance["mapping_id"].duplicated().any()
        or psm_results["spec_idx"].duplicated().any()
    ):
        raise ValueError("stored mapping evidence cannot identify AIRR null-eligible spectra")
    evidence = psm_mappings.loc[:, ["spec_idx", "mapping_id"]].merge(
        provenance.loc[:, ["mapping_id", "category"]],
        on="mapping_id",
        how="left",
        validate="many_to_one",
    )
    if evidence["category"].isna().any():
        raise ValueError("stored PSM mappings reference missing provenance")
    cds_spec_idx = set(evidence.loc[evidence["category"].eq("CDS"), "spec_idx"])
    eligible_psms = psm_results.loc[
        ~psm_results["has_decoy"]
        & ~psm_results["spec_idx"].isin(cds_spec_idx)
        & psm_results["Sequence"].str.len().ge(ig_min_len)
    ]
    if len(eligible_psms) != counts["eligible_spectra"]:
        raise ValueError("AIRR null eligible spectrum count disagrees with the prior summary")
    eligible_by_spec = eligible_psms.set_index("spec_idx")
    if not set(airr_targets["spec_idx"]).issubset(eligible_by_spec.index):
        raise ValueError("AIRR targets were not included in the fixed-null search population")
    if not set(null_scores["spec_idx"]).issubset(eligible_by_spec.index):
        raise ValueError("AIRR null scores reference ineligible spectrum identifiers")
    if (
        not null_scores.empty
        and not null_scores["spec_idx"].map(eligible_by_spec["Sequence"]).eq(null_scores["Sequence"]).all()
    ):
        raise ValueError("AIRR null score sequences disagree with raw PSM results")
    if not null_scores.empty and not np.array_equal(
        null_scores["spec_idx"].map(eligible_by_spec["Score"]).to_numpy(dtype=float),
        null_scores["Score"].to_numpy(dtype=float),
    ):
        raise ValueError("AIRR null scores disagree with raw PSM scores")

    prior_targets = _manifest_length_counts(prior_summary.get("target_counts_by_length"), field="target counts")
    if prior_targets != target_counts:
        raise ValueError("AIRR target counts disagree with the prior fixed-null summary")
    observed_matches = {
        int(length): int(count) for length, count in null_scores["Sequence"].str.len().value_counts().items()
    }
    prior_matches = _manifest_length_counts(prior_summary.get("null_matches_by_length"), field="match counts")
    if {length: count for length, count in prior_matches.items() if count > 0} != observed_matches:
        raise ValueError("AIRR null scores disagree with the prior fixed-null summary")
    prior_tested = _manifest_length_list(prior_summary.get("tested_lengths"), field="tested lengths")
    if version == 1:
        supported = _manifest_length_list(prior_summary.get("supported_lengths"), field="supported lengths")
        unsupported = _manifest_length_list(prior_summary.get("unsupported_lengths"), field="unsupported lengths")
        expected_tested = sorted(length for length, count in prior_targets.items() if count >= MIN_CALIBRATION_TARGETS)
        expected_supported = sorted(
            length for length in expected_tested if prior_matches.get(length, 0) >= _LEGACY_AIRR_NULL_MIN_MATCHES
        )
        expected_unsupported = sorted(set(expected_tested) - set(expected_supported))
        if (
            prior_tested != expected_tested
            or set(prior_matches) != set(expected_tested)
            or supported != expected_supported
            or unsupported != expected_unsupported
        ):
            raise ValueError("legacy AIRR null tested-length summary is inconsistent")
    elif (
        prior_tested != sorted(target_counts)
        or not set(prior_tested).issubset(prior_matches)
        or any(count == 0 and length not in prior_tested for length, count in prior_matches.items())
    ):
        raise ValueError("AIRR null tested-length summary is inconsistent")
    expected_replicates = AIRR_NULL_REPLICATES if target_counts else 0
    if counts["replicates_searched"] != expected_replicates:
        raise ValueError(
            "stored AIRR null search lacks the complete fixed replicate set; rerun the AIRR null search before recalibration"
        )
    if not target_counts and (prior_matches or not null_scores.empty):
        raise ValueError("AIRR null matches exist although no AIRR target length was tested")
    reported_lengths = sorted(set(target_counts) | set(observed_matches))
    return {
        "version": 2,
        "seed": AIRR_NULL_SEED,
        "replicates": AIRR_NULL_REPLICATES,
        "source_records": counts["source_records"],
        "distinct_source_sequences": counts["distinct_source_sequences"],
        "permutable_source_sequences": counts["permutable_source_sequences"],
        "eligible_spectra": counts["eligible_spectra"],
        "replicates_searched": counts["replicates_searched"],
        "target_counts_by_length": {str(length): target_counts[length] for length in sorted(target_counts)},
        "tested_lengths": sorted(target_counts),
        "null_matches_by_length": {str(length): observed_matches.get(length, 0) for length in reported_lengths},
    }


def _recalibrated_mapping_summary(  # noqa: PLR0913
    psm_results: pd.DataFrame,
    psm_mappings: pd.DataFrame,
    provenance: pd.DataFrame,
    prior_summary: pd.DataFrame,
    search: dict[str, object],
    search_summary: dict[str, object],
    airr_null_summary: dict[str, object] | None,
    q_cutoff: float,
) -> pd.DataFrame:
    summary = mapping_summary(
        psm_results,
        raw_n=_summary_count(prior_summary, "input_prediction_rows"),
        rank0_n=_summary_count(prior_summary, "rank0_psms"),
        q_cutoff=q_cutoff,
    )
    summary.loc[len(summary)] = (
        "unsupported_sequence_psms",
        _summary_count(prior_summary, "unsupported_sequence_psms"),
        q_cutoff,
    )
    summary = pd.concat(
        [summary, mapping_location_summary(psm_results, psm_mappings, provenance, q_cutoff)],
        ignore_index=True,
    )
    bag_min_seed = search.get("bag_min_seed")
    genomic_summary = search_summary.get("genomic")
    if (
        not isinstance(bag_min_seed, int)
        or isinstance(bag_min_seed, bool)
        or not isinstance(genomic_summary, dict)
        or any(
            not isinstance(metric, str) or not isinstance(value, int) or isinstance(value, bool) or value < 0
            for metric, value in genomic_summary.items()
        )
    ):
        raise ValueError("run manifest contains invalid genomic search metrics")
    summary = _append_search_metrics(summary, cast("dict[str, int]", genomic_summary), bag_min_seed)
    airr_input_selection = search_summary.get("airr_input_selection")
    airr_search_summary = search_summary.get("airr")
    if (airr_input_selection is None) != (airr_search_summary is None):
        raise ValueError("run manifest contains incomplete AIRR search metrics")
    if airr_input_selection is not None:
        if not isinstance(airr_input_selection, dict) or not isinstance(airr_search_summary, dict):
            raise TypeError("run manifest AIRR search metrics must be objects")
        settings = summary.loc[0, ["q_cutoff"]].to_dict()
        airr_metrics = {
            **{f"airr_input_{name}": value for name, value in airr_input_selection.items() if name != "version"},
            **{f"airr_search_{name}": value for name, value in airr_search_summary.items()},
        }
        if airr_null_summary is not None:
            airr_metrics.update(airr_null_summary_metrics(airr_null_summary))
        summary = pd.concat(
            [
                summary,
                pd.DataFrame(
                    [{"metric": metric, "count": value, **settings} for metric, value in airr_metrics.items()]
                ),
            ],
            ignore_index=True,
        )
    return summary


def recalibrate_generation(out_dir: str) -> Path:
    """Recompute calibration and deliverables from one completed run generation.

    The immutable search artifacts and raw AlphaNovo scores are reused. A new
    generation is published atomically; the reference, genomic, and AIRR
    searches are not rerun.

    Parameters
    ----------
    out_dir : str
        Managed per-sample Kaleidoscope output path.

    Returns
    -------
    pathlib.Path
        Updated managed output path.
    """
    out = Path(out_dir)
    if not out.is_symlink():
        raise ValueError("recalibration requires a managed Kaleidoscope output symlink")
    with _recalibration_reader(out) as source:
        run_manifest = _verified_run_manifest(source)
        sample = cast("str", run_manifest["sample"])
        prior_summary = pd.read_csv(source / "mapping_summary.csv")
        q_cutoff = _summary_q_cutoff(prior_summary)
        psm_results = pd.read_parquet(source / "psm_results.parquet")
        if len(psm_results) and set(psm_results["sample"]) != {sample}:
            raise ValueError("PSM result sample does not match the run manifest")
        psm_mappings = pd.read_parquet(source / "psm_mappings.parquet")
        provenance = pd.read_parquet(source / "provenance.parquet")
        airr_null_scores = pd.read_parquet(source / "airr_null_scores.parquet")
        search_summary = run_manifest.get("search_summary")
        if not isinstance(search_summary, dict) or set(search_summary) != {
            "genomic",
            "airr",
            "airr_input_selection",
            "airr_null",
        }:
            raise ValueError("run manifest has an invalid search summary")
        inputs = run_manifest.get("inputs")
        if not isinstance(inputs, dict) or "ig_airr" not in inputs:
            raise ValueError("run manifest has invalid input identities")
        airr_assayed = inputs["ig_airr"] is not None
        search = _validated_recalibration_search(
            run_manifest.get("search"),
            airr_assayed=airr_assayed,
        )
        statistical_control = _validated_recalibration_statistical_control(
            run_manifest.get("statistical_control"),
            q_cutoff,
        )
        if airr_assayed:
            if not isinstance(inputs["ig_airr"], dict) or not isinstance(search_summary["airr"], dict):
                raise ValueError("AIRR-assayed run is missing its source or search summary")
            input_selection = _validated_airr_input_selection(search_summary["airr_input_selection"])
            expected_source_records = input_selection["retained_records"]
        else:
            if (
                search_summary["airr"] is not None
                or search_summary["airr_input_selection"] is not None
                or search_summary["airr_null"] is not None
            ):
                raise ValueError("run without an AIRR assay contains AIRR search metadata")
            expected_source_records = None
        sparse_null_summary = _sparse_airr_null_summary(
            sample,
            psm_results,
            psm_mappings,
            provenance,
            airr_null_scores,
            search_summary["airr_null"],
            airr_assayed=airr_assayed,
            ig_min_len=cast("int", search["ig_min_len"]),
            expected_source_records=expected_source_records,
        )
        recalibrated = calibrate_competition_table(
            psm_results,
            q_cutoff,
            score_population_complete=cast("bool", statistical_control["score_population_complete"]),
            airr_null_scores=airr_null_scores if sparse_null_summary is not None else None,
            airr_null_replicates=(
                cast("int", sparse_null_summary["replicates_searched"]) if sparse_null_summary is not None else 0
            ),
        )
        recalibrated = cast_psm_result_schema(recalibrated)
        updated_search_summary = {**search_summary, "airr_null": sparse_null_summary}
        summary = _recalibrated_mapping_summary(
            recalibrated,
            psm_mappings,
            provenance,
            prior_summary,
            search,
            updated_search_summary,
            sparse_null_summary,
            q_cutoff,
        )
        updated_manifest = {
            **run_manifest,
            "search_summary": updated_search_summary,
            "statistical_control": statistical_control_contract(
                q_cutoff,
                score_population_complete=cast("bool", statistical_control["score_population_complete"]),
            ),
        }
        _publish_run_generation(
            out,
            psm_results=recalibrated,
            psm_mappings=source / "psm_mappings.parquet",
            provenance=source / "provenance.parquet",
            airr_null_scores=source / "airr_null_scores.parquet",
            summary=summary,
            run_manifest=updated_manifest,
            preserved_identities=cast(
                "dict[str, dict[str, object]]",
                run_manifest["outputs"],
            ),
            expected_generation=source,
        )
    logger.info(
        "recalibrated {} spectrum competitions ({} accepted) without rerunning searches in {}",
        len(recalibrated),
        int(recalibrated["accepted"].sum()),
        out,
    )
    return out


def run_pipeline(  # noqa: C901, PLR0913, PLR0915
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

    Genomic competitions use the CDS-anchored mixture null. AIRR targets use
    repeated composition-preserving repertoire nulls. Each ``spec_idx``
    contributes at most one row to one calibration pool; unresolved realization
    sets remain composite, and target/decoy collisions are rejected.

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
        Minimum AIRR source peptide and realized target/null sequence length.
        Values below nine are rejected because shorter repertoire matches are
        composition-dominated under the validated cohort null.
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
    if (
        not isinstance(ig_min_len, int)
        or isinstance(ig_min_len, bool)
        or ig_min_len < 9
        or (ig_airr is not None and ig_min_len > max_len)
    ):
        raise ValueError("ig_min_len must be at least 9 and no greater than max_len when AIRR is assayed")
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
    airr_records: list[AirrRecord] | None = None
    airr_null_scores = _empty_airr_null_scores()
    airr_null_summary: dict[str, object] | None = None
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
        genomic_search_summary = asdict(searcher.summary)
        del exons, fragment_sequences, gtf_idx, protected_residues, queries, query_scores, ref, searcher
        if airr_source is not None:
            logger.info("searching optional AIRR target track at source and realized length >= {}", ig_min_len)
            airr_psms = psms.loc[psms["Sequence"].str.len().ge(max(min_len, ig_min_len))]
            airr_queries, airr_scores, airr_fragments, airr_protected_residues = search_inputs(airr_psms)
            airr_searcher = PeptideSearcher(
                airr_queries,
                fragment_sequences=airr_fragments,
                protected_residues=airr_protected_residues,
                bag_min_seed=bag_min_seed,
            )
            airr_records, parsed_airr_identity, airr_input_selection = read_airr_with_selection(airr_source)
            if any(parsed_airr_identity[name] != airr_identity[name] for name in ("sha256", "size")):
                raise RuntimeError("AIRR source changed between snapshot validation and parsing")
            airr_provenance, airr_realizations = map_airr_records(
                airr_records,
                airr_searcher,
                airr_scores,
                sample,
                min_len=ig_min_len,
            )
            airr_search_summary = asdict(airr_searcher.summary)
            provenance = collapse_match_modes(pd.concat([provenance, airr_provenance], ignore_index=True))
            realizations = collapse_match_modes(pd.concat([realizations, airr_realizations], ignore_index=True))

    _attach_variant_display_ids(provenance, small)
    del small
    provenance = add_mapping_ids(provenance)
    competition_psms = psms.drop(columns="ProtectedResidues")
    competitions, compatible = build_competition_table(
        competition_psms,
        realizations,
    )
    del realizations
    if airr_records is not None and airr_searcher is not None:
        airr_null_scores, airr_null_summary = _build_airr_null_scores(
            airr_records,
            airr_searcher,
            competition_psms,
            competitions,
            compatible,
            sample,
            min_len=ig_min_len,
        )
    psm_results = calibrate_competition_table(
        competitions,
        q_cutoff,
        score_population_complete=score_population_complete,
        airr_null_scores=airr_null_scores if airr_records is not None else None,
        airr_null_replicates=(int(airr_null_summary["replicates_searched"]) if airr_null_summary is not None else 0),
    )
    psm_mappings = build_psm_mapping_links(compatible, provenance)
    del compatible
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
    summary = _append_search_metrics(summary, genomic_search_summary, bag_min_seed)
    if airr_input_selection is not None and airr_search_summary is not None:
        settings = summary.loc[0, ["q_cutoff"]].to_dict()
        airr_metrics = {
            **{f"airr_input_{name}": value for name, value in airr_input_selection.items() if name != "version"},
            **{f"airr_search_{name}": value for name, value in airr_search_summary.items()},
        }
        if airr_null_summary is not None:
            airr_metrics.update(airr_null_summary_metrics(airr_null_summary))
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
        "airr_null": airr_null_summary,
    }
    run_manifest = _run_manifest(
        sample,
        input_contract,
        search_contract,
        search_summary,
        q_cutoff,
        score_population_complete=score_population_complete,
    )
    _publish_run_generation(
        out,
        psm_results=psm_results,
        psm_mappings=psm_mappings,
        provenance=provenance,
        airr_null_scores=airr_null_scores,
        summary=summary,
        run_manifest=run_manifest,
    )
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
    ig_min_len: int = typer.Option(9, min=9, help="minimum AIRR source and realized target/null length"),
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


@app.command("recalibrate")
def recalibrate_cmd(
    out_dir: str = typer.Option(..., help="managed per-sample output path to recalibrate in place"),
) -> None:
    """Recompute FDR and deliverables without rerunning searches."""
    recalibrate_generation(out_dir)


def main() -> None:
    """Run the Kaleidoscope command-line interface."""
    app()


if __name__ == "__main__":
    main()
