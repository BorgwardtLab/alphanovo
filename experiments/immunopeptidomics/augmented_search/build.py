"""Build one AlphaNovo-extended FASTA for every PXD006939 DDA run."""

import hashlib
import json
import os
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphanovo.cli.extend_fasta import FilterOptions, extend_fasta
from alphanovo.tokenizers import Alphabet
from alphanovo.utils import prediction_speclib_writer as speclib_writer
from alphanovo.utils.data import Results
from alphanovo.utils.data_tensors import coerce_token_sequences
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.peptides import normalize_peptide_sequence

IMMUNO_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics")
# The bundle root is named explicitly rather than derived from __file__: this script lives in the
# repository while its manifest, per-run FASTAs and audit live on the pool beside the search that
# consumes them. Deriving it from the source location would write build artifacts into the worktree.
OUTPUT_ROOT = IMMUNO_ROOT / "pxd006939_alphanovo_per_run_fasta"
REFERENCE_FASTA = IMMUNO_ROOT / "searches/pxd006939_repro/db/chong2018_uniprot_sp_isoforms_plus_contam.fasta"
# Which AlphaNovo arm this bundle describes. Every appended record comes from these predictions, so
# this name is the bundle's provenance: changing it invalidates the FASTAs, the search that pins them
# by digest, and the figure that reads the search. Archive the existing bundle before rebuilding.
PREDICTION_DIR_NAME = "predictions_alphanovo_joint_bidirectional"
CLASS_ROOTS = {
    "hla1": IMMUNO_ROOT / "pxd6939_hla1_bench",
    "hla2": IMMUNO_ROOT / "pxd6939_bench",
}
EXPECTED_RUN_COUNTS = {"hla1": 51, "hla2": 40}
BUILD_VERSION = 2
HASH_CHUNK_BYTES = 1024 * 1024
MANIFEST_COLUMNS = [
    "line",
    "hla_class",
    "rawbase",
    "prediction_csv",
    "source_hdf",
    "raw_file",
    "reference_fasta",
    "output_fasta",
    "summary_json",
]
FILTER_SETTINGS = {
    "score_filter": None,
    "use_anchor_bags": True,
    "mass_equiv": True,
    "require_full_coverage": False,
    "remove_precursor_penalty": False,
    "substring_collapse": True,
    "il_normalization": True,
    "fragment_base_types": None,
    "max_fragment_charge": 2,
    "max_anchor_bag_length": 50,
    "fragment_intensity_threshold": 0.0,
}


@dataclass(frozen=True, slots=True)
class AuditContext:
    reference_size: int
    reference_sha256: str
    reference_records: int
    rehash: bool


@dataclass(frozen=True, slots=True)
class AuditedRun:
    filter_stats: dict[str, int]
    input_counts: dict[str, int]
    output_bytes: int
    output_records: int


app = typer.Typer(add_completion=False)


def _write_text_atomic(path: Path, text: str) -> None:
    """Write text through a same-directory temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    """Hash a file with a loop bounded by its observed byte size."""
    size_bytes = path.stat().st_size
    chunk_count = (size_bytes + HASH_CHUNK_BYTES - 1) // HASH_CHUNK_BYTES
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for _ in range(chunk_count):
            block = handle.read(HASH_CHUNK_BYTES)
            if not block:
                raise OSError(f"{path} ended before its stated size of {size_bytes} bytes")
            digest.update(block)
        if handle.read(1):
            raise OSError(f"{path} grew while it was being hashed")
    return digest.hexdigest()


def _sha256_prefix(path: Path, size_bytes: int) -> str:
    """Hash exactly the first ``size_bytes`` bytes of a file."""
    if size_bytes < 0 or path.stat().st_size < size_bytes:
        raise ValueError(f"{path} is shorter than the requested {size_bytes}-byte prefix")
    digest = hashlib.sha256()
    remaining = size_bytes
    chunk_count = (size_bytes + HASH_CHUNK_BYTES - 1) // HASH_CHUNK_BYTES
    with path.open("rb") as handle:
        for _ in range(chunk_count):
            read_size = min(HASH_CHUNK_BYTES, remaining)
            block = handle.read(read_size)
            if len(block) != read_size:
                raise OSError(f"{path} ended while hashing its {size_bytes}-byte prefix")
            digest.update(block)
            remaining -= read_size
    if remaining != 0:
        raise AssertionError(f"{path}: prefix hash left {remaining} bytes unread")
    return digest.hexdigest()


def _fasta_record_count(path: Path) -> int:
    """Count FASTA records without materializing the file."""
    with path.open("rb") as handle:
        return sum(line.startswith(b">") for line in handle)


def _manifest_rows() -> list[dict[str, str | int]]:
    """Resolve and validate every per-run input/output mapping."""
    rows: list[dict[str, str | int]] = []
    for hla_class, benchmark_root in CLASS_ROOTS.items():
        predictions = sorted((benchmark_root / PREDICTION_DIR_NAME).glob("*_predictions.csv"))
        expected_count = EXPECTED_RUN_COUNTS[hla_class]
        if len(predictions) != expected_count:
            raise ValueError(f"{hla_class}: expected {expected_count} predictions, found {len(predictions)}")
        for prediction_path in predictions:
            rawbase = prediction_path.name.removesuffix("_predictions.csv")
            hdf_path = benchmark_root / "hdf" / f"{rawbase}.hdf"
            raw_path = IMMUNO_ROOT / "PXD006939" / f"{rawbase}.raw"
            output_path = OUTPUT_ROOT / "fasta" / hla_class / f"{rawbase}.fasta"
            summary_path = OUTPUT_ROOT / "summary" / hla_class / f"{rawbase}.json"
            for source_path in (prediction_path, hdf_path, raw_path, REFERENCE_FASTA):
                if not source_path.is_file():
                    raise FileNotFoundError(source_path)
            rows.append(
                {
                    "line": len(rows) + 1,
                    "hla_class": hla_class,
                    "rawbase": rawbase,
                    "prediction_csv": str(prediction_path),
                    "source_hdf": str(hdf_path),
                    "raw_file": str(raw_path),
                    "reference_fasta": str(REFERENCE_FASTA),
                    "output_fasta": str(output_path),
                    "summary_json": str(summary_path),
                }
            )
    rawbases = [str(row["rawbase"]) for row in rows]
    if len(rawbases) != len(set(rawbases)):
        raise ValueError("rawbase names are not unique across HLA classes")
    return rows


def _read_manifest(path: Path) -> pd.DataFrame:
    """Read a manifest and enforce its exact schema and line numbering."""
    frame = pd.read_csv(path, sep="\t")
    if frame.columns.tolist() != MANIFEST_COLUMNS:
        raise ValueError(f"unexpected manifest columns: {frame.columns.tolist()}")
    expected_lines = list(range(1, len(frame) + 1))
    if frame["line"].astype(int).tolist() != expected_lines:
        raise ValueError("manifest line column is not contiguous and one-based")
    if frame["rawbase"].duplicated().any():
        raise ValueError("manifest contains duplicate rawbase values")
    return frame


def _decode_text(value: object) -> str:
    """Decode byte-valued alphabase columns and preserve ordinary strings."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _enrich_predictions(prediction_path: Path, hdf_path: Path) -> pd.DataFrame:
    """Regenerate each prediction's anchor-bag representation from its source spectrum."""
    predictions = pd.read_csv(prediction_path)
    required = {
        "spec_idx",
        "beam_rank",
        "peptide_prediction",
        "peptide_prediction_detokenized",
        "peptide_prediction_detokenized_unmodified",
        "score",
    }
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"{prediction_path} lacks columns: {sorted(missing)}")
    if predictions["spec_idx"].duplicated().any():
        raise ValueError(f"{prediction_path} contains duplicate spec_idx values")
    if not predictions["beam_rank"].eq(0).all():
        raise ValueError(f"{prediction_path} contains non-top-beam predictions")
    predictions["peptide_prediction"] = coerce_token_sequences(predictions["peptide_prediction"])

    source_library = SpecLibFlat()
    source_library.load_hdf(str(hdf_path))
    source_precursor, source_fragment = speclib_writer._prepare_source_tables(source_library)
    prepared = speclib_writer._prepare_predictions_table(
        Results(metrics=None, predictions=predictions),
        Alphabet(),
    )
    if prepared is None:
        raise ValueError(f"{prediction_path} produced no enrichable predictions")
    joined = speclib_writer._attach_source_metadata(prepared, source_precursor)
    joined, fragment_df = speclib_writer._reindex_fragment_data(
        joined,
        source_precursor,
        source_fragment,
    )
    joined = speclib_writer._finalize_precursor_table(joined)
    enriched = speclib_writer._build_enriched_library(
        joined,
        fragment_df,
        source_library,
        speclib_writer.FragmentConfig(base_fragment_types=None, max_fragment_charge=2),
    )

    bags = enriched.precursor_df[["spec_idx", "sequence", "sequence_with_bags"]].copy()
    bags.rename(columns={"sequence": "decoded_sequence"}, inplace=True)
    bags["spec_idx"] = pd.to_numeric(bags["spec_idx"], errors="raise").astype(int)
    if bags["spec_idx"].duplicated().any():
        raise ValueError(f"{prediction_path} produced duplicate anchor bags")
    bags["decoded_sequence"] = bags["decoded_sequence"].map(_decode_text)
    bags["sequence_with_bags"] = bags["sequence_with_bags"].map(_decode_text)

    columns = [
        "spec_idx",
        "peptide_prediction_detokenized_unmodified",
        "peptide_prediction_detokenized",
        "score",
    ]
    extension_input = predictions[columns].merge(bags, on="spec_idx", how="left", validate="one_to_one")
    sequences = extension_input["peptide_prediction_detokenized_unmodified"].astype(str)
    valid = sequences.str.fullmatch(r"[A-Z]+")
    bag_eligible = valid & sequences.str.len().le(50)
    missing_bags = bag_eligible & extension_input["sequence_with_bags"].isna()
    if missing_bags.any():
        raise ValueError(
            f"{prediction_path} has {int(missing_bags.sum())} bag-eligible predictions without anchor bags"
        )
    comparable = extension_input.loc[
        bag_eligible,
        ["peptide_prediction_detokenized_unmodified", "decoded_sequence"],
    ]
    expected = comparable["peptide_prediction_detokenized_unmodified"].map(normalize_peptide_sequence)
    observed = comparable["decoded_sequence"].map(normalize_peptide_sequence)
    if not expected.equals(observed):
        raise ValueError(f"{prediction_path} anchor bags were attached to mismatched decoded sequences")
    return extension_input.drop(columns="decoded_sequence")


def _is_complete(summary_path: Path, output_path: Path) -> bool:
    """Return whether a prior output has a matching complete summary and digest."""
    if not summary_path.is_file() or not output_path.is_file():
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if summary.get("status") != "complete" or summary.get("build_version") != BUILD_VERSION:
        return False
    if summary.get("output", {}).get("path") != str(output_path):
        return False
    return summary.get("output", {}).get("sha256") == _sha256(output_path)


def _build_summary(
    row: pd.Series,
    extension_input: pd.DataFrame,
    result: object,
    output_path: Path,
) -> dict[str, object]:
    """Assemble the auditable summary for one completed FASTA."""
    source_path = Path(str(row["reference_fasta"]))
    source_records = _fasta_record_count(source_path)
    output_records = _fasta_record_count(output_path)
    stats = asdict(result.stats)
    expected_records = source_records + int(stats["appended"])
    if output_records != expected_records:
        raise ValueError(f"output has {output_records} records; expected {expected_records}")
    bag_values = extension_input["sequence_with_bags"]
    bag_strings = bag_values.dropna().astype(str)
    sequences = extension_input["peptide_prediction_detokenized_unmodified"].astype(str)
    valid_sequences = sequences.str.fullmatch(r"[A-Z]+")
    predictions_over_bag_limit = int((valid_sequences & sequences.str.len().gt(50)).sum())
    return {
        "status": "complete",
        "build_version": BUILD_VERSION,
        "hla_class": str(row["hla_class"]),
        "rawbase": str(row["rawbase"]),
        "settings": FILTER_SETTINGS,
        "inputs": {
            "prediction_csv": str(row["prediction_csv"]),
            "prediction_sha256": _sha256(Path(str(row["prediction_csv"]))),
            "source_hdf": str(row["source_hdf"]),
            "source_hdf_sha256": _sha256(Path(str(row["source_hdf"]))),
            "raw_file": str(row["raw_file"]),
            "reference_fasta": str(source_path),
            "anchor_bags_generated": int(bag_values.notna().sum()),
            "partially_resolved_bags": int(bag_strings.str.contains("[", regex=False).sum()),
            "predictions_over_anchor_bag_limit": predictions_over_bag_limit,
            "prediction_rows": len(extension_input),
        },
        "filter_stats": stats,
        "output": {
            "path": str(output_path),
            "sha256": _sha256(output_path),
            "source_records": source_records,
            "records": output_records,
            "appended_records": int(stats["appended"]),
            "bytes": output_path.stat().st_size,
        },
    }


@app.command("manifest")
def make_manifest(
    output: Path = typer.Option(OUTPUT_ROOT / "manifest.tsv", help="Manifest destination."),
) -> None:
    """Create the exact 91-run input/output manifest."""
    if output.is_file():
        # Checked before resolving inputs: overwriting a manifest built from another arm would leave
        # the bundle half-migrated, because the FASTAs already on disk came from the previous
        # predictions, and both the search that pins them by digest and verify.py's prediction
        # cross-check would then compare one checkpoint's peptides against another's. This is the
        # durable blocker, so it reports before any transient complaint about a partial arm.
        previous = {Path(path).parent.name for path in _read_manifest(output)["prediction_csv"]}
        if previous != {PREDICTION_DIR_NAME}:
            raise ValueError(
                f"{output} describes {sorted(previous)}, not {PREDICTION_DIR_NAME!r}; "
                f"archive {OUTPUT_ROOT} before rebuilding it for another arm"
            )
    frame = pd.DataFrame(_manifest_rows(), columns=MANIFEST_COLUMNS)
    _write_text_atomic(output, frame.to_csv(sep="\t", index=False))
    typer.echo(json.dumps({"manifest": str(output), "runs": len(frame)}, sort_keys=True))


@app.command()
def build(
    line: int = typer.Option(..., min=1, help="One-based manifest row."),
    manifest: Path = typer.Option(OUTPUT_ROOT / "manifest.tsv", help="Input manifest."),
) -> None:
    """Build one run-specific extended FASTA with all prediction scores retained."""
    frame = _read_manifest(manifest)
    if line > len(frame):
        raise typer.BadParameter(f"line {line} exceeds manifest length {len(frame)}")
    row = frame.iloc[line - 1]
    output_path = Path(str(row["output_fasta"]))
    summary_path = Path(str(row["summary_json"]))
    configure_logging(OUTPUT_ROOT / "logs" / f"{line:03d}_{row['rawbase']}.log")
    if _is_complete(summary_path, output_path):
        logger.info(f"[skip] {row['rawbase']}: complete output already verified")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    work_root = OUTPUT_ROOT / "work"
    work_root.mkdir(exist_ok=True)
    temporary_output = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    temporary_output.unlink(missing_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix=f"an_fasta_{line:03d}_", dir=work_root) as temporary_name:
            temporary_root = Path(temporary_name)
            extension_input = _enrich_predictions(
                Path(str(row["prediction_csv"])),
                Path(str(row["source_hdf"])),
            )
            per_run_input = temporary_root / str(row["rawbase"]) / f"{row['rawbase']}_predictions.csv"
            per_run_input.parent.mkdir(parents=True)
            extension_input.to_csv(per_run_input, index=False)
            options = FilterOptions(
                use_anchor_bags=True,
                mass_equiv=True,
                require_full_coverage=False,
                remove_precursor_penalty=False,
            )
            result = extend_fasta(
                [str(per_run_input)],
                Path(str(row["reference_fasta"])),
                temporary_output,
                float("-inf"),
                options,
                prefix="alphanovo",
            )
            os.replace(temporary_output, output_path)
    finally:
        temporary_output.unlink(missing_ok=True)
    summary = _build_summary(row, extension_input, result, output_path)
    _write_text_atomic(summary_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    logger.info(f"[ok] {row['rawbase']}: {summary['output']['appended_records']:,} peptides -> {output_path}")


def _load_run_summary(row: dict[str, object]) -> tuple[dict[str, object], Path]:
    """Load one complete summary and validate its manifest identity."""
    rawbase = str(row["rawbase"])
    summary_path = Path(str(row["summary_json"]))
    output_path = Path(str(row["output_fasta"]))
    if not summary_path.is_file() or not output_path.is_file():
        raise ValueError("missing output or summary")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "complete" or summary.get("build_version") != BUILD_VERSION:
        raise ValueError("incomplete or stale summary")
    if summary.get("rawbase") != rawbase or summary.get("hla_class") != row["hla_class"]:
        raise ValueError("summary identity mismatch")
    expected_paths = {
        "prediction_csv": str(row["prediction_csv"]),
        "source_hdf": str(row["source_hdf"]),
        "raw_file": str(row["raw_file"]),
        "reference_fasta": str(row["reference_fasta"]),
    }
    if any(summary["inputs"].get(key) != value for key, value in expected_paths.items()):
        raise ValueError("summary input path mismatch")
    if summary.get("settings") != FILTER_SETTINGS:
        raise ValueError("filter settings mismatch")
    if summary["output"].get("path") != str(output_path):
        raise ValueError("summary output path mismatch")
    return summary, output_path


def _audit_run(row: dict[str, object], context: AuditContext) -> AuditedRun:
    """Validate one extended FASTA and return its aggregate counters."""
    summary, output_path = _load_run_summary(row)
    output = summary["output"]
    if context.rehash and output["sha256"] != _sha256(output_path):
        raise ValueError("output digest mismatch")
    if _sha256_prefix(output_path, context.reference_size) != context.reference_sha256:
        raise ValueError("output does not begin with the reference FASTA")

    actual_records = _fasta_record_count(output_path)
    stats = {key: int(value) for key, value in summary["filter_stats"].items()}
    inputs = summary["inputs"]
    expected_output_records = context.reference_records + stats["appended"]
    if (
        output["source_records"] != context.reference_records
        or output["records"] != actual_records
        or actual_records != expected_output_records
    ):
        raise ValueError("FASTA record-count mismatch")
    if output["bytes"] != output_path.stat().st_size:
        raise ValueError("FASTA byte-count mismatch")
    if stats["total_rows"] != int(inputs["prediction_rows"]):
        raise ValueError("predictions were dropped before filtering")
    if stats["total_passed_score"] != stats["total_rows"]:
        raise ValueError("score filtering removed predictions")

    input_counts = {
        "prediction_rows": int(inputs["prediction_rows"]),
        "anchor_bags_generated": int(inputs["anchor_bags_generated"]),
        "partially_resolved_bags": int(inputs["partially_resolved_bags"]),
        "predictions_over_anchor_bag_limit": int(inputs["predictions_over_anchor_bag_limit"]),
        "predictions_without_anchor_bags": (
            int(inputs["prediction_rows"])
            - int(inputs["anchor_bags_generated"])
            - int(inputs["predictions_over_anchor_bag_limit"])
        ),
    }
    return AuditedRun(
        filter_stats=stats,
        input_counts=input_counts,
        output_bytes=int(output["bytes"]),
        output_records=actual_records,
    )


@app.command()
def audit(
    manifest: Path = typer.Option(OUTPUT_ROOT / "manifest.tsv", help="Input manifest."),
    rehash: bool = typer.Option(  # noqa: FBT001
        True,  # noqa: FBT003
        "--rehash/--no-rehash",
        help="Recompute every output digest.",
    ),
) -> None:
    """Verify every manifest row and aggregate the filtering counts."""
    frame = _read_manifest(manifest)
    expected_runs = sum(EXPECTED_RUN_COUNTS.values())
    reference_paths = frame["reference_fasta"].drop_duplicates().tolist()
    if len(reference_paths) != 1:
        raise ValueError(f"manifest must name one reference FASTA, found {reference_paths}")
    reference_path = Path(str(reference_paths[0]))
    context = AuditContext(
        reference_size=reference_path.stat().st_size,
        reference_sha256=_sha256(reference_path),
        reference_records=_fasta_record_count(reference_path),
        rehash=rehash,
    )

    filter_aggregate: Counter[str] = Counter()
    input_aggregate: Counter[str] = Counter()
    errors: list[str] = []
    output_bytes = 0
    output_records = 0
    for row in frame.to_dict(orient="records"):
        try:
            run = _audit_run(row, context)
        except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            errors.append(f"{row['rawbase']}: {exc}")
            continue
        filter_aggregate.update(run.filter_stats)
        input_aggregate.update(run.input_counts)
        output_bytes += run.output_bytes
        output_records += run.output_records

    report = {
        "status": "complete" if not errors and len(frame) == expected_runs else "failed",
        "runs_expected": expected_runs,
        "runs_manifest": len(frame),
        "runs_complete": len(frame) - len(errors),
        "runs_by_class": {key: int(value) for key, value in frame.groupby("hla_class").size().items()},
        "reference_fasta": str(reference_path),
        "reference_sha256": context.reference_sha256,
        "reference_records": context.reference_records,
        "output_bytes": output_bytes,
        "output_records": output_records,
        "input_counts": dict(sorted(input_aggregate.items())),
        "filter_stats": dict(sorted(filter_aggregate.items())),
        "errors": errors,
    }
    _write_text_atomic(OUTPUT_ROOT / "audit.json", json.dumps(report, indent=2, sort_keys=True) + "\n")
    typer.echo(json.dumps(report, sort_keys=True))
    if report["status"] != "complete":
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
