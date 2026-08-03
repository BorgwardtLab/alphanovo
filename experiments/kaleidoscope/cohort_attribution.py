"""Build cohort-level origin and repertoire attribution from Kaleidoscope outputs."""

import hashlib
import json
import math
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import typer
from loguru import logger

from kaleidoscope.annotate import CATEGORY_PRIORITY, collapse_priority
from kaleidoscope.cli import (
    content_file_identity,
    file_identity,
    generation_reader,
    generation_stage,
    prediction_file_identity,
    publish_generation,
    validate_output_path,
    variant_preparation_identity,
)
from kaleidoscope.competition import (
    AIRR_NULL_REPLICATES,
    AIRR_NULL_SCORE_DTYPES,
    AIRR_NULL_SEED,
    CALIBRATION_RESULT_COLUMNS,
    COMPETITION_STATES,
    PSM_RESULT_DTYPES,
    airr_null_summary_metrics,
    calibrate_competition_table,
    statistical_control_contract,
)
from kaleidoscope.deliverables import (
    PROVENANCE_COLUMNS,
    PSM_MAPPING_COLUMNS,
    annotate_psm_locations,
)
from kaleidoscope.ig import airr_peptide_presence_snapshot

_REQUIRED_PSM_RESULT_COLUMNS = frozenset(PSM_RESULT_DTYPES)
_LOCATION_FIELDS = (
    "primary_origin",
    "compatible_origins",
    "n_target_realizations",
    "n_target_mappings",
    "n_target_physical_loci",
    "n_primary_mappings",
    "n_primary_physical_loci",
    "primary_physical_locus_id",
    "locus_ambiguous",
    "variant_compatible",
    "variant_dependent",
)
_RUN_OUTPUT_FILES = (
    "airr_null_scores.parquet",
    "psm_results.parquet",
    "psm_mappings.parquet",
    "provenance.parquet",
    "mapping_summary.csv",
    "peptide_candidates.csv",
    "category_split.csv",
    "category_summary.csv",
)
_SOURCE_OUTPUT_FILES = ("run_manifest.json", *_RUN_OUTPUT_FILES)


def _is_safe_sample_id(sample: object) -> bool:
    return (
        isinstance(sample, str)
        and sample == sample.strip()
        and sample not in {"", ".", ".."}
        and not Path(sample).is_absolute()
        and Path(sample).name == sample
    )


def _read_manifest_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def _resolve_sample_roots(
    manifest: pd.DataFrame,
    results_root: Path,
    samples: tuple[str, ...],
) -> dict[str, Path]:
    resolved_root = results_root.resolve()
    sample_roots: dict[str, Path] = {}
    resolved_samples: set[Path] = set()
    for sample in samples:
        prediction_path = manifest.loc[sample, "predictions"]
        if not isinstance(prediction_path, str) or not prediction_path.strip():
            raise ValueError(f"{sample}: predictions path is missing")
        sample_root = results_root / sample
        resolved_sample = sample_root.resolve()
        if resolved_sample.parent != resolved_root:
            raise ValueError(f"{sample}: result directory escapes or aliases results root")
        if resolved_sample in resolved_samples:
            raise ValueError(f"{sample}: result directory aliases another included sample")
        resolved_samples.add(resolved_sample)
        sample_roots[sample] = sample_root
    return sample_roots


def _load_manifest(
    manifest_path: Path,
    results_root: Path,
    samples: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, Path]]:
    if not samples:
        raise ValueError("At least one sample is required")
    manifest_table = _read_manifest_table(manifest_path)
    missing_columns = {"sample", "predictions", "mutect2_vcf"}.difference(manifest_table.columns)
    if missing_columns:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing_columns)}")
    removed_columns = {"manta_vcf"}.intersection(manifest_table.columns)
    if removed_columns:
        raise ValueError(f"Manifest contains removed structural-variant columns: {sorted(removed_columns)}")
    invalid_samples = [repr(sample) for sample in manifest_table["sample"] if not _is_safe_sample_id(sample)]
    if invalid_samples:
        raise ValueError(f"Manifest contains unsafe sample IDs: {invalid_samples}")
    duplicate_samples = sorted(manifest_table.loc[manifest_table["sample"].duplicated(), "sample"].unique())
    if duplicate_samples:
        raise ValueError(f"Manifest contains duplicate samples: {duplicate_samples}")
    manifest = manifest_table.set_index("sample")
    missing_samples = sorted(set(samples).difference(manifest.index))
    if missing_samples:
        raise ValueError(f"Samples absent from manifest: {missing_samples}")
    return manifest, _resolve_sample_roots(manifest, results_root, samples)


def _optional_manifest_input(value: object) -> str | None:
    if not isinstance(value, str) or value.strip() in {"", "-"}:
        return None
    return value


def _expected_input_contract(
    manifest: pd.DataFrame,
    sample: str,
) -> dict[str, dict[str, object] | None]:
    variant_vcf = _optional_manifest_input(manifest.loc[sample, "mutect2_vcf"])
    preparation_marker = (
        _optional_manifest_input(manifest.loc[sample, "variant_preparation"])
        if "variant_preparation" in manifest
        else None
    )
    variant_sample = (
        _optional_manifest_input(manifest.loc[sample, "variant_sample"])
        if preparation_marker is not None and "variant_sample" in manifest
        else None
    )
    return {
        "predictions": prediction_file_identity(str(manifest.loc[sample, "predictions"])),
        "mutect2_vcf": content_file_identity(variant_vcf),
        "variant_preparation": variant_preparation_identity(
            preparation_marker,
            variant_vcf,
            None,
            variant_sample,
            verify_digest=False,
        ),
        "ig_airr": content_file_identity(
            _optional_manifest_input(manifest.loc[sample, "ig_airr"]) if "ig_airr" in manifest else None
        ),
    }


def _metric_count(summary: pd.DataFrame, sample: str, metric: str) -> int:
    raw_count = summary.loc[metric, "count"]
    try:
        numeric_count = float(raw_count)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{sample}: mapping summary metric {metric!r} has a non-numeric count") from exc
    if not math.isfinite(numeric_count) or numeric_count < 0 or not numeric_count.is_integer():
        raise ValueError(f"{sample}: mapping summary metric {metric!r} must have a non-negative integer count")
    return int(numeric_count)


def _is_file_identity(value: object) -> bool:
    if not isinstance(value, dict) or set(value) != {"path", "size", "mtime_ns"}:
        return False
    path = value["path"]
    size = value["size"]
    mtime_ns = value["mtime_ns"]
    return (
        isinstance(path, str)
        and bool(path)
        and Path(path).is_absolute()
        and isinstance(size, int)
        and not isinstance(size, bool)
        and size >= 0
        and isinstance(mtime_ns, int)
        and not isinstance(mtime_ns, bool)
    )


def _is_content_file_identity(value: object) -> bool:
    if not isinstance(value, dict) or set(value) != {"path", "size", "mtime_ns", "sha256"}:
        return False
    core = {name: value[name] for name in ("path", "size", "mtime_ns")}
    digest = value["sha256"]
    return (
        _is_file_identity(core)
        and isinstance(digest, str)
        and len(digest) == 64
        and all(character in "0123456789abcdef" for character in digest)
    )


def _content_identity(path: Path) -> dict[str, object]:
    identity = file_identity(path)
    assert identity is not None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    identity["sha256"] = digest.hexdigest()
    return identity


def _validate_output_contract(sample: str, sample_root: Path, value: object) -> None:
    if not isinstance(value, dict) or set(value) != set(_RUN_OUTPUT_FILES):
        raise ValueError(f"{sample}: run manifest has an invalid output artifact inventory")
    for filename in _RUN_OUTPUT_FILES:
        identity = value[filename]
        if (
            not isinstance(identity, dict)
            or set(identity) != {"sha256", "size"}
            or not isinstance(identity["sha256"], str)
            or len(identity["sha256"]) != 64
            or any(character not in "0123456789abcdef" for character in identity["sha256"])
            or not isinstance(identity["size"], int)
            or isinstance(identity["size"], bool)
            or identity["size"] < 0
        ):
            raise ValueError(f"{sample}: run manifest has an invalid identity for {filename}")
        observed = _content_identity(sample_root / filename)
        if identity != {"sha256": observed["sha256"], "size": observed["size"]}:
            raise ValueError(f"{sample}: published output artifact does not match its manifest: {filename}")


def _is_prediction_identity(value: object) -> bool:
    if not isinstance(value, dict) or set(value) != {
        "path",
        "size",
        "mtime_ns",
        "integrity",
    }:
        return False
    core = {name: value[name] for name in ("path", "size", "mtime_ns")}
    integrity = value["integrity"]
    required_integrity = {
        "sha256",
        "size",
        "row_count",
        "rank_zero_count",
        "spec_idx_count",
        "completion_path",
        "completion_verified",
        "expected_spec_idx_count",
        "inference_batches_complete",
        "source_files",
    }
    if not _is_file_identity(core) or not isinstance(integrity, dict) or set(integrity) != required_integrity:
        return False
    counts: dict[str, int] = {}
    for field in ("size", "row_count", "rank_zero_count", "spec_idx_count"):
        count = integrity[field]
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            return False
        counts[field] = count
    return (
        isinstance(integrity["sha256"], str)
        and len(integrity["sha256"]) == 64
        and all(character in "0123456789abcdef" for character in integrity["sha256"])
        and counts["size"] == value["size"]
        and counts["rank_zero_count"] <= counts["row_count"]
        and counts["spec_idx_count"] == counts["rank_zero_count"]
        and integrity["expected_spec_idx_count"] == integrity["spec_idx_count"]
        and integrity["inference_batches_complete"] is True
        and isinstance(integrity["source_files"], list)
        and bool(integrity["source_files"])
        and all(_is_content_file_identity(identity) for identity in integrity["source_files"])
        and isinstance(integrity["completion_path"], str)
        and Path(integrity["completion_path"]).is_absolute()
        and integrity["completion_verified"] is True
    )


def _is_variant_preparation_identity(value: object) -> bool:
    if not isinstance(value, dict) or set(value) != {"path", "size", "mtime_ns", "validation"}:
        return False
    core = {name: value[name] for name in ("path", "size", "mtime_ns")}
    validation = value["validation"]
    if (
        not _is_file_identity(core)
        or not isinstance(validation, dict)
        or not isinstance(validation.get("output_vcf"), str)
        or not isinstance(validation.get("public_output_vcf"), str)
        or not isinstance(validation.get("sample"), str)
    ):
        return False
    try:
        current = variant_preparation_identity(
            value["path"],
            validation["public_output_vcf"],
            None,
            validation["sample"],
            verify_digest=False,
        )
    except (OSError, TypeError, ValueError):
        return False
    return current == value


def _load_mapping_summary(sample: str, sample_root: Path) -> tuple[pd.DataFrame, float]:
    summary = pd.read_csv(sample_root / "mapping_summary.csv")
    missing_columns = {"metric", "count", "q_cutoff"}.difference(summary.columns)
    if missing_columns:
        raise ValueError(f"{sample}: mapping summary is missing columns {sorted(missing_columns)}")
    if summary["metric"].duplicated().any():
        raise ValueError(f"{sample}: mapping summary contains duplicate metrics")
    required_metrics = {"accepted_psms_after_fdr", "length_valid_psms", "bag_min_seed"}
    missing_metrics = required_metrics.difference(summary["metric"])
    if missing_metrics:
        raise ValueError(f"{sample}: mapping summary is missing metrics {sorted(missing_metrics)}")
    run_thresholds = summary["q_cutoff"].drop_duplicates()
    if len(run_thresholds) != 1:
        raise ValueError(f"{sample}: mapping summary contains inconsistent run thresholds")
    sample_q_cutoff = float(run_thresholds.iloc[0])
    if not math.isfinite(sample_q_cutoff):
        raise ValueError(f"{sample}: mapping summary contains a non-finite Q-value threshold")
    summary_by_metric = summary.set_index("metric")
    for metric in required_metrics:
        _metric_count(summary_by_metric, sample, metric)
    return summary_by_metric, sample_q_cutoff


def _validate_search_contract(sample: str, value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{sample}: run manifest search contract must be an object")
    contract = cast("dict[str, object]", value)
    required_search = {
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
    if set(contract) != required_search:
        raise ValueError(f"{sample}: run manifest search contract has unexpected or missing fields")
    if (
        contract["source_sequence_search"] != "exact after I/L canonicalization"
        or contract["fragment_sequence_search"] != "exact spectrum-selected realization before bag seed gating"
        or contract["mass_equivalent_search"] != "at most one substitution across the full peptide"
        or contract["bag_order_search"] != "threshold controlled"
    ):
        raise ValueError(f"{sample}: run manifest has unsupported search semantics")
    if contract["mass_equivalent_substitution_budget"] != 1:
        raise ValueError(f"{sample}: run manifest has unsupported mass-equivalent substitution budget")
    bag_min_seed = contract["bag_min_seed"]
    min_len = contract["min_len"]
    ig_min_len = contract["ig_min_len"]
    max_len = contract["max_len"]
    if (
        isinstance(bag_min_seed, bool)
        or not isinstance(bag_min_seed, int)
        or isinstance(min_len, bool)
        or not isinstance(min_len, int)
        or isinstance(ig_min_len, bool)
        or not isinstance(ig_min_len, int)
        or isinstance(max_len, bool)
        or not isinstance(max_len, int)
    ):
        raise TypeError(f"{sample}: run manifest search bounds must be integers")
    if bag_min_seed < 3 or min_len < 1 or max_len < min_len or ig_min_len < 9 or ig_min_len > max_len:
        raise ValueError(f"{sample}: run manifest has invalid search bounds")
    return contract


def _length_count_map(sample: str, value: object, *, field: str) -> dict[int, int]:
    if not isinstance(value, dict):
        raise TypeError(f"{sample}: AIRR null {field} must be an object")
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
            raise ValueError(f"{sample}: AIRR null {field} contains an invalid length count")
        counts[int(raw_length)] = count
    return counts


def _length_list(sample: str, value: object, *, field: str) -> list[int]:
    if (
        not isinstance(value, list)
        or any(not isinstance(length, int) or isinstance(length, bool) or length < 1 for length in value)
        or value != sorted(set(value))
    ):
        raise ValueError(f"{sample}: AIRR null {field} must be sorted unique positive integers")
    return cast("list[int]", value)


def _validate_airr_null_summary(  # noqa: C901
    sample: str,
    value: object,
    *,
    airr_assayed: bool,
) -> dict[str, object] | None:
    if not airr_assayed:
        if value is not None:
            raise ValueError(f"{sample}: run without an AIRR assay contains an AIRR null summary")
        return None
    required = {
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
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError(f"{sample}: run manifest has an invalid AIRR null summary schema")
    summary = cast("dict[str, object]", value)
    if summary["version"] != 2 or summary["seed"] != AIRR_NULL_SEED or summary["replicates"] != AIRR_NULL_REPLICATES:
        raise ValueError(f"{sample}: run manifest has an unsupported AIRR null policy")
    count_fields = (
        "source_records",
        "distinct_source_sequences",
        "permutable_source_sequences",
        "eligible_spectra",
        "replicates_searched",
    )
    for field in count_fields:
        count = summary[field]
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"{sample}: AIRR null summary counts must be non-negative integers")
    source_records = int(summary["source_records"])
    distinct_sources = int(summary["distinct_source_sequences"])
    permutable_sources = int(summary["permutable_source_sequences"])
    if not source_records >= distinct_sources >= permutable_sources:
        raise ValueError(f"{sample}: AIRR null source counts are inconsistent")

    target_counts = _length_count_map(sample, summary["target_counts_by_length"], field="target counts")
    null_matches = _length_count_map(sample, summary["null_matches_by_length"], field="match counts")
    tested_lengths = _length_list(sample, summary["tested_lengths"], field="tested lengths")
    expected_tested = sorted(target_counts)
    if (
        any(count < 1 for count in target_counts.values())
        or tested_lengths != expected_tested
        or not set(tested_lengths).issubset(null_matches)
        or any(count == 0 and length not in tested_lengths for length, count in null_matches.items())
    ):
        raise ValueError(f"{sample}: AIRR null tested-length summary is inconsistent")
    expected_replicates = AIRR_NULL_REPLICATES if expected_tested else 0
    if summary["replicates_searched"] != expected_replicates:
        raise ValueError(f"{sample}: AIRR null summary does not record the fixed replicate count")
    if not expected_tested and null_matches:
        raise ValueError(f"{sample}: AIRR null matches exist although no peptide length was tested")
    if expected_tested and (permutable_sources == 0 or distinct_sources != permutable_sources):
        raise ValueError(f"{sample}: AIRR null lacks a nonempty canonical equal-cardinality source")
    return summary


def _validate_airr_input_selection(sample: str, value: object) -> dict[str, int]:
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
        raise ValueError(f"{sample}: run manifest has an invalid AIRR input-selection summary")
    summary = cast("dict[str, int]", value)
    count_fields = required - {"version"}
    if any(
        not isinstance(summary[field], int) or isinstance(summary[field], bool) or summary[field] < 0
        for field in count_fields
    ):
        raise ValueError(f"{sample}: AIRR input-selection counts must be non-negative integers")
    if summary["input_rows"] != summary["retained_records"] + sum(
        summary[field] for field in count_fields - {"input_rows", "retained_records"}
    ):
        raise ValueError(f"{sample}: AIRR input-selection counts are inconsistent")
    return summary


def _validate_search_summary(
    sample: str,
    value: object,
    *,
    airr_assayed: bool,
) -> dict[str, object] | None:
    required = {"genomic", "airr", "airr_input_selection", "airr_null"}
    if not isinstance(value, dict) or set(value) != required or not isinstance(value["genomic"], dict):
        raise ValueError(f"{sample}: run manifest has an invalid search summary schema")
    input_selection: dict[str, int] | None = None
    if airr_assayed:
        if not isinstance(value["airr"], dict):
            raise ValueError(f"{sample}: AIRR-assayed run is missing its AIRR search summary")
        input_selection = _validate_airr_input_selection(sample, value["airr_input_selection"])
    elif value["airr"] is not None or value["airr_input_selection"] is not None or value["airr_null"] is not None:
        raise ValueError(f"{sample}: run without an AIRR assay contains AIRR search metadata")
    null_summary = _validate_airr_null_summary(
        sample,
        value["airr_null"],
        airr_assayed=airr_assayed,
    )
    if (
        airr_assayed
        and input_selection is not None
        and null_summary is not None
        and null_summary["source_records"] != input_selection["retained_records"]
    ):
        raise ValueError(f"{sample}: AIRR null source count disagrees with retained AIRR records")
    return null_summary


def _validate_airr_null_metrics(
    sample: str,
    summary: pd.DataFrame,
    null_summary: dict[str, object] | None,
) -> None:
    expected = {} if null_summary is None else airr_null_summary_metrics(null_summary)
    observed = {metric for metric in summary.index if isinstance(metric, str) and metric.startswith("airr_null_")}
    if observed != set(expected):
        raise ValueError(f"{sample}: mapping summary has missing or unexpected AIRR null metrics")
    for metric, count in expected.items():
        if _metric_count(summary, sample, metric) != count:
            raise ValueError(f"{sample}: mapping summary AIRR null metric {metric} disagrees with the run manifest")


def _validate_statistical_control(
    sample: str,
    value: object,
    q_cutoff: float,
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{sample}: run manifest statistical control must be an object")
    contract = cast("dict[str, object]", value)
    score_population_complete = contract.get("score_population_complete")
    if not isinstance(score_population_complete, bool):
        raise TypeError(f"{sample}: score population completeness marker must be boolean")
    expected = statistical_control_contract(
        q_cutoff,
        score_population_complete=score_population_complete,
    )
    if contract != expected:
        raise ValueError(f"{sample}: run manifest has unsupported statistical control")
    if not score_population_complete:
        raise ValueError(f"{sample}: cohort attribution requires a complete score population")
    return contract


def _validate_input_contract(sample: str, value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{sample}: run manifest input contract must be an object")
    contract = cast("dict[str, object]", value)
    required_inputs = {"predictions", "ref_fasta", "gtf", "mutect2_vcf", "variant_preparation", "ig_airr"}
    if set(contract) != required_inputs:
        raise ValueError(f"{sample}: run manifest input contract has unexpected or missing fields")
    if not _is_prediction_identity(contract["predictions"]) or any(
        not _is_content_file_identity(contract[name]) for name in ("ref_fasta", "gtf")
    ):
        raise ValueError(f"{sample}: run manifest has invalid required input identities")
    if any(
        contract[name] is not None and not _is_content_file_identity(contract[name])
        for name in ("mutect2_vcf", "ig_airr")
    ):
        raise ValueError(f"{sample}: run manifest has invalid optional input identities")
    if contract["variant_preparation"] is not None and not _is_variant_preparation_identity(
        contract["variant_preparation"]
    ):
        raise ValueError(f"{sample}: run manifest has an invalid variant preparation identity")
    return contract


def _load_run_search_contract(
    sample: str,
    sample_root: Path,
    summary: pd.DataFrame,
    expected_inputs: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, object], dict[str, object], dict[str, object] | None]:
    run_manifest = json.loads((sample_root / "run_manifest.json").read_text(encoding="utf-8"))
    if not isinstance(run_manifest, dict):
        raise TypeError(f"{sample}: run manifest must contain a JSON object")
    required = {"version", "sample", "inputs", "search", "search_summary", "statistical_control", "outputs"}
    if set(run_manifest) != required or run_manifest["version"] != 2:
        raise ValueError(f"{sample}: run manifest has an unsupported schema")
    if run_manifest.get("sample") != sample:
        raise ValueError(f"{sample}: run manifest sample does not match the cohort manifest")
    _validate_output_contract(sample, sample_root, run_manifest["outputs"])
    search = _validate_search_contract(sample, run_manifest.get("search"))
    inputs = _validate_input_contract(sample, run_manifest.get("inputs"))
    airr_null_summary = _validate_search_summary(
        sample,
        run_manifest.get("search_summary"),
        airr_assayed=inputs["ig_airr"] is not None,
    )
    _validate_airr_null_metrics(sample, summary, airr_null_summary)
    statistical_control = _validate_statistical_control(
        sample,
        run_manifest.get("statistical_control"),
        float(summary["q_cutoff"].iloc[0]),
    )
    for name, expected in expected_inputs.items():
        if inputs[name] != expected:
            raise ValueError(f"{sample}: cohort manifest {name} does not match the completed run")
    bag_min_seed = _metric_count(summary, sample, "bag_min_seed")
    if search["bag_min_seed"] != bag_min_seed:
        raise ValueError(f"{sample}: run manifest and mapping summary disagree on bag_min_seed")
    return search, inputs, statistical_control, airr_null_summary


def _load_source_contract(
    manifest: pd.DataFrame,
    sample_roots: Mapping[str, Path],
    samples: tuple[str, ...],
    length_bounds: tuple[int, int],
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    first_sample = samples[0]
    first_root = sample_roots[first_sample]
    first_summary, q_cutoff = _load_mapping_summary(first_sample, first_root)
    search, first_inputs, statistical_control, first_airr_null_summary = _load_run_search_contract(
        first_sample,
        first_root,
        first_summary,
        _expected_input_contract(manifest, first_sample),
    )
    min_len, max_len = length_bounds
    if search.get("min_len") != min_len or search.get("max_len") != max_len:
        raise ValueError(f"{first_sample}: attribution length bounds {length_bounds} do not match the completed run")
    summaries = {first_sample: first_summary}
    sample_inputs = {first_sample: first_inputs}
    airr_null_summaries = {first_sample: first_airr_null_summary}
    for sample in samples[1:]:
        sample_root = sample_roots[sample]
        summary, sample_q_cutoff = _load_mapping_summary(sample, sample_root)
        sample_search, inputs, sample_statistical_control, sample_airr_null_summary = _load_run_search_contract(
            sample,
            sample_root,
            summary,
            _expected_input_contract(manifest, sample),
        )
        if not math.isclose(sample_q_cutoff, q_cutoff, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{sample}: run q_cutoff={sample_q_cutoff} does not match cohort q_cutoff={q_cutoff}")
        if sample_search != search:
            raise ValueError(f"{sample}: run search contract differs from the cohort")
        if sample_statistical_control != statistical_control:
            raise ValueError(f"{sample}: run statistical control differs from the cohort")
        if any(inputs[name] != first_inputs[name] for name in ("ref_fasta", "gtf")):
            raise ValueError(f"{sample}: reference FASTA or GTF differs from the cohort")
        summaries[sample] = summary
        sample_inputs[sample] = inputs
        airr_null_summaries[sample] = sample_airr_null_summary

    airr_assayed = {inputs["ig_airr"] is not None for inputs in sample_inputs.values()}
    if len(airr_assayed) != 1:
        raise ValueError(
            "Repertoire attribution requires every included sample to have the same AIRR assay availability"
        )
    small_variants_assayed = {sample: inputs["mutect2_vcf"] is not None for sample, inputs in sample_inputs.items()}
    return summaries, {
        "q_cutoff": q_cutoff,
        "search": search,
        "statistical_control": statistical_control,
        "reference_inputs": {name: first_inputs[name] for name in ("ref_fasta", "gtf")},
        "sample_inputs": {
            sample: {name: inputs[name] for name in ("predictions", "mutect2_vcf", "variant_preparation", "ig_airr")}
            for sample, inputs in sample_inputs.items()
        },
        "airr_assayed": airr_assayed.pop(),
        "airr_null_summaries": airr_null_summaries,
        "small_variants_assayed": small_variants_assayed,
    }


def _validate_accepted_peptides(sample: str, sample_root: Path, accepted_psms: pd.DataFrame) -> None:
    path = sample_root / "peptide_candidates.csv"
    columns = pd.read_csv(path, nrows=0).columns
    required_columns = {"peptide", "accepted"}
    missing_columns = required_columns.difference(columns)
    if missing_columns:
        raise ValueError(f"{sample}: peptide candidates are missing columns {sorted(missing_columns)}")
    try:
        candidates = pd.read_csv(path, dtype={"peptide": "string", "accepted": "boolean"})
    except (TypeError, ValueError) as error:
        raise ValueError(f"{sample}: peptide candidate acceptance column is not boolean") from error
    if candidates["peptide"].isna().any() or candidates["peptide"].duplicated().any():
        raise ValueError(f"{sample}: peptide candidates contain missing or duplicate peptide identities")
    if candidates["accepted"].isna().any():
        raise ValueError(f"{sample}: peptide candidate acceptance column is not non-null boolean")
    expected = set(candidates.loc[candidates["accepted"], "peptide"])
    reconstructed = set(accepted_psms["peptide"])
    if reconstructed != expected:
        raise ValueError(f"{sample}: reconstructed accepted peptide identities do not match run outputs")


def _validate_psm_table(  # noqa: C901, PLR0912, PLR0915
    sample: str,
    psm_results: pd.DataFrame,
    summary: pd.DataFrame,
    q_cutoff: float,
) -> None:
    missing = _REQUIRED_PSM_RESULT_COLUMNS - set(psm_results.columns)
    if missing:
        raise ValueError(f"{sample}: PSM results are missing columns {sorted(missing)}")
    if psm_results["spec_idx"].isna().any() or psm_results["spec_idx"].duplicated().any():
        raise ValueError(f"{sample}: PSM results contain missing or duplicate spectrum identifiers")
    if not pd.api.types.is_integer_dtype(psm_results["spec_idx"]):
        raise ValueError(f"{sample}: PSM result spectrum identifiers must be integers")
    if len(psm_results) and set(psm_results["sample"]) != {sample}:
        raise ValueError(f"{sample}: PSM result sample does not match the cohort manifest")
    expected_length_valid = _metric_count(summary, sample, "length_valid_psms")
    if len(psm_results) != expected_length_valid:
        raise ValueError(f"{sample}: PSM results contain {len(psm_results)} rows; expected {expected_length_valid}")

    boolean_columns = tuple(column for column, dtype in PSM_RESULT_DTYPES.items() if dtype == "bool")
    for column in boolean_columns:
        if not pd.api.types.is_bool_dtype(psm_results[column]) or psm_results[column].isna().any():
            raise ValueError(f"{sample}: PSM result {column} must be non-null boolean")
    integer_columns = tuple(column for column, dtype in PSM_RESULT_DTYPES.items() if dtype == "int64")
    for column in integer_columns:
        if (
            not pd.api.types.is_integer_dtype(psm_results[column])
            or psm_results[column].isna().any()
            or psm_results[column].lt(0).any()
        ):
            raise ValueError(f"{sample}: PSM result {column} must be a non-negative integer")
    required_identifiers = ["sample", "spec_idx", "Sequence", "competition_state"]
    if psm_results[required_identifiers].isna().any().any():
        raise ValueError(f"{sample}: PSM results contain missing required identifiers")
    states = set(psm_results["competition_state"])
    if not states <= COMPETITION_STATES:
        raise ValueError(
            f"{sample}: PSM results contain invalid competition states {sorted(states - COMPETITION_STATES)}"
        )
    expected_has_decoy = psm_results["competition_state"].isin(("decoy", "target_decoy_collision", "cross_pool_decoy"))
    if not psm_results["has_decoy"].equals(expected_has_decoy):
        raise ValueError(f"{sample}: PSM result decoy membership disagrees with competition state")
    has_decoy = psm_results["has_decoy"]
    if (has_decoy & psm_results["n_decoy_realizations"].le(0)).any() or (
        ~has_decoy & psm_results["n_decoy_realizations"].ne(0)
    ).any():
        raise ValueError(f"{sample}: PSM result decoy counts disagree with competition state")
    eligible = psm_results["competition_state"].isin(("target", "decoy"))
    no_call = ~eligible
    if psm_results.loc[no_call, ["calibration_pool", "Annotation", "Decoy"]].notna().any().any():
        raise ValueError(f"{sample}: no-call PSM results contain calibration labels")
    if psm_results.loc[eligible, ["calibration_pool", "Annotation", "Decoy"]].isna().any().any() or not set(
        psm_results.loc[eligible, "calibration_pool"]
    ) <= {"genomic", "airr"}:
        raise ValueError(f"{sample}: eligible PSM results contain invalid calibration labels")
    target = psm_results["competition_state"].eq("target")
    decoy = psm_results["competition_state"].eq("decoy")
    if not psm_results.loc[target, "Decoy"].eq("T").all() or not psm_results.loc[decoy, "Decoy"].eq("D").all():
        raise ValueError(f"{sample}: PSM target/decoy labels disagree with competition state")
    if psm_results.loc[no_call, "calibration_valid"].any():
        raise ValueError(f"{sample}: no-call PSM results cannot have valid calibration")
    if no_call.any() and not psm_results.loc[no_call, "calibration_reason"].astype("string").equals(
        psm_results.loc[no_call, "competition_state"].astype("string")
    ):
        raise ValueError(f"{sample}: no-call PSM calibration reason disagrees with competition state")

    scores = pd.to_numeric(psm_results["Score"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError(f"{sample}: PSM results contain non-finite source scores")
    if not pd.api.types.is_numeric_dtype(psm_results["Q"]):
        raise ValueError(f"{sample}: PSM result Q must be numeric")
    q_values = psm_results["Q"].to_numpy(dtype=float)
    calibrated = psm_results["calibration_valid"].to_numpy()
    invalid_calibrated_q = calibrated & (~np.isfinite(q_values) | (q_values <= 0) | (q_values > 1))
    if invalid_calibrated_q.any() or psm_results.loc[~calibrated, "Q"].notna().any():
        raise ValueError(f"{sample}: PSM results contain invalid calibrated Q-values")
    expected_acceptance = (
        psm_results["competition_state"].eq("target") & psm_results["calibration_valid"] & psm_results["Q"].le(q_cutoff)
    )
    if not np.array_equal(
        psm_results["accepted"].to_numpy(dtype=bool),
        expected_acceptance.to_numpy(dtype=bool),
    ):
        raise ValueError(f"{sample}: PSM result acceptance does not match the run contract")


def _validate_airr_null_scores(  # noqa: C901, PLR0912, PLR0913, PLR0915
    sample: str,
    sample_root: Path,
    psm_results: pd.DataFrame,
    evidence: pd.DataFrame,
    *,
    airr_assayed: bool,
    min_len: int,
    q_cutoff: float,
    null_summary: dict[str, object] | None,
) -> None:
    table = pd.read_parquet(sample_root / "airr_null_scores.parquet")
    observed_dtypes = {column: str(dtype) for column, dtype in table.dtypes.items()}
    if list(table.columns) != list(AIRR_NULL_SCORE_DTYPES) or observed_dtypes != AIRR_NULL_SCORE_DTYPES:
        raise ValueError(f"{sample}: AIRR null scores have an invalid schema")
    for column in ("null_replicate", "spec_idx"):
        if table[column].isna().any() or table[column].lt(0).any():
            raise ValueError(f"{sample}: AIRR null score {column} must be a non-negative integer")
    if (
        table["Sequence"].isna().any()
        or not all(isinstance(value, str) and bool(value) for value in table["Sequence"])
        or table["Score"].isna().any()
    ):
        raise ValueError(f"{sample}: AIRR null scores contain invalid sequence or score values")
    if not np.isfinite(table["Score"].to_numpy(dtype=float)).all():
        raise ValueError(f"{sample}: AIRR null scores contain non-finite scores")
    if table["null_replicate"].ge(AIRR_NULL_REPLICATES).any():
        raise ValueError(f"{sample}: AIRR null replicate identifier exceeds the fixed null policy")
    if table.duplicated(["null_replicate", "spec_idx"]).any():
        raise ValueError(f"{sample}: AIRR null scores contain duplicate replicate-spectrum matches")
    if not airr_assayed:
        if not table.empty:
            raise ValueError(f"{sample}: AIRR null scores are non-empty without an AIRR assay")
        return
    if null_summary is None:
        raise ValueError(f"{sample}: AIRR-assayed run is missing its AIRR null summary")
    if not table.empty and set(table["sample"]) != {sample}:
        raise ValueError(f"{sample}: AIRR null score sample does not match the cohort manifest")

    cds_spec_idx = set(evidence.loc[evidence["category"].eq("CDS"), "spec_idx"])
    eligible_psms = psm_results.loc[
        ~psm_results["has_decoy"]
        & ~psm_results["spec_idx"].isin(cds_spec_idx)
        & psm_results["Sequence"].str.len().ge(min_len)
    ]
    if len(eligible_psms) != int(null_summary["eligible_spectra"]):
        raise ValueError(f"{sample}: AIRR null eligible spectrum count disagrees with the run summary")
    eligible_sequences = eligible_psms.set_index("spec_idx")["Sequence"]
    if not set(table["spec_idx"]).issubset(eligible_sequences.index):
        raise ValueError(f"{sample}: AIRR null scores reference ineligible spectrum identifiers")
    if not table.empty and not table["spec_idx"].map(eligible_sequences).eq(table["Sequence"]).all():
        raise ValueError(f"{sample}: AIRR null score sequences disagree with PSM results")
    if not table.empty and not np.array_equal(
        table["spec_idx"].map(eligible_psms.set_index("spec_idx")["Score"]).to_numpy(dtype=float),
        table["Score"].to_numpy(dtype=float),
    ):
        raise ValueError(f"{sample}: AIRR null scores disagree with raw PSM scores")
    observed_null_counts = {
        int(length): int(count) for length, count in table["Sequence"].str.len().value_counts().items()
    }
    expected_null_counts = {
        length: count
        for length, count in _length_count_map(
            sample,
            null_summary["null_matches_by_length"],
            field="match counts",
        ).items()
        if count > 0
    }
    if observed_null_counts != expected_null_counts:
        raise ValueError(f"{sample}: AIRR null artifact disagrees with its run summary")

    airr_targets = psm_results.loc[
        psm_results["competition_state"].eq("target") & psm_results["calibration_pool"].eq("airr")
    ]
    observed_target_counts = {
        int(length): int(count) for length, count in airr_targets["Sequence"].str.len().value_counts().items()
    }
    expected_target_counts = _length_count_map(
        sample,
        null_summary["target_counts_by_length"],
        field="target counts",
    )
    if observed_target_counts != expected_target_counts:
        raise ValueError(f"{sample}: AIRR target counts disagree with the fixed-null summary")
    if not set(airr_targets["spec_idx"]).issubset(eligible_sequences.index):
        raise ValueError(f"{sample}: AIRR targets were not included in the fixed-null search population")
    published_airr = airr_targets.reset_index(drop=True)
    if not published_airr.empty:
        recomputed_airr = calibrate_competition_table(
            published_airr,
            q_cutoff,
            score_population_complete=True,
            airr_null_scores=table,
            airr_null_replicates=cast("int", null_summary["replicates_searched"]),
        )
        for column in ("fdr_score", *CALIBRATION_RESULT_COLUMNS, "accepted"):
            if not _series_equal(published_airr[column], recomputed_airr[column]):
                raise ValueError(f"{sample}: AIRR calibration field {column} disagrees with fixed-null recomputation")
    tested_lengths = set(_length_list(sample, null_summary["tested_lengths"], field="tested lengths"))
    calibrated_lengths = set(airr_targets.loc[airr_targets["calibration_valid"], "Sequence"].str.len().astype(int))
    if calibrated_lengths != tested_lengths:
        raise ValueError(f"{sample}: AIRR targets were not calibrated for every tested peptide length")


def _ordered_origins(values: pd.Series) -> str:
    rank = {category: position for position, category in enumerate(CATEGORY_PRIORITY)}
    return json.dumps(sorted(set(values), key=lambda category: (rank.get(category, len(rank)), category)))


def _series_equal(actual: pd.Series, expected: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(expected):
        try:
            actual_values = pd.to_numeric(actual, errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError):
            return False
        expected_values = expected.to_numpy(dtype=float)
        return bool(np.array_equal(actual_values, expected_values, equal_nan=True))
    return actual.astype("string").equals(expected.astype("string"))


def _mapping_evidence(  # noqa: C901
    sample: str,
    sample_root: Path,
    psm_results: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    psm_mappings = pd.read_parquet(sample_root / "psm_mappings.parquet")
    provenance = pd.read_parquet(sample_root / "provenance.parquet")
    missing_links = set(PSM_MAPPING_COLUMNS) - set(psm_mappings.columns)
    if missing_links:
        raise ValueError(f"{sample}: PSM mappings are missing columns {sorted(missing_links)}")
    required_provenance = {"mapping_id", "physical_locus_id", *PROVENANCE_COLUMNS}
    missing_provenance = required_provenance - set(provenance.columns)
    if missing_provenance:
        raise ValueError(f"{sample}: provenance is missing columns {sorted(missing_provenance)}")
    if (
        provenance[["mapping_id", "physical_locus_id"]].isna().any().any()
        or provenance["mapping_id"].duplicated().any()
    ):
        raise ValueError(f"{sample}: provenance contains missing or duplicate mapping identities")
    if psm_mappings[list(PSM_MAPPING_COLUMNS)].isna().any().any():
        raise ValueError(f"{sample}: PSM mappings contain missing identities")
    if psm_mappings.duplicated(["spec_idx", "mapping_id"]).any():
        raise ValueError(f"{sample}: PSM mappings contain duplicate spectrum-to-mapping links")
    if not pd.api.types.is_bool_dtype(provenance["variant_supported"]) or provenance["variant_supported"].isna().any():
        raise ValueError(f"{sample}: provenance variant support must be non-null boolean")
    unknown_spectra = set(psm_mappings["spec_idx"]) - set(psm_results["spec_idx"])
    if unknown_spectra:
        raise ValueError(f"{sample}: PSM mappings reference unknown spectrum identifiers")

    evidence_columns = [
        "mapping_id",
        "physical_locus_id",
        "query_sequence",
        "resolved_seq",
        "category",
        "locus_type",
        "variant_supported",
        "source_locus",
        "source_start",
        "source_end",
    ]
    evidence = psm_mappings.merge(
        provenance[evidence_columns],
        on="mapping_id",
        how="left",
        validate="many_to_one",
        suffixes=("_link", "_provenance"),
        indicator=True,
    )
    if not evidence["_merge"].eq("both").all():
        raise ValueError(f"{sample}: PSM mappings reference unknown provenance mappings")
    if not evidence["physical_locus_id_link"].equals(evidence["physical_locus_id_provenance"]):
        raise ValueError(f"{sample}: PSM mappings disagree with provenance physical loci")
    evidence = evidence.merge(
        psm_results[["spec_idx", "Sequence"]],
        on="spec_idx",
        how="left",
        validate="many_to_one",
    )
    if not evidence["query_sequence"].eq(evidence["Sequence"]).all():
        raise ValueError(f"{sample}: PSM mappings disagree with spectrum peptide identities")
    return psm_mappings, provenance, evidence


def _validate_location_fields(
    sample: str,
    psm_results: pd.DataFrame,
    psm_mappings: pd.DataFrame,
    provenance: pd.DataFrame,
    evidence: pd.DataFrame,
) -> None:
    primary_origins = evidence.groupby("spec_idx")["category"].agg(collapse_priority)
    compatible_origins = evidence.groupby("spec_idx")["category"].agg(_ordered_origins)
    target_realizations = evidence.groupby("spec_idx")["resolved_seq"].nunique()
    expected = psm_results[["spec_idx", "Sequence"]].copy()
    expected["primary_origin"] = expected["spec_idx"].map(primary_origins).astype("string")
    expected["compatible_origins"] = expected["spec_idx"].map(compatible_origins).fillna("[]").astype("string")
    expected["n_target_realizations"] = expected["spec_idx"].map(target_realizations).fillna(0).astype("int64")
    expected = annotate_psm_locations(expected, psm_mappings, provenance)

    expected_has_target = psm_results["spec_idx"].isin(set(evidence["spec_idx"]))
    if not psm_results["has_target"].equals(expected_has_target):
        raise ValueError(f"{sample}: PSM result target membership disagrees with mapping evidence")
    for column in _LOCATION_FIELDS:
        if not _series_equal(psm_results[column], expected[column]):
            raise ValueError(f"{sample}: PSM result {column} disagrees with mapping evidence")

    pool_evidence = (
        evidence.assign(
            _has_cds=evidence["category"].eq("CDS"),
            _has_airr=evidence["locus_type"].eq("airr"),
        )
        .groupby("spec_idx", sort=False)[["_has_cds", "_has_airr"]]
        .any()
    )
    target_rows = psm_results.loc[psm_results["competition_state"].eq("target")]
    has_cds = target_rows["spec_idx"].map(pool_evidence["_has_cds"])
    has_airr = target_rows["spec_idx"].map(pool_evidence["_has_airr"])
    if has_cds.isna().any() or has_airr.isna().any():
        raise ValueError(f"{sample}: target competition pool disagrees with mapping evidence")
    expected_pool = pd.Series(
        np.where(has_cds.to_numpy(dtype=bool) | ~has_airr.to_numpy(dtype=bool), "genomic", "airr"),
        index=target_rows.index,
    )
    if (
        not target_rows["calibration_pool"].eq(expected_pool).all()
        or not target_rows["Decoy"].eq("T").all()
        or not target_rows["Annotation"].eq(target_rows["primary_origin"]).all()
    ):
        raise ValueError(f"{sample}: target competition pool disagrees with mapping evidence")


def _airr_junction_supported(row: object) -> bool:
    source_locus = row.source_locus
    try:
        locus = json.loads(source_locus)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid AIRR source locus metadata: {source_locus!r}") from error
    if (
        not isinstance(locus, dict)
        or type(locus.get("junction_start")) is not int
        or type(locus.get("junction_end")) is not int
    ):
        raise ValueError(f"invalid AIRR junction coordinates: {source_locus!r}")
    return int(row.source_start) < locus["junction_end"] and int(row.source_end) > locus["junction_start"]


def _load_sample_origin_records(  # noqa: PLR0913
    sample: str,
    sample_root: Path,
    summary: pd.DataFrame,
    q_cutoff: float,
    *,
    small_variants_assayed: bool,
    airr_assayed: bool,
    airr_null_min_len: int,
    airr_null_summary: dict[str, object] | None,
) -> pd.DataFrame:
    psm_results = pd.read_parquet(sample_root / "psm_results.parquet")
    _validate_psm_table(sample, psm_results, summary, q_cutoff)
    psm_mappings, provenance, evidence = _mapping_evidence(sample, sample_root, psm_results)
    _validate_airr_null_scores(
        sample,
        sample_root,
        psm_results,
        evidence,
        airr_assayed=airr_assayed,
        min_len=airr_null_min_len,
        q_cutoff=q_cutoff,
        null_summary=airr_null_summary,
    )
    if not small_variants_assayed and provenance["variant_supported"].any():
        raise ValueError(f"{sample}: reference-only run contains variant-supported provenance")
    if not airr_assayed and (provenance["locus_type"].eq("airr").any() or provenance["category"].eq("IG").any()):
        raise ValueError(f"{sample}: run without an AIRR assay contains AIRR provenance")
    _validate_location_fields(sample, psm_results, psm_mappings, provenance, evidence)

    accepted = psm_results.loc[psm_results["accepted"]].copy()
    expected = _metric_count(summary, sample, "accepted_psms_after_fdr")
    if len(accepted) != expected:
        raise ValueError(f"{sample}: PSM results contain {len(accepted)} accepted rows; expected {expected}")
    accepted = accepted.rename(columns={"Sequence": "peptide", "primary_origin": "origin"})
    accepted["small_variants_assayed"] = small_variants_assayed
    _validate_accepted_peptides(sample, sample_root, accepted)
    if accepted["origin"].isna().any():
        raise ValueError(f"{sample}: accepted PSM is missing a primary origin")
    if (accepted["variant_dependent"] & ~accepted["variant_compatible"]).any():
        raise ValueError(f"{sample}: variant dependence without variant compatibility")

    ig_evidence = evidence.loc[evidence["category"].eq("IG")]
    realizations_by_spectrum = (
        ig_evidence.groupby("spec_idx")["resolved_seq"].agg(lambda values: tuple(sorted(set(values)))).to_dict()
    )
    junction_by_spectrum = {
        spec_idx: any(_airr_junction_supported(row) for row in rows.itertuples(index=False))
        for spec_idx, rows in ig_evidence.groupby("spec_idx")
    }
    accepted["ig_realizations"] = [
        realizations_by_spectrum.get(spec_idx, ()) if origin == "IG" else ()
        for spec_idx, origin in zip(accepted["spec_idx"], accepted["origin"], strict=True)
    ]
    accepted["ig_junction_supported"] = [
        junction_by_spectrum.get(spec_idx, False) if origin == "IG" else False
        for spec_idx, origin in zip(accepted["spec_idx"], accepted["origin"], strict=True)
    ]
    if accepted.loc[accepted["origin"].eq("IG"), "ig_realizations"].map(len).eq(0).any():
        raise ValueError(f"{sample}: accepted IG PSM has no compatible AIRR realization")
    return accepted[
        [
            "peptide",
            "origin",
            "variant_compatible",
            "variant_dependent",
            "small_variants_assayed",
            "ig_realizations",
            "ig_junction_supported",
        ]
    ].reset_index(drop=True)


def _donor_ids(
    manifest: pd.DataFrame,
    samples: tuple[str, ...],
    *,
    require_explicit: bool,
) -> dict[str, str]:
    if "donor" not in manifest:
        if require_explicit:
            raise ValueError("AIRR cohort attribution requires an explicit donor column")
        return {sample: sample for sample in samples}
    donor_by_sample: dict[str, str] = {}
    for sample in samples:
        donor = manifest.loc[sample, "donor"]
        if not isinstance(donor, str) or donor.strip() in {"", "-", "."}:
            if require_explicit:
                raise ValueError(f"{sample}: cohort donor identifier is missing")
            donor_by_sample[sample] = sample
        else:
            donor_by_sample[sample] = donor.strip()
    return donor_by_sample


def _annotate_airr_presence(  # noqa: C901, PLR0912, PLR0915
    records_by_sample: dict[str, pd.DataFrame],
    manifest: pd.DataFrame,
    samples: tuple[str, ...],
    source_contract: dict[str, object],
) -> tuple[dict[str, pd.DataFrame], dict[str, str], dict[str, dict[str, object]]]:
    donor_by_sample = _donor_ids(
        manifest,
        samples,
        require_explicit=bool(source_contract["airr_assayed"]),
    )
    donors = set(donor_by_sample.values())
    n_airr_assayed = len(donors) if source_contract["airr_assayed"] else 0
    annotated = {sample: records.copy() for sample, records in records_by_sample.items()}
    for records in annotated.values():
        records["n_airr_present"] = 0
        records["n_ms_detected"] = 0
        records["n_airr_assayed"] = n_airr_assayed
        records["ig_repertoire_status"] = pd.NA

    ig_records = [
        (sample, row)
        for sample, records in annotated.items()
        for row in records.loc[records["origin"].eq("IG")].itertuples()
    ]
    if not ig_records:
        return annotated, donor_by_sample, {}
    if not source_contract["airr_assayed"]:
        raise ValueError("IG assignments are present although the completed runs have no AIRR assays")

    candidates_by_peptide: dict[str, set[str]] = {}
    ms_donors_by_peptide: dict[str, set[str]] = {}
    for sample, row in ig_records:
        candidates_by_peptide.setdefault(row.peptide, set()).update(row.ig_realizations)
        ms_donors_by_peptide.setdefault(row.peptide, set()).add(donor_by_sample[sample])
    all_candidates = set().union(*candidates_by_peptide.values())

    sample_inputs = cast("dict[str, dict[str, object]]", source_contract["sample_inputs"])
    paths_by_donor: dict[str, set[Path]] = {}
    expected_by_path: dict[Path, dict[str, object]] = {}
    for sample in samples:
        airr_identity = cast("dict[str, object]", sample_inputs[sample]["ig_airr"])
        path = Path(cast("str", airr_identity["path"]))
        paths_by_donor.setdefault(donor_by_sample[sample], set()).add(path)
        previous_identity = expected_by_path.setdefault(path, airr_identity)
        if previous_identity != airr_identity:
            raise ValueError(f"AIRR repertoire path has inconsistent input identities: {path}")
    donor_by_path: dict[Path, str] = {}
    for donor, paths in paths_by_donor.items():
        for path in paths:
            previous = donor_by_path.setdefault(path, donor)
            if previous != donor:
                raise ValueError(f"AIRR repertoire path is assigned to multiple donor IDs: {path}")
    path_presence: dict[Path, set[str]] = {}
    path_snapshots: dict[str, dict[str, object]] = {}
    presence_by_donor: dict[str, set[str]] = {}
    for donor, paths in paths_by_donor.items():
        present: set[str] = set()
        for path in paths:
            if path not in path_presence:
                path_presence[path], snapshot = airr_peptide_presence_snapshot(path, all_candidates)
                if snapshot != expected_by_path[path]:
                    raise ValueError(f"AIRR repertoire changed after the completed source run: {path}")
                path_snapshots[str(path)] = snapshot
            present.update(path_presence[path])
        presence_by_donor[donor] = present

    metrics_by_peptide: dict[str, tuple[int, int, str]] = {}
    for peptide, candidates in candidates_by_peptide.items():
        present_donors = {donor for donor, present in presence_by_donor.items() if not candidates.isdisjoint(present)}
        if not present_donors:
            raise ValueError(f"accepted IG peptide {peptide!r} is absent from every bound AIRR repertoire")
        status = "IG repertoire-unique" if len(present_donors) == 1 else "IG repertoire-shared"
        metrics_by_peptide[peptide] = (
            len(present_donors),
            len(ms_donors_by_peptide[peptide]),
            status,
        )

    for sample, records in annotated.items():
        is_ig = records["origin"].eq("IG")
        for index in records.index[is_ig]:
            peptide = records.loc[index, "peptide"]
            n_present, n_detected, status = metrics_by_peptide[peptide]
            if donor_by_sample[sample] not in {
                donor
                for donor, present in presence_by_donor.items()
                if not candidates_by_peptide[peptide].isdisjoint(present)
            }:
                raise ValueError(f"{sample}: accepted IG peptide {peptide!r} is absent from its own AIRR repertoire")
            records.loc[index, "n_airr_present"] = n_present
            records.loc[index, "n_ms_detected"] = n_detected
            records.loc[index, "ig_repertoire_status"] = status
    return annotated, donor_by_sample, path_snapshots


def load_accepted_origin_records(
    results_root: Path,
    manifest_path: Path,
    samples: tuple[str, ...],
    *,
    min_len: int = 8,
    max_len: int = 40,
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """Load authoritative accepted PSM origin records.

    Parameters
    ----------
    results_root : pathlib.Path
        Directory containing one completed Kaleidoscope output per sample.
    manifest_path : pathlib.Path
        Cohort input manifest.
    samples : tuple[str, ...]
        Samples to include.
    min_len, max_len : int
        Source peptide length bounds used by each completed run.

    Returns
    -------
    tuple[dict[str, pandas.DataFrame], dict[str, object]]
        Accepted spectrum records and their validated common run contract.
    """
    manifest, public_roots = _load_manifest(manifest_path, results_root, samples)
    with ExitStack() as leases:
        sample_roots = {
            sample: leases.enter_context(generation_reader(public_roots[sample], generation_marker="run_manifest.json"))
            for sample in samples
        }
        summaries, source_contract = _load_source_contract(
            manifest,
            sample_roots,
            samples,
            (min_len, max_len),
        )
        q_cutoff = float(source_contract["q_cutoff"])
        small_variants_assayed = cast("dict[str, bool]", source_contract["small_variants_assayed"])
        airr_assayed = bool(source_contract["airr_assayed"])
        airr_null_summaries = cast(
            "dict[str, dict[str, object] | None]",
            source_contract["airr_null_summaries"],
        )
        search_contract = cast("dict[str, object]", source_contract["search"])
        airr_null_min_len = max(min_len, cast("int", search_contract["ig_min_len"]))
        records_by_sample = {
            sample: _load_sample_origin_records(
                sample,
                sample_roots[sample],
                summaries[sample],
                q_cutoff,
                small_variants_assayed=small_variants_assayed[sample],
                airr_assayed=airr_assayed,
                airr_null_min_len=airr_null_min_len,
                airr_null_summary=airr_null_summaries[sample],
            )
            for sample in samples
        }
        records_by_sample, donor_by_sample, airr_scan_inputs = _annotate_airr_presence(
            records_by_sample,
            manifest,
            samples,
            source_contract,
        )
        source_contract["donor_by_sample"] = donor_by_sample
        source_contract["airr_scan_inputs"] = airr_scan_inputs
        source_contract["source_generations"] = {
            sample: {
                "generation_path": str(sample_roots[sample]),
                "files": {
                    filename: _content_identity(sample_roots[sample] / filename) for filename in _SOURCE_OUTPUT_FILES
                },
            }
            for sample in samples
        }
        return records_by_sample, source_contract


def _small_variant_assay_availability(sample: str, records: pd.DataFrame) -> pd.Series:
    if "small_variants_assayed" not in records:
        raise ValueError(f"{sample}: accepted records are missing small-variant assay availability")
    availability = records["small_variants_assayed"]
    if (
        availability.isna().any()
        or not pd.api.types.is_bool_dtype(availability)
        or (not availability.empty and not availability.eq(availability.iloc[0]).all())
    ):
        raise ValueError(f"{sample}: small-variant assay availability must be one non-null boolean")
    if ((~availability) & (records["variant_compatible"] | records["variant_dependent"])).any():
        raise ValueError(f"{sample}: reference-only records contain variant-supported genomic evidence")
    return availability


def classify_origin_status(  # noqa: C901
    records_by_sample: Mapping[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Assign genomic variant status and repertoire-based IG status.

    For samples with a bound small-variant assay, genomic status follows the
    selected-origin realization definitions used by :mod:`kaleidoscope.deliverables`.
    Reference-only non-IG records have unavailable genomic variant status. IG status
    is based on exact presence of compatible peptide realizations across the bound
    AIRR repertoires, not on cross-sample mass-spectrometry detection.

    Parameters
    ----------
    records_by_sample : collections.abc.Mapping[str, pandas.DataFrame]
        Accepted PSM-level origin records for every sample in the comparison cohort.

    Returns
    -------
    tuple[dict[str, pandas.DataFrame], pandas.DataFrame]
        Classified PSM records keyed by sample and repertoire/MS prevalence metrics
        for every accepted IG peptide.
    """
    if not records_by_sample:
        raise ValueError("At least one sample is required")

    ig_metric_columns = [
        "n_airr_present",
        "n_airr_assayed",
        "n_ms_detected",
        "ig_junction_supported",
        "ig_repertoire_status",
    ]
    ig_tables: list[pd.DataFrame] = []
    classified: dict[str, pd.DataFrame] = {}
    for sample, records in records_by_sample.items():
        availability = _small_variant_assay_availability(sample, records)
        ig = records["origin"].eq("IG")
        if ig.any():
            missing = set(ig_metric_columns) - set(records.columns)
            if missing:
                raise ValueError(f"{sample}: IG records are missing repertoire metrics: {sorted(missing)}")
            ig_table = records.loc[ig, ["peptide", *ig_metric_columns]].copy()
            for column in ("n_airr_present", "n_airr_assayed", "n_ms_detected"):
                if ig_table[column].isna().any() or not pd.api.types.is_integer_dtype(ig_table[column]):
                    raise ValueError(f"{sample}: IG {column} must be non-null integer")
            if (
                (ig_table["n_airr_present"] < 1).any()
                or (ig_table["n_airr_present"] > ig_table["n_airr_assayed"]).any()
                or (ig_table["n_ms_detected"] < 1).any()
            ):
                raise ValueError(f"{sample}: IG repertoire/MS prevalence metrics are inconsistent")
            if ig_table["ig_junction_supported"].isna().any() or not pd.api.types.is_bool_dtype(
                ig_table["ig_junction_supported"]
            ):
                raise ValueError(f"{sample}: IG junction support must be non-null boolean")
            ig_tables.append(ig_table)

        genomic = ~ig
        assayed_genomic = genomic & availability
        status = pd.Series(pd.NA, index=records.index, dtype="object")
        status.loc[genomic & ~availability] = "Genomic variant status unavailable"
        status.loc[assayed_genomic] = "Genomic reference-compatible"
        status.loc[assayed_genomic & records["variant_compatible"] & ~records["variant_dependent"]] = (
            "Genomic mixed reference/variant"
        )
        status.loc[assayed_genomic & records["variant_dependent"]] = "Genomic variant-dependent (unphased)"
        if ig.any():
            status.loc[ig] = records.loc[ig, "ig_repertoire_status"]
        classified[sample] = records.assign(status=status)

    prevalence_columns = [
        "peptide",
        "n_airr_present",
        "n_airr_assayed",
        "airr_prevalence",
        "n_ms_detected",
        "junction_supported",
        "status",
    ]
    prevalence_rows: list[dict[str, object]] = []
    if ig_tables:
        all_ig = pd.concat(ig_tables, ignore_index=True)
        for peptide, rows in all_ig.groupby("peptide", sort=True):
            metrics = {
                column: rows[column].drop_duplicates().tolist()
                for column in (*ig_metric_columns[:3], "ig_repertoire_status")
            }
            inconsistent = {column: values for column, values in metrics.items() if len(values) != 1}
            if inconsistent:
                raise ValueError(f"IG peptide {peptide!r} has inconsistent cohort metrics: {inconsistent}")
            n_present = metrics["n_airr_present"][0]
            n_assayed = metrics["n_airr_assayed"][0]
            prevalence_rows.append(
                {
                    "peptide": peptide,
                    "n_airr_present": n_present,
                    "n_airr_assayed": n_assayed,
                    "airr_prevalence": n_present / n_assayed,
                    "n_ms_detected": metrics["n_ms_detected"][0],
                    "junction_supported": bool(rows["ig_junction_supported"].any()),
                    "status": metrics["ig_repertoire_status"][0],
                }
            )
    ig_prevalence = pd.DataFrame(prevalence_rows, columns=prevalence_columns)
    return classified, ig_prevalence


def summarize_origin_status(
    records_by_sample: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Count accepted spectra by sample, selected origin, and status.

    Parameters
    ----------
    records_by_sample : collections.abc.Mapping[str, pandas.DataFrame]
        Classified accepted PSM records returned by :func:`classify_origin_status`.

    Returns
    -------
    pandas.DataFrame
        Tidy table with ``sample``, ``origin``, ``status``, and ``n_spectra`` columns.
    """
    rows = []
    for sample, records in records_by_sample.items():
        counts = records.groupby(["origin", "status"], sort=False).size().rename("n_spectra").reset_index()
        counts.insert(0, "sample", sample)
        rows.append(counts)
    return pd.concat(rows, ignore_index=True)


def main(  # noqa: PLR0913
    results_root: Path = typer.Option(..., exists=True, file_okay=False),
    manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    out_dir: Path = typer.Option(Path("results/kaleidoscope_cohort_attribution")),
    exclude_sample: list[str] | None = typer.Option(None, "--exclude-sample"),
    min_len: int = typer.Option(8),
    max_len: int = typer.Option(40),
) -> None:
    """Generate auditable cohort-level origin and repertoire-attribution tables."""
    manifest_table = _read_manifest_table(manifest)
    excluded = set(exclude_sample or [])
    unknown_exclusions = sorted(excluded.difference(manifest_table["sample"]))
    if unknown_exclusions:
        raise typer.BadParameter(f"Excluded samples absent from manifest: {unknown_exclusions}")
    samples = tuple(sample for sample in manifest_table["sample"] if sample not in excluded)

    records, source_contract = load_accepted_origin_records(
        results_root,
        manifest,
        samples,
        min_len=min_len,
        max_len=max_len,
    )
    classified, ig_prevalence = classify_origin_status(records)
    counts = summarize_origin_status(classified)

    metadata = {
        "version": 2,
        "results_root": str(results_root.resolve()),
        "manifest": str(manifest.resolve()),
        "samples": list(samples),
        "excluded_samples": sorted(excluded),
        "min_len": min_len,
        "max_len": max_len,
        "q_cutoff": source_contract["q_cutoff"],
        "source_run_contract": source_contract,
        "accepted_spectra": int(counts["n_spectra"].sum()),
        "definitions": {
            "genomic_variant_status_unavailable": (
                "the sample's completed source run has no bound small-variant assay"
            ),
            "genomic_reference_compatible": (
                "the sample has a bound small-variant assay and no selected-origin genomic realization "
                "requires a variant"
            ),
            "genomic_mixed_reference_variant": (
                "the sample has a bound small-variant assay and selected-origin genomic realizations include "
                "both reference-compatible and variant-supported paths"
            ),
            "genomic_variant_dependent_unphased": (
                "the sample has a bound small-variant assay and every selected-origin genomic realization is "
                "variant-supported; phase is not modeled"
            ),
            "ig_repertoire_shared": (
                "compatible peptide realization occurs in at least two distinct bound donor AIRR repertoires"
            ),
            "ig_repertoire_unique": (
                "compatible peptide realization occurs in exactly one distinct bound donor AIRR repertoire"
            ),
            "n_ms_detected": "distinct donor IDs with an accepted IG-origin PSM for the peptide",
        },
    }
    validate_output_path(out_dir, generation_marker="attribution_manifest.json")
    with generation_stage(out_dir) as staged:
        counts.to_csv(staged / "sample_origin_status.csv", index=False)
        ig_prevalence.to_csv(staged / "ig_peptide_prevalence.csv", index=False)
        metadata["outputs"] = {}
        for filename in ("sample_origin_status.csv", "ig_peptide_prevalence.csv"):
            identity = _content_identity(staged / filename)
            metadata["outputs"][filename] = {
                "sha256": identity["sha256"],
                "size": identity["size"],
            }
        (staged / "attribution_manifest.json").write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
        publish_generation(staged, out_dir, generation_marker="attribution_manifest.json")
    logger.info(
        "wrote {} accepted spectra across {} samples to {}", metadata["accepted_spectra"], len(samples), out_dir
    )


if __name__ == "__main__":
    typer.run(main)
