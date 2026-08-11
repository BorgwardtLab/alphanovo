"""Validate completed Kaleidoscope runs and their cohort manifest.

Every published run is re-derived from the files on disk rather than trusted: the artifact
inventory, the embedded run contract, the per-spectrum competition, the mapping evidence behind
each published location field, and the AIRR fixed-null calibration are all recomputed and
compared. A truncated, hand-edited, or stale result therefore fails here instead of quietly
becoming a smaller cohort. :mod:`kaleidoscope.cohort_attribution` consumes what this module
certifies.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from alphanovo.utils.prediction_provenance import canonical_json_digest
from kaleidoscope.annotate import collapse_priority, ordered_origins_json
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
from kaleidoscope.prediction_validation import validate_prediction_generation_identity
from kaleidoscope.result_io import RUN_CONTRACT_KEY, validate_parquet_contracts
from kaleidoscope.run_contract import (
    RUN_CSV_FILES,
    RUN_PARQUET_FILES,
    RUN_RESULT_FILES,
    build_search_request,
    content_file_identity,
    file_identity,
    is_safe_sample_id,
)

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
_RUN_OUTPUT_FILES = tuple(sorted(RUN_RESULT_FILES))
_RUN_CONTRACT_FIELDS = frozenset(
    {
        "sample",
        "request_digest",
        "search_implementation",
        "inputs",
        "search",
        "search_summary",
        "execution",
        "statistical_control",
        "artifacts",
        "csv_artifacts",
    }
)
_MANIFEST_COLUMNS = frozenset(
    {
        "sample",
        "predictions",
        "spectrum_hdf",
        "somatic_vcf",
        "germline_candidate_vcf",
        "ig_airr",
        "donor",
        "variant_sample",
    }
)


@dataclass(frozen=True)
class RunSearchContract:
    """One completed run's validated search parameters, inputs, and statistics.

    Attributes
    ----------
    search : dict[str, object]
        Effective search semantics and length bounds.
    inputs : dict[str, object]
        Content identities of every run input, including absent optional ones.
    statistical_control : dict[str, object]
        Published statistical-control contract for the run's Q-value cutoff.
    airr_null_summary : dict[str, object] or None
        Fixed-null summary, or ``None`` for a run without an AIRR assay.
    implementation : dict[str, object]
        Identity of the search implementation that produced the run.
    contract_sha256 : str
        Digest of the whole embedded run contract, reused as the source-result identity.
    """

    search: dict[str, object]
    inputs: dict[str, object]
    statistical_control: dict[str, object]
    airr_null_summary: dict[str, object] | None
    implementation: dict[str, object]
    contract_sha256: str


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _optional_manifest_input(value: object) -> str | None:
    if not isinstance(value, str) or value.strip() in {"", "-"}:
        return None
    return value


def read_manifest_table(path: Path) -> pd.DataFrame:
    """Read a cohort manifest as literal strings.

    Parameters
    ----------
    path : pathlib.Path
        Tab-separated manifest path.

    Returns
    -------
    pandas.DataFrame
        Manifest with every cell kept as the exact written string.
    """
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


def _validate_manifest_schema(manifest: pd.DataFrame) -> None:
    removed_columns = {"manta_vcf", "mutect2_vcf", "variant_preparation"}.intersection(manifest.columns)
    if removed_columns:
        raise ValueError(f"Manifest contains removed preflight columns: {sorted(removed_columns)}")
    missing_columns = _MANIFEST_COLUMNS.difference(manifest.columns)
    if missing_columns:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing_columns)}")
    unexpected_columns = set(manifest.columns).difference(_MANIFEST_COLUMNS)
    if unexpected_columns:
        raise ValueError(f"Manifest contains unexpected columns: {sorted(unexpected_columns)}")


def _validate_manifest_rows(manifest: pd.DataFrame) -> None:
    # `is_safe_sample_id` is the producer's own admissible-sample domain, so a cohort can only
    # contain samples a run could have been published for. It also rejects the leading `=`, `+`,
    # `-`, and `@` that a spreadsheet would execute out of the published CSV artifacts; the CSV
    # values themselves are written verbatim.
    invalid_samples = [repr(sample) for sample in manifest["sample"] if not is_safe_sample_id(sample)]
    if invalid_samples:
        raise ValueError(f"Manifest contains unsafe sample IDs: {invalid_samples}")
    duplicate_samples = sorted(manifest.loc[manifest["sample"].duplicated(), "sample"].unique())
    if duplicate_samples:
        raise ValueError(f"Manifest contains duplicate samples: {duplicate_samples}")
    for row in manifest.itertuples(index=False):
        required_values = {
            "predictions": row.predictions,
            "spectrum_hdf": row.spectrum_hdf,
            "donor": row.donor,
        }
        missing_values = [
            column
            for column, value in required_values.items()
            if not isinstance(value, str) or value.strip() in {"", "-", "."}
        ]
        if missing_values:
            raise ValueError(f"{row.sample}: manifest is missing required values: {missing_values}")
        somatic_vcf = _optional_manifest_input(row.somatic_vcf)
        germline_candidate_vcf = _optional_manifest_input(row.germline_candidate_vcf)
        variant_sample = _optional_manifest_input(row.variant_sample)
        if germline_candidate_vcf is not None and somatic_vcf is None:
            raise ValueError(f"{row.sample}: germline candidates require a somatic VCF")
        if somatic_vcf is not None and variant_sample is None:
            raise ValueError(f"{row.sample}: somatic variants require variant_sample")
        if somatic_vcf is None and variant_sample is not None:
            raise ValueError(f"{row.sample}: variant_sample requires a somatic VCF")


def load_manifest(
    manifest_source: Path | pd.DataFrame,
    results_root: Path,
    samples: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, Path]]:
    """Validate a cohort manifest and settle each sample's result directory.

    Parameters
    ----------
    manifest_source : pathlib.Path or pandas.DataFrame
        Manifest path, or an already snapshot-bound parsed table.
    results_root : pathlib.Path
        Directory holding one completed run per sample.
    samples : tuple[str, ...]
        Samples to include.

    Returns
    -------
    tuple[pandas.DataFrame, dict[str, pathlib.Path]]
        Manifest indexed by sample, and each included sample's result directory.
    """
    if not samples:
        raise ValueError("At least one sample is required")
    manifest_table = (
        manifest_source.copy() if isinstance(manifest_source, pd.DataFrame) else read_manifest_table(manifest_source)
    )
    _validate_manifest_schema(manifest_table)
    _validate_manifest_rows(manifest_table)
    manifest = manifest_table.set_index("sample")
    missing_samples = sorted(set(samples).difference(manifest.index))
    if missing_samples:
        raise ValueError(f"Samples absent from manifest: {missing_samples}")
    return manifest, _resolve_sample_roots(manifest, results_root, samples)


def expected_input_contract(manifest: pd.DataFrame, sample: str) -> dict[str, object]:
    """Describe the inputs the manifest claims one completed run consumed.

    Uses stat-only identities so a multi-gigabyte prediction CSV or spectrum HDF is never
    re-hashed just to check that the cohort points at the same file the run read.

    Parameters
    ----------
    manifest : pandas.DataFrame
        Manifest indexed by sample.
    sample : str
        Sample to describe.

    Returns
    -------
    dict[str, object]
        Input identities keyed by manifest column, plus the ``variant_sample`` label.
    """

    def identity(column: str) -> dict[str, object] | None:
        return file_identity(_optional_manifest_input(manifest.loc[sample, column]))

    prediction_path = _optional_manifest_input(manifest.loc[sample, "predictions"])
    spectrum_hdf_path = _optional_manifest_input(manifest.loc[sample, "spectrum_hdf"])
    if prediction_path is None or spectrum_hdf_path is None:
        raise ValueError(f"{sample}: predictions and spectrum_hdf paths are required")
    predictions = file_identity(prediction_path)
    spectrum_hdf = file_identity(spectrum_hdf_path)
    assert predictions is not None
    assert spectrum_hdf is not None
    return {
        "predictions": predictions,
        "spectrum_hdf": spectrum_hdf,
        "somatic_vcf": identity("somatic_vcf"),
        "germline_candidate_vcf": identity("germline_candidate_vcf"),
        "ig_airr": identity("ig_airr"),
        "variant_sample": _optional_manifest_input(manifest.loc[sample, "variant_sample"]),
    }


def metric_count(summary: pd.DataFrame, sample: str, metric: str) -> int:
    """Read one mapping-summary metric as a non-negative integer count.

    Parameters
    ----------
    summary : pandas.DataFrame
        Mapping summary indexed by metric.
    sample : str
        Sample the summary belongs to, used only in error messages.
    metric : str
        Metric row to read.

    Returns
    -------
    int
        The metric's count.
    """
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
    if not isinstance(value, dict) or not {"path", "size", "mtime_ns", "sha256"} <= set(value):
        return False
    core = {name: value[name] for name in ("path", "size", "mtime_ns")}
    return _is_file_identity(core) and _is_sha256(value["sha256"])


def _is_search_implementation_identity(value: object) -> bool:
    # Content digest and module inventory are what make the identity reproducible; the identity
    # carries no schema counter to check, and any extra key it grows still enters the request
    # digest, so drift is caught there rather than by pinning a number here.
    if not isinstance(value, dict):
        return False
    modules = value.get("modules")
    return (
        _is_sha256(value.get("sha256"))
        and isinstance(modules, list)
        and bool(modules)
        and all(isinstance(module, str) and module for module in modules)
        and len(set(modules)) == len(modules)
    )


def content_identity(path: Path) -> dict[str, object]:
    """Return the content identity of a file that must exist.

    Parameters
    ----------
    path : pathlib.Path
        Existing file.

    Returns
    -------
    dict[str, object]
        Path, size, modification time, and SHA-256 digest.
    """
    identity = content_file_identity(path)
    assert identity is not None
    return identity


def _validate_output_contract(sample: str, sample_root: Path, contract: Mapping[str, object]) -> None:
    if sample_root.is_symlink() or not sample_root.is_dir():
        raise ValueError(f"{sample}: source result must be a final direct directory")
    observed_files = {path.name for path in sample_root.iterdir()}
    if observed_files != set(_RUN_OUTPUT_FILES):
        raise ValueError(
            f"{sample}: source result has unexpected artifacts: "
            f"expected={sorted(_RUN_OUTPUT_FILES)}, observed={sorted(observed_files)}"
        )
    if contract.get("artifacts") != sorted(RUN_RESULT_FILES):
        raise ValueError(f"{sample}: embedded result contract has an invalid artifact inventory")
    csv_artifacts = contract.get("csv_artifacts")
    if not isinstance(csv_artifacts, dict) or set(csv_artifacts) != set(RUN_CSV_FILES):
        raise ValueError(f"{sample}: embedded result contract has invalid CSV identities")
    for filename in RUN_CSV_FILES:
        identity = csv_artifacts[filename]
        observed = content_identity(sample_root / filename)
        if (
            not isinstance(identity, dict)
            or set(identity) != {"sha256", "size"}
            or identity != {"sha256": observed["sha256"], "size": observed["size"]}
        ):
            raise ValueError(f"{sample}: CSV artifact does not match embedded metadata: {filename}")


def _is_prediction_identity(value: object) -> bool:
    if not _is_content_file_identity(value):
        return False
    assert isinstance(value, dict)
    integrity = value.get("integrity")
    if not isinstance(integrity, dict) or integrity.get("completion_verified") is not True:
        return False
    try:
        validate_prediction_generation_identity(value.get("generation"))
    except (TypeError, ValueError):
        return False
    return True


def _is_variant_preparation_identity(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    required = {
        "sample",
        "inputs",
        "source_sample_identity",
        "germline_candidate_contract",
        "counts",
        "prepared_vcf",
    }
    prepared = value.get("prepared_vcf")
    return (
        set(value) == required
        and isinstance(value["sample"], str)
        and isinstance(value["inputs"], dict)
        and isinstance(value["source_sample_identity"], dict)
        and isinstance(value["germline_candidate_contract"], dict)
        and isinstance(value["counts"], dict)
        and isinstance(prepared, dict)
        and set(prepared) == {"sha256", "size"}
        and _is_sha256(prepared["sha256"])
        and isinstance(prepared["size"], int)
        and not isinstance(prepared["size"], bool)
        and prepared["size"] >= 0
    )


def load_mapping_summary(sample: str, sample_root: Path) -> tuple[pd.DataFrame, float]:
    """Read one run's mapping summary and its single Q-value threshold.

    Parameters
    ----------
    sample : str
        Sample the result belongs to.
    sample_root : pathlib.Path
        Completed run directory.

    Returns
    -------
    tuple[pandas.DataFrame, float]
        Summary indexed by metric, and the run's Q-value cutoff.
    """
    summary = pd.read_csv(sample_root / "mapping_summary.csv")
    missing_columns = {"metric", "count", "q_cutoff"}.difference(summary.columns)
    if missing_columns:
        raise ValueError(f"{sample}: mapping summary is missing columns {sorted(missing_columns)}")
    if summary["metric"].duplicated().any():
        raise ValueError(f"{sample}: mapping summary contains duplicate metrics")
    required_metrics = {"accepted_psms_after_fdr", "search_eligible_psms", "bag_min_seed"}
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
        metric_count(summary_by_metric, sample, metric)
    return summary_by_metric, sample_q_cutoff


def _validate_search_contract(sample: str, value: object, *, airr_assayed: bool) -> dict[str, object]:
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
    if bag_min_seed < 3 or min_len < 1 or max_len < min_len or ig_min_len < 9:
        raise ValueError(f"{sample}: run manifest has invalid search bounds")
    # `ig_min_len` is published by every run, including runs that searched no repertoire, where it
    # gates nothing. Only an AIRR-assayed run needs a searchable IG length window, so a
    # genomic-only run with a short `max_len` stays a valid cohort member.
    if airr_assayed and ig_min_len > max_len:
        raise ValueError(f"{sample}: AIRR-assayed run has an IG length floor above its peptide length ceiling")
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
    if summary["seed"] != AIRR_NULL_SEED or summary["replicates"] != AIRR_NULL_REPLICATES:
        raise ValueError(f"{sample}: embedded result has an unsupported AIRR null policy")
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
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError(f"{sample}: embedded result has an invalid AIRR input-selection summary")
    summary = cast("dict[str, int]", value)
    if any(
        not isinstance(summary[field], int) or isinstance(summary[field], bool) or summary[field] < 0
        for field in required
    ):
        raise ValueError(f"{sample}: AIRR input-selection counts must be non-negative integers")
    if summary["input_rows"] != summary["retained_records"] + sum(
        summary[field] for field in required - {"input_rows", "retained_records"}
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
        input_selection is not None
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
        if metric_count(summary, sample, metric) != count:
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
        raise TypeError(f"{sample}: embedded run input contract must be an object")
    contract = cast("dict[str, object]", value)
    required_inputs = {
        "predictions",
        "spectrum_hdf",
        "ref_fasta",
        "gtf",
        "somatic_vcf",
        "germline_candidate_vcf",
        "variant_preparation",
        "ig_airr",
    }
    if set(contract) != required_inputs:
        raise ValueError(f"{sample}: embedded run input contract has unexpected or missing fields")
    if not _is_prediction_identity(contract["predictions"]) or any(
        not _is_content_file_identity(contract[name]) for name in ("spectrum_hdf", "ref_fasta", "gtf")
    ):
        raise ValueError(f"{sample}: embedded run metadata has invalid required input identities")
    optional_inputs = ("somatic_vcf", "germline_candidate_vcf", "ig_airr")
    if any(contract[name] is not None and not _is_content_file_identity(contract[name]) for name in optional_inputs):
        raise ValueError(f"{sample}: embedded run metadata has invalid optional input identities")
    preparation = contract["variant_preparation"]
    if (preparation is None) != (contract["somatic_vcf"] is None):
        raise ValueError(f"{sample}: variant preparation and somatic assay availability disagree")
    if preparation is not None:
        if not _is_variant_preparation_identity(preparation):
            raise ValueError(f"{sample}: embedded variant preparation metadata is invalid")
        assert isinstance(preparation, dict)
        preparation_inputs = preparation["inputs"]
        assert isinstance(preparation_inputs, dict)
        expected = {
            "somatic_vcf": contract["somatic_vcf"],
            "germline_candidate_vcf": contract["germline_candidate_vcf"],
            "reference_fasta": contract["ref_fasta"],
        }
        if preparation_inputs != expected:
            raise ValueError(f"{sample}: variant preparation inputs disagree with run inputs")
    return contract


def _validate_execution_contract(sample: str, value: object) -> dict[str, int]:
    if not isinstance(value, dict) or set(value) != {"window_size", "workers"}:
        raise ValueError(f"{sample}: embedded execution contract is invalid")
    window_size = value["window_size"]
    workers = value["workers"]
    if (
        not isinstance(window_size, int)
        or isinstance(window_size, bool)
        or window_size < 1
        or not isinstance(workers, int)
        or isinstance(workers, bool)
        or workers < 1
    ):
        raise ValueError(f"{sample}: embedded execution contract is invalid")
    return {"window_size": window_size, "workers": workers}


def _validate_manifest_agreement(
    sample: str,
    inputs: Mapping[str, object],
    expected_inputs: Mapping[str, object],
) -> None:
    for name in ("predictions", "spectrum_hdf", "somatic_vcf", "germline_candidate_vcf", "ig_airr"):
        expected = expected_inputs[name]
        observed = inputs[name]
        if expected is None:
            matches = observed is None
        elif isinstance(observed, dict) and isinstance(expected, dict):
            matches = all(observed.get(field) == expected[field] for field in expected)
        else:
            matches = False
        if not matches:
            raise ValueError(f"{sample}: cohort manifest {name} does not match the completed run")


def load_run_contract(sample: str, run_dir: Path) -> dict[str, object]:
    """Read one completed run's embedded contract and check its artifact inventory.

    Parameters
    ----------
    sample : str
        Sample the run must be published for.
    run_dir : pathlib.Path
        Completed run directory.

    Returns
    -------
    dict[str, object]
        The single contract embedded identically in every Parquet artifact.
    """
    contract = validate_parquet_contracts(run_dir, RUN_PARQUET_FILES, metadata_key=RUN_CONTRACT_KEY)
    if set(contract) != _RUN_CONTRACT_FIELDS:
        raise ValueError(f"{sample}: embedded run metadata has unexpected or missing fields")
    if contract["sample"] != sample:
        raise ValueError(f"{sample}: embedded sample identity does not match the cohort manifest")
    _validate_output_contract(sample, run_dir, contract)
    return contract


def load_run_search_contract(
    sample: str,
    sample_root: Path,
    summary: pd.DataFrame,
    expected_inputs: Mapping[str, object],
) -> RunSearchContract:
    """Validate one completed run against its manifest row and its own request digest.

    Parameters
    ----------
    sample : str
        Sample the run was published for.
    sample_root : pathlib.Path
        Completed run directory.
    summary : pandas.DataFrame
        Mapping summary indexed by metric, from :func:`load_mapping_summary`.
    expected_inputs : collections.abc.Mapping[str, object]
        Manifest-derived input identities, from :func:`expected_input_contract`.

    Returns
    -------
    RunSearchContract
        The run's validated search parameters, inputs, and statistics.
    """
    result_contract = load_run_contract(sample, sample_root)
    inputs = _validate_input_contract(sample, result_contract["inputs"])
    airr_assayed = inputs["ig_airr"] is not None
    search = _validate_search_contract(sample, result_contract["search"], airr_assayed=airr_assayed)
    airr_null_summary = _validate_search_summary(
        sample,
        result_contract["search_summary"],
        airr_assayed=airr_assayed,
    )
    _validate_airr_null_metrics(sample, summary, airr_null_summary)
    q_cutoff = float(summary["q_cutoff"].iloc[0])
    statistical_control = _validate_statistical_control(sample, result_contract["statistical_control"], q_cutoff)
    implementation = result_contract["search_implementation"]
    if not _is_search_implementation_identity(implementation):
        raise ValueError(f"{sample}: embedded search implementation identity is invalid")
    assert isinstance(implementation, dict)
    execution = _validate_execution_contract(sample, result_contract["execution"])

    preparation = inputs["variant_preparation"]
    variant_sample = preparation["sample"] if isinstance(preparation, dict) else None
    # Rebuilt with the producer's own constructor, so the two sides cannot drift apart: an added
    # request field changes both digests at once instead of failing every completed run here.
    request = build_search_request(
        sample,
        {name: value for name, value in inputs.items() if name != "variant_preparation"},
        implementation,
        cast("int", search["bag_min_seed"]),
        cast("int", search["ig_min_len"]),
        cast("int", search["min_len"]),
        cast("int", search["max_len"]),
        cast("str | None", variant_sample),
        q_cutoff,
        execution["window_size"],
    )
    if result_contract["request_digest"] != canonical_json_digest(request):
        raise ValueError(f"{sample}: embedded run request digest is invalid")

    _validate_manifest_agreement(sample, inputs, expected_inputs)
    if variant_sample != expected_inputs["variant_sample"]:
        raise ValueError(f"{sample}: cohort manifest variant_sample does not match the completed run")
    if search["bag_min_seed"] != metric_count(summary, sample, "bag_min_seed"):
        raise ValueError(f"{sample}: embedded metadata and mapping summary disagree on bag_min_seed")
    return RunSearchContract(
        search=search,
        inputs=inputs,
        statistical_control=statistical_control,
        airr_null_summary=airr_null_summary,
        implementation=implementation,
        contract_sha256=canonical_json_digest(result_contract),
    )


def _require_cohort_agreement(
    sample: str,
    contract: RunSearchContract,
    reference: RunSearchContract,
    q_cutoff: float,
    reference_q_cutoff: float,
) -> None:
    if not math.isclose(q_cutoff, reference_q_cutoff, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{sample}: run q_cutoff={q_cutoff} does not match cohort q_cutoff={reference_q_cutoff}")
    if contract.search != reference.search:
        raise ValueError(f"{sample}: run search contract differs from the cohort")
    if contract.statistical_control != reference.statistical_control:
        raise ValueError(f"{sample}: run statistical control differs from the cohort")
    if contract.implementation != reference.implementation:
        raise ValueError(f"{sample}: search implementation differs from the cohort")
    if any(contract.inputs[name] != reference.inputs[name] for name in ("ref_fasta", "gtf")):
        raise ValueError(f"{sample}: reference FASTA or GTF differs from the cohort")


def load_source_contract(
    manifest: pd.DataFrame,
    sample_roots: Mapping[str, Path],
    samples: tuple[str, ...],
    length_bounds: tuple[int, int],
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """Validate every completed run and reduce them to one shared cohort contract.

    Parameters
    ----------
    manifest : pandas.DataFrame
        Manifest indexed by sample.
    sample_roots : collections.abc.Mapping[str, pathlib.Path]
        Completed run directory per sample.
    samples : tuple[str, ...]
        Samples to include, in publication order.
    length_bounds : tuple[int, int]
        Source peptide ``(min_len, max_len)`` the cohort claims the runs used.

    Returns
    -------
    tuple[dict[str, pandas.DataFrame], dict[str, object]]
        Mapping summary per sample, and the cohort's common source-run contract.
    """
    summaries: dict[str, pd.DataFrame] = {}
    contracts: dict[str, RunSearchContract] = {}
    reference: RunSearchContract | None = None
    q_cutoff = math.nan
    for sample in samples:
        sample_root = sample_roots[sample]
        summary, sample_q_cutoff = load_mapping_summary(sample, sample_root)
        contract = load_run_search_contract(
            sample,
            sample_root,
            summary,
            expected_input_contract(manifest, sample),
        )
        if reference is None:
            reference = contract
            q_cutoff = sample_q_cutoff
            min_len, max_len = length_bounds
            if contract.search.get("min_len") != min_len or contract.search.get("max_len") != max_len:
                raise ValueError(f"{sample}: attribution length bounds {length_bounds} do not match the completed run")
        else:
            _require_cohort_agreement(sample, contract, reference, sample_q_cutoff, q_cutoff)
        summaries[sample] = summary
        contracts[sample] = contract
    assert reference is not None

    airr_assayed = {contract.inputs["ig_airr"] is not None for contract in contracts.values()}
    if len(airr_assayed) != 1:
        raise ValueError(
            "Repertoire attribution requires every included sample to have the same AIRR assay availability"
        )
    return summaries, {
        "q_cutoff": q_cutoff,
        "search": reference.search,
        "search_implementation": reference.implementation,
        "statistical_control": reference.statistical_control,
        "reference_inputs": {name: reference.inputs[name] for name in ("ref_fasta", "gtf")},
        "sample_inputs": {
            sample: {
                name: contract.inputs[name]
                for name in (
                    "predictions",
                    "spectrum_hdf",
                    "somatic_vcf",
                    "germline_candidate_vcf",
                    "variant_preparation",
                    "ig_airr",
                )
            }
            for sample, contract in contracts.items()
        },
        "airr_assayed": airr_assayed.pop(),
        "airr_null_summaries": {sample: contract.airr_null_summary for sample, contract in contracts.items()},
        "small_variants_assayed": {
            sample: contract.inputs["somatic_vcf"] is not None for sample, contract in contracts.items()
        },
        "source_results": {
            sample: {
                "result_path": str(sample_roots[sample].resolve()),
                "contract_sha256": contract.contract_sha256,
            }
            for sample, contract in contracts.items()
        },
    }


def validate_accepted_peptides(sample: str, sample_root: Path, accepted_psms: pd.DataFrame) -> None:
    """Require the reconstructed accepted peptides to match the published peptide handoff.

    Parameters
    ----------
    sample : str
        Sample the result belongs to.
    sample_root : pathlib.Path
        Completed run directory.
    accepted_psms : pandas.DataFrame
        Accepted PSM rows with a ``peptide`` column.
    """
    path = sample_root / "peptide_candidates.csv"
    columns = pd.read_csv(path, nrows=0).columns
    required_columns = {"peptide", "has_accepted_psm"}
    missing_columns = required_columns.difference(columns)
    if missing_columns:
        raise ValueError(f"{sample}: peptide candidates are missing columns {sorted(missing_columns)}")
    try:
        candidates = pd.read_csv(path, dtype={"peptide": "string", "has_accepted_psm": "boolean"})
    except (TypeError, ValueError) as error:
        raise ValueError(f"{sample}: peptide candidate has_accepted_psm column is not boolean") from error
    if candidates["peptide"].isna().any() or candidates["peptide"].duplicated().any():
        raise ValueError(f"{sample}: peptide candidates contain missing or duplicate peptide identities")
    if candidates["has_accepted_psm"].isna().any():
        raise ValueError(f"{sample}: peptide candidate has_accepted_psm column is not non-null boolean")
    expected = set(candidates.loc[candidates["has_accepted_psm"], "peptide"])
    reconstructed = set(accepted_psms["peptide"])
    if reconstructed != expected:
        raise ValueError(f"{sample}: reconstructed accepted peptide identities do not match run outputs")


def validate_psm_table(  # noqa: C901, PLR0912, PLR0915
    sample: str,
    psm_results: pd.DataFrame,
    summary: pd.DataFrame,
    q_cutoff: float,
) -> None:
    """Recheck one run's spectrum-level competition, calibration, and acceptance.

    Parameters
    ----------
    sample : str
        Sample the result belongs to.
    psm_results : pandas.DataFrame
        Published one-row-per-spectrum result table.
    summary : pandas.DataFrame
        Mapping summary indexed by metric.
    q_cutoff : float
        Inclusive spectrum-level Q-value cutoff.
    """
    missing = _REQUIRED_PSM_RESULT_COLUMNS - set(psm_results.columns)
    if missing:
        raise ValueError(f"{sample}: PSM results are missing columns {sorted(missing)}")
    if psm_results["spec_idx"].isna().any() or psm_results["spec_idx"].duplicated().any():
        raise ValueError(f"{sample}: PSM results contain missing or duplicate spectrum identifiers")
    if not pd.api.types.is_integer_dtype(psm_results["spec_idx"]):
        raise ValueError(f"{sample}: PSM result spectrum identifiers must be integers")
    if len(psm_results) and set(psm_results["sample"]) != {sample}:
        raise ValueError(f"{sample}: PSM result sample does not match the cohort manifest")
    expected_search_eligible = metric_count(summary, sample, "search_eligible_psms")
    if len(psm_results) != expected_search_eligible:
        raise ValueError(f"{sample}: PSM results contain {len(psm_results)} rows; expected {expected_search_eligible}")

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


def _series_equal(actual: pd.Series, expected: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(expected):
        try:
            actual_values = pd.to_numeric(actual, errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError):
            return False
        expected_values = expected.to_numpy(dtype=float)
        return bool(np.array_equal(actual_values, expected_values, equal_nan=True))
    return actual.astype("string").equals(expected.astype("string"))


def validate_airr_null_scores(  # noqa: C901, PLR0912, PLR0913, PLR0915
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
    """Recompute the AIRR fixed-null calibration from the published raw scores.

    Parameters
    ----------
    sample : str
        Sample the result belongs to.
    sample_root : pathlib.Path
        Completed run directory.
    psm_results : pandas.DataFrame
        Published one-row-per-spectrum result table.
    evidence : pandas.DataFrame
        Joined mapping evidence from :func:`mapping_evidence`.
    airr_assayed : bool
        Whether the run bound an AIRR repertoire.
    min_len : int
        Shortest peptide length the null search could reach.
    q_cutoff : float
        Inclusive spectrum-level Q-value cutoff.
    null_summary : dict[str, object] or None
        Published fixed-null summary, or ``None`` without an AIRR assay.
    """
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
    eligible_by_spectrum = eligible_psms.set_index("spec_idx")
    eligible_sequences = eligible_by_spectrum["Sequence"]
    if not set(table["spec_idx"]).issubset(eligible_sequences.index):
        raise ValueError(f"{sample}: AIRR null scores reference ineligible spectrum identifiers")
    if not table.empty and not table["spec_idx"].map(eligible_sequences).eq(table["Sequence"]).all():
        raise ValueError(f"{sample}: AIRR null score sequences disagree with PSM results")
    if not table.empty and not np.array_equal(
        table["spec_idx"].map(eligible_by_spectrum["Score"]).to_numpy(dtype=float),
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


def _validate_mapping_tables(
    sample: str,
    psm_mappings: pd.DataFrame,
    provenance: pd.DataFrame,
    psm_results: pd.DataFrame,
) -> None:
    """Check both published mapping tables before they are joined."""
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
    if set(psm_mappings["spec_idx"]) - set(psm_results["spec_idx"]):
        raise ValueError(f"{sample}: PSM mappings reference unknown spectrum identifiers")


def mapping_evidence(
    sample: str,
    sample_root: Path,
    psm_results: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Join published PSM mappings to provenance into one evidence table.

    Parameters
    ----------
    sample : str
        Sample the result belongs to.
    sample_root : pathlib.Path
        Completed run directory.
    psm_results : pandas.DataFrame
        Published one-row-per-spectrum result table.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame, pandas.DataFrame]
        PSM mappings, provenance, and their spectrum-resolved join.
    """
    psm_mappings = pd.read_parquet(sample_root / "psm_mappings.parquet")
    provenance = pd.read_parquet(sample_root / "provenance.parquet")
    _validate_mapping_tables(sample, psm_mappings, provenance, psm_results)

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


def validate_location_fields(
    sample: str,
    psm_results: pd.DataFrame,
    psm_mappings: pd.DataFrame,
    provenance: pd.DataFrame,
    evidence: pd.DataFrame,
) -> None:
    """Rebuild every published location field and competition pool from mapping evidence.

    Parameters
    ----------
    sample : str
        Sample the result belongs to.
    psm_results : pandas.DataFrame
        Published one-row-per-spectrum result table.
    psm_mappings, provenance, evidence : pandas.DataFrame
        Tables returned by :func:`mapping_evidence`.
    """
    # One factorization of `spec_idx` feeds every per-spectrum reduction below, including the
    # pool flags, which are pre-computed as columns so their reduction stays vectorized.
    by_spectrum = evidence.assign(
        _has_cds=evidence["category"].eq("CDS"),
        _has_airr=evidence["locus_type"].eq("airr"),
    ).groupby("spec_idx", sort=False)
    primary_origins = by_spectrum["category"].agg(collapse_priority)
    compatible_origins = by_spectrum["category"].agg(lambda categories: ordered_origins_json(set(categories)))
    target_realizations = by_spectrum["resolved_seq"].nunique()
    pool_evidence = by_spectrum[["_has_cds", "_has_airr"]].any()

    expected = psm_results[["spec_idx", "Sequence"]].copy()
    expected["primary_origin"] = expected["spec_idx"].map(primary_origins).astype("string")
    expected["compatible_origins"] = expected["spec_idx"].map(compatible_origins).fillna("[]").astype("string")
    expected["n_target_realizations"] = expected["spec_idx"].map(target_realizations).fillna(0).astype("int64")
    expected = annotate_psm_locations(expected, psm_mappings, provenance)

    expected_has_target = psm_results["spec_idx"].isin(pool_evidence.index)
    if not psm_results["has_target"].equals(expected_has_target):
        raise ValueError(f"{sample}: PSM result target membership disagrees with mapping evidence")
    for column in _LOCATION_FIELDS:
        if not _series_equal(psm_results[column], expected[column]):
            raise ValueError(f"{sample}: PSM result {column} disagrees with mapping evidence")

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
