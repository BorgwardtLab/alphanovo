"""Build cohort-level origin and privacy attribution from Kaleidoscope outputs."""

import json
import math
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from kaleidoscope.cli import file_identity, load_psms, publish_generation, validate_output_path
from kaleidoscope.deliverables import assigned_origin_rows, peptide_origin_summary

STATUS_ORDER = (
    "Genomic public",
    "Genomic mixed",
    "Genomic private",
    "IG shared",
    "IG private",
)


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
    for sample in samples:
        prediction_path = manifest.loc[sample, "predictions"]
        if not isinstance(prediction_path, str) or not prediction_path.strip():
            raise ValueError(f"{sample}: predictions path is missing")
        sample_root = (results_root / sample).resolve()
        if sample_root.parent != resolved_root:
            raise ValueError(f"{sample}: result directory escapes or aliases results root")
        if sample_root in sample_roots.values():
            raise ValueError(f"{sample}: result directory aliases another included sample")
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
) -> dict[str, dict[str, str | int] | None]:
    return {
        "predictions": file_identity(str(manifest.loc[sample, "predictions"])),
        "mutect2_vcf": file_identity(_optional_manifest_input(manifest.loc[sample, "mutect2_vcf"])),
        "ig_airr": file_identity(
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


def _load_mapping_summary(sample: str, sample_root: Path, min_score: float) -> tuple[pd.DataFrame, float]:
    summary = pd.read_csv(sample_root / "mapping_summary.csv")
    missing_columns = {"metric", "count", "q_cutoff", "min_score"}.difference(summary.columns)
    if missing_columns:
        raise ValueError(f"{sample}: mapping summary is missing columns {sorted(missing_columns)}")
    if summary["metric"].duplicated().any():
        raise ValueError(f"{sample}: mapping summary contains duplicate metrics")
    required_metrics = {"accepted_psms_after_fdr", "length_valid_psms", "bag_min_seed"}
    missing_metrics = required_metrics.difference(summary["metric"])
    if missing_metrics:
        raise ValueError(f"{sample}: mapping summary is missing metrics {sorted(missing_metrics)}")
    run_thresholds = summary[["q_cutoff", "min_score"]].drop_duplicates()
    if len(run_thresholds) != 1:
        raise ValueError(f"{sample}: mapping summary contains inconsistent run thresholds")
    sample_q_cutoff = float(run_thresholds.iloc[0]["q_cutoff"])
    sample_min_score = float(run_thresholds.iloc[0]["min_score"])
    if not math.isfinite(sample_q_cutoff) or not math.isfinite(sample_min_score):
        raise ValueError(f"{sample}: mapping summary contains non-finite run thresholds")
    if not math.isclose(sample_min_score, min_score, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{sample}: attribution min_score={min_score} does not match run min_score={sample_min_score}")
    summary_by_metric = summary.set_index("metric")
    for metric in required_metrics:
        _metric_count(summary_by_metric, sample, metric)
    return summary_by_metric, sample_q_cutoff


def _validate_search_contract(sample: str, value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{sample}: run manifest search contract must be an object")
    required_search = {
        "resolved_sequence_search",
        "isobaric_substitutions",
        "bag_order_search",
        "bag_min_seed",
        "min_len",
        "max_len",
    }
    if set(value) != required_search:
        raise ValueError(f"{sample}: run manifest search contract has unexpected or missing fields")
    if (
        value["resolved_sequence_search"] != "always"
        or value["isobaric_substitutions"] != "single substitution per realized sequence"
        or value["bag_order_search"] != "threshold controlled"
    ):
        raise ValueError(f"{sample}: run manifest has unsupported search semantics")
    numeric_search = (value["bag_min_seed"], value["min_len"], value["max_len"])
    if any(not isinstance(bound, int) or isinstance(bound, bool) for bound in numeric_search):
        raise TypeError(f"{sample}: run manifest search bounds must be integers")
    bag_min_seed, min_len, max_len = numeric_search
    if bag_min_seed < 3 or min_len < 1 or max_len < min_len:
        raise ValueError(f"{sample}: run manifest has invalid search bounds")
    return value


def _validate_input_contract(sample: str, value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{sample}: run manifest input contract must be an object")
    required_inputs = {"predictions", "ref_fasta", "gtf", "mutect2_vcf", "ig_airr"}
    if set(value) != required_inputs:
        raise ValueError(f"{sample}: run manifest input contract has unexpected or missing fields")
    if any(not _is_file_identity(value[name]) for name in ("predictions", "ref_fasta", "gtf")):
        raise ValueError(f"{sample}: run manifest has invalid required input identities")
    if any(value[name] is not None and not _is_file_identity(value[name]) for name in ("mutect2_vcf", "ig_airr")):
        raise ValueError(f"{sample}: run manifest has invalid optional input identities")
    return value


def _load_run_search_contract(
    sample: str,
    sample_root: Path,
    summary: pd.DataFrame,
    expected_inputs: Mapping[str, object],
) -> tuple[int, dict[str, object], dict[str, object]]:
    run_manifest = json.loads((sample_root / "run_manifest.json").read_text(encoding="utf-8"))
    if not isinstance(run_manifest, dict):
        raise TypeError(f"{sample}: run manifest must contain a JSON object")
    schema_version = run_manifest.get("schema_version")
    if schema_version != 2 or isinstance(schema_version, bool):
        raise ValueError(f"{sample}: unsupported run manifest schema_version {schema_version!r}")
    if run_manifest.get("sample") != sample:
        raise ValueError(f"{sample}: run manifest sample does not match the cohort manifest")
    search = _validate_search_contract(sample, run_manifest.get("search"))
    inputs = _validate_input_contract(sample, run_manifest.get("inputs"))
    for name, expected in expected_inputs.items():
        if inputs[name] != expected:
            raise ValueError(f"{sample}: cohort manifest {name} does not match the completed run")
    bag_min_seed = _metric_count(summary, sample, "bag_min_seed")
    if search["bag_min_seed"] != bag_min_seed:
        raise ValueError(f"{sample}: run manifest and mapping summary disagree on bag_min_seed")
    return schema_version, search, inputs


def _load_source_contract(
    manifest: pd.DataFrame,
    sample_roots: Mapping[str, Path],
    samples: tuple[str, ...],
    min_score: float,
    length_bounds: tuple[int, int],
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    first_sample = samples[0]
    first_root = sample_roots[first_sample]
    first_summary, q_cutoff = _load_mapping_summary(first_sample, first_root, min_score)
    schema_version, search, first_inputs = _load_run_search_contract(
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
    for sample in samples[1:]:
        sample_root = sample_roots[sample]
        summary, sample_q_cutoff = _load_mapping_summary(sample, sample_root, min_score)
        sample_schema_version, sample_search, inputs = _load_run_search_contract(
            sample,
            sample_root,
            summary,
            _expected_input_contract(manifest, sample),
        )
        if not math.isclose(sample_q_cutoff, q_cutoff, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{sample}: run q_cutoff={sample_q_cutoff} does not match cohort q_cutoff={q_cutoff}")
        if sample_schema_version != schema_version or sample_search != search:
            raise ValueError(f"{sample}: run search contract differs from the cohort")
        if any(inputs[name] != first_inputs[name] for name in ("ref_fasta", "gtf")):
            raise ValueError(f"{sample}: reference FASTA or GTF differs from the cohort")
        summaries[sample] = summary
        sample_inputs[sample] = inputs

    airr_assayed = {inputs["ig_airr"] is not None for inputs in sample_inputs.values()}
    if len(airr_assayed) != 1:
        raise ValueError("IG privacy requires every included sample to have the same AIRR assay availability")
    if not all(inputs["mutect2_vcf"] is not None for inputs in sample_inputs.values()):
        raise ValueError("Genomic privacy requires a Mutect2 input for every included sample")
    return summaries, {
        "schema_version": schema_version,
        "q_cutoff": q_cutoff,
        "min_score": min_score,
        "search": search,
        "reference_inputs": {name: first_inputs[name] for name in ("ref_fasta", "gtf")},
        "sample_inputs": {
            sample: {name: inputs[name] for name in ("predictions", "mutect2_vcf", "ig_airr")}
            for sample, inputs in sample_inputs.items()
        },
        "airr_assayed": airr_assayed.pop(),
        "small_variants_assayed": True,
    }


def _validate_accepted_peptides(sample: str, sample_root: Path, accepted_psms: pd.DataFrame) -> None:
    candidates = pd.read_csv(sample_root / "peptide_candidates.csv")
    required_columns = {"peptide", "origin", "accepted"}
    missing_columns = required_columns.difference(candidates.columns)
    if missing_columns:
        raise ValueError(f"{sample}: peptide candidates are missing columns {sorted(missing_columns)}")
    if candidates.empty:
        accepted_candidates = candidates[["peptide", "origin"]]
    else:
        if not pd.api.types.is_bool_dtype(candidates["accepted"]):
            raise ValueError(f"{sample}: peptide candidate acceptance column is not boolean")
        accepted_candidates = candidates.loc[candidates["accepted"], ["peptide", "origin"]]
    if accepted_candidates["peptide"].duplicated().any():
        raise ValueError(f"{sample}: peptide candidates contain duplicate accepted peptides")
    expected = set(accepted_candidates.itertuples(index=False, name=None))
    reconstructed = set(accepted_psms[["peptide", "origin"]].itertuples(index=False, name=None))
    if reconstructed != expected:
        raise ValueError(f"{sample}: reconstructed accepted peptide identities do not match run outputs")


def load_accepted_origin_records(  # noqa: PLR0913
    results_root: Path,
    manifest_path: Path,
    samples: tuple[str, ...],
    *,
    min_len: int = 8,
    max_len: int = 40,
    min_score: float = 0.9,
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """Load accepted PSMs with their selected origin and genomic status.

    Parameters
    ----------
    results_root : pathlib.Path
        Directory containing one completed Kaleidoscope output directory per sample.
    manifest_path : pathlib.Path
        Tab-separated input manifest with ``sample``, ``predictions``, ``mutect2_vcf``, and optional
        ``ig_airr`` columns.
    samples : tuple[str, ...]
        Samples to include.
    min_len, max_len : int
        Peptide length bounds used for the Kaleidoscope run.
    min_score : float
        Post-FDR AlphaNovo score floor used for the Kaleidoscope run.

    Returns
    -------
    tuple[dict[str, pandas.DataFrame], dict[str, object]]
        Accepted PSM-level records keyed by sample and the validated common source
        run contract. Each record table contains ``peptide``, ``origin``,
        ``personal_inclusive``, and ``personal_strict``.
    """
    manifest, sample_roots = _load_manifest(manifest_path, results_root, samples)
    summaries, source_contract = _load_source_contract(
        manifest,
        sample_roots,
        samples,
        min_score,
        (min_len, max_len),
    )

    records_by_sample: dict[str, pd.DataFrame] = {}
    for sample in samples:
        sample_root = sample_roots[sample]
        summary = summaries[sample]
        psms = load_psms(str(manifest.loc[sample, "predictions"]), min_len, max_len)
        expected_length_valid = _metric_count(summary, sample, "length_valid_psms")
        if len(psms) != expected_length_valid:
            raise ValueError(
                f"{sample}: attribution length bounds retain {len(psms)} PSMs; run retained {expected_length_valid}"
            )
        score_psms = psms.loc[psms["Score"] >= min_score]
        provenance = pd.read_parquet(sample_root / "provenance.parquet")
        if len(provenance) and ("sample" not in provenance or set(provenance["sample"]) != {sample}):
            raise ValueError(f"{sample}: provenance sample does not match the cohort manifest")
        selected = assigned_origin_rows(provenance)
        personal = peptide_origin_summary(provenance)
        accepted_keys = selected.loc[
            selected["accepted"],
            ["peptide", "pattern", "origin"],
        ].drop_duplicates()
        accepted_psms = score_psms.merge(
            accepted_keys,
            left_on=["Sequence", "Pattern"],
            right_on=["peptide", "pattern"],
            how="inner",
            validate="many_to_one",
        ).join(
            personal[["personal_inclusive", "personal_strict"]],
            on="peptide",
            validate="many_to_one",
        )
        expected = _metric_count(summary, sample, "accepted_psms_after_fdr")
        if len(accepted_psms) != expected:
            raise ValueError(f"{sample}: reconstructed {len(accepted_psms)} accepted PSMs; expected {expected}")
        _validate_accepted_peptides(sample, sample_root, accepted_psms)
        if (accepted_psms["personal_strict"] & ~accepted_psms["personal_inclusive"]).any():
            raise ValueError(f"{sample}: strict genomic attribution without inclusive variant support")
        records_by_sample[sample] = accepted_psms[
            ["peptide", "origin", "personal_inclusive", "personal_strict"]
        ].reset_index(drop=True)

    if not source_contract["airr_assayed"] and any(
        records["origin"].eq("IG").any() for records in records_by_sample.values()
    ):
        raise ValueError("IG assignments are present although the completed runs have no AIRR assays")
    return records_by_sample, source_contract


def classify_origin_status(
    records_by_sample: Mapping[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Assign genomic public/mixed/private and cohort-relative IG status.

    Genomic status follows the selected-origin realization definitions used by
    :mod:`kaleidoscope.deliverables`. IG status is cohort-relative: a peptide is private
    when accepted with an IG origin in exactly one included sample and shared otherwise.

    Parameters
    ----------
    records_by_sample : collections.abc.Mapping[str, pandas.DataFrame]
        Accepted PSM-level origin records for every sample in the comparison cohort.

    Returns
    -------
    tuple[dict[str, pandas.DataFrame], pandas.DataFrame]
        Classified PSM records keyed by sample and one row per accepted IG peptide with
        its donor prevalence and cohort-relative status.
    """
    if not records_by_sample:
        raise ValueError("At least one sample is required")

    ig_donor_frequency: Counter[str] = Counter()
    for records in records_by_sample.values():
        ig_donor_frequency.update(records.loc[records["origin"].eq("IG"), "peptide"].unique())

    classified: dict[str, pd.DataFrame] = {}
    for sample, records in records_by_sample.items():
        ig = records["origin"].eq("IG")
        ig_is_private = records["peptide"].map(ig_donor_frequency.__getitem__).eq(1)
        status = pd.Series("Genomic public", index=records.index, dtype="object")
        status.loc[~ig & records["personal_inclusive"] & ~records["personal_strict"]] = "Genomic mixed"
        status.loc[~ig & records["personal_strict"]] = "Genomic private"
        status.loc[ig & ~ig_is_private] = "IG shared"
        status.loc[ig & ig_is_private] = "IG private"
        classified[sample] = records.assign(status=status)

    ig_prevalence = pd.DataFrame(
        [
            {
                "peptide": peptide,
                "n_donors": n_donors,
                "status": "IG private" if n_donors == 1 else "IG shared",
            }
            for peptide, n_donors in sorted(ig_donor_frequency.items())
        ],
        columns=["peptide", "n_donors", "status"],
    )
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
    min_score: float = typer.Option(0.9),
) -> None:
    """Generate auditable cohort-level origin and privacy attribution tables."""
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
        min_score=min_score,
    )
    classified, ig_prevalence = classify_origin_status(records)
    counts = summarize_origin_status(classified)

    metadata = {
        "results_root": str(results_root.resolve()),
        "manifest": str(manifest.resolve()),
        "samples": list(samples),
        "excluded_samples": sorted(excluded),
        "min_len": min_len,
        "max_len": max_len,
        "min_score": min_score,
        "q_cutoff": source_contract["q_cutoff"],
        "source_run_contract": source_contract,
        "accepted_spectra": int(counts["n_spectra"].sum()),
        "definitions": {
            "genomic_public": "no selected-origin genomic realization carries a variant",
            "genomic_mixed": "some but not all selected-origin genomic realizations carry a variant",
            "genomic_private": "every selected-origin genomic realization carries a variant",
            "ig_shared": "accepted IG peptide occurs in at least two included donors",
            "ig_private": "accepted IG peptide occurs in exactly one included donor",
        },
    }
    validate_output_path(out_dir, generation_marker="attribution_manifest.json")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.tmp-", dir=out_dir.parent))
    try:
        counts.to_csv(staged / "donor_origin_status.csv", index=False)
        ig_prevalence.to_csv(staged / "ig_peptide_prevalence.csv", index=False)
        (staged / "attribution_manifest.json").write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
        publish_generation(staged, out_dir, generation_marker="attribution_manifest.json")
    except BaseException:
        if staged.exists():
            shutil.rmtree(staged)
        raise
    logger.info(
        "wrote {} accepted spectra across {} samples to {}", metadata["accepted_spectra"], len(samples), out_dir
    )


if __name__ == "__main__":
    typer.run(main)
