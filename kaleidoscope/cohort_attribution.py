"""Attribute a cohort's accepted spectra to genomic and repertoire origins.

Runs certified by :mod:`kaleidoscope.cohort_validation` are reduced to one accepted-PSM record
per spectrum, given a genomic variant status and, for IG assignments, a repertoire status derived
from exact peptide presence across the cohort's bound AIRR repertoires. The published tables and
their contract are written atomically at a new path.
"""

import json
from collections.abc import Hashable, Mapping, Sequence
from pathlib import Path
from typing import cast

import pandas as pd
from loguru import logger

from alphanovo.utils.prediction_provenance import canonical_json_digest
from kaleidoscope import cohort_validation
from kaleidoscope.cohort_validation import (
    content_identity,
    load_manifest,
    load_source_contract,
    mapping_evidence,
    metric_count,
    read_manifest_table,
    validate_accepted_peptides,
    validate_airr_null_scores,
    validate_location_fields,
    validate_psm_table,
)
from kaleidoscope.ig import airr_peptide_presence_snapshot
from kaleidoscope.result_io import (
    ATTRIBUTION_CONTRACT_KEY,
    publish_output_directory,
    write_parquet,
)
from kaleidoscope.run_contract import content_file_snapshot
from kaleidoscope.work_units import source_implementation_identity

_ATTRIBUTION_PARQUET_FILES = ("cohort_origin_records.parquet",)
_ATTRIBUTION_CSV_FILES = ("sample_origin_status.csv", "ig_peptide_prevalence.csv")
_ATTRIBUTION_RESULT_FILES = frozenset((*_ATTRIBUTION_PARQUET_FILES, *_ATTRIBUTION_CSV_FILES))
_ORIGIN_RECORD_COLUMNS = [
    "sample",
    "spec_idx",
    "peptide",
    "origin",
    "variant_compatible",
    "variant_dependent",
    "small_variants_assayed",
    "ig_realizations",
    "ig_junction_supported",
]
_IG_METRIC_COLUMNS = [
    "n_airr_present",
    "n_airr_assayed",
    "n_ms_detected",
    "ig_junction_supported",
    "ig_repertoire_status",
]
_IG_COHORT_METRICS = ["n_airr_present", "n_airr_assayed", "n_ms_detected", "ig_repertoire_status"]
_IG_PREVALENCE_COLUMNS = [
    "peptide",
    "n_airr_present",
    "n_airr_assayed",
    "airr_prevalence",
    "n_ms_detected",
    "junction_supported",
    "status",
]


def _airr_junction_supported(source_locus: object, source_start: object, source_end: object) -> bool:
    try:
        locus = json.loads(cast("str", source_locus))
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid AIRR source locus metadata: {source_locus!r}") from error
    if (
        not isinstance(locus, dict)
        or type(locus.get("junction_start")) is not int
        or type(locus.get("junction_end")) is not int
    ):
        raise ValueError(f"invalid AIRR junction coordinates: {source_locus!r}")
    start = int(cast("int", source_start))
    end = int(cast("int", source_end))
    return start < locus["junction_end"] and end > locus["junction_start"]


def _ig_evidence_by_spectrum(
    ig_evidence: pd.DataFrame,
) -> tuple[dict[Hashable, tuple[str, ...]], dict[Hashable, bool]]:
    """Reduce IG mapping evidence to realizations and junction support, one pass per spectrum.

    Both maps are keyed by the spectrum identifier exactly as ``groupby`` yields it, so callers
    look them up with the same ``spec_idx`` values the published tables carry.
    """
    realizations: dict[Hashable, tuple[str, ...]] = {}
    junction_supported: dict[Hashable, bool] = {}
    for spec_idx, rows in ig_evidence.groupby("spec_idx", sort=False):
        realizations[spec_idx] = tuple(sorted(set(rows["resolved_seq"])))
        junction_supported[spec_idx] = any(
            _airr_junction_supported(locus, start, end)
            for locus, start, end in zip(
                rows["source_locus"],
                rows["source_start"],
                rows["source_end"],
                strict=True,
            )
        )
    return realizations, junction_supported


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
    validate_psm_table(sample, psm_results, summary, q_cutoff)
    psm_mappings, provenance, evidence = mapping_evidence(sample, sample_root, psm_results)
    validate_airr_null_scores(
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
    validate_location_fields(sample, psm_results, psm_mappings, provenance, evidence)

    accepted = psm_results.loc[psm_results["accepted"]].copy()
    expected = metric_count(summary, sample, "accepted_psms_after_fdr")
    if len(accepted) != expected:
        raise ValueError(f"{sample}: PSM results contain {len(accepted)} accepted rows; expected {expected}")
    accepted = accepted.rename(columns={"Sequence": "peptide", "primary_origin": "origin"})
    accepted["small_variants_assayed"] = small_variants_assayed
    validate_accepted_peptides(sample, sample_root, accepted)
    if accepted["origin"].isna().any():
        raise ValueError(f"{sample}: accepted PSM is missing a primary origin")
    if (accepted["variant_dependent"] & ~accepted["variant_compatible"]).any():
        raise ValueError(f"{sample}: variant dependence without variant compatibility")

    realizations, junction_supported = _ig_evidence_by_spectrum(evidence.loc[evidence["category"].eq("IG")])
    # A spectrum can carry IG evidence and still collapse to a higher-priority origin, so the
    # repertoire columns follow the selected origin rather than the evidence alone.
    is_ig = accepted["origin"].eq("IG").to_numpy()
    spectra = accepted["spec_idx"].to_numpy()
    accepted["ig_realizations"] = [
        realizations.get(spec_idx, ()) if ig else () for spec_idx, ig in zip(spectra, is_ig, strict=True)
    ]
    accepted["ig_junction_supported"] = [
        junction_supported.get(spec_idx, False) if ig else False for spec_idx, ig in zip(spectra, is_ig, strict=True)
    ]
    if accepted.loc[is_ig, "ig_realizations"].map(len).eq(0).any():
        raise ValueError(f"{sample}: accepted IG PSM has no compatible AIRR realization")
    return accepted[_ORIGIN_RECORD_COLUMNS].reset_index(drop=True)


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


def _peptide_evidence(
    annotated: Mapping[str, pd.DataFrame],
    donor_by_sample: Mapping[str, str],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Collect each accepted IG peptide's candidate realizations and MS-detected donors."""
    candidates_by_peptide: dict[str, set[str]] = {}
    ms_donors_by_peptide: dict[str, set[str]] = {}
    for sample, records in annotated.items():
        ig_records = records.loc[records["origin"].eq("IG"), ["peptide", "ig_realizations"]]
        if ig_records.empty:
            continue
        donor = donor_by_sample[sample]
        for peptide, realizations in ig_records.groupby("peptide", sort=False)["ig_realizations"]:
            candidates = candidates_by_peptide.setdefault(peptide, set())
            for realization in realizations:
                candidates.update(realization)
            ms_donors_by_peptide.setdefault(peptide, set()).add(donor)
    return candidates_by_peptide, ms_donors_by_peptide


def _donor_repertoire_presence(
    samples: tuple[str, ...],
    donor_by_sample: Mapping[str, str],
    sample_inputs: Mapping[str, Mapping[str, object]],
    candidates: set[str],
) -> tuple[dict[str, set[str]], dict[str, dict[str, object]]]:
    """Scan each donor's bound repertoires once for the cohort's candidate realizations."""
    paths_by_donor: dict[str, set[Path]] = {}
    expected_by_path: dict[Path, dict[str, object]] = {}
    donor_by_path: dict[Path, str] = {}
    for sample in samples:
        airr_identity = cast("dict[str, object]", sample_inputs[sample]["ig_airr"])
        path = Path(cast("str", airr_identity["path"]))
        donor = donor_by_sample[sample]
        paths_by_donor.setdefault(donor, set()).add(path)
        if expected_by_path.setdefault(path, airr_identity) != airr_identity:
            raise ValueError(f"AIRR repertoire path has inconsistent input identities: {path}")
        if donor_by_path.setdefault(path, donor) != donor:
            raise ValueError(f"AIRR repertoire path is assigned to multiple donor IDs: {path}")

    path_presence: dict[Path, set[str]] = {}
    path_snapshots: dict[str, dict[str, object]] = {}
    presence_by_donor: dict[str, set[str]] = {}
    for donor, paths in paths_by_donor.items():
        present: set[str] = set()
        for path in paths:
            if path not in path_presence:
                path_presence[path], snapshot = airr_peptide_presence_snapshot(path, candidates)
                if snapshot != expected_by_path[path]:
                    raise ValueError(f"AIRR repertoire changed after the completed source run: {path}")
                path_snapshots[str(path)] = snapshot
            present.update(path_presence[path])
        presence_by_donor[donor] = present
    return presence_by_donor, path_snapshots


def _annotate_airr_presence(
    records_by_sample: Mapping[str, pd.DataFrame],
    manifest: pd.DataFrame,
    samples: tuple[str, ...],
    source_contract: Mapping[str, object],
) -> tuple[dict[str, pd.DataFrame], dict[str, str], dict[str, dict[str, object]]]:
    airr_assayed = bool(source_contract["airr_assayed"])
    donor_by_sample = _donor_ids(manifest, samples, require_explicit=airr_assayed)
    n_airr_assayed = len(set(donor_by_sample.values())) if airr_assayed else 0
    annotated = {sample: records.copy() for sample, records in records_by_sample.items()}
    for records in annotated.values():
        records["n_airr_present"] = 0
        records["n_ms_detected"] = 0
        records["n_airr_assayed"] = n_airr_assayed
        records["ig_repertoire_status"] = pd.NA

    candidates_by_peptide, ms_donors_by_peptide = _peptide_evidence(annotated, donor_by_sample)
    if not candidates_by_peptide:
        return annotated, donor_by_sample, {}
    if not airr_assayed:
        raise ValueError("IG assignments are present although the completed runs have no AIRR assays")

    presence_by_donor, path_snapshots = _donor_repertoire_presence(
        samples,
        donor_by_sample,
        cast("Mapping[str, Mapping[str, object]]", source_contract["sample_inputs"]),
        set().union(*candidates_by_peptide.values()),
    )
    # Each peptide's present-donor set is computed once and reused for its cohort metrics and for
    # the per-sample check that a donor's own repertoire contains what its spectra matched.
    present_donors_by_peptide: dict[str, set[str]] = {}
    for peptide, candidates in candidates_by_peptide.items():
        present_donors = {donor for donor, present in presence_by_donor.items() if not candidates.isdisjoint(present)}
        if not present_donors:
            raise ValueError(f"accepted IG peptide {peptide!r} is absent from every bound AIRR repertoire")
        present_donors_by_peptide[peptide] = present_donors
    n_present_by_peptide = {peptide: len(donors) for peptide, donors in present_donors_by_peptide.items()}
    n_detected_by_peptide = {peptide: len(donors) for peptide, donors in ms_donors_by_peptide.items()}
    status_by_peptide = {
        peptide: "IG repertoire-unique" if count == 1 else "IG repertoire-shared"
        for peptide, count in n_present_by_peptide.items()
    }

    for sample, records in annotated.items():
        is_ig = records["origin"].eq("IG")
        if not is_ig.any():
            continue
        donor = donor_by_sample[sample]
        peptides = records.loc[is_ig, "peptide"]
        absent = [peptide for peptide in peptides.unique() if donor not in present_donors_by_peptide[peptide]]
        if absent:
            raise ValueError(f"{sample}: accepted IG peptide {absent[0]!r} is absent from its own AIRR repertoire")
        records.loc[is_ig, "n_airr_present"] = peptides.map(n_present_by_peptide)
        records.loc[is_ig, "n_ms_detected"] = peptides.map(n_detected_by_peptide)
        records.loc[is_ig, "ig_repertoire_status"] = peptides.map(status_by_peptide)
    return annotated, donor_by_sample, path_snapshots


def load_accepted_origin_records(
    results_root: Path,
    manifest_source: Path | pd.DataFrame,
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
    manifest_source : pathlib.Path or pandas.DataFrame
        Cohort input manifest path or one already snapshot-bound parsed table.
    samples : tuple[str, ...]
        Samples to include.
    min_len, max_len : int
        Source peptide length bounds used by each completed run.

    Returns
    -------
    tuple[dict[str, pandas.DataFrame], dict[str, object]]
        Accepted spectrum records and their validated common run contract.
    """
    manifest, sample_roots = load_manifest(manifest_source, results_root, samples)
    summaries, source_contract = load_source_contract(manifest, sample_roots, samples, (min_len, max_len))
    q_cutoff = cast("float", source_contract["q_cutoff"])
    small_variants_assayed = cast("dict[str, bool]", source_contract["small_variants_assayed"])
    airr_assayed = bool(source_contract["airr_assayed"])
    airr_null_summaries = cast("dict[str, dict[str, object] | None]", source_contract["airr_null_summaries"])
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


def _validated_ig_metrics(sample: str, records: pd.DataFrame, ig: pd.Series) -> pd.DataFrame:
    missing = set(_IG_METRIC_COLUMNS) - set(records.columns)
    if missing:
        raise ValueError(f"{sample}: IG records are missing repertoire metrics: {sorted(missing)}")
    ig_table = records.loc[ig, ["peptide", *_IG_METRIC_COLUMNS]].copy()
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
    return ig_table


def _ig_prevalence(ig_tables: list[pd.DataFrame]) -> pd.DataFrame:
    if not ig_tables:
        return pd.DataFrame(columns=_IG_PREVALENCE_COLUMNS)
    all_ig = pd.concat(ig_tables, ignore_index=True)
    by_peptide = all_ig.groupby("peptide", sort=True)
    distinct = by_peptide[_IG_COHORT_METRICS].nunique(dropna=False)
    disagreeing = distinct.gt(1).any(axis=1)
    if disagreeing.any():
        peptide = disagreeing[disagreeing].index[0]
        rows = all_ig.loc[all_ig["peptide"].eq(peptide)]
        inconsistent = {
            column: rows[column].drop_duplicates().tolist()
            for column in _IG_COHORT_METRICS
            if distinct.loc[peptide, column] > 1
        }
        raise ValueError(f"IG peptide {peptide!r} has inconsistent cohort metrics: {inconsistent}")
    metrics = by_peptide[_IG_COHORT_METRICS].first()
    n_present = metrics["n_airr_present"]
    n_assayed = metrics["n_airr_assayed"]
    return pd.DataFrame(
        {
            "peptide": metrics.index,
            "n_airr_present": n_present.to_numpy(),
            "n_airr_assayed": n_assayed.to_numpy(),
            "airr_prevalence": (n_present / n_assayed).to_numpy(),
            "n_ms_detected": metrics["n_ms_detected"].to_numpy(),
            "junction_supported": by_peptide["ig_junction_supported"].any().to_numpy(),
            "status": metrics["ig_repertoire_status"].to_numpy(),
        },
        columns=_IG_PREVALENCE_COLUMNS,
    )


def classify_origin_status(
    records_by_sample: Mapping[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Assign genomic variant status and repertoire-based IG status.

    For samples with a bound small-variant assay, genomic status uses every
    compatible genomic realization retained by :mod:`kaleidoscope.deliverables`.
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

    ig_tables: list[pd.DataFrame] = []
    classified: dict[str, pd.DataFrame] = {}
    for sample, records in records_by_sample.items():
        availability = _small_variant_assay_availability(sample, records)
        ig = records["origin"].eq("IG")
        if ig.any():
            ig_tables.append(_validated_ig_metrics(sample, records, ig))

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
    return classified, _ig_prevalence(ig_tables)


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


_STATUS_DEFINITIONS = {
    "genomic_variant_status_unavailable": "the sample's completed source run has no bound small-variant assay",
    "genomic_reference_compatible": (
        "the sample has a bound small-variant assay and at least one compatible "
        "genomic realization is reference-compatible"
    ),
    "genomic_mixed_reference_variant": (
        "the sample has a bound small-variant assay and compatible genomic "
        "realizations include both reference-compatible and variant-supported paths"
    ),
    "genomic_variant_dependent_unphased": (
        "the sample has a bound small-variant assay and every compatible genomic "
        "realization is variant-supported; phase is not modeled"
    ),
    "ig_repertoire_shared": (
        "compatible peptide realization occurs in at least two distinct bound donor AIRR repertoires"
    ),
    "ig_repertoire_unique": (
        "compatible peptide realization occurs in exactly one distinct bound donor "
        "AIRR repertoire. Presence is evaluated only in the assayed cohort and at its "
        "observed sequencing depth, so this is not universal privacy"
    ),
    "n_ms_detected": "distinct donor IDs with an accepted IG-origin PSM for the peptide",
}


def _attribution_implementation_identity() -> dict[str, object]:
    return source_implementation_identity(
        (cohort_validation,),
        (("kaleidoscope.cohort_attribution", Path(__file__)),),
    )


# Six arguments because this is the whole cohort-attribution command surface: three paths that
# name the run, and three parameters that must match what the completed runs recorded. Bundling
# them into a request object would only move the same fields behind one more indirection and
# force the Typer adapter to build it.
def run_cohort_attribution(  # noqa: PLR0913
    results_root: Path,
    manifest: Path,
    out_dir: Path,
    *,
    exclude_samples: Sequence[str] = (),
    min_len: int = 8,
    max_len: int = 40,
) -> Path:
    """Generate auditable cohort-level origin and repertoire-attribution tables.

    Parameters
    ----------
    results_root : pathlib.Path
        Directory containing one completed Kaleidoscope run per sample.
    manifest : pathlib.Path
        Tab-separated cohort input manifest.
    out_dir : pathlib.Path
        New immutable output path for the published attribution result.
    exclude_samples : collections.abc.Sequence[str]
        Manifest samples to leave out of the cohort.
    min_len, max_len : int
        Source peptide length bounds every completed run must have used.

    Returns
    -------
    pathlib.Path
        The published output directory.
    """
    with content_file_snapshot(manifest) as (manifest_source, manifest_identity):
        assert manifest_source is not None
        assert manifest_identity is not None
        manifest_table = read_manifest_table(Path(manifest_source))
        excluded = set(exclude_samples)
        unknown_exclusions = sorted(excluded.difference(manifest_table["sample"]))
        if unknown_exclusions:
            raise ValueError(f"Excluded samples absent from manifest: {unknown_exclusions}")
        samples = tuple(sample for sample in manifest_table["sample"] if sample not in excluded)
        request = {
            "results_root": str(results_root.resolve()),
            "manifest": manifest_identity,
            "samples": list(samples),
            "excluded_samples": sorted(excluded),
            "min_len": min_len,
            "max_len": max_len,
        }
        records, source_contract = load_accepted_origin_records(
            results_root,
            manifest_table,
            samples,
            min_len=min_len,
            max_len=max_len,
        )
        classified, ig_prevalence = classify_origin_status(records)
        counts = summarize_origin_status(classified)
        origin_records = pd.concat([classified[sample] for sample in samples], ignore_index=True)
        if origin_records.duplicated(["sample", "spec_idx"]).any():
            raise ValueError("cohort origin records contain duplicate sample/spec_idx identities")
        contract: dict[str, object] = {
            **request,
            "request_digest": canonical_json_digest(request),
            "q_cutoff": source_contract["q_cutoff"],
            "source_run_contract": source_contract,
            "accepted_spectra": int(counts["n_spectra"].sum()),
            "definitions": _STATUS_DEFINITIONS,
            "attribution_implementation": _attribution_implementation_identity(),
            "artifacts": sorted(_ATTRIBUTION_RESULT_FILES),
        }
    # The input snapshots close with the block above, so a mid-run mutation fails here rather than
    # publishing tables derived from inputs whose recorded identities no longer match.
    with publish_output_directory(out_dir) as staged:
        counts.to_csv(staged / "sample_origin_status.csv", index=False)
        ig_prevalence.to_csv(staged / "ig_peptide_prevalence.csv", index=False)
        contract["csv_artifacts"] = {
            filename: {
                key: value for key, value in content_identity(staged / filename).items() if key in {"sha256", "size"}
            }
            for filename in _ATTRIBUTION_CSV_FILES
        }
        write_parquet(
            origin_records,
            staged / "cohort_origin_records.parquet",
            metadata_key=ATTRIBUTION_CONTRACT_KEY,
            contract=contract,
        )
    logger.info(
        "wrote {} accepted spectra across {} samples to {}",
        contract["accepted_spectra"],
        len(samples),
        out_dir,
    )
    return out_dir
