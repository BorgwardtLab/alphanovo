import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from alphanovo.utils.prediction_provenance import canonical_json_digest
from kaleidoscope import cohort_attribution as cohort_module
from kaleidoscope.cohort_attribution import (
    _annotate_airr_presence,
    classify_origin_status,
    load_accepted_origin_records,
    run_cohort_attribution,
    summarize_origin_status,
)
from kaleidoscope.cohort_validation import (
    expected_input_contract,
    load_manifest,
    load_mapping_summary,
    load_run_search_contract,
    load_source_contract,
)
from kaleidoscope.competition import (
    AIRR_NULL_REPLICATES,
    AIRR_NULL_SCORE_DTYPES,
    AIRR_NULL_SEED,
    CALIBRATION_RESULT_COLUMNS,
    PSM_RESULT_DTYPES,
    airr_null_summary_metrics,
    calibrate_competition_table,
    cast_psm_result_schema,
    statistical_control_contract,
)
from kaleidoscope.deliverables import (
    PROVENANCE_COLUMNS,
    annotate_psm_locations,
    cast_provenance_schema,
    cast_psm_mapping_schema,
)
from kaleidoscope.fdr import CALIBRATION_TARGETS_MIN
from kaleidoscope.parallel import search_implementation_identity
from kaleidoscope.result_io import (
    ATTRIBUTION_CONTRACT_KEY,
    RUN_CONTRACT_KEY,
    read_parquet_contract,
    write_parquet,
)
from kaleidoscope.run_contract import (
    RUN_CSV_FILES,
    RUN_PARQUET_FILES,
    RUN_RESULT_FILES,
    build_search_request,
    content_file_identity,
)


def _spectrum_hdf(predictions: Path) -> Path:
    return predictions.with_suffix(".hdf")


_MANIFEST_HEADER = (
    "sample\tpredictions\tspectrum_hdf\tsomatic_vcf\tgermline_candidate_vcf\tig_airr\tdonor\tvariant_sample\n"
)


def _manifest_row(
    sample: str,
    predictions: str | Path,
    spectrum_hdf: str | Path,
    *,
    somatic_vcf: str | Path = "-",
    germline_candidate_vcf: str | Path = "-",
    ig_airr: str | Path = "-",
    donor: str | None = None,
    variant_sample: str | None = None,
) -> str:
    somatic = str(somatic_vcf)
    source_sample = variant_sample if variant_sample is not None else (sample if somatic != "-" else "-")
    return (
        f"{sample}\t{predictions}\t{spectrum_hdf}\t{somatic}\t{germline_candidate_vcf}\t"
        f"{ig_airr}\t{donor or sample}\t{source_sample}\n"
    )


def _prediction_identity(path: Path) -> dict[str, object]:
    identity = content_file_identity(path)
    assert identity is not None
    provenance_file = dict(identity)
    identity["integrity"] = {
        "completion_verified": True,
        "method": "source_spectrum_hdf",
    }
    score_config = {"model": {"prediction_method": "greedy"}}
    implementation_files = [{"path": "scripts/inference.py", "sha256": "e" * 64, "size": 1}]
    identity["generation"] = {
        "provenance_file": provenance_file,
        "checkpoint": {
            "path": str(path.with_suffix(".ckpt").resolve()),
            "sha256": "c" * 64,
            "size": 1,
        },
        "score_generation_config": score_config,
        "score_generation_config_sha256": canonical_json_digest(score_config),
        "generation_implementation_manifest": {
            "sha256": canonical_json_digest(implementation_files),
            "files": implementation_files,
        },
        "source_input_sha256": ["d" * 64],
    }
    return identity


def _write_predictions(path: Path, *, peptide: str = "PEPTIDEAA") -> None:
    path.write_text(
        "spec_idx,beam_rank,peptide_prediction_detokenized_unmodified,score,"
        "score_population_complete\n"
        f"0,0,{peptide},0.9,true\n"
    )
    _spectrum_hdf(path).write_bytes(b"source spectrum HDF")


def test_classifies_genomic_evidence_and_ig_repertoire_prevalence() -> None:
    columns = [
        "peptide",
        "origin",
        "variant_compatible",
        "variant_dependent",
        "small_variants_assayed",
        "n_airr_present",
        "n_airr_assayed",
        "n_ms_detected",
        "ig_junction_supported",
        "ig_repertoire_status",
    ]
    donor_a = pd.DataFrame(
        [
            ("PUBLIC", "CDS", False, False, True, 0, 2, 0, False, None),
            ("MIXED", "CDS", True, False, True, 0, 2, 0, False, None),
            ("PRIVATE", "CDS", True, True, True, 0, 2, 0, False, None),
            ("NONCDS", "intronic", False, False, True, 0, 2, 0, False, None),
            ("IG_UNIQUE", "IG", False, False, True, 1, 2, 1, True, "IG repertoire-unique"),
            ("IG_UNIQUE", "IG", False, False, True, 1, 2, 1, True, "IG repertoire-unique"),
            ("IG_SHARED", "IG", False, False, True, 2, 2, 2, False, "IG repertoire-shared"),
        ],
        columns=columns,
    )
    donor_b = pd.DataFrame(
        [
            ("IG_SHARED", "IG", False, False, False, 2, 2, 2, False, "IG repertoire-shared"),
            ("UNAVAILABLE", "intronic", False, False, False, 0, 2, 0, False, None),
        ],
        columns=columns,
    )

    classified, ig_prevalence = classify_origin_status({"A": donor_a, "B": donor_b})

    statuses = classified["A"].groupby("peptide")["status"].first().to_dict()
    assert statuses == {
        "PUBLIC": "Genomic reference-compatible",
        "MIXED": "Genomic mixed reference/variant",
        "PRIVATE": "Genomic variant-dependent (unphased)",
        "NONCDS": "Genomic reference-compatible",
        "IG_UNIQUE": "IG repertoire-unique",
        "IG_SHARED": "IG repertoire-shared",
    }
    assert classified["B"].set_index("peptide").loc["UNAVAILABLE", "status"] == "Genomic variant status unavailable"
    assert ig_prevalence.set_index("peptide").to_dict("index") == {
        "IG_UNIQUE": {
            "n_airr_present": 1,
            "n_airr_assayed": 2,
            "airr_prevalence": 0.5,
            "n_ms_detected": 1,
            "junction_supported": True,
            "status": "IG repertoire-unique",
        },
        "IG_SHARED": {
            "n_airr_present": 2,
            "n_airr_assayed": 2,
            "airr_prevalence": 1.0,
            "n_ms_detected": 2,
            "junction_supported": False,
            "status": "IG repertoire-shared",
        },
    }
    counts = summarize_origin_status(classified).set_index(["sample", "origin", "status"])["n_spectra"]
    assert counts.loc[("A", "IG", "IG repertoire-unique")] == 2
    assert counts.loc[("A", "IG", "IG repertoire-shared")] == 1
    assert counts.loc[("B", "IG", "IG repertoire-shared")] == 1
    assert counts.loc[("B", "intronic", "Genomic variant status unavailable")] == 1
    assert counts.sum() == 9


def test_retains_ig_prevalence_schema_when_cohort_has_no_ig_matches(tmp_path: Path) -> None:
    records = pd.DataFrame(
        [("PUBLIC", "CDS", False, False, True)],
        columns=["peptide", "origin", "variant_compatible", "variant_dependent", "small_variants_assayed"],
    )

    _, ig_prevalence = classify_origin_status({"A": records})

    assert ig_prevalence.columns.tolist() == [
        "peptide",
        "n_airr_present",
        "n_airr_assayed",
        "airr_prevalence",
        "n_ms_detected",
        "junction_supported",
        "status",
    ]
    output = tmp_path / "ig_peptide_prevalence.csv"
    ig_prevalence.to_csv(output, index=False)
    assert pd.read_csv(output).columns.tolist() == ig_prevalence.columns.tolist()


def test_airr_cohort_requires_explicit_donor_ids() -> None:
    manifest = pd.DataFrame({"sample": ["A"], "predictions": ["predictions.csv"], "ig_airr": ["airr.tsv"]}).set_index(
        "sample"
    )
    records = {"A": pd.DataFrame(columns=["peptide", "origin", "variant_compatible", "variant_dependent"])}

    with pytest.raises(ValueError, match="explicit donor column"):
        _annotate_airr_presence(
            records,
            manifest,
            ("A",),
            {"airr_assayed": True},
        )


@pytest.mark.parametrize("donor", ["-", "."])
def test_airr_cohort_rejects_placeholder_donor_ids(donor):
    manifest = pd.DataFrame(
        {"sample": ["A"], "predictions": ["predictions.csv"], "ig_airr": ["airr.tsv"], "donor": [donor]}
    ).set_index("sample")
    records = {"A": pd.DataFrame(columns=["peptide", "origin", "variant_compatible", "variant_dependent"])}

    with pytest.raises(ValueError, match="donor identifier is missing"):
        _annotate_airr_presence(records, manifest, ("A",), {"airr_assayed": True})


def test_airr_cohort_rejects_one_repertoire_assigned_to_multiple_donors(tmp_path):
    columns = [
        "peptide",
        "origin",
        "variant_compatible",
        "variant_dependent",
        "ig_realizations",
        "ig_junction_supported",
    ]
    records = {
        sample: pd.DataFrame([("PEPTIDEAA", "IG", False, False, ("PEPTIDEAA",), False)], columns=columns)
        for sample in ("A", "B")
    }
    manifest = pd.DataFrame(
        {"sample": ["A", "B"], "donor": ["donor-a", "donor-b"]},
    ).set_index("sample")
    repertoire = tmp_path / "shared.tsv"
    source_contract = {
        "airr_assayed": True,
        "sample_inputs": {sample: {"ig_airr": {"path": str(repertoire)}} for sample in ("A", "B")},
    }

    with pytest.raises(ValueError, match="assigned to multiple donor IDs"):
        _annotate_airr_presence(records, manifest, ("A", "B"), source_contract)


def test_rejects_removed_manta_manifest_column(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "sample\tpredictions\tspectrum_hdf\tmutect2_vcf\tmanta_vcf\n"
        "A\tpredictions.csv\tspectra.hdf\tvariants.vcf\tmanta.vcf\n"
    )

    with pytest.raises(ValueError, match="removed preflight columns"):
        load_manifest(manifest, tmp_path / "results", ("A",))


def test_requires_complete_eight_column_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text("sample\tpredictions\tspectrum_hdf\tsomatic_vcf\nA\tpredictions.csv\tspectra.hdf\t-\n")

    with pytest.raises(ValueError, match="missing required columns"):
        load_manifest(manifest, tmp_path / "results", ("A",))


def test_preserves_literal_sample_ids_and_paths(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.tsv"
    manifest_path.write_text(
        _MANIFEST_HEADER
        + _manifest_row("001", "001_predictions.csv", "001.hdf")
        + _manifest_row("NA", "NA_predictions.csv", "NA.hdf")
    )

    manifest, sample_roots = load_manifest(manifest_path, tmp_path / "results", ("001", "NA"))

    assert manifest.index.tolist() == ["001", "NA"]
    assert set(sample_roots) == {"001", "NA"}


def _empty_psm_results() -> pd.DataFrame:
    return pd.DataFrame(columns=PSM_RESULT_DTYPES).astype(PSM_RESULT_DTYPES)


def _complete_mapping_outputs(
    partial: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if partial.empty:
        return (
            _empty_psm_results(),
            cast_psm_mapping_schema(pd.DataFrame(columns=["spec_idx", "mapping_id", "physical_locus_id"])),
            cast_provenance_schema(pd.DataFrame(columns=PROVENANCE_COLUMNS)).assign(
                mapping_id=pd.Series(dtype="string"),
                physical_locus_id=pd.Series(dtype="string"),
            ),
        )

    rows = []
    provenance_rows = []
    mapping_rows = []
    for source in partial.itertuples(index=False):
        values = source._asdict()
        spec_idx = int(values["spec_idx"])
        sequence = str(values["Sequence"])
        state = str(values["competition_state"])
        origin = str(values.get("primary_origin", "CDS"))
        calibration_valid = values.get("calibration_valid", True)
        valid_for_cast = bool(calibration_valid) if pd.notna(calibration_valid) else True
        has_target = state in {"target", "target_decoy_collision", "cross_pool_target"}
        has_decoy = state in {"decoy", "target_decoy_collision", "cross_pool_decoy"}
        pool = "airr" if origin == "IG" else "genomic"
        rows.append(
            {
                "sample": values["sample"],
                "spec_idx": spec_idx,
                "Sequence": sequence,
                "FragmentSequence": sequence,
                "Pattern": sequence,
                "Score": 0.9,
                "candidate_set_id": f"candidate-{spec_idx}",
                "competition_state": state,
                "calibration_pool": pool if state in {"target", "decoy"} else pd.NA,
                "Annotation": origin if state == "target" else pd.NA,
                "Decoy": "T" if state == "target" else ("D" if state == "decoy" else pd.NA),
                "has_target": has_target,
                "has_decoy": has_decoy,
                "n_target_realizations": int(has_target),
                "n_decoy_realizations": int(has_decoy),
                "compatible_origins": json.dumps([origin]) if has_target else "[]",
                "precursor_origins": json.dumps([origin]) if has_target else "[]",
                "fragment_unresolved_origins": "[]",
                "primary_origin": origin if has_target else pd.NA,
                "decoy_origins": json.dumps([origin]) if has_decoy else "[]",
                "decoy_primary_origin": origin if has_decoy else pd.NA,
                "fdr_score": 0.9,
                "pi": 0.8 if valid_for_cast else float("nan"),
                "pi_lower": 0.7 if valid_for_cast else float("nan"),
                "PEP": 0.005 if valid_for_cast else float("nan"),
                "Q": values.get("Q", 0.005 if valid_for_cast else float("nan")),
                "calibration_valid": valid_for_cast,
                "calibration_reason": "ok" if valid_for_cast else "fixture_invalid",
                "calibration_length_stratum": "8-40" if valid_for_cast else pd.NA,
                "calibration_n_targets": 100 if valid_for_cast else 0,
                "calibration_n_decoys": 100 if valid_for_cast else 0,
                "calibration_n_anchor_decoys": 100 if valid_for_cast else 0,
                "calibration_target_decoy_auc": 0.8 if valid_for_cast else float("nan"),
                "calibration_target_decoy_pvalue": 0.001 if valid_for_cast else float("nan"),
                "calibration_component_separation": 0.4 if valid_for_cast else float("nan"),
                "calibration_gof_distance": 0.05 if valid_for_cast else float("nan"),
                "calibration_gof_bound": 0.1 if valid_for_cast else float("nan"),
                "accepted": bool(values.get("accepted", False)),
                "n_target_mappings": 0,
                "n_target_physical_loci": 0,
                "n_primary_mappings": 0,
                "n_primary_physical_loci": 0,
                "primary_physical_locus_id": pd.NA,
                "locus_ambiguous": False,
                "variant_compatible": False,
                "variant_dependent": False,
            }
        )
        if not has_target:
            continue
        inclusive = bool(values.get("variant_compatible", False))
        strict = bool(values.get("variant_dependent", False))
        support_values = [True, False] if inclusive and not strict else [strict]
        for occurrence, variant_supported in enumerate(support_values):
            mapping_id = f"mapping-{spec_idx}-{occurrence}"
            physical_locus_id = f"locus-{spec_idx}-{occurrence}"
            mapping_rows.append(
                {
                    "spec_idx": spec_idx,
                    "mapping_id": mapping_id,
                    "physical_locus_id": physical_locus_id,
                }
            )
            provenance_rows.append(
                {
                    "mapping_id": mapping_id,
                    "physical_locus_id": physical_locus_id,
                    "sample": values["sample"],
                    "peptide": sequence,
                    "pattern": sequence,
                    "query_sequence": sequence,
                    "resolved_seq": sequence,
                    "match_mode": "resolved_sequence",
                    "length": len(sequence),
                    "max_source_score": 0.9,
                    "locus_type": "airr" if origin == "IG" else "genome",
                    "allele_path": "not_applicable" if origin == "IG" else "reference",
                    "source_record_id": f"record-{spec_idx}",
                    "source_locus": (
                        json.dumps({"junction_start": 2, "junction_end": 7})
                        if origin == "IG"
                        else f"source-{spec_idx}-{occurrence}"
                    ),
                    "source_sequence_hash": f"source-hash-{spec_idx}",
                    "source_start": occurrence,
                    "source_end": occurrence + len(sequence),
                    "chrom": "AIRR" if origin == "IG" else "1",
                    "start": occurrence,
                    "end": occurrence + len(sequence),
                    "segments": "[]",
                    "strand": "+",
                    "frame": 0,
                    "category": origin,
                    "variant_ids": f"variant-{spec_idx}" if variant_supported else "",
                    "variant_display_ids": "[]",
                    "variant_supported": variant_supported,
                }
            )

    provenance = cast_provenance_schema(
        pd.DataFrame(provenance_rows, columns=["mapping_id", "physical_locus_id", *PROVENANCE_COLUMNS])[
            PROVENANCE_COLUMNS
        ]
    )
    provenance.insert(0, "physical_locus_id", [row["physical_locus_id"] for row in provenance_rows])
    provenance.insert(0, "mapping_id", [row["mapping_id"] for row in provenance_rows])
    provenance = provenance.astype({"mapping_id": "string", "physical_locus_id": "string"})
    mappings = cast_psm_mapping_schema(
        pd.DataFrame(mapping_rows, columns=["spec_idx", "mapping_id", "physical_locus_id"])
    )
    complete = annotate_psm_locations(pd.DataFrame(rows), mappings, provenance)
    complete = cast_psm_result_schema(complete)
    for column in partial.columns:
        complete[column] = partial[column].reset_index(drop=True)
    return complete, mappings, provenance


def _fixture_airr_null(
    sample: str,
    results: pd.DataFrame,
    *,
    airr_assayed: bool,
) -> tuple[pd.DataFrame, dict[str, object]]:
    columns = ["sample", "null_replicate", "spec_idx", "Sequence", "Score"]
    dtypes = {
        "sample": "string",
        "null_replicate": "int64",
        "spec_idx": "int64",
        "Sequence": "string",
        "Score": "float64",
    }
    if not airr_assayed:
        empty = pd.DataFrame({column: pd.Series(dtype=dtypes[column]) for column in columns})
        return empty, {"genomic": {}, "airr": None, "airr_input_selection": None, "airr_null": None}

    airr_targets = results.loc[results["competition_state"].eq("target") & results["calibration_pool"].eq("airr")]
    cds_compatible = pd.Series(
        ("CDS" in json.loads(value) for value in results["compatible_origins"]),
        index=results.index,
        dtype="bool",
    )
    eligible = results.loc[~results["has_decoy"] & ~cds_compatible & results["Sequence"].str.len().ge(9)]
    target_counts = {
        int(length): int(count) for length, count in airr_targets["Sequence"].str.len().value_counts().items()
    }
    tested_lengths = sorted(target_counts)
    rows: list[dict[str, object]] = []
    for length in tested_lengths:
        representative = airr_targets.loc[airr_targets["Sequence"].str.len().eq(length)].iloc[-1]
        rows.append(
            {
                "sample": sample,
                "null_replicate": 0,
                "spec_idx": int(representative["spec_idx"]),
                "Sequence": str(representative["Sequence"]),
                "Score": float(representative["Score"]),
            }
        )
    null_scores = pd.DataFrame(rows, columns=columns).astype(dtypes)
    observed_matches = {
        int(length): int(count) for length, count in null_scores["Sequence"].str.len().value_counts().items()
    }
    reported_lengths = sorted(set(tested_lengths) | set(observed_matches))
    null_summary = {
        "seed": AIRR_NULL_SEED,
        "replicates": AIRR_NULL_REPLICATES,
        "source_records": 1,
        "distinct_source_sequences": 1,
        "permutable_source_sequences": 1,
        "eligible_spectra": len(eligible),
        "replicates_searched": AIRR_NULL_REPLICATES if tested_lengths else 0,
        "target_counts_by_length": {str(length): count for length, count in target_counts.items()},
        "tested_lengths": tested_lengths,
        "null_matches_by_length": {str(length): observed_matches.get(length, 0) for length in reported_lengths},
    }
    return null_scores, {
        "genomic": {},
        "airr": {},
        "airr_input_selection": {
            "input_rows": 1,
            "excluded_nonproductive": 0,
            "excluded_non_ig_locus": 0,
            "excluded_empty_or_stop_sequence": 0,
            "excluded_missing_junction": 0,
            "excluded_inconsistent_junction": 0,
            "excluded_missing_vj_calls": 0,
            "excluded_missing_record_id": 0,
            "retained_records": 1,
        },
        "airr_null": null_summary,
    }


def _write_run_contract(
    sample_root: Path,
    sample: str,
    inputs: dict[str, object],
    *,
    q_cutoff: float = 0.01,
    length_bounds: tuple[int, int, int] = (8, 9, 40),
    psm_results: pd.DataFrame | None = None,
) -> None:
    sample_root.mkdir(parents=True)
    prediction_identity = inputs["predictions"]
    assert isinstance(prediction_identity, dict)
    prediction_path = Path(str(prediction_identity["path"]))
    spectrum_hdf_identity = inputs.get("spectrum_hdf")
    if spectrum_hdf_identity is None:
        spectrum_hdf_identity = content_file_identity(_spectrum_hdf(prediction_path))
    inputs = {
        "predictions": prediction_identity,
        "spectrum_hdf": spectrum_hdf_identity,
        "ref_fasta": inputs["ref_fasta"],
        "gtf": inputs["gtf"],
        "somatic_vcf": inputs.get("somatic_vcf"),
        "germline_candidate_vcf": inputs.get("germline_candidate_vcf"),
        "variant_preparation": inputs.get("variant_preparation"),
        "ig_airr": inputs.get("ig_airr"),
    }
    if inputs["somatic_vcf"] is not None and inputs["variant_preparation"] is None:
        inputs["variant_preparation"] = {
            "sample": sample,
            "inputs": {
                "somatic_vcf": inputs["somatic_vcf"],
                "germline_candidate_vcf": inputs["germline_candidate_vcf"],
                "reference_fasta": inputs["ref_fasta"],
            },
            "source_sample_identity": {},
            "germline_candidate_contract": {},
            "counts": {},
            "prepared_vcf": {"sha256": "0" * 64, "size": 0},
        }
    partial = _empty_psm_results() if psm_results is None else psm_results
    results, mappings, provenance = _complete_mapping_outputs(partial)
    airr_null_scores, search_summary = _fixture_airr_null(
        sample,
        results,
        airr_assayed=inputs["ig_airr"] is not None,
    )
    null_summary = search_summary["airr_null"]
    airr_index = results.index[results["competition_state"].eq("target") & results["calibration_pool"].eq("airr")]
    if len(airr_index) and isinstance(null_summary, dict):
        calibrated = calibrate_competition_table(
            results.loc[airr_index],
            q_cutoff,
            score_population_complete=True,
            airr_null_scores=airr_null_scores,
            airr_null_replicates=int(null_summary["replicates_searched"]),
        )
        for column in ("fdr_score", *CALIBRATION_RESULT_COLUMNS, "accepted"):
            results.loc[airr_index, column] = calibrated[column].to_numpy()
        results = cast_psm_result_schema(results)
    summary_rows = [
        ("accepted_psms_after_fdr", int(results["accepted"].sum()), q_cutoff),
        ("length_valid_psms", len(results), q_cutoff),
        ("bag_min_seed", 3, q_cutoff),
    ]
    if isinstance(null_summary, dict):
        summary_rows.extend(
            (metric, count, q_cutoff) for metric, count in airr_null_summary_metrics(null_summary).items()
        )
    pd.DataFrame(summary_rows, columns=["metric", "count", "q_cutoff"]).to_csv(
        sample_root / "mapping_summary.csv",
        index=False,
    )
    accepted_peptides = results.loc[results["accepted"], "Sequence"].drop_duplicates()
    pd.DataFrame({"peptide": accepted_peptides, "accepted": True}).to_csv(
        sample_root / "peptide_candidates.csv",
        index=False,
    )
    pd.DataFrame().to_csv(sample_root / "category_split.csv", index=False)
    pd.DataFrame().to_csv(sample_root / "category_summary.csv", index=False)
    min_len, ig_min_len, max_len = length_bounds
    search = {
        "source_sequence_search": "exact after I/L canonicalization",
        "fragment_sequence_search": "exact spectrum-selected realization before bag seed gating",
        "mass_equivalent_search": "at most one substitution across the full peptide",
        "mass_equivalent_substitution_budget": 1,
        "bag_order_search": "threshold controlled",
        "bag_min_seed": 3,
        "min_len": min_len,
        "ig_min_len": ig_min_len,
        "max_len": max_len,
    }
    execution = {"window_size": 125_000, "workers": 1}
    implementation = search_implementation_identity()
    # Built with the producer's own constructor, so the fixture cannot drift away from the
    # request `kaleidoscope.run_contract` digests without this test noticing.
    variant_preparation = inputs.get("variant_preparation")
    request = build_search_request(
        sample,
        {name: value for name, value in inputs.items() if name != "variant_preparation"},
        implementation,
        3,
        ig_min_len,
        min_len,
        max_len,
        (variant_preparation or {}).get("sample"),
        q_cutoff,
        execution["window_size"],
    )
    contract = {
        "sample": sample,
        "request_digest": canonical_json_digest(request),
        "search_implementation": implementation,
        "inputs": inputs,
        "search": search,
        "search_summary": search_summary,
        "statistical_control": statistical_control_contract(
            q_cutoff,
            score_population_complete=True,
        ),
        "artifacts": sorted(RUN_RESULT_FILES),
        "execution": execution,
        "csv_artifacts": {
            filename: {
                "sha256": hashlib.sha256((sample_root / filename).read_bytes()).hexdigest(),
                "size": (sample_root / filename).stat().st_size,
            }
            for filename in RUN_CSV_FILES
        },
    }
    for filename, table in {
        "psm_results.parquet": results,
        "psm_mappings.parquet": mappings,
        "provenance.parquet": provenance,
        "airr_null_scores.parquet": airr_null_scores,
    }.items():
        write_parquet(
            table,
            sample_root / filename,
            metadata_key=RUN_CONTRACT_KEY,
            contract=contract,
        )


def _rewrite_run_contract(
    sample_root: Path,
    update,
) -> None:
    contract = read_parquet_contract(
        sample_root / "psm_results.parquet",
        metadata_key=RUN_CONTRACT_KEY,
    )
    update(contract)
    tables = {filename: pd.read_parquet(sample_root / filename) for filename in RUN_PARQUET_FILES}
    for filename, table in tables.items():
        write_parquet(
            table,
            sample_root / filename,
            metadata_key=RUN_CONTRACT_KEY,
            contract=contract,
        )


def _refresh_output_identity(sample_root: Path, filename: str) -> None:
    if filename in RUN_CSV_FILES:
        artifact = sample_root / filename

        def update(contract):
            contract["csv_artifacts"][filename] = {
                "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                "size": artifact.stat().st_size,
            }

        _rewrite_run_contract(sample_root, update)
        return
    contract_source = next(name for name in RUN_PARQUET_FILES if name != filename)
    contract = read_parquet_contract(
        sample_root / contract_source,
        metadata_key=RUN_CONTRACT_KEY,
    )
    table = pd.read_parquet(sample_root / filename)
    write_parquet(
        table,
        sample_root / filename,
        metadata_key=RUN_CONTRACT_KEY,
        contract=contract,
    )


def _cohort_inputs(tmp_path: Path, samples: tuple[str, ...]):
    ref_fasta = tmp_path / "ref.fa"
    gtf = tmp_path / "features.gtf"
    somatic_vcf = tmp_path / "variants.vcf"
    ref_fasta.write_text(">chr1\nATG\n")
    gtf.write_text("")
    somatic_vcf.write_text("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
    predictions = {}
    for sample in samples:
        predictions[sample] = tmp_path / f"{sample}.csv"
        _write_predictions(predictions[sample])
    return ref_fasta, gtf, somatic_vcf, predictions


def _write_single_target_cohort(
    tmp_path: Path,
    *,
    small_variants_assayed: bool = True,
    airr_assayed: bool = False,
) -> tuple[Path, Path, tuple[str, ...], Path]:
    samples = ("A",)
    results_root = tmp_path / "results"
    ref_fasta, gtf, variants, predictions = _cohort_inputs(tmp_path, samples)
    manifest = tmp_path / "manifest.tsv"
    variant_manifest_input = variants if small_variants_assayed else "-"
    airr: Path | None = None
    if airr_assayed:
        airr = tmp_path / "airr.tsv"
        airr.write_text(
            "sequence_id\tproductive\tsequence_alignment_aa\tlocus\tv_call\tj_call\tcdr3_aa\n"
            "record-1\tT\tTTACDEFGHIKVV\tIGH\tIGHV1*01\tIGHJ1*01\tDEFGH\n"
        )
        manifest.write_text(
            _MANIFEST_HEADER
            + _manifest_row(
                "A",
                predictions["A"],
                _spectrum_hdf(predictions["A"]),
                somatic_vcf=variant_manifest_input,
                ig_airr=airr,
                donor="donor-a",
            )
        )
    else:
        manifest.write_text(
            _MANIFEST_HEADER
            + _manifest_row(
                "A",
                predictions["A"],
                _spectrum_hdf(predictions["A"]),
                somatic_vcf=variant_manifest_input,
            )
        )
    psm_results = pd.DataFrame(
        {
            "sample": ["A"],
            "spec_idx": [1],
            "Sequence": ["PEPTIDEAA"],
            "competition_state": ["target"],
            "Q": [0.005],
            "calibration_valid": [True],
            "accepted": [True],
            "primary_origin": ["CDS"],
            "variant_compatible": [False],
            "variant_dependent": [False],
        }
    )
    sample_root = results_root / "A"
    _write_run_contract(
        sample_root,
        "A",
        {
            "predictions": _prediction_identity(predictions["A"]),
            "ref_fasta": content_file_identity(ref_fasta),
            "gtf": content_file_identity(gtf),
            "somatic_vcf": content_file_identity(variants) if small_variants_assayed else None,
            "ig_airr": content_file_identity(airr) if airr is not None else None,
        },
        psm_results=psm_results,
    )
    return results_root, manifest, samples, sample_root


def _write_airr_target_cohort(
    tmp_path: Path,
    *,
    blocked_kind: str | None = None,
) -> tuple[Path, Path, tuple[str, ...], Path]:
    samples = ("A",)
    results_root = tmp_path / "results"
    ref_fasta, gtf, variants, predictions = _cohort_inputs(tmp_path, samples)
    airr = tmp_path / "airr.tsv"
    airr.write_text(
        "sequence_id\tproductive\tsequence_alignment_aa\tlocus\tv_call\tj_call\tcdr3_aa\n"
        "record-1\tT\tTTACDEFGHIKVV\tIGH\tIGHV1*01\tIGHJ1*01\tDEFGH\n"
    )
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        _MANIFEST_HEADER
        + _manifest_row(
            "A",
            predictions["A"],
            _spectrum_hdf(predictions["A"]),
            somatic_vcf=variants,
            ig_airr=airr,
            donor="donor-a",
        )
    )
    psm_results = pd.DataFrame(
        {
            "sample": ["A"] * CALIBRATION_TARGETS_MIN,
            "spec_idx": range(1, CALIBRATION_TARGETS_MIN + 1),
            "Sequence": ["ACDEFGHIK"] * CALIBRATION_TARGETS_MIN,
            "competition_state": ["target"] * CALIBRATION_TARGETS_MIN,
            "Score": [*([0.9] * (CALIBRATION_TARGETS_MIN - 1)), 0.1],
            "Q": [0.005, *([0.5] * (CALIBRATION_TARGETS_MIN - 1))],
            "calibration_valid": [True] * CALIBRATION_TARGETS_MIN,
            "accepted": [True, *([False] * (CALIBRATION_TARGETS_MIN - 1))],
            "primary_origin": ["IG"] * CALIBRATION_TARGETS_MIN,
            "variant_compatible": [False] * CALIBRATION_TARGETS_MIN,
            "variant_dependent": [False] * CALIBRATION_TARGETS_MIN,
        }
    )
    if blocked_kind is not None:
        if blocked_kind not in {"decoy", "CDS"}:
            raise ValueError(f"unsupported blocked fixture kind: {blocked_kind}")
        blocked = pd.DataFrame(
            {
                "sample": ["A"],
                "spec_idx": [CALIBRATION_TARGETS_MIN + 1],
                "Sequence": ["ACDEFGHIK"],
                "competition_state": ["decoy" if blocked_kind == "decoy" else "target"],
                "Score": [0.9],
                "Q": [0.5],
                "calibration_valid": [True],
                "accepted": [False],
                "primary_origin": [pd.NA if blocked_kind == "decoy" else "CDS"],
                "variant_compatible": [False],
                "variant_dependent": [False],
            }
        )
        psm_results = pd.concat([psm_results, blocked], ignore_index=True)
    sample_root = results_root / "A"
    _write_run_contract(
        sample_root,
        "A",
        {
            "predictions": _prediction_identity(predictions["A"]),
            "ref_fasta": content_file_identity(ref_fasta),
            "gtf": content_file_identity(gtf),
            "somatic_vcf": content_file_identity(variants),
            "ig_airr": content_file_identity(airr),
        },
        psm_results=psm_results,
    )
    if blocked_kind == "decoy":
        published = pd.read_parquet(sample_root / "psm_results.parquet")
        blocked = published["spec_idx"].eq(CALIBRATION_TARGETS_MIN + 1)
        published.loc[blocked, "calibration_pool"] = "airr"
        published.loc[blocked, "Annotation"] = "IG"
        published.loc[blocked, "Decoy"] = "D"
        published.loc[blocked, "primary_origin"] = pd.NA
        published.to_parquet(sample_root / "psm_results.parquet", index=False)
        _refresh_output_identity(sample_root, "psm_results.parquet")
    return results_root, manifest, samples, sample_root


def test_rejects_q_thresholds_that_differ_between_completed_runs(tmp_path: Path) -> None:
    samples = ("A", "B")
    results_root = tmp_path / "results"
    ref_fasta, gtf, variants, predictions = _cohort_inputs(tmp_path, samples)
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        _MANIFEST_HEADER
        + "".join(
            _manifest_row(
                sample,
                predictions[sample],
                _spectrum_hdf(predictions[sample]),
                somatic_vcf=variants,
            )
            for sample in samples
        )
    )
    for sample, cutoff in zip(samples, (0.01, 0.02), strict=True):
        _write_run_contract(
            results_root / sample,
            sample,
            {
                "predictions": _prediction_identity(predictions[sample]),
                "ref_fasta": content_file_identity(ref_fasta),
                "gtf": content_file_identity(gtf),
                "somatic_vcf": content_file_identity(variants),
                "ig_airr": None,
            },
            q_cutoff=cutoff,
        )

    with pytest.raises(ValueError, match="q_cutoff"):
        load_accepted_origin_records(results_root, manifest, samples)


def test_rejects_statistical_control_that_differs_between_completed_runs(tmp_path: Path) -> None:
    samples = ("A", "B")
    results_root = tmp_path / "results"
    ref_fasta, gtf, variants, predictions = _cohort_inputs(tmp_path, samples)
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        _MANIFEST_HEADER
        + "".join(
            _manifest_row(
                sample,
                predictions[sample],
                _spectrum_hdf(predictions[sample]),
                somatic_vcf=variants,
            )
            for sample in samples
        )
    )
    for sample in samples:
        _write_run_contract(
            results_root / sample,
            sample,
            {
                "predictions": _prediction_identity(predictions[sample]),
                "ref_fasta": content_file_identity(ref_fasta),
                "gtf": content_file_identity(gtf),
                "somatic_vcf": content_file_identity(variants),
                "ig_airr": None,
            },
        )

    def change_pooling(contract: dict[str, object]) -> None:
        contract["statistical_control"]["pooling"] = "shared"

    _rewrite_run_contract(results_root / "B", change_pooling)

    with pytest.raises(ValueError, match="unsupported statistical control"):
        load_accepted_origin_records(results_root, manifest, samples)


def test_loads_authoritative_accepted_psm_results(tmp_path: Path) -> None:
    samples = ("A",)
    results_root = tmp_path / "results"
    ref_fasta, gtf, variants, predictions = _cohort_inputs(tmp_path, samples)
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        _MANIFEST_HEADER
        + _manifest_row(
            "A",
            predictions["A"],
            _spectrum_hdf(predictions["A"]),
            somatic_vcf=variants,
        )
    )
    psm_results = pd.DataFrame(
        {
            "sample": ["A", "A"],
            "spec_idx": [1, 2],
            "Sequence": ["PRIVATE", "REJECTED"],
            "competition_state": ["target", "target"],
            "Q": [0.005, float("nan")],
            "calibration_valid": [True, False],
            "accepted": [True, False],
            "primary_origin": ["CDS", "CDS"],
            "variant_compatible": [True, False],
            "variant_dependent": [True, False],
        }
    )
    _write_run_contract(
        results_root / "A",
        "A",
        {
            "predictions": _prediction_identity(predictions["A"]),
            "ref_fasta": content_file_identity(ref_fasta),
            "gtf": content_file_identity(gtf),
            "somatic_vcf": content_file_identity(variants),
            "ig_airr": None,
        },
        psm_results=psm_results,
    )

    records, contract = load_accepted_origin_records(results_root, manifest, samples)

    assert records["A"].to_dict("records") == [
        {
            "sample": "A",
            "spec_idx": 1,
            "peptide": "PRIVATE",
            "origin": "CDS",
            "variant_compatible": True,
            "variant_dependent": True,
            "small_variants_assayed": True,
            "ig_realizations": (),
            "ig_junction_supported": False,
            "n_airr_present": 0,
            "n_ms_detected": 0,
            "n_airr_assayed": 0,
            "ig_repertoire_status": None,
        }
    ]
    assert contract["q_cutoff"] == 0.01
    assert "min_score" not in contract


def test_reference_only_run_marks_genomic_status_unavailable(tmp_path: Path) -> None:
    samples = ("A",)
    results_root = tmp_path / "results"
    ref_fasta, gtf, _variants, predictions = _cohort_inputs(tmp_path, samples)
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(_MANIFEST_HEADER + _manifest_row("A", predictions["A"], _spectrum_hdf(predictions["A"])))
    psm_results = pd.DataFrame(
        {
            "sample": ["A"],
            "spec_idx": [1],
            "Sequence": ["REFERENCE"],
            "competition_state": ["target"],
            "Q": [0.005],
            "calibration_valid": [True],
            "accepted": [True],
            "primary_origin": ["CDS"],
            "variant_compatible": [False],
            "variant_dependent": [False],
        }
    )
    _write_run_contract(
        results_root / "A",
        "A",
        {
            "predictions": _prediction_identity(predictions["A"]),
            "ref_fasta": content_file_identity(ref_fasta),
            "gtf": content_file_identity(gtf),
            "somatic_vcf": None,
            "ig_airr": None,
        },
        psm_results=psm_results,
    )

    records, contract = load_accepted_origin_records(results_root, manifest, samples)
    classified, _prevalence = classify_origin_status(records)

    assert contract["small_variants_assayed"] == {"A": False}
    assert records["A"]["small_variants_assayed"].tolist() == [False]
    assert classified["A"]["status"].tolist() == ["Genomic variant status unavailable"]


def test_reference_only_run_rejects_variant_supported_provenance(tmp_path: Path) -> None:
    results_root, manifest, samples, sample_root = _write_single_target_cohort(
        tmp_path,
        small_variants_assayed=False,
    )
    provenance = pd.read_parquet(sample_root / "provenance.parquet")
    provenance.loc[0, "variant_supported"] = True
    provenance.to_parquet(sample_root / "provenance.parquet", index=False)
    _refresh_output_identity(sample_root, "provenance.parquet")

    with pytest.raises(ValueError, match="reference-only run contains variant-supported provenance"):
        load_accepted_origin_records(results_root, manifest, samples)


def test_ig_status_uses_all_bound_repertoires_including_reference_only_donors(tmp_path: Path) -> None:
    samples = ("A", "A-replicate", "B")
    results_root = tmp_path / "results"
    ref_fasta, gtf, variants, predictions = _cohort_inputs(tmp_path, samples)
    donor_a_airr = tmp_path / "donor-a.tsv"
    donor_b_airr = tmp_path / "donor-b.tsv"
    header = "sequence_id\tproductive\tsequence_alignment_aa\tlocus\tv_call\tj_call\tcdr3_aa\n"
    donor_a_airr.write_text(header + "a\tT\tTTACDEFGHIKVV\tIGH\tIGHV1*01\tIGHJ1*01\tDEFGH\n")
    donor_b_airr.write_text(header + "b\tT\tMNACDEFGHIKQR\tIGH\tIGHV2*01\tIGHJ2*01\tDEFGH\n")
    airr_by_sample = {
        "A": donor_a_airr,
        "A-replicate": donor_a_airr,
        "B": donor_b_airr,
    }
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        _MANIFEST_HEADER
        + "".join(
            _manifest_row(
                sample,
                predictions[sample],
                _spectrum_hdf(predictions[sample]),
                somatic_vcf=variants if sample != "B" else "-",
                ig_airr=airr_by_sample[sample],
                donor="donor-a" if sample != "B" else "donor-b",
            )
            for sample in samples
        )
    )
    for sample in samples:
        psm_results = None
        if sample != "B":
            psm_results = pd.DataFrame(
                {
                    "sample": [sample] * CALIBRATION_TARGETS_MIN,
                    "spec_idx": range(1, CALIBRATION_TARGETS_MIN + 1),
                    "Sequence": ["ACDEFGHIK"] * CALIBRATION_TARGETS_MIN,
                    "competition_state": ["target"] * CALIBRATION_TARGETS_MIN,
                    "Score": [*([0.9] * (CALIBRATION_TARGETS_MIN - 1)), 0.1],
                    "Q": [0.005, *([0.5] * (CALIBRATION_TARGETS_MIN - 1))],
                    "calibration_valid": [True] * CALIBRATION_TARGETS_MIN,
                    "accepted": [True, *([False] * (CALIBRATION_TARGETS_MIN - 1))],
                    "primary_origin": ["IG"] * CALIBRATION_TARGETS_MIN,
                    "variant_compatible": [False] * CALIBRATION_TARGETS_MIN,
                    "variant_dependent": [False] * CALIBRATION_TARGETS_MIN,
                }
            )
        _write_run_contract(
            results_root / sample,
            sample,
            {
                "predictions": _prediction_identity(predictions[sample]),
                "ref_fasta": content_file_identity(ref_fasta),
                "gtf": content_file_identity(gtf),
                "somatic_vcf": content_file_identity(variants) if sample != "B" else None,
                "ig_airr": content_file_identity(airr_by_sample[sample]),
            },
            psm_results=psm_results,
        )

    records, contract = load_accepted_origin_records(results_root, manifest, samples)

    assert contract["donor_by_sample"] == {
        "A": "donor-a",
        "A-replicate": "donor-a",
        "B": "donor-b",
    }
    assert contract["small_variants_assayed"] == {
        "A": True,
        "A-replicate": True,
        "B": False,
    }
    for sample in ("A", "A-replicate"):
        row = records[sample].iloc[0]
        assert row["n_airr_present"] == 2
        assert row["n_airr_assayed"] == 2
        assert row["n_ms_detected"] == 1
        assert row["ig_junction_supported"]
        assert row["ig_repertoire_status"] == "IG repertoire-shared"
    assert records["B"].empty

    _, prevalence = classify_origin_status(records)
    assert prevalence.to_dict("records") == [
        {
            "peptide": "ACDEFGHIK",
            "n_airr_present": 2,
            "n_airr_assayed": 2,
            "airr_prevalence": 1.0,
            "n_ms_detected": 1,
            "junction_supported": True,
            "status": "IG repertoire-shared",
        }
    ]


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("accepted", False, "acceptance does not match"),
        ("Q", 0.0, "invalid calibrated Q-values"),
        ("Q", -0.1, "invalid calibrated Q-values"),
        ("Q", float("inf"), "invalid calibrated Q-values"),
        ("calibration_valid", pd.NA, "must be non-null boolean"),
    ],
)
def test_rejects_malformed_or_inconsistent_psm_acceptance(
    tmp_path: Path,
    column: str,
    value: object,
    message: str,
) -> None:
    samples = ("A",)
    results_root = tmp_path / "results"
    ref_fasta, gtf, variants, predictions = _cohort_inputs(tmp_path, samples)
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        _MANIFEST_HEADER
        + _manifest_row(
            "A",
            predictions["A"],
            _spectrum_hdf(predictions["A"]),
            somatic_vcf=variants,
        )
    )
    psm_results = pd.DataFrame(
        {
            "sample": ["A"],
            "spec_idx": [1],
            "Sequence": ["PRIVATE"],
            "competition_state": ["target"],
            "Q": [0.005],
            "calibration_valid": [True],
            "accepted": [True],
            "primary_origin": ["CDS"],
            "variant_compatible": [True],
            "variant_dependent": [True],
        }
    )
    if value is pd.NA:
        psm_results[column] = psm_results[column].astype(object)
    psm_results.loc[0, column] = value
    _write_run_contract(
        results_root / "A",
        "A",
        {
            "predictions": _prediction_identity(predictions["A"]),
            "ref_fasta": content_file_identity(ref_fasta),
            "gtf": content_file_identity(gtf),
            "somatic_vcf": content_file_identity(variants),
            "ig_airr": None,
        },
        psm_results=psm_results,
    )

    with pytest.raises(ValueError, match=message):
        load_accepted_origin_records(results_root, manifest, samples)


def test_rejects_published_artifact_that_no_longer_matches_run_manifest(tmp_path: Path):
    samples = ("A",)
    results_root = tmp_path / "results"
    ref_fasta, gtf, variants, predictions = _cohort_inputs(tmp_path, samples)
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        _MANIFEST_HEADER
        + _manifest_row(
            "A",
            predictions["A"],
            _spectrum_hdf(predictions["A"]),
            somatic_vcf=variants,
        )
    )
    sample_root = results_root / "A"
    _write_run_contract(
        sample_root,
        "A",
        {
            "predictions": _prediction_identity(predictions["A"]),
            "ref_fasta": content_file_identity(ref_fasta),
            "gtf": content_file_identity(gtf),
            "somatic_vcf": content_file_identity(variants),
            "ig_airr": None,
        },
    )
    artifact = sample_root / "psm_results.parquet"
    artifact.write_bytes(artifact.read_bytes() + b"corruption")

    with pytest.raises(ValueError, match=r"Parquet result is unreadable: .*psm_results\.parquet"):
        load_accepted_origin_records(results_root, manifest, samples)


def test_rejects_airr_null_scores_without_airr_assay(tmp_path: Path):
    samples = ("A",)
    results_root = tmp_path / "results"
    ref_fasta, gtf, variants, predictions = _cohort_inputs(tmp_path, samples)
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        _MANIFEST_HEADER
        + _manifest_row(
            "A",
            predictions["A"],
            _spectrum_hdf(predictions["A"]),
            somatic_vcf=variants,
        )
    )
    sample_root = results_root / "A"
    _write_run_contract(
        sample_root,
        "A",
        {
            "predictions": _prediction_identity(predictions["A"]),
            "ref_fasta": content_file_identity(ref_fasta),
            "gtf": content_file_identity(gtf),
            "somatic_vcf": content_file_identity(variants),
            "ig_airr": None,
        },
    )
    pd.DataFrame(
        {
            "sample": ["A"],
            "null_replicate": [0],
            "spec_idx": [1],
            "Sequence": ["PEPTIDEAA"],
            "Score": [0.1],
        }
    ).astype(AIRR_NULL_SCORE_DTYPES).to_parquet(sample_root / "airr_null_scores.parquet", index=False)
    _refresh_output_identity(sample_root, "airr_null_scores.parquet")

    with pytest.raises(ValueError, match="without an AIRR assay"):
        load_accepted_origin_records(results_root, manifest, samples)


def test_rejects_airr_summary_without_fixed_replicate_count(tmp_path: Path):
    results_root, manifest, samples, sample_root = _write_airr_target_cohort(tmp_path)

    def change_replicates(contract: dict[str, object]) -> None:
        contract["search_summary"]["airr_null"]["replicates_searched"] = AIRR_NULL_REPLICATES - 1

    _rewrite_run_contract(sample_root, change_replicates)

    with pytest.raises(ValueError, match="fixed replicate count"):
        load_accepted_origin_records(results_root, manifest, samples)


def test_rejects_calibrated_airr_targets_without_null_rows(tmp_path: Path):
    results_root, manifest, samples, sample_root = _write_airr_target_cohort(tmp_path)
    null_scores = pd.read_parquet(sample_root / "airr_null_scores.parquet")
    null_scores.iloc[0:0].to_parquet(sample_root / "airr_null_scores.parquet", index=False)
    _refresh_output_identity(sample_root, "airr_null_scores.parquet")

    with pytest.raises(ValueError, match="artifact disagrees with its run summary"):
        load_accepted_origin_records(results_root, manifest, samples)


def test_rejects_airr_null_score_that_differs_from_raw_psm_score(tmp_path: Path):
    results_root, manifest, samples, sample_root = _write_airr_target_cohort(tmp_path)
    null_scores = pd.read_parquet(sample_root / "airr_null_scores.parquet")
    null_scores.loc[0, "Score"] -= 0.1
    null_scores.to_parquet(sample_root / "airr_null_scores.parquet", index=False)
    _refresh_output_identity(sample_root, "airr_null_scores.parquet")

    with pytest.raises(ValueError, match="disagree with raw PSM scores"):
        load_accepted_origin_records(results_root, manifest, samples)


def test_rejects_airr_pep_that_disagrees_with_fixed_null_scores(tmp_path: Path) -> None:
    results_root, manifest, samples, sample_root = _write_airr_target_cohort(tmp_path)
    psm_results = pd.read_parquet(sample_root / "psm_results.parquet")
    psm_results.loc[0, "PEP"] += 0.1
    psm_results.to_parquet(sample_root / "psm_results.parquet", index=False)
    _refresh_output_identity(sample_root, "psm_results.parquet")

    with pytest.raises(ValueError, match="calibration field PEP"):
        load_accepted_origin_records(results_root, manifest, samples)


def test_rejects_self_consistent_airr_acceptance_with_stale_q_value(tmp_path: Path) -> None:
    results_root, manifest, samples, sample_root = _write_airr_target_cohort(tmp_path)
    psm_results = pd.read_parquet(sample_root / "psm_results.parquet")
    psm_results.loc[0, "Q"] = 0.5
    psm_results.loc[0, "accepted"] = False
    psm_results.to_parquet(sample_root / "psm_results.parquet", index=False)
    _refresh_output_identity(sample_root, "psm_results.parquet")

    summary_path = sample_root / "mapping_summary.csv"
    summary = pd.read_csv(summary_path)
    accepted = summary["metric"].eq("accepted_psms_after_fdr")
    summary.loc[accepted, "count"] = int(psm_results["accepted"].sum())
    summary.to_csv(summary_path, index=False)
    _refresh_output_identity(sample_root, "mapping_summary.csv")

    with pytest.raises(ValueError, match="calibration field Q"):
        load_accepted_origin_records(results_root, manifest, samples)


@pytest.mark.parametrize(
    ("column", "dtype"),
    [
        ("sample", "int64"),
        ("null_replicate", "int32"),
        ("spec_idx", "int32"),
        ("Sequence", "object"),
        ("Score", "int64"),
    ],
)
def test_rejects_airr_null_scores_with_wrong_dtype(
    tmp_path: Path,
    column: str,
    dtype: str,
) -> None:
    results_root, manifest, samples, sample_root = _write_airr_target_cohort(tmp_path)
    null_scores = pd.read_parquet(sample_root / "airr_null_scores.parquet")
    if column == "sample":
        null_scores[column] = pd.Series(range(len(null_scores)), dtype=dtype)
    else:
        null_scores[column] = null_scores[column].astype(dtype)
    null_scores.to_parquet(sample_root / "airr_null_scores.parquet", index=False)
    _refresh_output_identity(sample_root, "airr_null_scores.parquet")

    with pytest.raises(ValueError, match="invalid schema"):
        load_accepted_origin_records(results_root, manifest, samples)


def test_rejects_wrong_empty_airr_null_score_schema(tmp_path: Path) -> None:
    results_root, manifest, samples, sample_root = _write_single_target_cohort(tmp_path)
    null_scores = pd.read_parquet(sample_root / "airr_null_scores.parquet")
    null_scores["Score"] = pd.Series(dtype="int64")
    null_scores.to_parquet(sample_root / "airr_null_scores.parquet", index=False)
    _refresh_output_identity(sample_root, "airr_null_scores.parquet")

    with pytest.raises(ValueError, match="invalid schema"):
        load_accepted_origin_records(results_root, manifest, samples)


@pytest.mark.parametrize("blocked_kind", ["decoy", "CDS"])
def test_rejects_airr_null_scores_for_blocked_spectra(
    tmp_path: Path,
    blocked_kind: str,
) -> None:
    results_root, manifest, samples, sample_root = _write_airr_target_cohort(
        tmp_path,
        blocked_kind=blocked_kind,
    )
    null_scores = pd.read_parquet(sample_root / "airr_null_scores.parquet")
    null_scores.loc[0, "spec_idx"] = CALIBRATION_TARGETS_MIN + 1
    null_scores.to_parquet(sample_root / "airr_null_scores.parquet", index=False)
    _refresh_output_identity(sample_root, "airr_null_scores.parquet")

    with pytest.raises(ValueError, match="ineligible spectrum"):
        load_accepted_origin_records(results_root, manifest, samples)


def test_rejects_airr_null_eligible_count_that_disagrees_with_psms(tmp_path: Path) -> None:
    results_root, manifest, samples, sample_root = _write_airr_target_cohort(tmp_path)

    def change_eligible_count(contract: dict[str, object]) -> None:
        contract["search_summary"]["airr_null"]["eligible_spectra"] += 1

    _rewrite_run_contract(sample_root, change_eligible_count)
    summary_path = sample_root / "mapping_summary.csv"
    summary = pd.read_csv(summary_path)
    eligible = summary["metric"].eq("airr_null_eligible_spectra")
    summary.loc[eligible, "count"] += 1
    summary.to_csv(summary_path, index=False)
    _refresh_output_identity(sample_root, "mapping_summary.csv")

    with pytest.raises(ValueError, match="eligible spectrum count"):
        load_accepted_origin_records(results_root, manifest, samples)


def test_rejects_airr_null_source_count_that_disagrees_with_retained_records(tmp_path: Path) -> None:
    results_root, manifest, samples, sample_root = _write_airr_target_cohort(tmp_path)

    def change_source_count(contract: dict[str, object]) -> None:
        contract["search_summary"]["airr_null"]["source_records"] += 1

    _rewrite_run_contract(sample_root, change_source_count)
    summary_path = sample_root / "mapping_summary.csv"
    summary = pd.read_csv(summary_path)
    source_records = summary["metric"].eq("airr_null_source_records")
    summary.loc[source_records, "count"] += 1
    summary.to_csv(summary_path, index=False)
    _refresh_output_identity(sample_root, "mapping_summary.csv")

    with pytest.raises(ValueError, match="source count disagrees"):
        load_accepted_origin_records(results_root, manifest, samples)


def test_rejects_tested_airr_lengths_with_empty_null_source(tmp_path: Path) -> None:
    results_root, manifest, samples, sample_root = _write_airr_target_cohort(tmp_path)

    def empty_null_source(contract: dict[str, object]) -> None:
        null_summary = contract["search_summary"]["airr_null"]
        for field in ("source_records", "distinct_source_sequences", "permutable_source_sequences"):
            null_summary[field] = 0
        input_selection = contract["search_summary"]["airr_input_selection"]
        input_selection["input_rows"] = 0
        input_selection["retained_records"] = 0

    _rewrite_run_contract(sample_root, empty_null_source)
    summary_path = sample_root / "mapping_summary.csv"
    summary = pd.read_csv(summary_path)
    source_metrics = summary["metric"].isin(
        (
            "airr_null_source_records",
            "airr_null_distinct_source_sequences",
            "airr_null_permutable_source_sequences",
        )
    )
    summary.loc[source_metrics, "count"] = 0
    summary.to_csv(summary_path, index=False)
    _refresh_output_identity(sample_root, "mapping_summary.csv")

    with pytest.raises(ValueError, match="nonempty canonical"):
        load_accepted_origin_records(results_root, manifest, samples)


@pytest.mark.parametrize("failure", ["missing", "mismatched"])
def test_rejects_airr_mapping_summary_without_bound_null_metrics(
    tmp_path: Path,
    failure: str,
) -> None:
    results_root, manifest, samples, sample_root = _write_airr_target_cohort(tmp_path)
    summary_path = sample_root / "mapping_summary.csv"
    summary = pd.read_csv(summary_path)
    if failure == "missing":
        summary = summary.loc[~summary["metric"].str.startswith("airr_null_")]
    else:
        summary.loc[summary["metric"].eq("airr_null_total_matches"), "count"] += 1
    summary.to_csv(summary_path, index=False)
    _refresh_output_identity(sample_root, "mapping_summary.csv")

    with pytest.raises(ValueError, match="AIRR null metric"):
        load_accepted_origin_records(results_root, manifest, samples)


def test_rejects_airr_null_metrics_without_airr_assay(tmp_path: Path) -> None:
    results_root, manifest, samples, sample_root = _write_single_target_cohort(tmp_path)
    summary_path = sample_root / "mapping_summary.csv"
    summary = pd.read_csv(summary_path)
    summary.loc[len(summary)] = ("airr_null_source_records", 0, 0.01)
    summary.to_csv(summary_path, index=False)
    _refresh_output_identity(sample_root, "mapping_summary.csv")

    with pytest.raises(ValueError, match="unexpected AIRR null metrics"):
        load_accepted_origin_records(results_root, manifest, samples)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("primary_origin", "IG"),
        ("compatible_origins", '["IG"]'),
        ("n_target_mappings", 99),
        ("variant_compatible", False),
    ],
)
def test_rejects_psm_origin_fields_that_disagree_with_mapping_evidence(
    tmp_path: Path,
    column: str,
    value: object,
) -> None:
    samples = ("A",)
    results_root = tmp_path / "results"
    ref_fasta, gtf, variants, predictions = _cohort_inputs(tmp_path, samples)
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        _MANIFEST_HEADER
        + _manifest_row(
            "A",
            predictions["A"],
            _spectrum_hdf(predictions["A"]),
            somatic_vcf=variants,
        )
    )
    psm_results = pd.DataFrame(
        {
            "sample": ["A"],
            "spec_idx": [1],
            "Sequence": ["PRIVATE"],
            "competition_state": ["target"],
            "Q": [0.005],
            "calibration_valid": [True],
            "accepted": [True],
            "primary_origin": ["CDS"],
            "variant_compatible": [True],
            "variant_dependent": [True],
        }
    )
    sample_root = results_root / "A"
    _write_run_contract(
        sample_root,
        "A",
        {
            "predictions": _prediction_identity(predictions["A"]),
            "ref_fasta": content_file_identity(ref_fasta),
            "gtf": content_file_identity(gtf),
            "somatic_vcf": content_file_identity(variants),
            "ig_airr": None,
        },
        psm_results=psm_results,
    )
    published = pd.read_parquet(sample_root / "psm_results.parquet")
    published.loc[0, column] = value
    published.to_parquet(sample_root / "psm_results.parquet", index=False)
    _refresh_output_identity(sample_root, "psm_results.parquet")

    with pytest.raises(ValueError, match=column):
        load_accepted_origin_records(results_root, manifest, samples)


def test_rejects_target_with_mismatched_calibration_pool(tmp_path: Path) -> None:
    results_root, manifest, samples, sample_root = _write_single_target_cohort(tmp_path)
    psm_results = pd.read_parquet(sample_root / "psm_results.parquet")
    psm_results.loc[0, "calibration_pool"] = "airr"
    psm_results.to_parquet(sample_root / "psm_results.parquet", index=False)
    _refresh_output_identity(sample_root, "psm_results.parquet")

    with pytest.raises(ValueError, match="target competition pool disagrees with mapping evidence"):
        load_accepted_origin_records(results_root, manifest, samples)


@pytest.mark.parametrize(("column", "value"), [("locus_type", "airr"), ("category", "IG")])
def test_rejects_airr_provenance_without_airr_assay(
    tmp_path: Path,
    column: str,
    value: str,
) -> None:
    results_root, manifest, samples, sample_root = _write_single_target_cohort(tmp_path)
    provenance = pd.read_parquet(sample_root / "provenance.parquet")
    provenance.loc[0, column] = value
    provenance.to_parquet(sample_root / "provenance.parquet", index=False)
    _refresh_output_identity(sample_root, "provenance.parquet")

    with pytest.raises(ValueError, match="without an AIRR assay contains AIRR provenance"):
        load_accepted_origin_records(results_root, manifest, samples)


def test_accepts_target_with_evidence_spanning_calibration_pools(tmp_path: Path) -> None:
    results_root, manifest, samples, sample_root = _write_single_target_cohort(tmp_path, airr_assayed=True)
    mappings = pd.read_parquet(sample_root / "psm_mappings.parquet")
    provenance = pd.read_parquet(sample_root / "provenance.parquet")
    contract = read_parquet_contract(
        sample_root / "psm_results.parquet",
        metadata_key=RUN_CONTRACT_KEY,
    )

    cross_pool_mapping = mappings.iloc[[0]].copy()
    cross_pool_mapping["mapping_id"] = "mapping-cross-pool"
    cross_pool_mapping["physical_locus_id"] = "locus-cross-pool"
    mappings = pd.concat([mappings, cross_pool_mapping], ignore_index=True)

    cross_pool_provenance = provenance.iloc[[0]].copy()
    cross_pool_provenance["mapping_id"] = "mapping-cross-pool"
    cross_pool_provenance["physical_locus_id"] = "locus-cross-pool"
    cross_pool_provenance["locus_type"] = "airr"
    cross_pool_provenance["category"] = "IG"
    cross_pool_provenance["allele_path"] = "not_applicable"
    cross_pool_provenance["source_record_id"] = "record-cross-pool"
    cross_pool_provenance["source_locus"] = json.dumps({"junction_start": 2, "junction_end": 7})
    cross_pool_provenance["chrom"] = "AIRR"
    provenance = pd.concat([provenance, cross_pool_provenance], ignore_index=True)

    psm_results = pd.read_parquet(sample_root / "psm_results.parquet")
    psm_results = annotate_psm_locations(psm_results, mappings, provenance)
    psm_results.loc[0, "compatible_origins"] = json.dumps(["CDS", "IG"])
    for filename, table in {
        "psm_results.parquet": psm_results,
        "psm_mappings.parquet": mappings,
        "provenance.parquet": provenance,
    }.items():
        write_parquet(
            table,
            sample_root / filename,
            metadata_key=RUN_CONTRACT_KEY,
            contract=contract,
        )

    records, _contract = load_accepted_origin_records(results_root, manifest, samples)

    assert len(records["A"]) == 1
    assert records["A"].loc[0, "origin"] == "CDS"
    assert pd.read_parquet(sample_root / "psm_results.parquet").loc[0, "n_target_mappings"] == 2


def test_rejects_mapping_links_that_disagree_with_provenance(tmp_path: Path) -> None:
    samples = ("A",)
    results_root = tmp_path / "results"
    ref_fasta, gtf, variants, predictions = _cohort_inputs(tmp_path, samples)
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        _MANIFEST_HEADER
        + _manifest_row(
            "A",
            predictions["A"],
            _spectrum_hdf(predictions["A"]),
            somatic_vcf=variants,
        )
    )
    psm_results = pd.DataFrame(
        {
            "sample": ["A"],
            "spec_idx": [1],
            "Sequence": ["PRIVATE"],
            "competition_state": ["target"],
            "Q": [0.005],
            "calibration_valid": [True],
            "accepted": [True],
            "primary_origin": ["CDS"],
            "variant_compatible": [True],
            "variant_dependent": [True],
        }
    )
    sample_root = results_root / "A"
    _write_run_contract(
        sample_root,
        "A",
        {
            "predictions": _prediction_identity(predictions["A"]),
            "ref_fasta": content_file_identity(ref_fasta),
            "gtf": content_file_identity(gtf),
            "somatic_vcf": content_file_identity(variants),
            "ig_airr": None,
        },
        psm_results=psm_results,
    )
    links = pd.read_parquet(sample_root / "psm_mappings.parquet")
    links.loc[0, "physical_locus_id"] = "tampered"
    links.to_parquet(sample_root / "psm_mappings.parquet", index=False)
    _refresh_output_identity(sample_root, "psm_mappings.parquet")

    with pytest.raises(ValueError, match="disagree with provenance physical loci"):
        load_accepted_origin_records(results_root, manifest, samples)


def test_loads_complete_empty_sample_outputs(tmp_path: Path) -> None:
    samples = ("A",)
    results_root = tmp_path / "results"
    ref_fasta, gtf, variants, predictions = _cohort_inputs(tmp_path, samples)
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        _MANIFEST_HEADER
        + _manifest_row(
            "A",
            predictions["A"],
            _spectrum_hdf(predictions["A"]),
            somatic_vcf=variants,
        )
    )
    _write_run_contract(
        results_root / "A",
        "A",
        {
            "predictions": _prediction_identity(predictions["A"]),
            "ref_fasta": content_file_identity(ref_fasta),
            "gtf": content_file_identity(gtf),
            "somatic_vcf": content_file_identity(variants),
            "ig_airr": None,
        },
    )

    records, _contract = load_accepted_origin_records(results_root, manifest, samples)

    assert records["A"].empty


def test_rejects_manifest_input_identity_not_used_by_completed_run(tmp_path: Path) -> None:
    completed_predictions = tmp_path / "completed.csv"
    requested_predictions = tmp_path / "requested.csv"
    shared = tmp_path / "shared"
    _write_predictions(completed_predictions, peptide="COMPLETED")
    _write_predictions(requested_predictions, peptide="REQUESTED")
    shared.write_text("shared")
    sample_root = tmp_path / "results" / "A"
    inputs = {
        "predictions": _prediction_identity(completed_predictions),
        "ref_fasta": content_file_identity(shared),
        "gtf": content_file_identity(shared),
        "somatic_vcf": content_file_identity(shared),
        "ig_airr": None,
    }
    _write_run_contract(sample_root, "A", inputs)
    summary = pd.read_csv(sample_root / "mapping_summary.csv").set_index("metric")
    expected_inputs = {
        "predictions": _prediction_identity(requested_predictions),
        "spectrum_hdf": content_file_identity(_spectrum_hdf(requested_predictions)),
        "somatic_vcf": content_file_identity(shared),
        "ig_airr": None,
    }

    with pytest.raises(ValueError, match="manifest predictions"):
        load_run_search_contract("A", sample_root, summary, expected_inputs)


def test_rejects_mixed_airr_coverage_before_privacy_classification(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    airr = tmp_path / "airr.tsv"
    prediction_a = tmp_path / "A.csv"
    prediction_b = tmp_path / "B.csv"
    for path in (shared, airr):
        path.write_text(path.name)
    _write_predictions(prediction_a)
    _write_predictions(prediction_b)
    manifest = pd.DataFrame(
        [
            ("A", str(prediction_a), str(_spectrum_hdf(prediction_a)), str(shared), "-", str(airr), "A", "A"),
            ("B", str(prediction_b), str(_spectrum_hdf(prediction_b)), str(shared), "-", "-", "B", "B"),
        ],
        columns=_MANIFEST_HEADER.rstrip().split("\t"),
    ).set_index("sample")
    sample_roots = {sample: tmp_path / "results" / sample for sample in ("A", "B")}
    for sample, prediction, sample_airr in (
        ("A", prediction_a, content_file_identity(airr)),
        ("B", prediction_b, None),
    ):
        _write_run_contract(
            sample_roots[sample],
            sample,
            {
                "predictions": _prediction_identity(prediction),
                "ref_fasta": content_file_identity(shared),
                "gtf": content_file_identity(shared),
                "somatic_vcf": content_file_identity(shared),
                "ig_airr": sample_airr,
            },
        )

    with pytest.raises(ValueError, match="same AIRR assay availability"):
        load_source_contract(manifest, sample_roots, ("A", "B"), (8, 40))


def test_rejects_missing_required_input_identity(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    predictions = tmp_path / "predictions.csv"
    shared.write_text("shared")
    _write_predictions(predictions)
    sample_root = tmp_path / "results" / "A"
    inputs = {
        "predictions": _prediction_identity(predictions),
        "ref_fasta": None,
        "gtf": content_file_identity(shared),
        "somatic_vcf": content_file_identity(shared),
        "ig_airr": None,
    }
    _write_run_contract(sample_root, "A", inputs)
    summary = pd.read_csv(sample_root / "mapping_summary.csv").set_index("metric")

    with pytest.raises(ValueError, match="invalid required input identities"):
        load_run_search_contract("A", sample_root, summary, {})


def test_rejects_fractional_required_mapping_count(tmp_path: Path) -> None:
    sample_root = tmp_path / "results" / "A"
    sample_root.mkdir(parents=True)
    pd.DataFrame(
        [
            ("accepted_psms_after_fdr", 0, 0.01),
            ("length_valid_psms", 0, 0.01),
            ("bag_min_seed", 3.5, 0.01),
        ],
        columns=["metric", "count", "q_cutoff"],
    ).to_csv(sample_root / "mapping_summary.csv", index=False)

    with pytest.raises(ValueError, match="non-negative integer count"):
        load_mapping_summary("A", sample_root)


def _write_short_max_len_cohort(tmp_path: Path, *, airr_assayed: bool) -> tuple[Path, Path]:
    results_root = tmp_path / "results"
    ref_fasta, gtf, variants, predictions = _cohort_inputs(tmp_path, ("A",))
    airr: Path | None = None
    if airr_assayed:
        airr = tmp_path / "airr.tsv"
        airr.write_text(
            "sequence_id\tproductive\tsequence_alignment_aa\tlocus\tv_call\tj_call\tcdr3_aa\n"
            "record-1\tT\tTTACDEFGHIKVV\tIGH\tIGHV1*01\tIGHJ1*01\tDEFGH\n"
        )
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        _MANIFEST_HEADER
        + _manifest_row(
            "A",
            predictions["A"],
            _spectrum_hdf(predictions["A"]),
            somatic_vcf=variants,
            ig_airr=airr if airr is not None else "-",
            donor="donor-a",
        )
    )
    _write_run_contract(
        results_root / "A",
        "A",
        {
            "predictions": _prediction_identity(predictions["A"]),
            "ref_fasta": content_file_identity(ref_fasta),
            "gtf": content_file_identity(gtf),
            "somatic_vcf": content_file_identity(variants),
            "ig_airr": content_file_identity(airr) if airr is not None else None,
        },
        length_bounds=(8, 9, 8),
    )
    return results_root, manifest


def test_accepts_non_airr_run_whose_max_len_is_below_the_ig_length_floor(tmp_path: Path) -> None:
    results_root, manifest = _write_short_max_len_cohort(tmp_path, airr_assayed=False)

    records, contract = load_accepted_origin_records(results_root, manifest, ("A",), min_len=8, max_len=8)

    assert records["A"].empty
    assert contract["search"]["ig_min_len"] == 9
    assert contract["search"]["max_len"] == 8


def test_rejects_airr_run_whose_max_len_is_below_the_ig_length_floor(tmp_path: Path) -> None:
    results_root, manifest = _write_short_max_len_cohort(tmp_path, airr_assayed=True)

    with pytest.raises(ValueError, match="IG length floor above its peptide length ceiling"):
        load_accepted_origin_records(results_root, manifest, ("A",), min_len=8, max_len=8)


@pytest.mark.parametrize("sample", ["=cmd|calc", "+A", "-A", "@A", "sub/A", "..", " A"])
def test_rejects_unsafe_manifest_sample_ids(tmp_path: Path, sample: str) -> None:
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(_MANIFEST_HEADER + _manifest_row(sample, "predictions.csv", "spectra.hdf"))

    with pytest.raises(ValueError, match="unsafe sample IDs"):
        load_manifest(manifest, tmp_path / "results", (sample,))


def test_cohort_attribution_publishes_traceable_direct_artifacts(tmp_path: Path) -> None:
    results_root, manifest, _samples, _sample_root = _write_single_target_cohort(tmp_path)
    out = tmp_path / "cohort"

    run_cohort_attribution(
        results_root=results_root,
        manifest=manifest,
        out_dir=out,
        exclude_samples=(),
        min_len=8,
        max_len=40,
    )

    assert out.is_dir() and not out.is_symlink()
    assert {path.name for path in out.iterdir()} == {
        "cohort_origin_records.parquet",
        "ig_peptide_prevalence.csv",
        "sample_origin_status.csv",
    }
    records = pd.read_parquet(out / "cohort_origin_records.parquet")
    assert records[["sample", "spec_idx"]].to_dict("records") == [{"sample": "A", "spec_idx": 1}]
    assert not records.duplicated(["sample", "spec_idx"]).any()
    contract = read_parquet_contract(
        out / "cohort_origin_records.parquet",
        metadata_key=ATTRIBUTION_CONTRACT_KEY,
    )
    assert contract["request_digest"] == canonical_json_digest(
        {
            name: contract[name]
            for name in ("results_root", "manifest", "samples", "excluded_samples", "min_len", "max_len")
        }
    )
    assert contract["accepted_spectra"] == 1
    assert len(contract["attribution_implementation"]["sha256"]) == 64
    assert contract["attribution_implementation"]["modules"] == [
        "kaleidoscope.cohort_attribution",
        "kaleidoscope.cohort_validation",
    ]
    assert contract["artifacts"] == [
        "cohort_origin_records.parquet",
        "ig_peptide_prevalence.csv",
        "sample_origin_status.csv",
    ]
    for filename in ("ig_peptide_prevalence.csv", "sample_origin_status.csv"):
        artifact = out / filename
        assert contract["csv_artifacts"][filename] == {
            "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "size": artifact.stat().st_size,
        }
    before_rerun = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in out.iterdir()}
    with pytest.raises(FileExistsError, match="immutable output path already exists"):
        run_cohort_attribution(
            results_root=results_root,
            manifest=manifest,
            out_dir=out,
            exclude_samples=(),
            min_len=8,
            max_len=40,
        )
    after_rerun = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in out.iterdir()}
    assert after_rerun == before_rerun


def test_cohort_manifest_mutation_blocks_publication(tmp_path: Path, monkeypatch) -> None:
    results_root, manifest, _samples, _sample_root = _write_single_target_cohort(tmp_path)
    out = tmp_path / "cohort"
    load_records = cohort_module.load_accepted_origin_records

    def mutate_manifest_after_loading(*args, **kwargs):
        loaded = load_records(*args, **kwargs)
        manifest.write_text(manifest.read_text().replace("A\t", "B\t", 1))
        return loaded

    monkeypatch.setattr(cohort_module, "load_accepted_origin_records", mutate_manifest_after_loading)
    with pytest.raises(ValueError, match="run input changed while it was being processed"):
        run_cohort_attribution(
            results_root=results_root,
            manifest=manifest,
            out_dir=out,
            exclude_samples=(),
            min_len=8,
            max_len=40,
        )

    assert not out.exists()


def test_expected_cohort_inputs_stat_large_sources_without_rehashing(tmp_path: Path, monkeypatch) -> None:
    predictions = tmp_path / "sample.csv"
    spectrum_hdf = tmp_path / "sample.hdf"
    predictions.write_text("predictions")
    spectrum_hdf.write_bytes(b"spectra")
    manifest = pd.DataFrame(
        {
            "sample": ["A"],
            "predictions": [str(predictions)],
            "spectrum_hdf": [str(spectrum_hdf)],
            "somatic_vcf": ["-"],
            "germline_candidate_vcf": ["-"],
            "ig_airr": ["-"],
            "donor": ["A"],
            "variant_sample": ["-"],
        }
    ).set_index("sample")
    open_path = Path.open

    def reject_content_reads(path, *args, **kwargs):
        if path in {predictions, spectrum_hdf}:
            raise AssertionError(f"unexpected content read: {path}")
        return open_path(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", reject_content_reads)
    inputs = expected_input_contract(manifest, "A")

    assert set(inputs["predictions"]) == {"path", "size", "mtime_ns"}
    assert set(inputs["spectrum_hdf"]) == {"path", "size", "mtime_ns"}
