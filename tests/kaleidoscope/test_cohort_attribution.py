import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.kaleidoscope.cohort_attribution import (
    _load_manifest,
    _load_mapping_summary,
    _load_run_search_contract,
    _load_source_contract,
    classify_origin_status,
    load_accepted_origin_records,
    summarize_origin_status,
)
from kaleidoscope.cli import file_identity


def test_classifies_genomic_evidence_and_ig_cohort_prevalence() -> None:
    donor_a = pd.DataFrame(
        [
            ("PUBLIC", "CDS", False, False),
            ("MIXED", "CDS", True, False),
            ("PRIVATE", "CDS", True, True),
            ("NONCDS", "intronic", False, False),
            ("IG_PRIVATE", "IG", False, False),
            ("IG_PRIVATE", "IG", False, False),
            ("IG_SHARED", "IG", False, False),
        ],
        columns=["peptide", "origin", "personal_inclusive", "personal_strict"],
    )
    donor_b = pd.DataFrame(
        [("IG_SHARED", "IG", False, False)],
        columns=donor_a.columns,
    )

    classified, ig_prevalence = classify_origin_status({"A": donor_a, "B": donor_b})

    statuses = classified["A"].groupby("peptide")["status"].first().to_dict()
    assert statuses == {
        "PUBLIC": "Genomic public",
        "MIXED": "Genomic mixed",
        "PRIVATE": "Genomic private",
        "NONCDS": "Genomic public",
        "IG_PRIVATE": "IG private",
        "IG_SHARED": "IG shared",
    }
    assert ig_prevalence.set_index("peptide").to_dict("index") == {
        "IG_PRIVATE": {"n_donors": 1, "status": "IG private"},
        "IG_SHARED": {"n_donors": 2, "status": "IG shared"},
    }

    counts = summarize_origin_status(classified).set_index(["sample", "origin", "status"])["n_spectra"]
    assert counts.loc[("A", "IG", "IG private")] == 2
    assert counts.loc[("A", "IG", "IG shared")] == 1
    assert counts.loc[("B", "IG", "IG shared")] == 1
    assert counts.sum() == 8


def test_retains_ig_prevalence_schema_when_cohort_has_no_ig_matches(tmp_path: Path) -> None:
    records = pd.DataFrame(
        [("PUBLIC", "CDS", False, False)],
        columns=["peptide", "origin", "personal_inclusive", "personal_strict"],
    )

    _, ig_prevalence = classify_origin_status({"A": records})

    assert ig_prevalence.empty
    assert ig_prevalence.columns.tolist() == ["peptide", "n_donors", "status"]
    output = tmp_path / "ig_peptide_prevalence.csv"
    ig_prevalence.to_csv(output, index=False)
    assert pd.read_csv(output).columns.tolist() == ["peptide", "n_donors", "status"]


def test_rejects_removed_manta_manifest_column(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "sample\tpredictions\tmutect2_vcf\tmanta_vcf\nA\tpredictions.csv\tvariants.vcf\tmanta.vcf\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="removed structural-variant columns"):
        _load_manifest(manifest, tmp_path / "results", ("A",))


def test_preserves_literal_sample_ids_and_paths(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.tsv"
    manifest_path.write_text(
        "sample\tpredictions\tmutect2_vcf\n001\t001_predictions.csv\t-\nNA\tNA_predictions.csv\t-\n",
        encoding="utf-8",
    )

    manifest, sample_roots = _load_manifest(manifest_path, tmp_path / "results", ("001", "NA"))

    assert manifest.index.tolist() == ["001", "NA"]
    assert set(sample_roots) == {"001", "NA"}


def _write_run_contract(
    sample_root: Path,
    sample: str,
    inputs: dict[str, object],
    *,
    q_cutoff: float = 0.01,
    min_score: float = 0.9,
) -> None:
    sample_root.mkdir(parents=True)
    pd.DataFrame(
        [
            ("accepted_psms_after_fdr", 0, q_cutoff, min_score),
            ("length_valid_psms", 0, q_cutoff, min_score),
            ("bag_min_seed", 3, q_cutoff, min_score),
        ],
        columns=["metric", "count", "q_cutoff", "min_score"],
    ).to_csv(sample_root / "mapping_summary.csv", index=False)
    (sample_root / "run_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "sample": sample,
                "inputs": inputs,
                "search": {
                    "resolved_sequence_search": "always",
                    "isobaric_substitutions": "single substitution per realized sequence",
                    "bag_order_search": "threshold controlled",
                    "bag_min_seed": 3,
                    "min_len": 8,
                    "max_len": 40,
                },
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("run_thresholds", "message"),
    [
        ({"A": (0.01, 0.95)}, "min_score"),
        ({"A": (0.01, 0.9), "B": (0.02, 0.9)}, "q_cutoff"),
    ],
)
def test_rejects_attribution_thresholds_that_differ_from_completed_runs(
    tmp_path: Path,
    run_thresholds: dict[str, tuple[float, float]],
    message: str,
) -> None:
    results_root = tmp_path / "results"
    manifest = tmp_path / "manifest.tsv"
    ref_fasta = tmp_path / "ref.fa"
    gtf = tmp_path / "features.gtf"
    mutect2_vcf = tmp_path / "variants.vcf"
    ref_fasta.write_text(">chr1\nATG\n", encoding="utf-8")
    gtf.write_text("", encoding="utf-8")
    mutect2_vcf.write_text("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n", encoding="utf-8")
    prediction_paths = {sample: tmp_path / f"{sample}.csv" for sample in run_thresholds}
    for prediction_path in prediction_paths.values():
        prediction_path.write_text("", encoding="utf-8")
    manifest.write_text(
        "sample\tpredictions\tmutect2_vcf\n"
        + "".join(f"{sample}\t{prediction_paths[sample]}\t{mutect2_vcf}\n" for sample in run_thresholds),
        encoding="utf-8",
    )
    for sample, (q_cutoff, min_score) in run_thresholds.items():
        _write_run_contract(
            results_root / sample,
            sample,
            {
                "predictions": file_identity(prediction_paths[sample]),
                "ref_fasta": file_identity(ref_fasta),
                "gtf": file_identity(gtf),
                "mutect2_vcf": file_identity(mutect2_vcf),
                "ig_airr": None,
            },
            q_cutoff=q_cutoff,
            min_score=min_score,
        )

    with pytest.raises(ValueError, match=message):
        load_accepted_origin_records(
            results_root,
            manifest,
            tuple(run_thresholds),
            min_score=0.9,
        )


def test_rejects_manifest_input_identity_not_used_by_completed_run(tmp_path: Path) -> None:
    completed_predictions = tmp_path / "completed.csv"
    requested_predictions = tmp_path / "requested.csv"
    shared = tmp_path / "shared"
    completed_predictions.write_text("completed", encoding="utf-8")
    requested_predictions.write_text("requested", encoding="utf-8")
    shared.write_text("shared", encoding="utf-8")
    sample_root = tmp_path / "results" / "A"
    inputs = {
        "predictions": file_identity(completed_predictions),
        "ref_fasta": file_identity(shared),
        "gtf": file_identity(shared),
        "mutect2_vcf": file_identity(shared),
        "ig_airr": None,
    }
    _write_run_contract(sample_root, "A", inputs)
    summary = pd.read_csv(sample_root / "mapping_summary.csv").set_index("metric")
    expected_inputs = {
        "predictions": file_identity(requested_predictions),
        "mutect2_vcf": file_identity(shared),
        "ig_airr": None,
    }

    with pytest.raises(ValueError, match="manifest predictions"):
        _load_run_search_contract("A", sample_root, summary, expected_inputs)


def test_rejects_mixed_airr_coverage_before_privacy_classification(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    airr = tmp_path / "airr.tsv"
    prediction_a = tmp_path / "A.csv"
    prediction_b = tmp_path / "B.csv"
    for path in (shared, airr, prediction_a, prediction_b):
        path.write_text(path.name, encoding="utf-8")
    manifest = pd.DataFrame(
        [
            ("A", str(prediction_a), str(shared), str(airr)),
            ("B", str(prediction_b), str(shared), "-"),
        ],
        columns=["sample", "predictions", "mutect2_vcf", "ig_airr"],
    ).set_index("sample")
    sample_roots = {sample: tmp_path / "results" / sample for sample in ("A", "B")}
    for sample, prediction, sample_airr in (
        ("A", prediction_a, file_identity(airr)),
        ("B", prediction_b, None),
    ):
        _write_run_contract(
            sample_roots[sample],
            sample,
            {
                "predictions": file_identity(prediction),
                "ref_fasta": file_identity(shared),
                "gtf": file_identity(shared),
                "mutect2_vcf": file_identity(shared),
                "ig_airr": sample_airr,
            },
        )

    with pytest.raises(ValueError, match="same AIRR assay availability"):
        _load_source_contract(manifest, sample_roots, ("A", "B"), 0.9, (8, 40))


@pytest.mark.parametrize("schema_version", [True, 3])
def test_rejects_unsupported_run_manifest_schema_version(tmp_path: Path, schema_version: object) -> None:
    shared = tmp_path / "shared"
    shared.write_text("shared", encoding="utf-8")
    sample_root = tmp_path / "results" / "A"
    inputs = {
        "predictions": file_identity(shared),
        "ref_fasta": file_identity(shared),
        "gtf": file_identity(shared),
        "mutect2_vcf": file_identity(shared),
        "ig_airr": None,
    }
    _write_run_contract(sample_root, "A", inputs)
    run_manifest_path = sample_root / "run_manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text())
    run_manifest["schema_version"] = schema_version
    run_manifest_path.write_text(json.dumps(run_manifest), encoding="utf-8")
    summary = pd.read_csv(sample_root / "mapping_summary.csv").set_index("metric")

    with pytest.raises(ValueError, match="unsupported run manifest schema_version"):
        _load_run_search_contract("A", sample_root, summary, {})


def test_rejects_missing_required_input_identity(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    shared.write_text("shared", encoding="utf-8")
    sample_root = tmp_path / "results" / "A"
    inputs = {
        "predictions": file_identity(shared),
        "ref_fasta": None,
        "gtf": file_identity(shared),
        "mutect2_vcf": file_identity(shared),
        "ig_airr": None,
    }
    _write_run_contract(sample_root, "A", inputs)
    summary = pd.read_csv(sample_root / "mapping_summary.csv").set_index("metric")

    with pytest.raises(ValueError, match="invalid required input identities"):
        _load_run_search_contract("A", sample_root, summary, {})


def test_rejects_fractional_required_mapping_count(tmp_path: Path) -> None:
    sample_root = tmp_path / "results" / "A"
    sample_root.mkdir(parents=True)
    pd.DataFrame(
        [
            ("accepted_psms_after_fdr", 0, 0.01, 0.9),
            ("length_valid_psms", 0, 0.01, 0.9),
            ("bag_min_seed", 3.5, 0.01, 0.9),
        ],
        columns=["metric", "count", "q_cutoff", "min_score"],
    ).to_csv(sample_root / "mapping_summary.csv", index=False)

    with pytest.raises(ValueError, match="non-negative integer count"):
        _load_mapping_summary("A", sample_root, 0.9)
