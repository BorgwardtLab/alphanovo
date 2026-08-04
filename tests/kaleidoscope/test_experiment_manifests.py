from pathlib import Path

import pandas as pd
import pytest

EXPERIMENT_ROOT = Path(__file__).parents[2] / "experiments" / "kaleidoscope"
MANIFEST_COLUMNS = [
    "sample",
    "predictions",
    "spectrum_hdf",
    "somatic_vcf",
    "germline_candidate_vcf",
    "ig_airr",
    "donor",
    "variant_sample",
]


def _manifest(cohort: str) -> pd.DataFrame:
    name = "plasma_wgs_airr_manifest.tsv" if cohort == "plasma" else "mpnst_manifest.tsv"
    return pd.read_csv(
        EXPERIMENT_ROOT / name,
        sep="\t",
        dtype=str,
        keep_default_na=False,
    )


@pytest.mark.parametrize("cohort", ["plasma", "mpnst"])
def test_run_manifests_bind_direct_prediction_and_spectrum_inputs(cohort):
    manifest = _manifest(cohort)

    assert manifest.columns.tolist() == MANIFEST_COLUMNS
    assert manifest["sample"].is_unique
    for row in manifest.itertuples(index=False):
        source = Path(row.predictions)
        spectrum_hdf = Path(row.spectrum_hdf)
        acquisition = source.name.removesuffix("_predictions_enriched.csv").removesuffix("_predictions.csv")
        assert row.sample in acquisition.split("_")
        assert spectrum_hdf.name == f"{acquisition}.hdf"
        assert "kaleidoscope_certified_predictions" not in row.predictions


@pytest.mark.parametrize("cohort", ["plasma", "mpnst"])
def test_run_manifests_bind_direct_variant_inputs(cohort):
    manifest = _manifest(cohort)
    variant_runs = manifest.loc[manifest["variant_sample"].ne("-")]
    reference_only = manifest.loc[manifest["variant_sample"].eq("-")]

    assert variant_runs["somatic_vcf"].ne("-").all()
    assert variant_runs["germline_candidate_vcf"].eq("-").all()
    assert reference_only["somatic_vcf"].eq("-").all()
    assert reference_only["germline_candidate_vcf"].eq("-").all()
    for row in variant_runs.itertuples(index=False):
        assert Path(row.somatic_vcf).name == f"{row.variant_sample}.Tumor.Mutect2.vcf"
        assert "kaleidoscope_variant_preparations" not in row.somatic_vcf


def test_plasma_manifest_keeps_sample_variant_and_airr_identities_aligned():
    manifest = _manifest("plasma")

    for row in manifest.itertuples(index=False):
        sample_number = int(row.sample.removeprefix("Ind"))
        variant_sample = f"s{sample_number:02d}"
        assert row.donor == row.sample
        assert Path(row.ig_airr).parent.name == f"sample_S{sample_number:02d}"
        if row.sample == "Ind4":
            assert (row.somatic_vcf, row.germline_candidate_vcf, row.variant_sample) == ("-", "-", "-")
        else:
            assert row.variant_sample == variant_sample


def test_mpnst_manifest_keeps_prediction_and_variant_sources_aligned():
    manifest = _manifest("mpnst").set_index("sample")
    expected_variants = {
        "C7": "NF90-8",
        "C8": "NF90-8",
        "C9": "S462",
        "C10": "S462",
        "C11": "ST88-14",
        "C12": "ST88-14",
        "D1": "-",
        "D2": "-",
    }

    assert manifest["variant_sample"].to_dict() == expected_variants
    assert manifest["donor"].to_dict() == {sample: sample for sample in expected_variants}
    assert manifest["ig_airr"].eq("-").all()
