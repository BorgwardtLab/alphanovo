from pathlib import Path

import pandas as pd
import pytest

EXPERIMENT_ROOT = Path(__file__).parents[2] / "experiments" / "kaleidoscope"


@pytest.mark.parametrize("cohort", ["plasma", "mpnst"])
def test_run_manifests_use_every_certified_prediction_output(cohort):
    certification = pd.read_csv(
        EXPERIMENT_ROOT / f"{cohort}_prediction_certification_manifest.tsv",
        sep="\t",
        dtype=str,
    )
    run_name = "plasma_wgs_airr_manifest.tsv" if cohort == "plasma" else "mpnst_manifest.tsv"
    run_manifest = pd.read_csv(EXPERIMENT_ROOT / run_name, sep="\t", dtype=str).set_index("sample")

    expected_outputs = {}
    for row in certification.itertuples(index=False):
        source = Path(row.source_csv)
        spectrum_hdf = Path(row.spectrum_hdf)
        sample = Path(row.out_dir).name
        assert sample in source.stem.split("_")
        assert spectrum_hdf.name == source.name.removesuffix("_predictions.csv") + ".hdf"
        expected_outputs[sample] = str(Path(row.out_dir) / source.name)

    assert run_manifest["predictions"].to_dict() == expected_outputs


@pytest.mark.parametrize("cohort", ["plasma", "mpnst"])
def test_run_manifests_use_every_prepared_variant_generation(cohort):
    preparation = pd.read_csv(
        EXPERIMENT_ROOT / f"{cohort}_variant_preparation_manifest.tsv",
        sep="\t",
        dtype=str,
        keep_default_na=False,
    ).set_index("variant_sample")
    run_name = "plasma_wgs_airr_manifest.tsv" if cohort == "plasma" else "mpnst_manifest.tsv"
    run_manifest = pd.read_csv(
        EXPERIMENT_ROOT / run_name,
        sep="\t",
        dtype=str,
        keep_default_na=False,
    )
    prepared_runs = run_manifest.loc[run_manifest["variant_sample"].ne("-")]

    assert set(prepared_runs["variant_sample"]) == set(preparation.index)
    for row in prepared_runs.itertuples(index=False):
        expected = preparation.loc[row.variant_sample]
        assert row.mutect2_vcf == expected["output_vcf"]
        assert row.variant_preparation == expected["summary_json"]


def test_plasma_manifest_keeps_sample_variant_and_airr_identities_aligned():
    manifest = pd.read_csv(
        EXPERIMENT_ROOT / "plasma_wgs_airr_manifest.tsv",
        sep="\t",
        dtype=str,
        keep_default_na=False,
    )
    preparation = pd.read_csv(
        EXPERIMENT_ROOT / "plasma_variant_preparation_manifest.tsv",
        sep="\t",
        dtype=str,
    ).set_index("variant_sample")
    for variant_sample, source in preparation["somatic_vcf"].items():
        assert Path(source).name == f"{variant_sample}.Tumor.Mutect2.vcf"
        assert "plasma_lab_wgs" not in source

    for row in manifest.itertuples(index=False):
        sample_number = int(row.sample.removeprefix("Ind"))
        variant_sample = f"s{sample_number:02d}"
        assert row.donor == row.sample
        assert Path(row.ig_airr).parent.name == f"sample_S{sample_number:02d}"
        if row.sample == "Ind4":
            assert (row.mutect2_vcf, row.variant_preparation, row.variant_sample) == ("-", "-", "-")
        else:
            assert row.variant_sample == variant_sample


def test_mpnst_manifest_keeps_prediction_and_variant_sources_aligned():
    manifest = pd.read_csv(
        EXPERIMENT_ROOT / "mpnst_manifest.tsv",
        sep="\t",
        dtype=str,
        keep_default_na=False,
    ).set_index("sample")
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
