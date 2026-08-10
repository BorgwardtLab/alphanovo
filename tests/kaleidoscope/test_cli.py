import hashlib
import math
import os
import re
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

import kaleidoscope.cli as cli_module
from kaleidoscope.cli import (
    app,
    run_pipeline,
    search_inputs,
    validate_output_path,
)
from kaleidoscope.cli import (
    load_psms as _load_psms,
)
from kaleidoscope.competition import AIRR_NULL_SCORE_DTYPES
from kaleidoscope.fdr import NULL_TAIL_ALPHA
from kaleidoscope.result_io import (
    RUN_CONTRACT_KEY,
    read_parquet_contract,
)
from kaleidoscope.translate import CODON_TABLE

DATA = Path(__file__).parent / "test_data"


def _reference_for(tmp_path: Path, amino_acids: str) -> Path:
    codons = {amino_acid: triplet for triplet, amino_acid in CODON_TABLE.items()}
    path = tmp_path / "ref.fa"
    coding_sequence = "".join(codons[amino_acid] for amino_acid in amino_acids) + "TAA"
    path.write_text(">1\n" + coding_sequence.ljust(60, "N") + "\n")
    return path


def _spectrum_hdf_for(
    predictions: Path,
    *,
    spec_idx: list[int] | None = None,
    root: Path | None = None,
) -> Path:
    stem = predictions.stem.removesuffix("_predictions_enriched").removesuffix("_predictions")
    path = (root or predictions.parent) / f"{stem}.hdf"
    if spec_idx is None:
        raw = pd.read_csv(predictions)
        if "spec_idx" not in raw:
            spec_idx = []
        else:
            rank_zero = raw.loc[raw["beam_rank"].eq(0)] if "beam_rank" in raw else raw
            spec_idx = sorted(rank_zero["spec_idx"].unique())
    with h5py.File(path, "w") as handle:
        precursor = handle.create_group("library/precursor_df")
        precursor.create_dataset("spec_idx", data=np.asarray(spec_idx, dtype=np.int64))
    return path


def load_psms(
    path: str,
    min_len: int,
    max_len: int,
    spectrum_hdf: str | None = None,
) -> pd.DataFrame:
    predictions = Path(path)
    paired_hdf = Path(spectrum_hdf) if spectrum_hdf is not None else _spectrum_hdf_for(predictions)
    return _load_psms(path, min_len, max_len, str(paired_hdf))


def test_load_psms_selects_rank_zero_and_preserves_raw_scores(tmp_path):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "spec_idx,beam_rank,peptide_prediction_detokenized_unmodified,score,score_population_complete\n"
        "2,1,ACDEFGHIK,9.0,true\n"
        "2,0,ACDEFGHIK,1.4,true\n"
        "3,0,LMNPQRSTV,-0.2,true\n"
    )

    psms = load_psms(str(predictions), min_len=9, max_len=40)

    assert psms["spec_idx"].tolist() == [2, 3]
    assert psms["Score"].tolist() == [1.4, -0.2]
    assert psms.attrs["raw_prediction_rows"] == 3
    assert psms.attrs["rank0_psms"] == 2
    assert psms.attrs["score_population_complete"] is True
    assert psms.attrs["prediction_integrity"]["completion_verified"] is True


def test_load_psms_honours_a_declared_incomplete_score_population(tmp_path):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "spec_idx,beam_rank,peptide_prediction_detokenized_unmodified,score,score_population_complete\n"
        "2,0,ACDEFGHIK,1.4,true\n"
        "3,0,LMNPQRSTV,-0.2,false\n"
    )

    psms = load_psms(str(predictions), min_len=9, max_len=40)

    # The HDF certification still passes: the CSV covers every measured spectrum. One row declaring
    # its own population incomplete is a veto on top of that, and it costs the run every Q-value.
    assert psms.attrs["prediction_integrity"]["completion_verified"] is True
    assert psms.attrs["score_population_complete"] is False


def test_load_psms_rejects_a_non_boolean_completeness_marker(tmp_path):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "spec_idx,beam_rank,peptide_prediction_detokenized_unmodified,score,score_population_complete\n"
        "2,0,ACDEFGHIK,1.4,probably\n"
    )

    with pytest.raises(ValueError, match="score_population_complete must be boolean"):
        load_psms(str(predictions), min_len=9, max_len=40)


def test_load_psms_rejects_incomplete_source_hdf_population(tmp_path):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "spec_idx,beam_rank,peptide_prediction_detokenized_unmodified,score,"
        "score_population_complete\n"
        "0,0,ACDEFGHIK,0.9,true\n"
    )
    spectrum_hdf = _spectrum_hdf_for(predictions, spec_idx=[0, 1])

    with pytest.raises(ValueError, match="does not cover 1 source-HDF spectra"):
        _load_psms(
            str(predictions),
            min_len=9,
            max_len=40,
            spectrum_hdf=str(spectrum_hdf),
        )


def test_load_psms_rejects_mismatched_acquisition_stems(tmp_path):
    predictions = tmp_path / "sample_predictions.csv"
    predictions.write_text("spec_idx,beam_rank,peptide_prediction_detokenized_unmodified,score\n0,0,ACDEFGHIK,0.9\n")
    spectrum_hdf = _spectrum_hdf_for(predictions)
    mismatched_hdf = spectrum_hdf.with_name("other.hdf")
    spectrum_hdf.rename(mismatched_hdf)

    with pytest.raises(ValueError, match="acquisition stems do not match"):
        _load_psms(str(predictions), min_len=9, max_len=40, spectrum_hdf=str(mismatched_hdf))


def test_load_psms_rejects_duplicate_source_hdf_identifiers(tmp_path):
    predictions = tmp_path / "sample_predictions.csv"
    predictions.write_text("spec_idx,beam_rank,peptide_prediction_detokenized_unmodified,score\n0,0,ACDEFGHIK,0.9\n")
    spectrum_hdf = _spectrum_hdf_for(predictions, spec_idx=[0, 0])

    with pytest.raises(ValueError, match="duplicate spec_idx"):
        _load_psms(str(predictions), min_len=9, max_len=40, spectrum_hdf=str(spectrum_hdf))


def test_load_psms_rejects_searchable_prediction_only_identifiers(tmp_path):
    predictions = tmp_path / "sample_predictions.csv"
    predictions.write_text(
        "spec_idx,beam_rank,peptide_prediction_detokenized_unmodified,score\n0,0,ACDEFGHIK,0.9\n1,0,LMNPQRSTV,0.8\n"
    )
    spectrum_hdf = _spectrum_hdf_for(predictions, spec_idx=[0])

    with pytest.raises(ValueError, match="searchable prediction spec_idx values"):
        _load_psms(str(predictions), min_len=9, max_len=40, spectrum_hdf=str(spectrum_hdf))


def test_load_psms_binds_rows_and_digest_to_one_file_snapshot(tmp_path, monkeypatch):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "spec_idx,beam_rank,peptide_prediction_detokenized_unmodified,score,score_population_complete\n"
        "0,0,ACDEFGHIK,0.1,true\n"
    )
    original_digest = hashlib.sha256(predictions.read_bytes()).hexdigest()
    original_reader = cli_module._read_prediction_rows

    def replace_after_read(source):
        raw = original_reader(source)
        replacement = tmp_path / "replacement.csv"
        replacement.write_text(
            "spec_idx,beam_rank,peptide_prediction_detokenized_unmodified,score,score_population_complete\n"
            "0,0,ACDEFGHIK,0.9,true\n"
        )
        replacement.replace(predictions)
        return raw

    monkeypatch.setattr(cli_module, "_read_prediction_rows", replace_after_read)
    psms = load_psms(str(predictions), min_len=9, max_len=40)

    assert psms["Score"].tolist() == [0.1]
    assert psms.attrs["prediction_identity"]["path"] == str(predictions.resolve())
    assert psms.attrs["prediction_identity"]["sha256"] == original_digest
    assert psms.attrs["score_population_complete"] is True


def test_content_snapshot_binds_same_size_atomic_replacement_to_open_inode(tmp_path):
    source = tmp_path / "reference.fa"
    source.write_text(">1\nAAAA\n")
    source_stat = source.stat()

    with cli_module.content_file_snapshot(source) as (parser_path, identity):
        replacement = tmp_path / "replacement.fa"
        replacement.write_text(">1\nTTTT\n")
        os.utime(replacement, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))
        replacement.replace(source)

        assert parser_path is not None
        assert Path(parser_path).read_text() == ">1\nAAAA\n"
        assert identity is not None
        assert identity["sha256"] == hashlib.sha256(b">1\nAAAA\n").hexdigest()

    assert source.read_text() == ">1\nTTTT\n"


@pytest.mark.parametrize("score", ["nan", "inf", "-inf"])
def test_load_psms_rejects_nonfinite_scores(tmp_path, score):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(f"spec_idx,peptide_prediction_detokenized_unmodified,score\n0,ACDEFGHIK,{score}\n")

    with pytest.raises(ValueError, match="non-finite score"):
        load_psms(str(predictions), min_len=9, max_len=40)


def test_load_psms_excludes_unsupported_peptide_residues(tmp_path):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "spec_idx,peptide_prediction_detokenized_unmodified,score\n0,ACDEFGHIX,0.9\n1,ACDEFGHIK,0.8\n"
    )

    psms = load_psms(str(predictions), min_len=9, max_len=40)

    assert psms["spec_idx"].tolist() == [1]
    assert psms.attrs["unsupported_sequence_psms"] == 1


def test_load_psms_excludes_unsupported_rows_before_modified_sequence_parsing(tmp_path):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "spec_idx,peptide_prediction_detokenized_unmodified,"
        "peptide_prediction_detokenized,score\n"
        "0,EGGTE<unk>ATR,EGGTE<unk>ATR,0.9\n"
        "1,ACDEFGHIK,ACDEFGHIK,0.8\n"
    )

    psms = load_psms(str(predictions), min_len=9, max_len=40)

    assert psms["spec_idx"].tolist() == [1]
    assert psms.attrs["unsupported_sequence_psms"] == 1


def test_load_psms_aggregates_modified_residue_protections_per_query(tmp_path):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "spec_idx,peptide_prediction_detokenized_unmodified,"
        "peptide_prediction_detokenized,sequence_with_bags,score\n"
        "0,ACMSAAAAA,A[Carbamidomethyl@C]MSAAAAA,[ACMS]AAAAA,0.9\n"
        "1,ACMSAAAAA,AC[Oxidation@M]SAAAAA,[ACMS]AAAAA,0.8\n"
    )

    psms = load_psms(str(predictions), min_len=9, max_len=40)
    queries, _scores, _fragments, protected_residues = search_inputs(psms)

    assert psms["ProtectedResidues"].tolist() == [("C",), ("M",)]
    assert queries == {"[ACMS]AAAAA": ("ACMSAAAAA",)}
    assert protected_residues == {("[ACMS]AAAAA", "ACMSAAAAA"): frozenset({"C", "M"})}


def test_load_psms_validates_modified_sequence_after_il_normalization(tmp_path):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "spec_idx,peptide_prediction_detokenized_unmodified,"
        "peptide_prediction_detokenized,score\n"
        "0,ACDEIFGHK,ACDE[Oxidation@L]FGHK,0.9\n"
    )

    psms = load_psms(str(predictions), min_len=9, max_len=40)

    assert psms.loc[0, "Sequence"] == "ACDEIFGHK"
    assert psms.loc[0, "ProtectedResidues"] == ("I",)


@pytest.mark.parametrize(
    ("modified", "message"),
    [
        ("ACD[Oxidation]FGHIK", "missing '@'"),
        ("ACD[Oxidation@M]FGHIK", "does not match unmodified prediction"),
    ],
)
def test_load_psms_rejects_invalid_modified_peptides(tmp_path, modified, message):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "spec_idx,peptide_prediction_detokenized_unmodified,"
        "peptide_prediction_detokenized,score\n"
        f"0,ACDEFGHIK,{modified},0.9\n"
    )

    with pytest.raises(ValueError, match=message):
        load_psms(str(predictions), min_len=9, max_len=40)


def test_load_psms_requires_stable_spectrum_ids(tmp_path):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text("peptide_prediction_detokenized_unmodified,score\nACDEFGHIK,0.9\n")

    with pytest.raises(ValueError, match="spec_idx"):
        load_psms(str(predictions), min_len=9, max_len=40)


def test_load_psms_rejects_nonintegral_spectrum_ids(tmp_path):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "spec_idx,peptide_prediction_detokenized_unmodified,score\n1.2,ACDEFGHIK,0.9\n1.8,LMNPQRSTV,0.8\n"
    )

    with pytest.raises(ValueError, match="integer-valued int64"):
        load_psms(str(predictions), min_len=9, max_len=40)


def test_load_psms_rejects_multiple_rank_zero_rows(tmp_path):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "spec_idx,beam_rank,peptide_prediction_detokenized_unmodified,score\n0,0,ACDEFGHIK,0.9\n0,0,LMNPQRSTV,0.8\n"
    )

    with pytest.raises(ValueError, match="multiple beam_rank=0"):
        load_psms(str(predictions), min_len=9, max_len=40)


def test_run_subcommand_exposes_only_q_based_acceptance():
    result = CliRunner().invoke(app, ["run", "--help"], env={"COLUMNS": "200"})

    assert result.exit_code == 0
    help_text = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    options = set(help_text.split())
    assert {
        "--sample",
        "--predictions",
        "--spectrum-hdf",
        "--somatic-vcf",
        "--germline-candidate-vcf",
        "--q-cutoff",
        "--window-size",
    } <= options
    assert {"--manta-vcf", "--mutect2-vcf", "--variant-preparation", "--min-score"}.isdisjoint(options)


def test_cli_exposes_the_run_and_cohort_commands():
    assert [command.name for command in app.registered_commands] == ["run", "cohort-fdr"]


def test_slurm_launcher_maps_eight_column_manifest_to_run_arguments(tmp_path):
    capture = tmp_path / "arguments.txt"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_uv = fake_bin / "uv"
    fake_uv.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$CAPTURE"\n')
    fake_uv.chmod(0o755)
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        "sample\tpredictions\tspectrum_hdf\tsomatic_vcf\tgermline_candidate_vcf\t"
        "ig_airr\tdonor\tvariant_sample\n"
        "sample-a\tpredictions.csv\tspectra.hdf\tsomatic.vcf\tgermline.vcf\t"
        "airr.tsv\tdonor-a\tvariant-a\n"
    )
    launcher = Path(__file__).parents[2] / "experiments" / "kaleidoscope" / "run.sbatch"
    environment = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "CAPTURE": str(capture),
        "SLURM_ARRAY_TASK_ID": "1",
        "MANIFEST": str(manifest),
        "REF_FASTA": "reference.fa",
        "GTF": "features.gtf",
        "OUT_ROOT": "results",
        "Q_CUTOFF": "0.02",
        "BAG_MIN_SEED": "7",
    }

    completed = subprocess.run(  # noqa: S603
        ["/bin/bash", str(launcher)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert capture.read_text().splitlines() == [
        "run",
        "kaleidoscope",
        "run",
        "--sample",
        "sample-a",
        "--predictions",
        "predictions.csv",
        "--spectrum-hdf",
        "spectra.hdf",
        "--ref-fasta",
        "reference.fa",
        "--gtf",
        "features.gtf",
        "--somatic-vcf",
        "somatic.vcf",
        "--variant-sample",
        "variant-a",
        "--germline-candidate-vcf",
        "germline.vcf",
        "--ig-airr",
        "airr.tsv",
        "--out-dir",
        "results/sample-a",
        "--window-size",
        "375000",
        "--q-cutoff",
        "0.02",
        "--bag-min-seed",
        "7",
    ]


def test_run_pipeline_prepares_small_variants_internally(tmp_path):
    vcf = tmp_path / "sample-a.somatic.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n1\t4\tsomatic-1\tG\tA\t.\tPASS\t.\n"
    )

    spectrum_hdf = _spectrum_hdf_for(DATA / "toy_predictions.csv", root=tmp_path)
    out = run_pipeline(
        predictions=str(DATA / "toy_predictions.csv"),
        spectrum_hdf=str(spectrum_hdf),
        ref_fasta=str(_reference_for(tmp_path, "MACKDEFGHIK")),
        gtf=str(DATA / "toy_features.gtf"),
        out_dir=str(tmp_path / "out"),
        sample="sample-a",
        somatic_vcf=str(vcf),
        variant_sample="sample-a",
        min_len=9,
        q_cutoff=1.0,
        n_workers=1,
    )
    contract = read_parquet_contract(out / "psm_results.parquet", metadata_key=RUN_CONTRACT_KEY)
    assert contract["inputs"]["somatic_vcf"]["sha256"] == hashlib.sha256(vcf.read_bytes()).hexdigest()
    assert contract["inputs"]["variant_preparation"]["counts"]["somatic_input_records"] == 1
    assert not (out / "variants.vcf").exists()


@pytest.mark.parametrize(("min_len", "max_len"), [(0, 8), (9, 8), (True, 8), (8, False)])
def test_run_pipeline_rejects_invalid_genomic_length_bounds(min_len, max_len):
    with pytest.raises(ValueError, match="1 <= min_len <= max_len"):
        run_pipeline(
            predictions="",
            spectrum_hdf="",
            ref_fasta="",
            gtf="",
            out_dir="",
            sample="sample",
            min_len=min_len,
            max_len=max_len,
        )


def _assert_statistical_control(control: dict) -> None:
    """Check the published statistical-control contract."""
    assert control["reported_score"] == "raw AlphaNovo score"
    assert control["calibration_score"] == "raw AlphaNovo score"
    assert control["target_decoy_collision"] == "no-call"
    assert control["calibration_pools"] == ["genomic", "airr"]
    assert control["pooling"] == "separate"
    assert control["post_calibration_score_gate"] is False
    # The acceptance count is trustworthy, a per-peptide reading of the same Q is not, so the
    # contract has to say which one it is.
    assert control["airr_q_granularity"].startswith("per length group, not per peptide")
    assert control["airr_null_policy"] == {
        "seed": 12345,
        "replicates": 1000,
        "minimum_targets_per_length": 1,
        "minimum_null_matches_per_length": 0,
    }


def test_run_pipeline_writes_spectrum_and_mapping_outputs(tmp_path):
    ref_fasta = _reference_for(tmp_path, "MACKDEFGHIK")
    vcf = None

    spectrum_hdf = _spectrum_hdf_for(DATA / "toy_predictions.csv", root=tmp_path)
    out = run_pipeline(
        predictions=str(DATA / "toy_predictions.csv"),
        spectrum_hdf=str(spectrum_hdf),
        ref_fasta=str(ref_fasta),
        gtf=str(DATA / "toy_features.gtf"),
        somatic_vcf=vcf,
        out_dir=str(tmp_path / "out"),
        sample="sample-a",
        min_len=9,
        q_cutoff=1.0,
        n_workers=1,
    )

    psm_results = pd.read_parquet(out / "psm_results.parquet")
    provenance = pd.read_parquet(out / "provenance.parquet")
    links = pd.read_parquet(out / "psm_mappings.parquet")
    assert len(psm_results) == psm_results["spec_idx"].nunique() == 2
    assert set(psm_results["sample"]) == {"sample-a"}
    assert psm_results["Score"].tolist() == [0.3, -0.5]
    assert not psm_results["accepted"].any()
    assert psm_results["Q"].isna().all()
    assert set(psm_results["calibration_reason"]) == {"fewer_than_100_anchor_targets"}
    assert len(provenance) == 2
    assert {"mapping_id", "physical_locus_id", "max_source_score", "category"} <= set(provenance.columns)
    assert {"Q", "Q_realization", "accepted"}.isdisjoint(provenance.columns)
    assert len(set(links["spec_idx"])) == 2
    assert len(set(links["mapping_id"])) == 2

    candidates = pd.read_csv(out / "peptide_candidates.csv").set_index("peptide")
    peptide = candidates.loc["MACKDEFGHIK"]
    assert peptide["n_spectra"] == 2
    assert peptide["max_score"] == pytest.approx(0.3)
    assert bool(peptide["mapped"])
    assert not bool(peptide["accepted"])

    summary = pd.read_csv(out / "mapping_summary.csv").set_index("metric")["count"]
    assert summary["input_prediction_rows"] == 3
    assert summary["rank0_psms"] == 3
    assert summary["length_valid_psms"] == 2
    assert summary["accepted_psms_after_fdr"] == 0
    assert summary["target_mappings_before_fdr"] == 2
    assert summary["physical_loci_before_fdr"] == 1
    assert summary["psm_mapping_links_before_fdr"] == 4
    assert summary["target_mappings_after_fdr"] == 0
    assert summary["bag_min_seed"] == 3

    contract = read_parquet_contract(out / "psm_results.parquet", metadata_key=RUN_CONTRACT_KEY)
    assert set(contract) == {
        "artifacts",
        "csv_artifacts",
        "inputs",
        "execution",
        "request_digest",
        "sample",
        "search",
        "search_implementation",
        "search_summary",
        "statistical_control",
    }
    assert set(contract["artifacts"]) == {
        "airr_null_scores.parquet",
        "psm_results.parquet",
        "psm_mappings.parquet",
        "provenance.parquet",
        "mapping_summary.csv",
        "peptide_candidates.csv",
        "category_split.csv",
        "category_summary.csv",
    }
    for filename, identity in contract["csv_artifacts"].items():
        artifact = out / filename
        assert identity == {
            "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "size": artifact.stat().st_size,
        }
    for filename in ("airr_null_scores.parquet", "psm_results.parquet", "psm_mappings.parquet", "provenance.parquet"):
        assert read_parquet_contract(out / filename, metadata_key=RUN_CONTRACT_KEY) == contract
    _assert_statistical_control(contract["statistical_control"])
    assert pd.read_csv(out / "category_split.csv").empty


def test_empty_generations_keep_stable_parquet_schemas(tmp_path):
    ref_fasta = _reference_for(tmp_path, "MACK")
    gtf = tmp_path / "features.gtf"
    attributes = 'gene_id "gene"; transcript_id "tx"; gene_biotype "protein_coding";'
    gtf.write_text(
        f"1\ttest\tgene\t1\t12\t.\t+\t.\t{attributes}\n"
        f"1\ttest\texon\t1\t12\t.\t+\t.\t{attributes}\n"
        f"1\ttest\tCDS\t1\t12\t.\t+\t0\t{attributes}\n"
    )
    outputs = {}
    for name, peptide in (
        ("mapped", "MACK"),
        ("unmapped", "YYYY"),
        ("length_empty", "A"),
    ):
        predictions = tmp_path / f"{name}.csv"
        predictions.write_text(
            "spec_idx,beam_rank,peptide_prediction_detokenized_unmodified,score,"
            "score_population_complete\n"
            f"0,0,{peptide},0.9,true\n"
        )
        spectrum_hdf = _spectrum_hdf_for(predictions)
        outputs[name] = run_pipeline(
            predictions=str(predictions),
            spectrum_hdf=str(spectrum_hdf),
            ref_fasta=str(ref_fasta),
            gtf=str(gtf),
            somatic_vcf=None,
            out_dir=str(tmp_path / f"out-{name}"),
            sample=name,
            min_len=4,
            q_cutoff=1.0,
            n_workers=1,
        )

    assert pd.read_parquet(outputs["unmapped"] / "provenance.parquet").empty
    assert pd.read_parquet(outputs["unmapped"] / "psm_mappings.parquet").empty
    assert pd.read_parquet(outputs["length_empty"] / "psm_results.parquet").empty
    for filename in (
        "airr_null_scores.parquet",
        "psm_results.parquet",
        "psm_mappings.parquet",
        "provenance.parquet",
    ):
        expected = pq.read_schema(outputs["mapped"] / filename)
        for name in ("unmapped", "length_empty"):
            observed = pq.read_schema(outputs[name] / filename)
            assert observed.equals(expected, check_metadata=False)


def test_run_pipeline_preserves_every_bag_source_mapping(tmp_path):
    ref_fasta = _reference_for(tmp_path, "MACKPEPTIDEKR")
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "spec_idx,beam_rank,peptide_prediction_detokenized_unmodified,sequence_with_bags,score,score_population_complete\n"
        "0,0,MACKPEPTIDEKR,MACKPE[IPT]DEKR,0.99,true\n"
        "1,0,MACKPETPIDEKR,MACKPE[IPT]DEKR,-0.95,true\n"
    )
    spectrum_hdf = _spectrum_hdf_for(predictions)

    out = run_pipeline(
        predictions=str(predictions),
        spectrum_hdf=str(spectrum_hdf),
        ref_fasta=str(ref_fasta),
        gtf=str(DATA / "toy_features.gtf"),
        somatic_vcf=None,
        out_dir=str(tmp_path / "out"),
        sample="sample-b",
        min_len=9,
        q_cutoff=1.0,
        n_workers=1,
    )

    provenance = pd.read_parquet(out / "provenance.parquet")
    rows = provenance.loc[provenance["pattern"].eq("MACKPE[IPT]DEKR")]
    assert set(rows["peptide"]) == {"MACKPEPTIDEKR", "MACKPETPIDEKR"}
    assert rows.set_index("peptide")["max_source_score"].to_dict() == {
        "MACKPEPTIDEKR": 0.99,
        "MACKPETPIDEKR": -0.95,
    }
    assert set(rows["resolved_seq"]) == {"MACKPEPTIDEKR"}
    psm_results = pd.read_parquet(out / "psm_results.parquet")
    assert len(psm_results) == 2
    assert set(psm_results["competition_state"]) == {"target"}
    assert not psm_results["accepted"].any()


def test_optional_airr_is_a_separate_competition_pool(tmp_path):
    genomic_loci = {
        "airr_dark": ("AGHFDSYPYS", False),
        "cds": ("DIQMTQSPS", True),
        "dark": ("LSTSVGDRV", False),
    }
    codons = {amino_acid: triplet for triplet, amino_acid in CODON_TABLE.items()}
    (tmp_path / "ref.fa").write_text(
        "".join(
            f">{chrom}\n{''.join(codons[aa] for aa in peptide)}TAA\n"
            for chrom, (peptide, _is_cds) in genomic_loci.items()
        )
    )
    gtf_lines = []
    for chrom, (peptide, is_cds) in genomic_loci.items():
        end = len(peptide) * 3
        attributes = f'gene_id "{chrom}"; transcript_id "{chrom}.1"; gene_biotype "protein_coding";'
        gtf_lines.append(f"{chrom}\ttest\tgene\t1\t{end}\t.\t+\t.\t{attributes}")
        if is_cds:
            gtf_lines.extend(
                [
                    f"{chrom}\ttest\texon\t1\t{end}\t.\t+\t.\t{attributes}",
                    f"{chrom}\ttest\tCDS\t1\t{end}\t.\t+\t0\t{attributes}",
                ]
            )
    (tmp_path / "features.gtf").write_text("\n".join(gtf_lines) + "\n")
    airr = tmp_path / "sample_airr.tsv"
    airr.write_text(
        (DATA / "sample_airr.tsv").read_text().rstrip("\n")
        + "\nshort-realization\tT\tNACDDCAN\tIGH\tIGHV1*01\tIGHJ1*01\tACDDC\n"
    )
    (tmp_path / "predictions.csv").write_text(
        "spec_idx,beam_rank,peptide_prediction_detokenized_unmodified,score,sequence_with_bags,score_population_complete\n"
        "0,0,AGHFDSYPYS,0.99,[AG]HFDSYPYS,true\n"
        "1,0,DIQMTQSPS,0.98,DIQMTQSPS,true\n"
        "2,0,LSTSVGDRV,0.97,LSTSVGDRV,true\n"
        "3,0,KAPKLLISK,0.96,KAPKLLISK,true\n"
        "4,0,MPEPTIDER,0.95,MPEPTIDER,true\n"
        "5,0,SYPYSDFHQ,0.94,SYPYSDFHQ,true\n"
        "6,0,DIQMTQSP,0.93,DIQMTQSP,true\n"
        "7,0,GGACDDCAN,0.92,[GG]ACDDCAN,true\n"
    )
    spectrum_hdf = _spectrum_hdf_for(tmp_path / "predictions.csv")

    out = run_pipeline(
        str(tmp_path / "predictions.csv"),
        str(tmp_path / "ref.fa"),
        str(tmp_path / "features.gtf"),
        str(tmp_path / "out"),
        spectrum_hdf=str(spectrum_hdf),
        sample="sample-a",
        ig_airr=str(airr),
        ig_min_len=9,
        min_len=8,
        q_cutoff=1.0,
        n_workers=1,
    )

    provenance = pd.read_parquet(out / "provenance.parquet")
    airr_peptides = set(provenance.loc[provenance["locus_type"].eq("airr"), "peptide"])
    assert {"AGHFDSYPYS", "DIQMTQSPS", "KAPKIIISK"} <= airr_peptides
    assert "DIQMTQSP" not in airr_peptides
    assert "GGACDDCAN" not in airr_peptides
    psm_results = pd.read_parquet(out / "psm_results.parquet").set_index("Sequence")
    assert psm_results.loc["KAPKIIISK", "calibration_pool"] == "airr"
    assert psm_results.loc["KAPKIIISK", "competition_state"] == "target"
    assert psm_results.loc["SYPYSDFHQ", "competition_state"] == "unmapped"
    assert psm_results.loc["DIQMTQSPS", "competition_state"] == "target"
    assert psm_results.loc["DIQMTQSPS", "calibration_pool"] == "genomic"
    assert psm_results.loc["DIQMTQSPS", "primary_origin"] == "CDS"
    assert psm_results.loc["AGHFDSYPYS", "competition_state"] == "target"
    assert psm_results.loc["AGHFDSYPYS", "calibration_pool"] == "airr"
    assert psm_results.loc["AGHFDSYPYS", "primary_origin"] == "IG"
    assert psm_results.loc["GGACDDCAN", "competition_state"] == "unmapped"
    contract = read_parquet_contract(out / "psm_results.parquet", metadata_key=RUN_CONTRACT_KEY)
    assert contract["search"]["ig_min_len"] == 9
    assert "version" not in contract["search_summary"]["airr_input_selection"]
    null_summary = contract["search_summary"]["airr_null"]
    airr_targets = psm_results.loc[
        psm_results["competition_state"].eq("target") & psm_results["calibration_pool"].eq("airr")
    ]
    target_lengths = sorted(airr_targets.index.str.len().unique())
    assert null_summary["replicates_searched"] == 1000
    assert null_summary["tested_lengths"] == target_lengths
    assert null_summary["null_matches_by_length"] == {str(length): 0 for length in target_lengths}
    assert pd.read_parquet(out / "airr_null_scores.parquet").empty
    assert airr_targets["calibration_valid"].all()
    assert airr_targets["accepted"].all()
    # The null repertoire never matched, so every AIRR target is priced at the rule of three on
    # 1,000 searches and the published reason says the q-value rests on absence of evidence.
    assert airr_targets["Q"].to_list() == pytest.approx([-math.log(NULL_TAIL_ALPHA) / 1000] * len(airr_targets))
    assert set(airr_targets["calibration_reason"]) == {"ok_null_unobserved"}


def _empty_compatible_realizations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "spec_idx": pd.Series(dtype="int64"),
            "is_decoy": pd.Series(dtype="bool"),
            "category": pd.Series(dtype="string"),
        }
    )


def test_airr_null_generation_always_searches_fixed_replicate_count(monkeypatch):
    competitions = pd.DataFrame(
        {
            "spec_idx": range(100),
            "competition_state": ["target"] * 100,
            "calibration_pool": ["airr"] * 100,
            "Sequence": ["PEPTIDEAA"] * 100,
        }
    )
    monkeypatch.setattr(cli_module, "AIRR_NULL_REPLICATES", 6)

    def fake_null_realizations(*_args, replicate, **_kwargs):
        return pd.DataFrame({"replicate": [replicate]})

    def fake_compatible(_psms, realizations):
        replicate = int(realizations.loc[0, "replicate"])
        return pd.DataFrame(
            {
                "spec_idx": [2 * replicate, 2 * replicate + 1],
                "Sequence": ["PEPTIDEAA", "PEPTIDEAA"],
                "Score": [0.1, 0.2],
            }
        )

    monkeypatch.setattr(cli_module, "airr_null_realizations", fake_null_realizations)
    monkeypatch.setattr(cli_module, "compatible_realizations", fake_compatible)

    scores, summary = cli_module._build_airr_null_scores(
        [],
        object(),
        pd.DataFrame({"spec_idx": range(100), "Sequence": ["PEPTIDEAA"] * 100}),
        competitions,
        _empty_compatible_realizations(),
        "sample-a",
        min_len=9,
    )

    assert "version" not in summary
    assert summary["replicates_searched"] == 6
    assert summary["tested_lengths"] == [9]
    assert summary["null_matches_by_length"] == {"9": 12}
    assert len(scores) == 12
    assert scores["null_replicate"].max() == 5
    assert {column: str(dtype) for column, dtype in scores.dtypes.items()} == AIRR_NULL_SCORE_DTYPES


def test_airr_null_generation_records_zero_matches_after_fixed_replicates(monkeypatch):
    competitions = pd.DataFrame(
        {
            "spec_idx": range(100),
            "competition_state": ["target"] * 100,
            "calibration_pool": ["airr"] * 100,
            "Sequence": ["PEPTIDEAA"] * 100,
        }
    )
    monkeypatch.setattr(cli_module, "AIRR_NULL_REPLICATES", 6)
    monkeypatch.setattr(
        cli_module,
        "airr_null_realizations",
        lambda *_args, **_kwargs: pd.DataFrame({"replicate": [0]}),
    )
    monkeypatch.setattr(
        cli_module,
        "compatible_realizations",
        lambda *_args, **_kwargs: pd.DataFrame(columns=["spec_idx", "Sequence", "Score"]),
    )

    scores, summary = cli_module._build_airr_null_scores(
        [],
        object(),
        pd.DataFrame({"spec_idx": range(100), "Sequence": ["PEPTIDEAA"] * 100}),
        competitions,
        _empty_compatible_realizations(),
        "sample-a",
        min_len=9,
    )

    assert scores.empty
    assert {column: str(dtype) for column, dtype in scores.dtypes.items()} == AIRR_NULL_SCORE_DTYPES
    assert summary["replicates_searched"] == 6
    assert summary["tested_lengths"] == [9]
    assert summary["null_matches_by_length"] == {"9": 0}


def test_a_failed_write_leaves_a_partial_result_that_the_next_run_replaces(tmp_path, monkeypatch):
    """Results are written straight into the output directory, so a crash mid-write is visible.

    The scratch-and-rename dance that used to hide this was removed deliberately: it existed only
    to keep a half-written result out of `out`, and the window it protected is the few seconds
    spent writing at the end of a run measured in minutes. What must still hold is that the next
    run replaces the wreckage completely, leaving no file from the failed attempt behind.
    """
    ref_fasta = _reference_for(tmp_path, "MACKDEFGHIK")
    out = tmp_path / "out"
    arguments = {
        "spectrum_hdf": str(_spectrum_hdf_for(DATA / "toy_predictions.csv", root=tmp_path)),
        "predictions": str(DATA / "toy_predictions.csv"),
        "ref_fasta": str(ref_fasta),
        "gtf": str(DATA / "toy_features.gtf"),
        "out_dir": str(out),
        "sample": "sample-a",
        "min_len": 9,
        "q_cutoff": 1.0,
        "n_workers": 1,
    }

    def fail_to_parquet(*_args, **_kwargs):
        raise RuntimeError("simulated final writer failure")

    with monkeypatch.context() as patch:
        patch.setattr(cli_module, "write_parquet", fail_to_parquet)
        with pytest.raises(RuntimeError, match="simulated final writer failure"):
            run_pipeline(**arguments)
    # The CSVs land before the first parquet, so the failed attempt leaves an incomplete directory.
    assert out.is_dir()
    assert not (out / "psm_results.parquet").exists()

    arguments["n_workers"] = 2
    published = run_pipeline(**arguments)
    assert published == out
    assert out.is_dir() and not out.is_symlink()
    contract = read_parquet_contract(out / "psm_results.parquet", metadata_key=RUN_CONTRACT_KEY)
    assert {path.name for path in out.iterdir()} == set(contract["artifacts"])
    assert contract["execution"]["workers"] == 2
    assert run_pipeline(**arguments) == out


def test_input_mutation_during_a_run_is_rejected_before_the_output_is_touched(tmp_path, monkeypatch):
    """An input edited while the run is working must abort before the previous result is removed.

    Results are written straight into the output directory, so the input-integrity check has to
    run before the write rather than between staging and publication. That covers the whole search
    of minutes, and leaves the seconds spent writing unguarded.
    """
    predictions = DATA / "toy_predictions.csv"
    ref_fasta = _reference_for(tmp_path, "MACKDEFGHIK")
    spectrum_hdf = _spectrum_hdf_for(predictions, root=tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "previous.txt").write_text("previous result")
    annotate = cli_module.annotate_psm_locations

    def mutate_reference_mid_run(*args, **kwargs):
        annotated = annotate(*args, **kwargs)
        ref_fasta.write_text(">1\n" + "N" * 60 + "\n")
        return annotated

    monkeypatch.setattr(cli_module, "annotate_psm_locations", mutate_reference_mid_run)
    with pytest.raises(ValueError, match="run input changed while it was being processed"):
        run_pipeline(
            predictions=str(predictions),
            spectrum_hdf=str(spectrum_hdf),
            ref_fasta=str(ref_fasta),
            gtf=str(DATA / "toy_features.gtf"),
            out_dir=str(out),
            sample="sample-a",
            min_len=9,
            q_cutoff=1.0,
            n_workers=1,
        )

    assert (out / "previous.txt").read_text() == "previous result"


def test_run_pipeline_rejects_file_and_symlink_outputs_before_loading_inputs(tmp_path):
    output_file = tmp_path / "result-file"
    output_file.write_text("keep")
    output_dir = tmp_path / "result-dir"
    output_dir.mkdir()
    output_link = tmp_path / "result-link"
    output_link.symlink_to(output_dir, target_is_directory=True)

    common = {
        "predictions": "missing-predictions.csv",
        "spectrum_hdf": "missing-spectra.hdf",
        "ref_fasta": "missing-reference.fasta",
        "gtf": "missing.gtf",
        "sample": "sample-a",
    }
    with pytest.raises(ValueError, match="directory or absent"):
        run_pipeline(out_dir=str(output_file), **common)
    with pytest.raises(ValueError, match="must not be a symlink"):
        run_pipeline(out_dir=str(output_link), **common)

    assert output_file.read_text() == "keep"
    assert output_link.is_symlink()


def test_validate_output_path_rejects_only_paths_that_are_not_a_prior_result(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="working directory"):
        validate_output_path(Path("."))

    # Publishing removes whatever is at `out`, so the guard's job is to keep that removal pointed
    # at an old result. An existing result directory is fine and gets replaced; a symlink or a
    # file is not, because removing it would take something the caller never meant to hand over.
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "keep.txt").write_text("keep")
    validate_output_path(existing)

    link = tmp_path / "link"
    link.symlink_to(existing)
    with pytest.raises(ValueError, match="must not be a symlink"):
        validate_output_path(link)


def test_repeated_local_runs_publish_identical_tables_and_request_digest(tmp_path):
    ref_fasta = _reference_for(tmp_path, "MACKDEFGHIK")
    arguments = {
        "spectrum_hdf": str(_spectrum_hdf_for(DATA / "toy_predictions.csv", root=tmp_path)),
        "predictions": str(DATA / "toy_predictions.csv"),
        "ref_fasta": str(ref_fasta),
        "gtf": str(DATA / "toy_features.gtf"),
        "sample": "sample-a",
        "min_len": 9,
        "q_cutoff": 1.0,
        "n_workers": 1,
    }
    first_out = tmp_path / "first"
    second_out = tmp_path / "second"

    assert run_pipeline(out_dir=str(first_out), **arguments) == first_out
    assert (
        run_pipeline(out_dir=str(second_out), n_workers=4, **{k: v for k, v in arguments.items() if k != "n_workers"})
        == second_out
    )

    for filename in cli_module.RUN_PARQUET_FILES:
        pd.testing.assert_frame_equal(
            pd.read_parquet(second_out / filename),
            pd.read_parquet(first_out / filename),
        )
    for filename in cli_module.RUN_CSV_FILES:
        pd.testing.assert_frame_equal(
            pd.read_csv(second_out / filename),
            pd.read_csv(first_out / filename),
            check_dtype=False,
        )
    first_contract = read_parquet_contract(first_out / "psm_results.parquet", metadata_key=RUN_CONTRACT_KEY)
    second_contract = read_parquet_contract(second_out / "psm_results.parquet", metadata_key=RUN_CONTRACT_KEY)
    assert second_contract["request_digest"] == first_contract["request_digest"]
