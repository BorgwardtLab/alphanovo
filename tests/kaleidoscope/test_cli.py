import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

import kaleidoscope.cli as cli_module
from alphanovo.utils.data import prediction_completion_path
from kaleidoscope.cli import (
    app,
    load_psms,
    run_pipeline,
    search_inputs,
    validate_output_path,
)
from kaleidoscope.competition import AIRR_NULL_SCORE_DTYPES
from kaleidoscope.translate import CODON_TABLE

DATA = Path(__file__).parent / "test_data"


def _reference_for(tmp_path: Path, amino_acids: str) -> Path:
    codons = {amino_acid: triplet for triplet, amino_acid in CODON_TABLE.items()}
    path = tmp_path / "ref.fa"
    coding_sequence = "".join(codons[amino_acid] for amino_acid in amino_acids) + "TAA"
    path.write_text(">1\n" + coding_sequence.ljust(60, "N") + "\n")
    return path


def _write_completion(predictions: Path, *, complete: bool = True) -> None:
    raw = pd.read_csv(predictions)
    source = predictions.with_suffix(".source")
    source.write_bytes(b"source spectra")
    source_stat = source.stat()
    spec_idx_count = int(raw["spec_idx"].nunique())
    payload = {
        "version": 2,
        "sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
        "size": predictions.stat().st_size,
        "row_count": len(raw),
        "rank_zero_count": (int(pd.to_numeric(raw["beam_rank"]).eq(0).sum()) if "beam_rank" in raw else len(raw)),
        "spec_idx_count": spec_idx_count,
        "expected_spec_idx_count": spec_idx_count,
        "inference_batches_complete": complete,
        "source_files": [
            {
                "path": str(source.resolve()),
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "size": source_stat.st_size,
                "mtime_ns": source_stat.st_mtime_ns,
            }
        ],
        "score_population_complete": complete,
    }
    prediction_completion_path(predictions).write_text(json.dumps(payload) + "\n")


def test_load_psms_selects_rank_zero_and_preserves_raw_scores(tmp_path):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "spec_idx,beam_rank,peptide_prediction_detokenized_unmodified,score,score_population_complete\n"
        "2,1,ACDEFGHIK,9.0,true\n"
        "2,0,ACDEFGHIK,1.4,true\n"
        "3,0,LMNPQRSTV,-0.2,true\n"
    )
    _write_completion(predictions)

    psms = load_psms(str(predictions), min_len=9, max_len=40)

    assert psms["spec_idx"].tolist() == [2, 3]
    assert psms["Score"].tolist() == [1.4, -0.2]
    assert psms.attrs["raw_prediction_rows"] == 3
    assert psms.attrs["rank0_psms"] == 2
    assert psms.attrs["score_population_complete"] is True
    assert psms.attrs["prediction_integrity"]["completion_verified"] is True


def test_load_psms_fails_closed_without_matching_completion_sidecar(tmp_path):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "spec_idx,beam_rank,peptide_prediction_detokenized_unmodified,score,"
        "score_population_complete\n"
        "0,0,ACDEFGHIK,0.9,true\n"
    )

    assert not load_psms(str(predictions), min_len=9, max_len=40).attrs["score_population_complete"]
    _write_completion(predictions)
    predictions.write_text(predictions.read_text() + "\n")
    mismatched = load_psms(str(predictions), min_len=9, max_len=40)
    assert not mismatched.attrs["score_population_complete"]
    assert mismatched.attrs["prediction_integrity"]["completion_verified"] is False


def test_load_psms_binds_rows_and_digest_to_one_file_snapshot(tmp_path, monkeypatch):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(
        "spec_idx,beam_rank,peptide_prediction_detokenized_unmodified,score,score_population_complete\n"
        "0,0,ACDEFGHIK,0.1,true\n"
    )
    _write_completion(predictions)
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
        _write_completion(predictions)
        return raw

    monkeypatch.setattr(cli_module, "_read_prediction_rows", replace_after_read)
    psms = load_psms(str(predictions), min_len=9, max_len=40)

    assert psms["Score"].tolist() == [0.1]
    assert psms.attrs["prediction_identity"]["path"] == str(predictions.resolve())
    assert psms.attrs["prediction_integrity"]["sha256"] == original_digest
    assert psms.attrs["score_population_complete"] is False


def test_content_snapshot_binds_same_size_atomic_replacement_to_open_inode(tmp_path):
    source = tmp_path / "reference.fa"
    source.write_text(">1\nAAAA\n")
    source_stat = source.stat()

    with cli_module._content_file_snapshot(source) as (parser_path, identity):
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
    assert {"--sample", "--predictions", "--mutect2-vcf", "--bag-min-seed", "--q-cutoff"} <= options
    assert {"--manta-vcf", "--min-seed", "--min-score"}.isdisjoint(options)


def test_run_pipeline_rejects_unprepared_small_variant_inputs(tmp_path):
    vcf = tmp_path / "raw.vcf"
    vcf.write_text("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")

    with pytest.raises(ValueError, match="requires a validated variant preparation marker"):
        run_pipeline(
            predictions=str(DATA / "toy_predictions.csv"),
            ref_fasta=str(_reference_for(tmp_path, "MACKDEFGHIK")),
            gtf=str(DATA / "toy_features.gtf"),
            mutect2_vcf=str(vcf),
            out_dir=str(tmp_path / "out"),
            sample="sample-a",
            min_len=9,
            q_cutoff=1.0,
            n_workers=1,
        )


@pytest.mark.parametrize(("min_len", "max_len"), [(0, 8), (9, 8), (True, 8), (8, False)])
def test_run_pipeline_rejects_invalid_genomic_length_bounds(min_len, max_len):
    with pytest.raises(ValueError, match="1 <= min_len <= max_len"):
        run_pipeline(
            "",
            "",
            "",
            None,
            "",
            sample="sample",
            min_len=min_len,
            max_len=max_len,
        )


def test_run_pipeline_writes_spectrum_and_mapping_outputs(tmp_path):
    ref_fasta = _reference_for(tmp_path, "MACKDEFGHIK")
    vcf = None

    out = run_pipeline(
        predictions=str(DATA / "toy_predictions.csv"),
        ref_fasta=str(ref_fasta),
        gtf=str(DATA / "toy_features.gtf"),
        mutect2_vcf=vcf,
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
    assert summary["bag_min_seed"] == 6

    manifest = json.loads((out / "run_manifest.json").read_text())
    assert set(manifest) == {
        "version",
        "sample",
        "inputs",
        "search",
        "search_summary",
        "statistical_control",
        "outputs",
    }
    assert manifest["version"] == 2
    assert set(manifest["outputs"]) == {
        "airr_null_scores.parquet",
        "psm_results.parquet",
        "psm_mappings.parquet",
        "provenance.parquet",
        "mapping_summary.csv",
        "peptide_candidates.csv",
        "category_split.csv",
        "category_summary.csv",
    }
    for filename, identity in manifest["outputs"].items():
        artifact = out / filename
        assert identity == {
            "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "size": artifact.stat().st_size,
        }
    control = manifest["statistical_control"]
    assert control["version"] == 9
    assert control["reported_score"] == "raw AlphaNovo score"
    assert control["calibration_score"] == "raw AlphaNovo score"
    assert control["target_decoy_collision"] == "no-call"
    assert control["calibration_pools"] == ["genomic", "airr"]
    assert control["pooling"] == "separate"
    assert control["post_calibration_score_gate"] is False
    assert control["airr_null_policy"] == {
        "seed": 12345,
        "replicates": 1000,
        "minimum_targets_per_length": 1,
        "minimum_null_matches_per_length": 0,
    }
    assert pd.read_csv(out / "category_split.csv").empty


def test_recalibrate_command_republishes_without_rewriting_search_artifacts(tmp_path):
    out = run_pipeline(
        predictions=str(DATA / "toy_predictions.csv"),
        ref_fasta=str(_reference_for(tmp_path, "MACKDEFGHIK")),
        gtf=str(DATA / "toy_features.gtf"),
        mutect2_vcf=None,
        out_dir=str(tmp_path / "out"),
        sample="sample-a",
        min_len=9,
        q_cutoff=1.0,
        n_workers=1,
    )
    source = out.resolve()
    preserved_names = ("psm_mappings.parquet", "provenance.parquet", "airr_null_scores.parquet")
    preserved_inodes = {filename: (source / filename).stat().st_ino for filename in preserved_names}
    manifest_path = source / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    preserved_identities = {filename: manifest["outputs"][filename] for filename in preserved_names}
    manifest["statistical_control"] = cli_module._legacy_statistical_control_contract(
        1.0,
        score_population_complete=True,
    )
    manifest_path.write_text(json.dumps(manifest))

    result = CliRunner().invoke(app, ["recalibrate", "--out-dir", str(out)])

    assert result.exit_code == 0, result.output
    assert out.resolve() != source
    assert not source.exists()
    recalibrated_manifest = json.loads((out / "run_manifest.json").read_text())
    assert recalibrated_manifest["statistical_control"]["version"] == 9
    assert all((out / filename).stat().st_ino != preserved_inodes[filename] for filename in preserved_names)
    assert {
        filename: recalibrated_manifest["outputs"][filename] for filename in preserved_names
    } == preserved_identities
    assert (
        pd.read_csv(out / "mapping_summary.csv")
        .set_index("metric")
        .loc[
            "accepted_psms_after_fdr",
            "count",
        ]
        == 0
    )
    current_source = out.resolve()
    result = CliRunner().invoke(app, ["recalibrate", "--out-dir", str(out)])
    assert result.exit_code == 0, result.output
    assert out.resolve() != current_source
    assert not current_source.exists()
    assert json.loads((out / "run_manifest.json").read_text())["statistical_control"]["version"] == 9


@pytest.mark.parametrize("invalid_contract", ["q_cutoff", "missing_field", "search_semantics"])
def test_recalibrate_rejects_incompatible_source_contracts(tmp_path, invalid_contract):
    out = run_pipeline(
        predictions=str(DATA / "toy_predictions.csv"),
        ref_fasta=str(_reference_for(tmp_path, "MACKDEFGHIK")),
        gtf=str(DATA / "toy_features.gtf"),
        mutect2_vcf=None,
        out_dir=str(tmp_path / "out"),
        sample="sample-a",
        min_len=9,
        q_cutoff=1.0,
        n_workers=1,
    )
    source = out.resolve()
    manifest_path = source / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if invalid_contract == "q_cutoff":
        manifest["statistical_control"]["q_cutoff"] = 0.5
    elif invalid_contract == "missing_field":
        manifest["statistical_control"].pop("acceptance_rule")
    else:
        manifest["search"]["mass_equivalent_substitution_budget"] = 2
    manifest_path.write_text(json.dumps(manifest))

    result = CliRunner().invoke(app, ["recalibrate", "--out-dir", str(out)])

    assert result.exit_code != 0
    assert out.resolve() == source


def test_recalibrate_accepts_irrelevant_non_airr_minimum_above_maximum(tmp_path):
    out = run_pipeline(
        predictions=str(DATA / "toy_predictions.csv"),
        ref_fasta=str(_reference_for(tmp_path, "MACKDEFGHIK")),
        gtf=str(DATA / "toy_features.gtf"),
        mutect2_vcf=None,
        out_dir=str(tmp_path / "out"),
        sample="sample-a",
        min_len=9,
        max_len=40,
        ig_min_len=50,
        q_cutoff=1.0,
        n_workers=1,
    )

    result = CliRunner().invoke(app, ["recalibrate", "--out-dir", str(out)])

    assert result.exit_code == 0, result.output
    assert json.loads((out / "run_manifest.json").read_text())["search"]["ig_min_len"] == 50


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
        _write_completion(predictions)
        outputs[name] = run_pipeline(
            predictions=str(predictions),
            ref_fasta=str(ref_fasta),
            gtf=str(gtf),
            mutect2_vcf=None,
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
    _write_completion(predictions)

    out = run_pipeline(
        predictions=str(predictions),
        ref_fasta=str(ref_fasta),
        gtf=str(DATA / "toy_features.gtf"),
        mutect2_vcf=None,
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
    _write_completion(tmp_path / "predictions.csv")

    out = run_pipeline(
        str(tmp_path / "predictions.csv"),
        str(tmp_path / "ref.fa"),
        str(tmp_path / "features.gtf"),
        None,
        str(tmp_path / "out"),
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
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["search"]["ig_min_len"] == 9
    assert manifest["search_summary"]["airr_input_selection"]["version"] == 2
    null_summary = manifest["search_summary"]["airr_null"]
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
    assert airr_targets["Q"].eq(0.001).all()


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

    assert summary["version"] == 2
    assert summary["replicates_searched"] == 6
    assert summary["tested_lengths"] == [9]
    assert summary["null_matches_by_length"] == {"9": 12}
    assert len(scores) == 12
    assert scores["null_replicate"].max() == 5
    assert {column: str(dtype) for column, dtype in scores.dtypes.items()} == AIRR_NULL_SCORE_DTYPES


def test_airr_null_generation_records_zero_matches_after_fixed_replicates(monkeypatch):
    competitions = pd.DataFrame(
        {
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


def test_sparse_null_summary_promotes_zero_match_lengths_from_legacy_search():
    psm_results = pd.DataFrame(
        {
            "spec_idx": range(101),
            "competition_state": ["target"] * 101,
            "calibration_pool": ["airr"] * 101,
            "has_decoy": [False] * 101,
            "Sequence": [*(["PEPTIDEAA"] * 100), "P" * 16],
            "Score": [0.5] * 101,
        }
    )
    null_scores = pd.DataFrame(
        {
            "sample": ["sample-a"],
            "null_replicate": [0],
            "spec_idx": [0],
            "Sequence": ["PEPTIDEAA"],
            "Score": [0.5],
        }
    ).astype(AIRR_NULL_SCORE_DTYPES)
    legacy_summary = {
        "version": 1,
        "seed": 12345,
        "replicates": 1000,
        "minimum_matches_per_length": 100,
        "source_records": 10,
        "distinct_source_sequences": 10,
        "permutable_source_sequences": 10,
        "eligible_spectra": 101,
        "replicates_searched": 1000,
        "target_counts_by_length": {"9": 100, "16": 1},
        "tested_lengths": [9],
        "null_matches_by_length": {"9": 1},
        "supported_lengths": [],
        "unsupported_lengths": [9],
    }

    psm_mappings = pd.DataFrame({"spec_idx": range(101), "mapping_id": range(101)})
    provenance = pd.DataFrame({"mapping_id": range(101), "category": ["IG"] * 101})

    summary = cli_module._sparse_airr_null_summary(
        "sample-a",
        psm_results,
        psm_mappings,
        provenance,
        null_scores,
        legacy_summary,
        airr_assayed=True,
        ig_min_len=9,
        expected_source_records=10,
    )

    assert summary is not None
    assert summary["version"] == 2
    assert summary["tested_lengths"] == [9, 16]
    assert summary["null_matches_by_length"] == {"9": 1, "16": 0}
    assert "minimum_matches_per_length" not in summary
    omitted_tested_length = {
        **legacy_summary,
        "tested_lengths": [],
        "null_matches_by_length": {},
        "unsupported_lengths": [],
    }
    with pytest.raises(ValueError, match="legacy AIRR null tested-length summary"):
        cli_module._sparse_airr_null_summary(
            "sample-a",
            psm_results,
            psm_mappings,
            provenance,
            null_scores.iloc[:0],
            omitted_tested_length,
            airr_assayed=True,
            ig_min_len=9,
            expected_source_records=10,
        )

    misclassified_support = {
        **legacy_summary,
        "supported_lengths": [9],
        "unsupported_lengths": [],
    }
    with pytest.raises(ValueError, match="legacy AIRR null tested-length summary"):
        cli_module._sparse_airr_null_summary(
            "sample-a",
            psm_results,
            psm_mappings,
            provenance,
            null_scores,
            misclassified_support,
            airr_assayed=True,
            ig_min_len=9,
            expected_source_records=10,
        )

    with pytest.raises(ValueError, match="source counts are inconsistent"):
        cli_module._sparse_airr_null_summary(
            "sample-a",
            psm_results,
            psm_mappings,
            provenance,
            null_scores,
            legacy_summary,
            airr_assayed=True,
            ig_min_len=9,
            expected_source_records=11,
        )

    unbound_null_scores = null_scores.copy()
    unbound_null_scores.loc[0, "spec_idx"] = 999
    with pytest.raises(ValueError, match="ineligible spectrum identifiers"):
        cli_module._sparse_airr_null_summary(
            "sample-a",
            psm_results,
            psm_mappings,
            provenance,
            unbound_null_scores,
            legacy_summary,
            airr_assayed=True,
            ig_min_len=9,
            expected_source_records=10,
        )

    ineligible_psms = psm_results.copy()
    ineligible_psms.loc[0, "has_decoy"] = True
    with pytest.raises(ValueError, match="eligible spectrum count"):
        cli_module._sparse_airr_null_summary(
            "sample-a",
            ineligible_psms,
            psm_mappings,
            provenance,
            null_scores,
            legacy_summary,
            airr_assayed=True,
            ig_min_len=9,
            expected_source_records=10,
        )


def test_run_pipeline_publishes_complete_generations_and_restores_after_failure(tmp_path, monkeypatch):
    ref_fasta = _reference_for(tmp_path, "MACKDEFGHIK")
    out = tmp_path / "out"
    arguments = {
        "predictions": str(DATA / "toy_predictions.csv"),
        "ref_fasta": str(ref_fasta),
        "gtf": str(DATA / "toy_features.gtf"),
        "mutect2_vcf": None,
        "out_dir": str(out),
        "sample": "sample-a",
        "min_len": 9,
        "q_cutoff": 1.0,
        "n_workers": 1,
    }

    run_pipeline(**arguments)
    (out / "obsolete-from-prior-generation.txt").write_text("stale")
    run_pipeline(**arguments)
    assert not (out / "obsolete-from-prior-generation.txt").exists()
    published = {path.name: path.read_bytes() for path in out.iterdir()}

    def fail_to_parquet(*_args, **_kwargs):
        raise RuntimeError("simulated final writer failure")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_to_parquet)
    with pytest.raises(RuntimeError, match="simulated final writer failure"):
        run_pipeline(**arguments)

    assert {path.name: path.read_bytes() for path in out.iterdir()} == published
    assert not list(tmp_path.glob(".out.tmp-*"))
    assert not list(tmp_path.glob(".out.backup-*"))


def test_publish_generation_pointer_failure_keeps_old_generation(tmp_path, monkeypatch):
    out = tmp_path / "out"
    old_staged = tmp_path / ".out.old"
    old_staged.mkdir()
    (old_staged / "run_manifest.json").write_text("old")
    (old_staged / "payload.txt").write_text("old")
    cli_module.publish_generation(
        old_staged,
        out,
        generation_marker="run_manifest.json",
    )
    old_generation = out.resolve()

    staged = tmp_path / ".out.tmp"
    staged.mkdir()
    (staged / "run_manifest.json").write_text("new")
    (staged / "payload.txt").write_text("new")

    def fail_pointer_replace(_first, _second):
        raise OSError("simulated pointer failure")

    monkeypatch.setattr(cli_module.os, "replace", fail_pointer_replace)
    with pytest.raises(OSError, match="simulated pointer failure"):
        cli_module.publish_generation(
            staged,
            out,
            generation_marker="run_manifest.json",
        )

    assert out.resolve() == old_generation
    assert (out / "payload.txt").read_text() == "old"
    assert len(list(tmp_path.glob(".out.generation-*"))) == 1


def test_publish_generation_cleanup_failure_keeps_new_generation_live(tmp_path, monkeypatch):
    out = tmp_path / "out"
    old_staged = tmp_path / ".out.old"
    old_staged.mkdir()
    (old_staged / "run_manifest.json").write_text("old")
    (old_staged / "payload.txt").write_text("old")
    cli_module.publish_generation(
        old_staged,
        out,
        generation_marker="run_manifest.json",
    )
    old_generation = out.resolve()

    staged = tmp_path / ".out.tmp"
    staged.mkdir()
    (staged / "run_manifest.json").write_text("new")
    (staged / "payload.txt").write_text("new")

    def fail_cleanup(_path):
        raise OSError("simulated cleanup failure")

    monkeypatch.setattr(cli_module.shutil, "rmtree", fail_cleanup)
    cli_module.publish_generation(
        staged,
        out,
        generation_marker="run_manifest.json",
    )

    assert (out / "payload.txt").read_text() == "new"
    assert old_generation.is_dir()
    assert (old_generation / "payload.txt").read_text() == "old"


def test_generation_reader_lease_keeps_one_complete_snapshot_during_publish(tmp_path):
    out = tmp_path / "out"

    def staged_generation(name: str, value: str) -> Path:
        staged = tmp_path / name
        staged.mkdir()
        (staged / "run_manifest.json").write_text(value)
        (staged / "payload.txt").write_text(value)
        return staged

    cli_module.publish_generation(
        staged_generation(".out.old", "old"),
        out,
        generation_marker="run_manifest.json",
    )
    old_generation = out.resolve()

    with cli_module.generation_reader(out, generation_marker="run_manifest.json") as snapshot:
        cli_module.publish_generation(
            staged_generation(".out.new", "new"),
            out,
            generation_marker="run_manifest.json",
        )
        assert snapshot == old_generation
        assert (snapshot / "payload.txt").read_text() == "old"
        assert (out / "payload.txt").read_text() == "new"
        assert old_generation.is_dir()

    cli_module.publish_generation(
        staged_generation(".out.latest", "latest"),
        out,
        generation_marker="run_manifest.json",
    )

    assert (out / "payload.txt").read_text() == "latest"
    assert not old_generation.exists()


def test_generation_cleanup_treats_output_glob_characters_literally(tmp_path):
    victim = tmp_path / f".victim.generation-{'a' * 32}"
    victim.mkdir()
    (victim / "run_manifest.json").write_text("victim")
    (victim / "payload.txt").write_text("keep")
    staged = tmp_path / ".literal-star.staged"
    staged.mkdir()
    (staged / "run_manifest.json").write_text("published")

    cli_module.publish_generation(
        staged,
        tmp_path / "*",
        generation_marker="run_manifest.json",
    )

    assert victim.is_dir()
    assert (victim / "payload.txt").read_text() == "keep"


def test_recalibration_reader_reaps_source_after_competing_publish(tmp_path):
    out = tmp_path / "out"
    old_staged = tmp_path / ".out.old"
    old_staged.mkdir()
    (old_staged / "run_manifest.json").write_text("old")
    cli_module.publish_generation(old_staged, out, generation_marker="run_manifest.json")
    old_generation = out.resolve()
    new_staged = tmp_path / ".out.new"
    new_staged.mkdir()
    (new_staged / "run_manifest.json").write_text("new")

    def publish_then_fail():
        with cli_module._recalibration_reader(out):
            cli_module.publish_generation(new_staged, out, generation_marker="run_manifest.json")
            raise RuntimeError("migration failed")

    with pytest.raises(RuntimeError, match="migration failed"):
        publish_then_fail()

    assert not old_generation.exists()
    assert (out / "run_manifest.json").read_text() == "new"


def test_verified_copy_rejects_source_changes_during_copy(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    source.write_text("original")
    destination = tmp_path / "destination.parquet"
    expected = cli_module._artifact_identity(source)
    real_copy = cli_module.shutil.copy2

    def changing_copy(source_path, destination_path, *, follow_symlinks):
        source.write_text("changed")
        return real_copy(source_path, destination_path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(cli_module.shutil, "copy2", changing_copy)
    with pytest.raises(ValueError, match="changed while it was copied"):
        cli_module._copy_verified_file(source, destination, expected)

    assert not destination.exists()


def test_generation_publication_fsyncs_parent_after_rename_and_pointer_swap(tmp_path, monkeypatch):
    staged = tmp_path / ".out.staged"
    staged.mkdir()
    (staged / "run_manifest.json").write_text("manifest")
    fsynced = []
    real_fsync_directory = cli_module._fsync_directory

    def recording_fsync(path):
        fsynced.append(path)
        real_fsync_directory(path)

    monkeypatch.setattr(cli_module, "_fsync_directory", recording_fsync)
    cli_module.publish_generation(staged, tmp_path / "out", generation_marker="run_manifest.json")

    assert fsynced.count(tmp_path) >= 2


def test_publication_reaps_abandoned_stage_but_retains_live_writer(tmp_path):
    abandoned = tmp_path / f".out.tmp-{'a' * 32}"
    abandoned.mkdir()
    (abandoned / cli_module._STAGING_LOCK).write_bytes(b"")
    (abandoned / "partial.parquet").write_bytes(b"partial")
    handoff = tmp_path / f".out.tmp-{'b' * 32}"
    handoff.mkdir()
    (handoff / cli_module._GENERATION_LOCK).write_bytes(b"")
    unleased = tmp_path / f".out.tmp-{'c' * 32}"
    unleased.mkdir()
    live = tmp_path / f".out.tmp-{'d' * 32}"
    live.mkdir()
    live_lock_path = live / cli_module._STAGING_LOCK
    live_lock_path.write_bytes(b"")
    staged = tmp_path / ".out.staged"
    staged.mkdir()
    (staged / "run_manifest.json").write_text("manifest")

    with live_lock_path.open("rb") as live_lock:
        cli_module.fcntl.flock(live_lock, cli_module.fcntl.LOCK_EX)
        cli_module.publish_generation(staged, tmp_path / "out", generation_marker="run_manifest.json")

        assert not abandoned.exists()
        assert not handoff.exists()
        assert not unleased.exists()
        assert live.is_dir()


def test_generation_stage_holds_lease_until_publication_finishes(tmp_path):
    out = tmp_path / "out"
    with cli_module.generation_stage(out) as staged:
        owner_lock = staged / cli_module._STAGING_LOCK
        with owner_lock.open("rb") as competing, pytest.raises(BlockingIOError):
            cli_module.fcntl.flock(
                competing,
                cli_module.fcntl.LOCK_EX | cli_module.fcntl.LOCK_NB,
            )

    assert not staged.exists()


def test_concurrent_generation_publishers_are_serialized(tmp_path, monkeypatch):
    out = tmp_path / "out"
    barrier = threading.Barrier(2)
    counter_lock = threading.Lock()
    active_replacements = 0
    max_active_replacements = 0
    real_replace = cli_module.os.replace

    def slow_replace(source, destination):
        nonlocal active_replacements, max_active_replacements
        with counter_lock:
            active_replacements += 1
            max_active_replacements = max(max_active_replacements, active_replacements)
        try:
            time.sleep(0.05)
            real_replace(source, destination)
        finally:
            with counter_lock:
                active_replacements -= 1

    def publish(value):
        staged = tmp_path / f".out.{value}"
        staged.mkdir()
        (staged / "run_manifest.json").write_text(value)
        (staged / "payload.txt").write_text(value)
        barrier.wait()
        cli_module.publish_generation(staged, out, generation_marker="run_manifest.json")

    monkeypatch.setattr(cli_module.os, "replace", slow_replace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(publish, value) for value in ("first", "second")]
        for future in futures:
            future.result()

    assert max_active_replacements == 1
    assert out.is_symlink()
    assert out.resolve().is_dir()
    assert (out / "payload.txt").read_text() in {"first", "second"}
    assert len(list(tmp_path.glob(".out.generation-*"))) == 1


def test_run_pipeline_rejects_file_and_symlink_outputs_before_loading_inputs(tmp_path):
    output_file = tmp_path / "result-file"
    output_file.write_text("keep")
    output_dir = tmp_path / "result-dir"
    output_dir.mkdir()
    output_link = tmp_path / "result-link"
    output_link.symlink_to(output_dir, target_is_directory=True)

    with pytest.raises(ValueError, match="directory or absent"):
        run_pipeline(
            "missing-predictions.csv",
            "missing-reference.fasta",
            "missing.gtf",
            "missing.vcf",
            str(output_file),
            sample="sample-a",
        )
    with pytest.raises(ValueError, match="not a managed Kaleidoscope generation"):
        run_pipeline(
            "missing-predictions.csv",
            "missing-reference.fasta",
            "missing.gtf",
            "missing.vcf",
            str(output_link),
            sample="sample-a",
        )

    assert output_file.read_text() == "keep"
    assert output_link.is_symlink()


def test_validate_output_path_rejects_working_directory_and_unmarked_contents(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="working directory"):
        validate_output_path(Path("."), generation_marker="run_manifest.json")

    unmarked = tmp_path / "unmarked"
    unmarked.mkdir()
    (unmarked / "keep.txt").write_text("keep")
    with pytest.raises(ValueError, match="generation marker"):
        validate_output_path(unmarked, generation_marker="run_manifest.json")
    assert (unmarked / "keep.txt").read_text() == "keep"
