import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import kaleidoscope.cli as cli_module
from kaleidoscope.cli import (
    _annotate_realizations,
    _run_realization_fdr,
    app,
    load_psms,
    run_pipeline,
    validate_output_path,
)
from kaleidoscope.translate import CODON_TABLE

DATA = Path(__file__).parent / "test_data"


def test_load_psms_dedup_and_filter():
    psms = load_psms(str(DATA / "toy_predictions.csv"), min_len=9, max_len=40)
    peps = psms.groupby("Pattern")["Score"].max().to_dict()
    assert "SHORT" not in peps  # too short
    assert "MACKDEFGHLK" not in peps  # package normalize_il collapses L -> I
    # negative scores clamp to 0; dedup keeps the max (max(0.3, 0) == 0.3)
    assert peps["MACKDEFGHIK"] == pytest.approx(0.3)


def test_load_psms_clamps_finite_scores_to_unit_interval(tmp_path):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text("peptide_prediction_detokenized_unmodified,score\nACDEFGHIK,1.4\nLMNPQRSTV,-0.2\n")

    psms = load_psms(str(predictions), min_len=9, max_len=40)

    assert psms["Score"].tolist() == [1.0, 0.0]


@pytest.mark.parametrize("score", ["nan", "inf", "-inf"])
def test_load_psms_rejects_non_finite_scores(tmp_path, score):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text(f"peptide_prediction_detokenized_unmodified,score\nACDEFGHIK,{score}\n")

    with pytest.raises(ValueError, match="non-finite score"):
        load_psms(str(predictions), min_len=9, max_len=40)


def test_search_inputs_preserve_every_pattern_sequence_association():
    psms = pd.DataFrame(
        {
            "Pattern": ["ACDEFG[NPT]YK", "ACDEFG[NPT]YK", "PEPTIDE"],
            "Sequence": ["ACDEFGNPTYK", "ACDEFGPTNYK", "PEPTIDE"],
            "Score": [0.4, 0.9, 0.7],
        }
    )

    queries, query_scores = cli_module.search_inputs(psms)

    assert queries == {
        "ACDEFG[NPT]YK": ("ACDEFGNPTYK", "ACDEFGPTNYK"),
        "PEPTIDE": ("PEPTIDE",),
    }
    assert query_scores == {
        ("ACDEFG[NPT]YK", "ACDEFGNPTYK"): 0.4,
        ("ACDEFG[NPT]YK", "ACDEFGPTNYK"): 0.9,
        ("PEPTIDE", "PEPTIDE"): 0.7,
    }


def test_run_subcommand_is_invokable_by_name():
    # The sbatch entrypoint depends on the explicit `run` subcommand staying available.
    # COLUMNS pins Rich's help width so the option name is not truncated in narrow CI shells.
    result = CliRunner().invoke(app, ["run", "--help"], env={"COLUMNS": "200"})
    assert result.exit_code == 0
    help_text = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    options = set(help_text.split())
    assert {"--sample", "--predictions", "--mutect2-vcf", "--bag-min-seed"} <= options
    assert {"--manta-vcf", "--min-seed"}.isdisjoint(options)


def test_run_pipeline_end_to_end(tmp_path):
    # reference encodes MACKDEFGHIK in frame 0 on +

    aa = "MACKDEFGHIK"
    inv = {v: k for k, v in CODON_TABLE.items()}
    ref_seq = "".join(inv[a] for a in aa) + "TAA"
    fa = tmp_path / "ref.fa"
    fa.write_text(">1\n" + ref_seq + "\n")
    mut = tmp_path / "m.vcf"
    mut.write_text("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
    out = run_pipeline(
        predictions=str(DATA / "toy_predictions.csv"),
        ref_fasta=str(fa),
        gtf=str(DATA / "toy_features.gtf"),
        mutect2_vcf=str(mut),
        out_dir=str(tmp_path / "out"),
        sample="sample-a",
        min_len=9,
        q_cutoff=1.0,  # accept all for the smoke test
        n_workers=1,  # serial path; avoid spawning a fork pool inside pytest
    )
    table = pd.read_parquet(Path(out) / "provenance.parquet")
    assert set(table["sample"]) == {"sample-a"}
    assert "donor" not in table.columns
    assert (table["peptide"] == "MACKDEFGHIK").any()  # L->I canonical
    assert table.loc[table["peptide"] == "MACKDEFGHIK", "category"].iloc[0] == "CDS"
    assert {"Q_realization", "accepted", "category"} <= set(table.columns)
    assert "bcr_unique" not in table.columns
    summary = pd.read_csv(Path(out) / "mapping_summary.csv").set_index("metric")["count"]
    assert summary["bag_min_seed"] == 6
    manifest = json.loads((Path(out) / "run_manifest.json").read_text())
    assert manifest["schema_version"] == 2
    assert set(manifest["inputs"]) == {"predictions", "ref_fasta", "gtf", "mutect2_vcf", "ig_airr"}
    assert manifest["inputs"]["mutect2_vcf"]["path"] == str(mut.resolve())
    assert manifest["inputs"]["ig_airr"] is None
    assert manifest["search"]["bag_min_seed"] == 6
    assert manifest["search"]["resolved_sequence_search"] == "always"
    assert (manifest["search"]["min_len"], manifest["search"]["max_len"]) == (9, 40)
    assert not any((Path(out) / name).exists() for name in ("funnel.csv", "ig_peptides.csv", "sankey.html"))
    candidates = pd.read_csv(Path(out) / "peptide_candidates.csv")
    assert {
        "peptide",
        "n_spectra",
        "max_score",
        "mapped",
        "accepted",
        "min_q_realization",
        "origin",
    } == set(candidates.columns)
    peptide = candidates.set_index("peptide").loc["MACKDEFGHIK"]
    assert (peptide["n_spectra"], peptide["max_score"]) == (2, 0.3)
    assert bool(peptide["mapped"]) and bool(peptide["accepted"])


def test_run_pipeline_publishes_complete_generations_and_preserves_previous_on_failure(tmp_path, monkeypatch):
    amino_acids = "MACKDEFGHIK"
    codons = {amino_acid: triplet for triplet, amino_acid in CODON_TABLE.items()}
    ref_fasta = tmp_path / "ref.fa"
    ref_fasta.write_text(">1\n" + "".join(codons[aa] for aa in amino_acids) + "TAA\n")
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
        "min_score": 0.9,
    }

    run_pipeline(**arguments)
    (out / "obsolete-from-prior-generation.txt").write_text("stale")
    run_pipeline(**arguments)
    assert not (out / "obsolete-from-prior-generation.txt").exists()
    assert pd.read_csv(out / "category_split.csv").empty
    summary = pd.read_csv(out / "mapping_summary.csv").set_index("metric")["count"]
    assert json.loads((out / "run_manifest.json").read_text())["inputs"]["mutect2_vcf"] is None
    assert summary["accepted_psms_after_fdr"] == 0
    published = {path.name: path.read_bytes() for path in out.iterdir()}

    def fail_to_parquet(*_args, **_kwargs):
        raise RuntimeError("simulated final writer failure")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_to_parquet)
    with pytest.raises(RuntimeError, match="simulated final writer failure"):
        run_pipeline(**arguments)

    assert {path.name: path.read_bytes() for path in out.iterdir()} == published
    assert not list(tmp_path.glob(".out.tmp-*"))
    assert not list(tmp_path.glob(".out.backup-*"))


def test_run_pipeline_realization_fdr_and_fanout(tmp_path):

    aa = "MACKPEPTIDEKR"  # the reference ORF; the bag pattern below resolves into PEPTIDE
    inv = {v: k for k, v in CODON_TABLE.items()}
    ref_seq = "".join(inv[a] for a in aa) + "TAA"
    (tmp_path / "ref.fa").write_text(">1\n" + ref_seq + "\n")
    (tmp_path / "m.vcf").write_text("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
    preds = tmp_path / "preds.csv"
    preds.write_text(
        "peptide_prediction_detokenized_unmodified,sequence_with_bags,score\n"
        "MACKPEPTIDEKR,MACKPE[IPT]DEKR,0.99\n"
        "MACKPETPIDEKR,MACKPE[IPT]DEKR,0.95\n"
    )
    out = run_pipeline(
        predictions=str(preds),
        ref_fasta=str(tmp_path / "ref.fa"),
        gtf=str(DATA / "toy_features.gtf"),
        mutect2_vcf=str(tmp_path / "m.vcf"),
        out_dir=str(tmp_path / "out"),
        sample="sample-b",
        min_len=9,
        q_cutoff=1.0,
        n_workers=1,
    )
    table = pd.read_parquet(Path(out) / "provenance.parquet")
    assert {"Q_realization", "accepted", "query_sequence", "match_mode"} <= set(table.columns)
    rows = table[table["pattern"] == "MACKPE[IPT]DEKR"]
    assert set(rows["peptide"]) == {"MACKPEPTIDEKR", "MACKPETPIDEKR"}
    assert rows.set_index("peptide")["score"].to_dict() == {
        "MACKPEPTIDEKR": 0.99,
        "MACKPETPIDEKR": 0.95,
    }
    assert (rows["resolved_seq"] == "MACKPEPTIDEKR").all()
    assert ((table["Q_realization"] >= 0) & (table["Q_realization"] <= 1)).all()
    assert bool(table["accepted"].all())  # q_cutoff=1.0 accepts every realization
    assert set(table["decoy_class"]) <= {"T", "B"}  # provenance holds only target-hit peptides
    split = pd.read_csv(Path(out) / "category_split.csv")  # per-sample public/personal table is written
    assert {"category", "n_spectra", "personal_strict_spectra", "personal_inclusive_spectra"} <= set(split.columns)
    # inclusive personal is always >= strict personal
    assert (split["personal_inclusive_spectra"] >= split["personal_strict_spectra"]).all()


def test_realization_fdr_runs_with_a_valid_nontrivial_group():
    sequences = [f"T{i:07d}" for i in range(100)] + [f"D{i:07d}" for i in range(100)]
    psms = pd.DataFrame(
        {
            "resolved_seq": sequences,
            "Score": np.r_[np.linspace(0.6, 1.0, 100), np.linspace(0.0, 0.4, 100)],
        }
    )
    annotations = pd.DataFrame(
        {
            "resolved_seq": sequences,
            "Annotation": "CDS",
            "Decoy": ["T"] * 100 + ["D"] * 100,
        }
    )

    q_values = _run_realization_fdr(psms, annotations)

    assert len(q_values) == 200
    assert (q_values < 1.0).all()
    assert (q_values <= 0.01).any()


def test_annotate_per_key_target_wins():
    realizations = pd.DataFrame(
        {
            "pattern": ["p1", "p1", "p2"],
            "resolved_seq": ["AAA", "AAA", "BBB"],  # AAA on both target and decoy; BBB decoy-only
            "category": ["CDS", "intronic", "intronic"],
            "is_decoy": [False, True, True],
        }
    )
    ann = _annotate_realizations(realizations).set_index("resolved_seq")
    assert ann.loc["AAA", "Decoy"] == "T"  # target-wins
    assert ann.loc["AAA", "Annotation"] == "CDS"  # top-priority target category
    assert ann.loc["BBB", "Decoy"] == "D"  # decoy-only


def _write_optional_airr_inputs(tmp_path):
    genomic_loci = {
        "airr_dark": ("AGHFDSYPYS", False),
        "cds": ("DIQMTQSPS", True),
        "dark": ("LSTSVGDRV", False),
    }
    codon = {amino_acid: triplet for triplet, amino_acid in CODON_TABLE.items()}
    (tmp_path / "ref.fa").write_text(
        "".join(
            f">{chrom}\n{''.join(codon[aa] for aa in peptide)}TAA\n"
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
    stop_variant_pos = len(genomic_loci["airr_dark"][0]) * 3 + 3
    (tmp_path / "sample.vcf").write_text(
        "##fileformat=VCFv4.2\n"
        '##FILTER=<ID=PASS,Description="passing">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        f"airr_dark\t{stop_variant_pos}\tstop_synonymous\tA\tG\t.\tPASS\t.\n"
    )
    (tmp_path / "predictions.csv").write_text(
        "peptide_prediction_detokenized_unmodified,score,sequence_with_bags\n"
        "AGHFDSYPYS,0.99,AGHFDSYPYS\n"
        "DIQMTQSPS,0.98,DIQMTQSPS\n"
        "LSTSVGDRV,0.97,LSTSVGDRV\n"
        "KAPKLLISK,0.96,KAPKLLISK\n"
        "MPEPTIDER,0.95,MPEPTIDER\n"
        "SYPYSDHFQ,0.94,SYPYSDHFQ\n"
    )


def test_optional_airr_uses_shared_fdr_and_cds_ig_dark_priority(tmp_path, monkeypatch):  # noqa: PLR0915
    _write_optional_airr_inputs(tmp_path)

    seen = {}

    def fake_ecdf_fdr(df, seq_col="Sequence", out_col="Q"):
        is_ig = df["Annotation"].eq("IG")
        seen["ig_target"] = bool((is_ig & df["Decoy"].eq("T")).any())
        seen["ig_decoy"] = bool((is_ig & df["Decoy"].eq("D")).any())
        return df.assign(**{out_col: 0.001})

    monkeypatch.setattr(cli_module, "ecdf_fdr", fake_ecdf_fdr)
    genomic_searchers = []
    airr_searchers = []
    original_map_peptides = cli_module.map_peptides
    original_map_airr_peptides = cli_module.map_airr_peptides

    def recording_map_peptides(*args, **kwargs):
        genomic_searchers.append(args[4])
        return original_map_peptides(*args, **kwargs)

    def recording_map_airr_peptides(path, searcher, *args, **kwargs):
        airr_searchers.append(searcher)
        return original_map_airr_peptides(path, searcher, *args, **kwargs)

    monkeypatch.setattr(cli_module, "map_peptides", recording_map_peptides)
    monkeypatch.setattr(cli_module, "map_airr_peptides", recording_map_airr_peptides)
    common_args = [
        "run",
        "--sample",
        "sample-a",
        "--predictions",
        str(tmp_path / "predictions.csv"),
        "--ref-fasta",
        str(tmp_path / "ref.fa"),
        "--gtf",
        str(tmp_path / "features.gtf"),
        "--mutect2-vcf",
        str(tmp_path / "sample.vcf"),
        "--min-len",
        "9",
        "--q-cutoff",
        "0.01",
        "--n-workers",
        "1",
        "--min-score",
        "0",
    ]
    runner = CliRunner()
    out = tmp_path / "with-airr"
    result = runner.invoke(
        app,
        [
            *common_args,
            "--ig-airr",
            str(DATA / "sample_airr.tsv"),
            "--out-dir",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.exception
    assert seen == {"ig_target": True, "ig_decoy": True}
    assert len(genomic_searchers) == len(airr_searchers) == 1
    assert genomic_searchers[0] is airr_searchers[0]

    provenance = pd.read_parquet(out / "provenance.parquet")
    airr_peptides = set(provenance.loc[provenance["locus_type"] == "airr", "peptide"])
    assert {"AGHFDSYPYS", "DIQMTQSPS", "KAPKIIISK"} <= airr_peptides
    assert "ISTSVGDRV" not in airr_peptides  # its only sample AIRR record is nonproductive
    assert "MPEPTIDER" not in airr_peptides  # its sample record is TCR, not IGH/IGK/IGL

    candidates = pd.read_csv(out / "peptide_candidates.csv").set_index("peptide")
    assert candidates.loc["DIQMTQSPS", "origin"] == "CDS"  # CDS wins over its AIRR match
    assert candidates.loc["AGHFDSYPYS", "origin"] == "IG"  # AIRR wins over an intronic genomic hit
    assert candidates.loc["KAPKIIISK", "origin"] == "IG"  # AIRR-only peptides use the shared FDR
    assert candidates.loc["ISTSVGDRV", "origin"] == "intronic"
    assert pd.isna(candidates.loc["MPEPTIDER", "origin"])
    assert not bool(candidates.loc["MPEPTIDER", "mapped"])

    summary = pd.read_csv(out / "mapping_summary.csv").set_index("metric")["count"]
    assert summary["accepted_peptides_after_fdr"] == 4
    category_counts = pd.read_csv(out / "category_split.csv").set_index("category")["n_spectra"]
    assert category_counts.to_dict() == {"CDS": 1, "IG": 2, "intronic": 1}

    without_airr_out = tmp_path / "without-airr"
    result = runner.invoke(app, [*common_args, "--out-dir", str(without_airr_out)])
    assert result.exit_code == 0, result.exception
    without_airr = pd.read_csv(without_airr_out / "peptide_candidates.csv").set_index("peptide")
    assert without_airr.loc["DIQMTQSPS", "origin"] == "CDS"
    assert without_airr.loc["AGHFDSYPYS", "origin"] == "intronic"
    assert without_airr.loc["ISTSVGDRV", "origin"] == "intronic"
    assert pd.isna(without_airr.loc["KAPKIIISK", "origin"])
    assert not bool(without_airr.loc["KAPKIIISK", "mapped"])
    without_airr_summary = pd.read_csv(without_airr_out / "mapping_summary.csv").set_index("metric")["count"]
    assert without_airr_summary["accepted_peptides_after_fdr"] == 3
    without_airr_categories = set(pd.read_csv(without_airr_out / "category_split.csv")["category"])
    assert "IG" not in without_airr_categories


def test_run_pipeline_rejects_file_and_symlink_outputs_before_loading_inputs(tmp_path):
    output_file = tmp_path / "result-file"
    output_file.write_text("keep")
    output_dir = tmp_path / "result-dir"
    output_dir.mkdir()
    output_link = tmp_path / "result-link"
    output_link.symlink_to(output_dir, target_is_directory=True)

    for output in (output_file, output_link):
        with pytest.raises(ValueError, match="directory or absent"):
            run_pipeline(
                "missing-predictions.csv",
                "missing-reference.fasta",
                "missing.gtf",
                "missing.vcf",
                str(output),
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
