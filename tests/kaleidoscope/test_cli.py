import re
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

import kaleidoscope.cli as cli_module
from kaleidoscope.cli import _annotate_realizations, app, load_psms, run_pipeline
from kaleidoscope.translate import CODON_TABLE

DATA = Path(__file__).parents[1] / "test_data" / "proteogenomics"


def test_load_psms_dedup_and_filter():
    psms = load_psms(str(DATA / "toy_predictions.csv"), min_len=9, max_len=40)
    peps = psms.groupby("Pattern")["Score"].max().to_dict()
    assert "SHORT" not in peps  # too short
    assert "MACKDEFGHLK" not in peps  # package normalize_il collapses L -> I
    # negative scores clamp to 0; dedup keeps the max (max(0.3, 0) == 0.3)
    assert peps["MACKDEFGHIK"] == pytest.approx(0.3)


def test_run_subcommand_is_invokable_by_name():
    # The sbatch entrypoint depends on the explicit `run` subcommand staying available.
    # COLUMNS pins Rich's help width so the option name is not truncated in narrow CI shells.
    result = CliRunner().invoke(app, ["run", "--help"], env={"COLUMNS": "200"})
    assert result.exit_code == 0
    help_text = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "--sample" in help_text and "--predictions" in help_text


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
    assert (Path(out) / "ig_peptides.csv").exists()
    assert not (Path(out) / "bcr_peptides.csv").exists()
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


def test_run_pipeline_realization_fdr_and_fanout(tmp_path):

    aa = "MACKPEPTIDEKR"  # the reference ORF; the bag pattern below resolves into PEPTIDE
    inv = {v: k for k, v in CODON_TABLE.items()}
    ref_seq = "".join(inv[a] for a in aa) + "TAA"
    (tmp_path / "ref.fa").write_text(">1\n" + ref_seq + "\n")
    (tmp_path / "m.vcf").write_text("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
    preds = tmp_path / "preds.csv"
    preds.write_text(
        "peptide_prediction_detokenized_unmodified,sequence_with_bags,score\n"
        "MACKPETPIDEKR,MACKPE[IPT]DEKR,0.95\n"  # de novo guessed PETP order; genome resolves PEPT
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
    assert {"Q_realization", "accepted"} <= set(table.columns)
    assert (table["resolved_seq"] == "MACKPEPTIDEKR").any()  # genome-resolved order recovered
    assert (table["pattern"] == "MACKPE[IPT]DEKR").any()
    assert ((table["Q_realization"] >= 0) & (table["Q_realization"] <= 1)).all()
    assert bool(table["accepted"].all())  # q_cutoff=1.0 accepts every realization
    assert set(table["decoy_class"]) <= {"T", "B"}  # provenance holds only target-hit peptides
    split = pd.read_csv(Path(out) / "category_split.csv")  # per-sample public/personal table is written
    assert {"category", "n_spectra", "personal_strict_spectra", "personal_inclusive_spectra"} <= set(split.columns)
    # inclusive personal is always >= strict personal
    assert (split["personal_inclusive_spectra"] >= split["personal_strict_spectra"]).all()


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


def test_optional_airr_uses_shared_fdr_and_cds_ig_dark_priority(tmp_path, monkeypatch):
    _write_optional_airr_inputs(tmp_path)

    seen = {}

    def fake_ecdf_fdr(df, seq_col="Sequence", out_col="Q"):
        is_ig = df["Annotation"].eq("IG")
        seen["ig_target"] = bool((is_ig & df["Decoy"].eq("T")).any())
        seen["ig_decoy"] = bool((is_ig & df["Decoy"].eq("D")).any())
        return df.assign(**{out_col: 0.001})

    monkeypatch.setattr(cli_module, "ecdf_fdr", fake_ecdf_fdr)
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

    funnel = pd.read_csv(out / "funnel.csv").set_index(["source", "target"])["count"]
    assert funnel.loc[("accepted", "CDS")] == 1
    assert funnel.loc[("accepted", "IG")] == 2
    assert funnel.loc[("accepted", "intronic")] == 1
    ig_counts = pd.read_csv(out / "ig_peptides.csv").set_index("peptide")["n_spectra"]
    assert ig_counts.to_dict() == {"AGHFDSYPYS": 1, "KAPKIIISK": 1}

    without_airr_out = tmp_path / "without-airr"
    result = runner.invoke(app, [*common_args, "--out-dir", str(without_airr_out)])
    assert result.exit_code == 0, result.exception
    without_airr = pd.read_csv(without_airr_out / "peptide_candidates.csv").set_index("peptide")
    assert without_airr.loc["DIQMTQSPS", "origin"] == "CDS"
    assert without_airr.loc["AGHFDSYPYS", "origin"] == "intronic"
    assert without_airr.loc["ISTSVGDRV", "origin"] == "intronic"
    assert pd.isna(without_airr.loc["KAPKIIISK", "origin"])
    assert not bool(without_airr.loc["KAPKIIISK", "mapped"])
    without_airr_funnel = pd.read_csv(without_airr_out / "funnel.csv").set_index(["source", "target"]).index
    assert ("accepted", "IG") not in without_airr_funnel
