import re
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from kaleidoscope.cli import _annotate_realizations, app, load_psms, run_pipeline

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
    from kaleidoscope.translate import CODON_TABLE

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
    assert {"Q_realization", "accepted", "ig_exclusive"} <= set(table.columns)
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
        "ig_exclusive",
    } == set(candidates.columns)
    peptide = candidates.set_index("peptide").loc["MACKDEFGHIK"]
    assert (peptide["n_spectra"], peptide["max_score"]) == (2, 0.3)
    assert bool(peptide["mapped"]) and bool(peptide["accepted"])


def test_run_pipeline_realization_fdr_and_fanout(tmp_path):
    from kaleidoscope.translate import CODON_TABLE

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
