import re
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from alphanovo.proteogenomics.cli import _annotate_per_key, app, load_peptides, run_donor

DATA = Path(__file__).parents[1] / "test_data" / "proteogenomics"


def test_load_peptides_dedup_and_filter():
    peps = load_peptides(str(DATA / "toy_predictions.csv"), min_len=9, max_len=40)
    assert "SHORT" not in peps  # too short
    assert "MACKDEFGHLK" not in peps  # package normalize_il collapses L -> I
    # negative scores clamp to 0; dedup keeps the max (max(0.3, 0) == 0.3)
    assert peps["MACKDEFGHIK"] == pytest.approx(0.3)


def test_run_donor_subcommand_is_invokable_by_name():
    # guards the Typer single-command collapse: `cli run-donor ...` (used by the sbatch) must work.
    # exit_code==0 is the real guard (a missing subcommand exits 2). COLUMNS pins the Rich help
    # width so the option name is never truncated: CI renders help at a narrower width than a dev
    # shell, which silently truncated `--predictions` -> `--predict…` and failed the substring check.
    result = CliRunner().invoke(app, ["run-donor", "--help"], env={"COLUMNS": "200"})
    assert result.exit_code == 0
    help_text = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "--predictions" in help_text


def test_run_donor_end_to_end(tmp_path):
    # reference encodes MACKDEFGHIK in frame 0 on +
    from alphanovo.proteogenomics.translate import CODON_TABLE

    aa = "MACKDEFGHIK"
    inv = {v: k for k, v in CODON_TABLE.items()}
    ref_seq = "".join(inv[a] for a in aa) + "TAA"
    fa = tmp_path / "ref.fa"
    fa.write_text(">1\n" + ref_seq + "\n")
    mut = tmp_path / "m.vcf"
    mut.write_text("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
    man = tmp_path / "sv.vcf"
    man.write_text("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
    out = run_donor(
        predictions=str(DATA / "toy_predictions.csv"),
        ref_fasta=str(fa),
        gtf=str(DATA / "toy_features.gtf"),
        mutect2_vcf=str(mut),
        manta_vcf=str(man),
        out_dir=str(tmp_path / "out"),
        min_len=9,
        q_cutoff=1.0,  # accept all for the smoke test
        n_workers=1,  # serial path; avoid spawning a fork pool inside pytest
    )
    table = pd.read_parquet(Path(out) / "provenance.parquet")
    assert (table["peptide"] == "MACKDEFGHIK").any()  # L->I canonical
    assert table.loc[table["peptide"] == "MACKDEFGHIK", "category"].iloc[0] == "CDS"
    assert {"Q_realization", "accepted"} <= set(table.columns)


def test_run_donor_dual_fdr_and_fanout(tmp_path):
    from alphanovo.proteogenomics.translate import CODON_TABLE

    aa = "MACKPEPTIDEKR"  # the reference ORF; the bag pattern below resolves into PEPTIDE
    inv = {v: k for k, v in CODON_TABLE.items()}
    ref_seq = "".join(inv[a] for a in aa) + "TAA"
    (tmp_path / "ref.fa").write_text(">1\n" + ref_seq + "\n")
    for name in ("m.vcf", "sv.vcf"):
        (tmp_path / name).write_text("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
    preds = tmp_path / "preds.csv"
    preds.write_text(
        "peptide_prediction_detokenized_unmodified,sequence_with_bags,score\n"
        "MACKPETPIDEKR,MACKPE[IPT]DEKR,0.95\n"  # de novo guessed PETP order; genome resolves PEPT
    )
    out = run_donor(
        predictions=str(preds),
        ref_fasta=str(tmp_path / "ref.fa"),
        gtf=str(DATA / "toy_features.gtf"),
        mutect2_vcf=str(tmp_path / "m.vcf"),
        manta_vcf=str(tmp_path / "sv.vcf"),
        out_dir=str(tmp_path / "out"),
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
    split = pd.read_csv(Path(out) / "category_split.csv")  # per-donor public/personal table is written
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
    ann = _annotate_per_key(realizations, "resolved_seq").set_index("resolved_seq")
    assert ann.loc["AAA", "Decoy"] == "T"  # target-wins
    assert ann.loc["AAA", "Annotation"] == "CDS"  # top-priority target category
    assert ann.loc["BBB", "Decoy"] == "D"  # decoy-only
