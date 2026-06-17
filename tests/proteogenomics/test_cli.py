import math
from pathlib import Path

import pandas as pd
import pytest

from alphanovo.proteogenomics.cli import load_peptides, run_donor

DATA = Path(__file__).parents[1] / "test_data" / "proteogenomics"


def test_load_peptides_dedup_and_filter():
    peps = load_peptides(str(DATA / "toy_predictions.csv"), min_len=9, max_len=40)
    assert "SHORT" not in peps  # too short
    assert "MACKDEFGHIK" not in peps  # I -> L normalized
    # dedup keeps the max Score (exp(-0.2) > exp(-0.5))
    assert peps["MACKDEFGHLK"] == pytest.approx(math.exp(-0.2))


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
    )
    table = pd.read_parquet(Path(out) / "provenance.parquet")
    assert (table["peptide"] == "MACKDEFGHLK").any()
    assert table.loc[table["peptide"] == "MACKDEFGHLK", "category"].iloc[0] == "CDS"
