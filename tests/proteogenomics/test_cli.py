import math
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from alphanovo.proteogenomics.annotate import GtfIndex
from alphanovo.proteogenomics.cli import app, build_fdr_input, load_peptides, run_donor
from alphanovo.proteogenomics.coordinate_map import Block, CoordinateMap
from alphanovo.proteogenomics.orf import Orf, OrfLocus
from alphanovo.proteogenomics.search import Hit

DATA = Path(__file__).parents[1] / "test_data" / "proteogenomics"


def test_load_peptides_dedup_and_filter():
    peps = load_peptides(str(DATA / "toy_predictions.csv"), min_len=9, max_len=40)
    assert "SHORT" not in peps  # too short
    assert "MACKDEFGHIK" not in peps  # I -> L normalized
    # dedup keeps the max Score (exp(-0.2) > exp(-0.5))
    assert peps["MACKDEFGHLK"] == pytest.approx(math.exp(-0.2))


def test_run_donor_subcommand_is_invokable_by_name():
    # guards the Typer single-command collapse: `cli run-donor ...` (used by the sbatch) must work
    result = CliRunner().invoke(app, ["run-donor", "--help"])
    assert result.exit_code == 0
    assert "--predictions" in result.output


def test_build_fdr_input_materializes_decoy_rows(tmp_path):
    g = tmp_path / "g.gtf"
    g.write_text('1\ts\tgene\t1\t100\t.\t+\t.\tgene_biotype "protein_coding";\n')
    gtf = GtfIndex.from_file(str(g))

    # a target peptide (already in `table`) and a decoy-only peptide (only a decoy hit)
    decoy_map = CoordinateMap("1", [Block(0, 30, "1", 0, "match", None)])
    decoy_hit = Hit("DECOYPEPK", Orf("DECOYPEPK", 0, OrfLocus("genome", "+", 0, 30, decoy_map, is_decoy=True)), 0)
    target_hit = Hit("PEPTLDEK", Orf("PEPTLDEK", 0, OrfLocus("genome", "+", 0, 30, decoy_map, is_decoy=False)), 0)
    by_pep = {"PEPTLDEK": [target_hit], "DECOYPEPK": [decoy_hit]}

    psms = pd.DataFrame({"Sequence": ["PEPTLDEK", "PEPTLDEK", "DECOYPEPK"], "Score": [0.9, 0.8, 0.3]})
    table = pd.DataFrame({"peptide": ["PEPTLDEK"], "category": ["CDS"]})

    fdr_in = build_fdr_input(by_pep, psms, table, gtf)
    assert (fdr_in["UniqueGenome"] == "All").all()  # group by length only, not by track
    assert (fdr_in["Decoy"] == "D").any()  # decoy-only peptide is now a decoy row
    assert set(fdr_in.loc[fdr_in["Sequence"] == "PEPTLDEK", "Decoy"]) == {"T"}
    assert set(fdr_in.loc[fdr_in["Sequence"] == "PEPTLDEK", "Annotation"]) == {"CDS"}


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
