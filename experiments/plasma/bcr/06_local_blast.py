"""Screen candidate BCR-V-region peptides against common contaminants (cRAP).

The candidates reaching this step are already (a) non-canonical -- they have no
I/L-collapsed exact match in the human reference proteome (step 02) -- and (b)
present in the individual's own antibody repertoire (step 05). Their antibody
origin is therefore established upstream; this step does not re-confirm it and
makes no "validation" claim.

The only remaining failure mode is that a peptide is actually a common laboratory
**contaminant** (trypsin, BSA, keratin, casein, ...) rather than an antibody
fragment. We screen against the cRAP contaminant set with local blastp; a peptide
that occurs exactly (100% identity, full query length) in a contaminant is removed.
The human proteome is not searched here because the non-canonical filter (step 02,
same FASTAs) already excludes any human-proteome match. nr is not used: short
peptides hit unrelated cross-species proteins in nr by chance.

``blastp`` (BLAST+ >= 2.16) must be on ``PATH`` (the blast+ module or the experiment
pixi env).

Pipeline
--------
::

    results/05_bcr_matches/peptides_for_blast.tsv
           |
           v
    results/06_blast/blastp_hits.tsv   (raw outfmt-6 cache)
    results/06_blast/blast_summary.tsv (one verdict row per peptide + metadata)
    results/06_blast/retained.tsv      (retained = not a contaminant)
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from plasma_bcr_data import BCR_MATCH_DIR, BLAST_DIR, CRAP_BLAST_DB

app = typer.Typer(add_completion=False)

OUTFMT = "6 qseqid qlen sseqid pident length qcovhsp stitle"


def run_blastp(query_fa: Path, db: Path, out_tsv: Path, blastp: str, threads: int) -> None:
    """Run blastp-short against a local DB, writing outfmt-6 to ``out_tsv``."""
    cmd = [
        blastp,
        "-query",
        str(query_fa),
        "-db",
        str(db),
        "-task",
        "blastp-short",
        "-evalue",
        "200000",
        "-max_target_seqs",
        "500",
        "-num_threads",
        str(threads),
        "-outfmt",
        OUTFMT,
        "-out",
        str(out_tsv),
    ]
    logger.info("  $ " + " ".join(cmd))
    subprocess.run(cmd, check=True)  # noqa: S603


def classify(hits: pd.DataFrame) -> dict:
    """Reduce one peptide's hits to a verdict row.

    A peptide is ``invalidated`` if it occurs exactly in a contaminant: a hit with
    full query coverage at 100% identity (``length == qlen`` and ``pident == 100``).
    """
    exact = hits[(hits["pident"] == 100.0) & (hits["length"] == hits["qlen"])]
    return {
        "n_hits": len(hits),
        "n_exact": len(exact),
        "best_exact_def": exact.iloc[0]["stitle"] if len(exact) else "",
        "validation": "invalidated" if len(exact) else "retained",
    }


@app.command()
def main(
    input_path: Path = typer.Option(
        BCR_MATCH_DIR / "peptides_for_blast.tsv", "--input", help="Individual-specific peptides TSV"
    ),
    out_dir: Path = typer.Option(BLAST_DIR, "--out-dir", help="Output directory for BLAST results"),
    crap_db: Path = typer.Option(CRAP_BLAST_DB, "--crap-db", help="cRAP contaminants BLAST db"),
    threads: int = typer.Option(8, "--threads", help="blastp threads"),
    blastp: str = typer.Option("blastp", "--blastp", help="blastp binary"),
    force: bool = typer.Option(False, "--force", help="Recompute even if cached hits exist"),
) -> None:
    """Screen individual-specific peptides against contaminants and record verdicts."""
    if not input_path.exists():
        raise FileNotFoundError(f"Missing {input_path}. Run 05_match_peptides_to_bcr.py first.")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage 05 already applied the analysis-wide resolved-residue floor, so the only reduction
    # here is the I/L collapse: two spellings of one physical peptide are one BLAST query.
    df = pd.read_csv(input_path, sep="\t")
    peps = df.drop_duplicates("peptide_il").reset_index(drop=True)
    logger.info(f"After I/L dedup: {len(peps)} peptides")

    query_fa = out_dir / "query_peptides.fasta"
    query_fa.write_text("".join(f">{p}\n{p}\n" for p in peps["peptide"]))

    hits_tsv = out_dir / "blastp_hits.tsv"
    if force or not hits_tsv.exists():
        run_blastp(query_fa, crap_db, hits_tsv, blastp=blastp, threads=threads)
    else:
        logger.info(f"Using cached {hits_tsv.name} (use --force to recompute)")

    cols = ["qseqid", "qlen", "sseqid", "pident", "length", "qcovhsp", "stitle"]
    if hits_tsv.stat().st_size:
        hits = pd.read_csv(hits_tsv, sep="\t", names=cols, dtype={"pident": float, "length": int, "qlen": int})
    else:
        hits = pd.DataFrame(columns=cols)

    verdicts = [{"peptide": pep, **classify(hits[hits["qseqid"] == pep])} for pep in peps["peptide"]]
    full = pd.DataFrame(verdicts).merge(df, on="peptide", how="left")
    full.to_csv(out_dir / "blast_summary.tsv", sep="\t", index=False)
    retained = full[full["validation"] != "invalidated"]
    retained.to_csv(out_dir / "retained.tsv", sep="\t", index=False)

    (out_dir / "blast_db_provenance.txt").write_text(f"crap_db: {crap_db}\n")
    logger.info(f"Verdicts:\n{full['validation'].value_counts().to_string()}")
    logger.info(f"Retained (not a contaminant): {len(retained)} / {len(full)} -> {out_dir / 'retained.tsv'}")


if __name__ == "__main__":
    app()
