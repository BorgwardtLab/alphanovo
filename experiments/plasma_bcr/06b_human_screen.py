"""Confirmatory human-proteome contaminant screen for retained peptides (E5).

Step 06 screens retained candidates against cRAP contaminants. This adds the second
defensive control the reviewers will ask for: a local ``blastp`` against the full
human proteome, flagging any peptide that occurs full-length at 100% identity in a
**non-immunoglobulin** human protein. (A full-length 100% hit to a human
immunoglobulin is not a contaminant -- it is exactly an antibody peptide -- so Ig
hits never invalidate.)

This is expected to invalidate zero retained peptides: step 02 already removes any
peptide with an I/L-collapsed exact match to the human reference proteome, Ig or not.
The screen makes that explicit and quantifies it as ``N/total invalidated``.

``blastp`` (BLAST+ >= 2.16) must be on ``PATH`` (the blast+ module or the experiment
pixi env). Run after the matching/blast stages.

Pipeline
--------
::

    results/validated_candidates.tsv
           |
           v
    results/06_blast/human_blastp_hits.tsv   (raw outfmt-6 cache)
    results/06_blast/human_screen.tsv        (one verdict row per peptide)
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from plasma_bcr_data import BLAST_DIR, HUMAN_BLAST_DB, RESULTS_DIR

app = typer.Typer(add_completion=False)

OUTFMT = "6 qseqid qlen sseqid pident length qcovhsp stitle"
IG_MARKERS = (
    "immunoglobulin",
    "ig kappa",
    "ig lambda",
    "ig heavy",
    "ig gamma",
    "ig mu",
    "ig alpha",
    "ighv",
    "ighg",
    "igha",
    "ighm",
    "ighd",
    "ighe",
    "igkv",
    "igkc",
    "iglv",
    "iglc",
)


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


def is_ig(stitle: object) -> bool:
    """True if a hit's subject title looks like a human immunoglobulin protein."""
    s = str(stitle).lower()
    return any(m in s for m in IG_MARKERS)


def classify(hits: pd.DataFrame) -> dict:
    """Verdict for one peptide: invalidated only by a full-length 100% non-Ig hit."""
    exact = hits[(hits["pident"] == 100.0) & (hits["length"] == hits["qlen"])]
    nonig = exact[~exact["stitle"].map(is_ig)]
    return {
        "n_exact": len(exact),
        "n_exact_nonig": len(nonig),
        "best_nonig_def": nonig.iloc[0]["stitle"] if len(nonig) else "",
        "human_verdict": "invalidated" if len(nonig) else "retained",
    }


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory (input and output)"),
    out_dir: Path = typer.Option(BLAST_DIR, "--out-dir", help="Output directory (06_blast)"),
    human_db: Path = typer.Option(HUMAN_BLAST_DB, "--human-db", help="Human proteome BLAST db"),
    threads: int = typer.Option(8, "--threads", help="blastp threads"),
    blastp: str = typer.Option("blastp", "--blastp", help="blastp binary"),
    force: bool = typer.Option(False, "--force", help="Recompute even if cached hits exist"),
) -> None:
    """Screen retained peptides against the human proteome (non-Ig full-length 100%)."""
    val = pd.read_csv(results_dir / "validated_candidates.tsv", sep="\t").drop_duplicates("peptide")
    out_dir.mkdir(parents=True, exist_ok=True)
    query_fa = out_dir / "human_query_peptides.fasta"
    query_fa.write_text("".join(f">{p}\n{p}\n" for p in val["peptide"]))

    hits_tsv = out_dir / "human_blastp_hits.tsv"
    if force or not hits_tsv.exists():
        run_blastp(query_fa, human_db, hits_tsv, blastp=blastp, threads=threads)
    else:
        logger.info(f"Using cached {hits_tsv.name} (use --force to recompute)")

    cols = ["qseqid", "qlen", "sseqid", "pident", "length", "qcovhsp", "stitle"]
    if hits_tsv.stat().st_size:
        hits = pd.read_csv(hits_tsv, sep="\t", names=cols, dtype={"pident": float, "length": int, "qlen": int})
    else:
        hits = pd.DataFrame(columns=cols)

    verdicts = [{"peptide": p, **classify(hits[hits["qseqid"] == p])} for p in val["peptide"]]
    full = pd.DataFrame(verdicts)
    full.to_csv(out_dir / "human_screen.tsv", sep="\t", index=False)
    n_inv = int((full["human_verdict"] == "invalidated").sum())
    logger.info(f"Human full-length 100% non-Ig invalidations: {n_inv}/{len(full)}")
    if n_inv:
        logger.warning(
            "Non-zero human invalidations:\n" + full[full["human_verdict"] == "invalidated"].to_string(index=False)
        )
    logger.info(f"Wrote {out_dir / 'human_screen.tsv'}")


if __name__ == "__main__":
    app()
