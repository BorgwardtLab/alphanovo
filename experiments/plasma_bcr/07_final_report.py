"""Compile the final validated-peptide section of REPORT.md.

Combines the BLAST verdicts with the BCR-match metadata (V/J/CDR3) into
``validated_candidates.tsv`` and appends a human-readable summary to REPORT.md.

Pipeline
--------
::

    results/06_blast/blast_summary.tsv  +  results/05_bcr_matches/peptides_for_blast.tsv
           |
           v
    results/validated_candidates.tsv
    results/REPORT.md   (appends "Final validated BCR-variable-region peptides")
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from plasma_bcr_data import BCR_MATCH_DIR, BLAST_DIR, RESULTS_DIR

app = typer.Typer(add_completion=False)

# Upstream funnel counts are frozen from the original pipeline run. They are NOT
# recomputed here and can drift from the data if upstream steps are re-run; see
# docs/REVIEW.md (section A) for the verified discrepancies. The BLAST outcomes,
# per-individual table, and pending count below ARE computed from the data.
FUNNEL_CANDIDATES = "79 041"
FUNNEL_SELF_HITS = "19 472"
FUNNEL_INDIVIDUAL_SPECIFIC = "459"
FUNNEL_SUBMITTED = "391"

MARKER = "\n## Final validated BCR-variable-region peptides"


def build_section(final: pd.DataFrame, per_ind: pd.DataFrame, outcome: pd.Series, n_pending: int) -> str:
    """Render the final-validated markdown section."""
    md = [
        "\n## Final validated BCR-variable-region peptides\n",
        "Pipeline summary:\n"
        "1. AlphaNovo de novo predictions: 18 individuals x ~45k spectra ~ 870k predictions\n"
        f"2. Unique peptides (score >= 0.9, length >= 7): aggregated -> {FUNNEL_CANDIDATES} (ind, peptide) candidates\n"
        f"3. Non-canonical (no UniProt human substring match, I=L collapsed): {FUNNEL_CANDIDATES} retained\n"
        f"4. BCR-seq match in own individual repertoire (IgBLAST AIRR): {FUNNEL_SELF_HITS} (ind, peptide) self-hits\n"
        f"5. Present ONLY in own repertoire among the 18 sequenced individuals -> {FUNNEL_INDIVIDUAL_SPECIFIC} unique peptides\n"
        f"6. Length >= 9 and I/L deduplicated -> {FUNNEL_SUBMITTED} unique peptides submitted to NCBI BLASTp short / nr\n"
        f"7. **{outcome.get('ig_match_only', 0)} validated** as immunoglobulin (top hit Ig/antibody, no non-Ig 100%/100% hit)\n"
        f"   - {outcome.get('non_ig_full_match', 0)} invalidated by full-length 100% match to a non-Ig protein\n"
        f"   - {outcome.get('no_full_match_no_ig', 0)} ambiguous (no full match anywhere; no Ig hint)\n"
        f"   - {n_pending} still pending (NCBI queue congestion - resubmit later)\n",
        "\n### Per-individual validated counts\n",
        "| Ind | validated peptides |\n|---:|---:|\n",
    ]
    for _, r in per_ind.iterrows():
        md.append(f"| {int(r['individual'])} | {int(r['n_validated'])} |\n")
    md.append(f"| **Total** | **{len(final)}** |\n")

    md.append("\n### Outputs\n")
    md.append("- `results/validated_candidates.tsv` - the final, BLAST-validated peptide list\n")
    md.append("- `results/06_blast/blast_summary.tsv` - full BLAST verdict for all peptides processed\n")
    md.append("- `results/05_bcr_matches/peptide_matches.tsv` - every self-individual BCR match found\n")
    md.append("- `results/peptides_classified.parquet` - all AlphaNovo peptides with category annotations\n")
    return "".join(md)


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory (input and output)"),
) -> None:
    """Write validated_candidates.tsv and append the final REPORT.md section."""
    blast = pd.read_csv(BLAST_DIR / "blast_summary.tsv", sep="\t")
    bcr_in = pd.read_csv(BCR_MATCH_DIR / "peptides_for_blast.tsv", sep="\t")

    val = blast[blast["validation"] == "ig_match_only"]
    final = (
        val[
            [
                "peptide",
                "validation",
                "best_ig_def",
                "best_ig_ident_pct",
                "best_ig_qcov_pct",
                "best_nonig_def",
                "best_nonig_ident_pct",
                "individual",
                "locus",
                "v_call",
                "j_call",
                "cdr3_aa",
            ]
        ]
        .sort_values(["individual", "peptide"])
        .reset_index(drop=True)
    )
    final.to_csv(results_dir / "validated_candidates.tsv", sep="\t", index=False)

    per_ind = final.groupby("individual").agg(n_validated=("peptide", "nunique")).reset_index()
    n_in = bcr_in[bcr_in["peptide"].str.len() >= 9].drop_duplicates("peptide_il").shape[0]
    n_pending = n_in - len(blast)
    outcome = blast["validation"].value_counts()

    section = build_section(final, per_ind, outcome, n_pending)
    rep_path = results_dir / "REPORT.md"
    rep_text = rep_path.read_text(encoding="utf-8")
    if MARKER in rep_text:
        rep_text = rep_text.split(MARKER)[0]
    rep_path.write_text(rep_text + section, encoding="utf-8")
    logger.info(f"Wrote {rep_path}; validated peptides: {len(final)}; pending: {n_pending}")


if __name__ == "__main__":
    app()
