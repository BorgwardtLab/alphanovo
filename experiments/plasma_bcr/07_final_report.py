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
from plasma_bcr_data import BCR_MATCH_DIR, BLAST_DIR, N_INDIVIDUALS, RESULTS_DIR

app = typer.Typer(add_completion=False)

MARKER = "\n## Final validated BCR-variable-region peptides"


def build_section(final: pd.DataFrame, per_ind: pd.Series, funnel: dict[str, int]) -> str:
    """Render the final-validated markdown section. All counts are computed from data."""
    md = [
        "\n## Final validated BCR-variable-region peptides\n",
        "Pipeline summary (all peptide counts are I/L-collapsed unique peptides):\n"
        f"1. Candidate non-canonical peptides (score >= 0.9, length >= 7): {funnel['candidates']:,}\n"
        f"2. Found in own individual BCR repertoire (IgBLAST AIRR): {funnel['self_hits']:,}\n"
        f"3. Present ONLY in own repertoire among the 18 sequenced individuals: {funnel['individual_specific']:,}\n"
        f"4. Length >= 9 and submitted to NCBI BLASTp short / nr: {funnel['submitted']:,}\n"
        f"5. **{funnel['validated']} validated** as immunoglobulin (top hit Ig/antibody, no non-Ig 100%/100% hit)\n"
        f"   - {funnel['invalidated']} invalidated by full-length 100% match to a non-Ig protein\n"
        f"   - {funnel['ambiguous']} ambiguous (no full match anywhere; no Ig hint)\n"
        f"   - {funnel['pending']} submitted but still pending (NCBI queue)\n"
        f"   - {funnel['not_submitted']} not submitted (length < 9)\n",
        "\n### Per-individual validated counts\n",
        "| Ind | validated peptides |\n|---:|---:|\n",
    ]
    for ind, n in per_ind.items():
        md.append(f"| {int(ind)} | {int(n)} |\n")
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

    # Per-individual validated counts over ALL individuals (0 for any with none).
    per_ind = final.groupby("individual")["peptide"].nunique().reindex(range(1, N_INDIVIDUALS + 1), fill_value=0)

    # Funnel computed from data, I/L-collapsed throughout.
    match_summary = pd.read_csv(BCR_MATCH_DIR / "peptide_match_summary.tsv", sep="\t")
    outcome = blast["validation"].value_counts()
    n_individual_specific = int(bcr_in["peptide_il"].nunique())
    n_submitted = int(bcr_in[bcr_in["peptide"].str.len() >= 9]["peptide_il"].nunique())
    funnel = {
        "candidates": int(match_summary["n_candidate_peptides"].sum()),
        "self_hits": int(match_summary["n_with_self_BCR_hit"].sum()),
        "individual_specific": n_individual_specific,
        "submitted": n_submitted,
        "validated": int(outcome.get("ig_match_only", 0)),
        "invalidated": int(outcome.get("non_ig_full_match", 0)),
        "ambiguous": int(outcome.get("no_full_match_no_ig", 0)),
        "pending": n_submitted - len(blast),
        "not_submitted": n_individual_specific - n_submitted,
    }

    section = build_section(final, per_ind, funnel)
    rep_path = results_dir / "REPORT.md"
    rep_text = rep_path.read_text(encoding="utf-8")
    if MARKER in rep_text:
        rep_text = rep_text.split(MARKER)[0]
    rep_path.write_text(rep_text + section, encoding="utf-8")
    logger.info(f"Wrote {rep_path}; validated peptides: {len(final)}; funnel: {funnel}")


if __name__ == "__main__":
    app()
