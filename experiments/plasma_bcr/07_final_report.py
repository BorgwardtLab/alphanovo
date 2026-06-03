"""Compile the final retained-peptide section of REPORT.md.

Combines the contaminant-screen verdicts (step 06) with the BCR-match metadata
(V/J/CDR3) into ``validated_candidates.tsv`` and appends a human-readable summary to
REPORT.md. A peptide is *retained* unless it exactly matches a common contaminant
(cRAP); antibody origin is established upstream (non-canonical + repertoire match).

Pipeline
--------
::

    results/06_blast/blast_summary.tsv  +  results/05_bcr_matches/peptides_for_blast.tsv
           |
           v
    results/validated_candidates.tsv
    results/REPORT.md   (appends "Final retained BCR-variable-region peptides")
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from plasma_bcr_data import BCR_MATCH_DIR, BLAST_DIR, N_INDIVIDUALS, RESULTS_DIR

app = typer.Typer(add_completion=False)

MARKER = "\n## Final retained BCR-variable-region peptides"
LEGACY_MARKER = "\n## Final validated BCR-variable-region peptides"


def build_section(final: pd.DataFrame, per_ind: pd.Series, funnel: dict[str, int]) -> str:
    """Render the final-retained markdown section. All counts are computed from data."""
    md = [
        "\n## Final retained BCR-variable-region peptides\n",
        "Candidates are non-canonical (absent from the human reference proteome, step 02) and "
        "matched to the individual's own antibody repertoire (step 05), so their antibody origin is "
        "established upstream. This step only removes peptides that occur exactly (100% identity, full "
        "length) in a common contaminant (cRAP) and are therefore likely contaminant artifacts.\n",
        "\nPipeline summary (all peptide counts are I/L-collapsed unique peptides):\n"
        f"1. Candidate non-canonical peptides (score >= 0.9, length >= 7): {funnel['candidates']:,}\n"
        f"2. Found in own individual BCR repertoire (IgBLAST AIRR): {funnel['self_hits']:,}\n"
        f"3. Present ONLY in own repertoire among the 18 sequenced individuals: {funnel['individual_specific']:,}\n"
        f"4. Length >= 9 and screened by local blastp vs cRAP contaminants: {funnel['screened']:,}\n"
        f"5. **{funnel['retained']} retained** (not an exact match to any contaminant)\n"
        f"   - {funnel['invalidated']} removed as exact contaminant matches\n"
        f"   - {funnel['not_screened']} not screened (length < 9)\n",
        "\n### Per-individual retained counts\n",
        "| Ind | retained peptides |\n|---:|---:|\n",
    ]
    for ind, n in per_ind.items():
        md.append(f"| {int(ind)} | {int(n)} |\n")
    md.append(f"| **Total** | **{len(final)}** |\n")

    md.append("\n### Outputs\n")
    md.append("- `results/validated_candidates.tsv` - the final, retained peptide list\n")
    md.append("- `results/06_blast/blast_summary.tsv` - contaminant-screen verdict for all peptides\n")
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

    retained = blast[blast["validation"] != "invalidated"]
    final = (
        retained[["peptide", "validation", "best_exact_def", "individual", "locus", "v_call", "j_call", "cdr3_aa"]]
        .sort_values(["individual", "peptide"])
        .reset_index(drop=True)
    )
    final.to_csv(results_dir / "validated_candidates.tsv", sep="\t", index=False)

    # Per-individual retained counts over ALL individuals (0 for any with none).
    per_ind = final.groupby("individual")["peptide"].nunique().reindex(range(1, N_INDIVIDUALS + 1), fill_value=0)

    # Funnel computed from data, I/L-collapsed throughout.
    match_summary = pd.read_csv(BCR_MATCH_DIR / "peptide_match_summary.tsv", sep="\t")
    outcome = blast["validation"].value_counts()
    n_individual_specific = int(bcr_in["peptide_il"].nunique())
    n_screened = int(bcr_in[bcr_in["peptide"].str.len() >= 9]["peptide_il"].nunique())
    funnel = {
        "candidates": int(match_summary["n_candidate_peptides"].sum()),
        "self_hits": int(match_summary["n_with_self_BCR_hit"].sum()),
        "individual_specific": n_individual_specific,
        "screened": n_screened,
        "retained": len(retained),
        "invalidated": int(outcome.get("invalidated", 0)),
        "not_screened": n_individual_specific - n_screened,
    }

    section = build_section(final, per_ind, funnel)
    rep_path = results_dir / "REPORT.md"
    rep_text = rep_path.read_text(encoding="utf-8")
    for marker in (MARKER, LEGACY_MARKER):
        if marker in rep_text:
            rep_text = rep_text.split(marker)[0]
    rep_path.write_text(rep_text + section, encoding="utf-8")
    logger.info(f"Wrote {rep_path}; retained peptides: {len(final)}; funnel: {funnel}")


if __name__ == "__main__":
    app()
