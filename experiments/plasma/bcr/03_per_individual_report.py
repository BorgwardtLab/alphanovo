"""Per-individual statistics combining AlphaNovo predictions with categorisation.

Pipeline
--------
::

    results/peptides_all.parquet  +  results/peptide_categories.parquet
           |
           v
    join -> results/peptides_classified.parquet
           |
           v
    results/per_individual_by_cutoff.tsv
    results/per_individual_score0.9.tsv
    results/non_canonical_candidates.tsv
    results/REPORT.md   (cohort + category sections)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from plasma_bcr_data import DEFAULT_SCORE_CUTOFF, MIN_RESOLVED_LENGTH, RESULTS_DIR, resolved_lengths

app = typer.Typer(add_completion=False)

SCORE_CUTOFFS = (-1.0, 0.0, 0.5, 0.9)
CATEGORIES = (
    "canonical_other",
    "canonical_ig_constant",
    "canonical_ig_variable",
    "canonical_ig_other",
    "non_canonical",
)


def build_report(
    pep: pd.DataFrame,
    df: pd.DataFrame,
    cats: pd.DataFrame,
    hq: pd.DataFrame,
    cand: pd.DataFrame,
    hq_cutoff: float,
    min_resolved: int,
) -> str:
    """Render the cohort + category sections of REPORT.md."""
    md: list[str] = ["# AlphaNovo de novo peptide origin report\n", "## Cohort\n"]
    md.append("- 18 individuals, AlphaNovo DDA predictions\n")
    md.append(f"- {len(pep):,} (individual, peptide) rows total before filtering\n")
    md.append(f"- {pep['peptide'].nunique():,} unique peptide sequences across the cohort\n")

    md.append("\n## Origin categories\n")
    md.append(
        "Each peptide is exact-substring matched (with I=L equivalence) against the human "
        "UniProt reference proteome (Swiss-Prot canonical + isoforms + TrEMBL, 105 657 entries).\n"
    )
    md.append("Categories (priority high -> low):\n")
    md.append("- `canonical_ig_variable` - matches an Ig V/D/J germline entry (e.g. IGHV3-23)\n")
    md.append("- `canonical_ig_constant` - matches an Ig heavy/light constant region entry\n")
    md.append("- `canonical_ig_other`   - matches another Ig-related entry (e.g. JCHAIN)\n")
    md.append("- `canonical_other`      - matches a non-Ig canonical or isoform protein\n")
    md.append("- `non_canonical`        - no substring match anywhere in the human proteome\n")

    md.append("\n## Global (cohort-wide, unique peptides)\n")
    global_summ = cats["category"].value_counts()
    md.append("\n| Category | Unique peptides | % |\n|---|---:|---:|\n")
    for c, n in global_summ.items():
        md.append(f"| {c} | {n:,} | {n / len(cats) * 100:.2f}% |\n")

    md.append(f"\n## Per individual, at AlphaNovo score >= {hq_cutoff} (high-confidence PSMs)\n")
    md.append("\n| Ind | Total | non_canonical | canonical_other | Ig_var | Ig_const | Ig_other |\n")
    md.append("|---:|---:|---:|---:|---:|---:|---:|\n")
    for ind, row in hq.iterrows():
        md.append(
            f"| {ind} | {int(row.get('total', 0))} | {int(row.get('non_canonical', 0))} | "
            f"{int(row.get('canonical_other', 0))} | {int(row.get('canonical_ig_variable', 0))} | "
            f"{int(row.get('canonical_ig_constant', 0))} | {int(row.get('canonical_ig_other', 0))} |\n"
        )

    md.append("\n## Score-cutoff sweep (cohort totals)\n")
    md.append("\n| score>= | Total (ind,pep) | non_canonical | canonical_other | Ig_var | Ig_const |\n")
    md.append("|---:|---:|---:|---:|---:|---:|\n")
    for cutoff in SCORE_CUTOFFS:
        s = df[df["score"] >= cutoff]
        md.append(
            f"| {cutoff} | {len(s):,} | {(s['category'] == 'non_canonical').sum():,} | "
            f"{(s['category'] == 'canonical_other').sum():,} | {(s['category'] == 'canonical_ig_variable').sum():,} | "
            f"{(s['category'] == 'canonical_ig_constant').sum():,} |\n"
        )

    md.append("\n## Candidates for downstream BCR-repertoire matching\n")
    md.append(f"Filter: AlphaNovo score >= {hq_cutoff}, non_canonical, >= {min_resolved} resolved AA.\n")
    md.append(f"- Rows (individual, peptide): **{len(cand):,}**\n")
    md.append(f"- Unique peptide sequences: **{cand['peptide'].nunique():,}**\n")
    md.append("- Per individual: see `non_canonical_candidates.tsv`\n")
    md.append(
        f"- Median length: {cand['pep_len'].median():.0f} AA, range {cand['pep_len'].min()}-{cand['pep_len'].max()}\n"
    )

    md.append("\n## Notes & caveats\n")
    md.append("- AlphaNovo predicts a peptide for every spectrum; at low score, predictions are essentially noise.\n")
    md.append("- I/L isobaric ambiguity is collapsed during the proteome search.\n")
    md.append("- 'canonical_ig_variable' means germline V/J UniProt entries; SHM and CDR3 fall into `non_canonical`.\n")
    md.append("- Next step matches candidates against the same individual's BCR-seq V(D)J protein sequences.\n")
    return "".join(md)


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory (input and output)"),
    score_cutoff: float = typer.Option(DEFAULT_SCORE_CUTOFF, "--score-cutoff", help="High-confidence PSM score cutoff"),
) -> None:
    """Join predictions with categories and emit per-individual reports."""
    pep = pd.read_parquet(results_dir / "peptides_all.parquet")
    cats = pd.read_parquet(results_dir / "peptide_categories.parquet")
    df = pep.merge(cats[["peptide", "category", "n_hits", "example_hit"]], on="peptide", how="left")
    df["category"] = df["category"].fillna("non_canonical")
    df.to_parquet(results_dir / "peptides_classified.parquet", index=False)
    logger.info(f"Joined table: {len(df):,} rows ({df['individual'].nunique()} individuals)")

    rows = []
    for cutoff in SCORE_CUTOFFS:
        sub = df[df["score"] >= cutoff]
        for ind, g in sub.groupby("individual"):
            tot = len(g)
            for cat in CATEGORIES:
                n = int((g["category"] == cat).sum())
                rows.append(
                    {
                        "individual": ind,
                        "score_cutoff": cutoff,
                        "category": cat,
                        "n_peptides": n,
                        "pct": round(n / tot * 100, 2) if tot else 0.0,
                        "n_total_at_cutoff": tot,
                    }
                )
    pd.DataFrame(rows).to_csv(results_dir / "per_individual_by_cutoff.tsv", sep="\t", index=False)

    hq = df[df["score"] >= score_cutoff].groupby(["individual", "category"]).size().unstack(fill_value=0)
    hq["total"] = hq.sum(axis=1)
    hq.to_csv(results_dir / f"per_individual_score{score_cutoff}.tsv", sep="\t")

    resolved = resolved_lengths(df["peptide"], df["sequence_with_bags"])
    cand = df[
        (df["score"] >= score_cutoff) & (df["category"] == "non_canonical") & (resolved >= MIN_RESOLVED_LENGTH)
    ].sort_values(["individual", "score"], ascending=[True, False])
    cand[["individual", "peptide", "pep_len", "score", "peptide_mod", "prec_charge", "prec_mz", "spec_idx"]].to_csv(
        results_dir / "non_canonical_candidates.tsv", sep="\t", index=False
    )
    logger.info(
        f"Candidates (score>={score_cutoff}, non-canonical, resolved>={MIN_RESOLVED_LENGTH}): "
        f"{len(cand):,} (ind, peptide) rows; {cand['peptide'].nunique():,} unique peptides"
    )

    report = build_report(pep, df, cats, hq, cand, score_cutoff, MIN_RESOLVED_LENGTH)
    (results_dir / "REPORT.md").write_text(report, encoding="utf-8")
    logger.info(f"Report written to {results_dir / 'REPORT.md'}")


if __name__ == "__main__":
    app()
