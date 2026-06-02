"""Classify which FR/CDR region(s) each validated BCR-V peptide spans.

For every validated peptide the matched AIRR record is looked up, a per-position
FR/CDR label array is built, and the peptide is located within it.

Pipeline
--------
::

    results/validated_candidates.tsv  +  results/05_bcr_matches/peptides_for_blast.tsv
           |
           v
    results/cdr_overlap.tsv
    results/cdr_overlap_summary.tsv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer
from bcr import REGIONS, peptide_region_class, region_labels
from loguru import logger
from plasma_bcr_data import BCR_MATCH_DIR, RESULTS_DIR, load_productive_airr

app = typer.Typer(add_completion=False)

AIRR_COLS = ["sequence_id", "sequence_alignment_aa", *[f"{r}_aa" for r in REGIONS]]


def airr_lookup(ind: int) -> dict[str, dict]:
    """Return ``sequence_id -> record`` for an individual's productive records."""
    df = load_productive_airr(ind, usecols=[*AIRR_COLS, "productive"])
    return df.set_index("sequence_id").to_dict("index")


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory (input and output)"),
) -> None:
    """Annotate validated peptides with their FR/CDR region membership."""
    val = pd.read_csv(results_dir / "validated_candidates.tsv", sep="\t")
    matches = pd.read_csv(BCR_MATCH_DIR / "peptides_for_blast.tsv", sep="\t")[
        ["individual", "peptide", "peptide_il", "sequence_id"]
    ]
    joined = val.merge(matches, on=["individual", "peptide"], how="left")

    rows = []
    cache: dict[int, dict] = {}
    for _, r in joined.iterrows():
        ind = int(r["individual"])
        if ind not in cache:
            cache[ind] = airr_lookup(ind)
        rec = cache[ind].get(r["sequence_id"])
        base = {
            **r.to_dict(),
            "in_any_cdr": False,
            "in_cdr1": False,
            "in_cdr2": False,
            "in_cdr3": False,
            "framework_only": False,
        }
        if rec is None:
            rows.append({**base, "regions": "no_record"})
            continue
        seq, labels = region_labels(rec)
        cls = peptide_region_class(r["peptide"], seq, labels)
        rows.append({**base, "regions": "not_found"} if cls is None else {**r.to_dict(), **cls})

    out = pd.DataFrame(rows)
    out.to_csv(results_dir / "cdr_overlap.tsv", sep="\t", index=False)

    n = len(out)
    n_any_cdr = int(out["in_any_cdr"].sum())
    summ = pd.DataFrame(
        [
            {"category": "any_hypervariable_CDR", "n_peptides": n_any_cdr, "pct": round(n_any_cdr / n * 100, 1)},
            {
                "category": "  in_CDR1",
                "n_peptides": int(out["in_cdr1"].sum()),
                "pct": round(out["in_cdr1"].sum() / n * 100, 1),
            },
            {
                "category": "  in_CDR2",
                "n_peptides": int(out["in_cdr2"].sum()),
                "pct": round(out["in_cdr2"].sum() / n * 100, 1),
            },
            {
                "category": "  in_CDR3 (highly variable)",
                "n_peptides": int(out["in_cdr3"].sum()),
                "pct": round(out["in_cdr3"].sum() / n * 100, 1),
            },
            {
                "category": "framework_only",
                "n_peptides": int(out["framework_only"].sum()),
                "pct": round(out["framework_only"].sum() / n * 100, 1),
            },
            {
                "category": "no_record / not_found",
                "n_peptides": int(((~out["in_any_cdr"]) & (~out["framework_only"])).sum()),
                "pct": round(((~out["in_any_cdr"]) & (~out["framework_only"])).sum() / n * 100, 1),
            },
            {"category": "TOTAL", "n_peptides": n, "pct": 100.0},
        ]
    )
    summ.to_csv(results_dir / "cdr_overlap_summary.tsv", sep="\t", index=False)
    logger.info(f"Total validated peptides: {n}\n{summ.to_string(index=False)}")

    by_locus = (
        out.groupby("locus")
        .agg(n=("peptide", "count"), in_cdr=("in_any_cdr", "sum"), in_cdr3=("in_cdr3", "sum"))
        .reset_index()
    )
    logger.info(f"By locus:\n{by_locus.to_string(index=False)}")


if __name__ == "__main__":
    app()
