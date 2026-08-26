"""Hierarchical origin breakdown of all AlphaNovo score >= 0.9 peptides.

Every (individual, peptide) row is placed into a six-level hierarchy by the
evidence stack: UniProt match -> Ig subclass; or de novo -> BCR-seq support ->
BLAST verdict -> CDR/FWR location. Rendered as a single sankey of where each
peptide hit comes from, with leaf counts in ``origin_tree_counts.tsv``.

Pipeline
--------
::

    results/peptides_classified.parquet + results/05_bcr_matches/* + results/06_blast/* + results/cdr_overlap.tsv
           |
           v
    results/origin_tree_counts.tsv
    results/figures/fig_origin_sankey.{png,html}
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import typer
from bcr import il
from loguru import logger
from plasma_bcr_data import (
    BCR_MATCH_DIR,
    BLAST_DIR,
    DEFAULT_SCORE_CUTOFF,
    FIGURES_DIR,
    MIN_RESOLVED_LENGTH,
    RESULTS_DIR,
    resolved_lengths,
)

app = typer.Typer(add_completion=False)

LEAF_PATH_COLS = ("level2", "level3", "level4", "level5")


def classify_rows(df: pd.DataFrame, score_cutoff: float) -> pd.DataFrame:
    """Assign the six-level origin hierarchy to each (individual, peptide) row."""
    matches = pd.read_csv(BCR_MATCH_DIR / "peptide_matches.tsv", sep="\t")
    matches["peptide_il"] = matches["peptide"].map(il)
    own_hits_set = set(zip(matches["individual"].astype(int), matches["peptide_il"]))

    cross = pd.read_csv(BCR_MATCH_DIR / "cross_individual_hits.tsv", sep="\t")
    cross["peptide_il"] = cross["peptide"].map(il)
    cross_owner_pep = set(zip(cross["peptide_owner"].astype(int), cross["peptide_il"]))
    bcr_found_pep_il = set(matches["peptide_il"]) | set(cross["peptide_il"])

    blast = pd.read_csv(BLAST_DIR / "blast_summary.tsv", sep="\t")
    blast["peptide_il"] = blast["peptide"].map(il)
    blast_outcome = dict(zip(blast["peptide_il"], blast["validation"]))

    cdr_df = pd.read_csv(RESULTS_DIR / "cdr_overlap.tsv", sep="\t")
    cdr_df["peptide_il"] = cdr_df["peptide"].map(il)
    region_class: dict[tuple[int, str], str] = {}
    for _, r in cdr_df.iterrows():
        key = (int(r["individual"]), r["peptide_il"])
        region_class[key] = (
            "hypervariable_CDR" if r["in_any_cdr"] else "framework_only" if r["framework_only"] else "uncertain"
        )

    rows = []
    for _, r in df.iterrows():
        ind, pep_il, cat, pep_len = int(r["individual"]), r["peptide_il"], r["category"], int(r["pep_len"])
        level3 = level4 = level5 = ""
        if cat == "non_canonical":
            level2 = "Non-canonical (de novo)"
            in_own = (ind, pep_il) in own_hits_set
            in_others = (ind, pep_il) in cross_owner_pep
            if in_own and not in_others:
                level3 = "BCR-supported: individual-specific"
                outcome = blast_outcome.get(pep_il)
                if outcome == "ig_match_only":
                    level4 = "BLAST validated (Ig)"
                    region = region_class.get((ind, pep_il), "uncertain")
                    level5 = (
                        "in CDR1/2/3"
                        if region == "hypervariable_CDR"
                        else "framework only"
                        if region == "framework_only"
                        else "region uncertain"
                    )
                elif outcome == "non_ig_full_match":
                    level4 = "BLAST contradicted (non-Ig hit)"
                elif outcome == "no_full_match_no_ig":
                    level4 = "BLAST ambiguous"
                elif pep_len >= 9:
                    level4 = "BLAST pending"
                else:
                    level4 = "Not submitted (length < 9)"
            elif in_own and in_others:
                level3 = "BCR-supported: public (own + others)"
            elif (not in_own) and pep_il in bcr_found_pep_il:
                level3 = "Only in other individuals' BCR"
            else:
                level3 = "No BCR-seq evidence (truly unknown)"
        else:
            level2 = "Canonical (UniProt human)"
            level3 = {
                "canonical_ig_variable": "Ig V germline",
                "canonical_ig_constant": "Ig constant",
                "canonical_ig_other": "Ig other (JCHAIN/PIGR/...)",
            }.get(cat, "Non-Ig canonical")
        rows.append(
            {
                "individual": ind,
                "peptide": r["peptide"],
                "level2": level2,
                "level3": level3,
                "level4": level4,
                "level5": level5,
            }
        )
    return pd.DataFrame(rows)


def _write_fig(fig: go.Figure, html_path: Path, png_path: Path) -> None:
    """Write a plotly figure to HTML, and to PNG when an image backend exists."""
    fig.write_html(html_path)
    try:
        fig.write_image(png_path, scale=2)
        logger.info(f"saved {html_path.name} + {png_path.name}")
    except Exception as e:  # noqa: BLE001 - PNG export needs kaleido; HTML is always written
        logger.warning(f"PNG export failed for {png_path.name} ({e}); HTML still saved")


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory"),
    figures_dir: Path = typer.Option(FIGURES_DIR, "--figures-dir", help="Output figures directory"),
    score_cutoff: float = typer.Option(DEFAULT_SCORE_CUTOFF, "--score-cutoff", help="Score cutoff"),
) -> None:
    """Build the origin sankey and origin_tree_counts.tsv."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(results_dir / "peptides_classified.parquet")
    resolved = resolved_lengths(df["peptide"], df["sequence_with_bags"])
    df = df[(df["score"] >= score_cutoff) & (resolved >= MIN_RESOLVED_LENGTH)].copy()
    df["peptide_il"] = df["peptide"].map(il)
    # Collapse I/L variants so every unit is a distinct (individual, peptide_il).
    df = df.drop_duplicates(["individual", "peptide_il"]).reset_index(drop=True)
    logger.info(f"  {len(df):,} distinct (individual, peptide_il) rows")

    h = classify_rows(df, score_cutoff)
    logger.info(f"\n{h['level2'].value_counts().to_string()}")
    counts = h.groupby(list(LEAF_PATH_COLS)).size().reset_index(name="n_rows")
    counts.to_csv(results_dir / "origin_tree_counts.tsv", sep="\t", index=False)

    node_labels = ["All peptides"]
    for level in LEAF_PATH_COLS:
        for v in h[level].unique():
            if v and v not in node_labels:
                node_labels.append(v)
    node_index = {n: i for i, n in enumerate(node_labels)}
    sources, targets, vals = [], [], []
    for k, v in h.groupby("level2").size().items():
        sources.append(node_index["All peptides"])
        targets.append(node_index[k])
        vals.append(int(v))
    for cols in (["level2", "level3"], ["level3", "level4"], ["level4", "level5"]):
        sub = h[h[cols[1]] != ""] if cols[1] != "level3" else h
        for (a, b), v in sub.groupby(cols).size().items():
            if a and b:
                sources.append(node_index[a])
                targets.append(node_index[b])
                vals.append(int(v))
    sk = go.Figure(
        go.Sankey(
            node={"label": node_labels, "pad": 18, "thickness": 18, "line": {"color": "#333", "width": 0.4}},
            link={"source": sources, "target": targets, "value": vals},
        )
    )
    _write_fig(sk, figures_dir / "fig_origin_sankey.html", figures_dir / "fig_origin_sankey.png")


if __name__ == "__main__":
    app()
