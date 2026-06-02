"""Hierarchical origin breakdown of all AlphaNovo score >= 0.9 peptides.

Every (individual, peptide) row is placed into a six-level hierarchy by the
evidence stack: UniProt match -> Ig subclass; or de novo -> BCR-seq support ->
BLAST verdict -> CDR/FWR location. Rendered as sunburst / icicle / treemap /
sankey plus a static tree, with leaf counts in ``origin_tree_counts.tsv``.

Pipeline
--------
::

    results/peptides_classified.parquet + results/05_bcr_matches/* + results/06_blast/* + results/cdr_overlap.tsv
           |
           v
    results/origin_tree_counts.tsv
    results/figures/fig_origin_{sunburst,icicle,treemap,sankey,tree_static}.{png,html}
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import typer
from bcr import il
from loguru import logger
from plasma_bcr_data import BCR_MATCH_DIR, BLAST_DIR, DEFAULT_MIN_LEN, DEFAULT_SCORE_CUTOFF, FIGURES_DIR, RESULTS_DIR

app = typer.Typer(add_completion=False)

LEAF_PATH_COLS = ("level2", "level3", "level4", "level5")
LEVEL_PALETTE = {
    "Canonical (UniProt human)": "#d84315",
    "Non-canonical (de novo)": "#1565c0",
    "Non-Ig canonical": "#ef6c00",
    "Ig V germline": "#bf360c",
    "Ig constant": "#ad1457",
    "Ig other (JCHAIN/PIGR/...)": "#6a1b9a",
    "BCR-supported: individual-specific": "#2e7d32",
    "BCR-supported: public (own + others)": "#37474f",
    "Only in other individuals' BCR": "#546e7a",
    "No BCR-seq evidence (truly unknown)": "#90a4ae",
    "BLAST validated (Ig)": "#1b5e20",
    "BLAST contradicted (non-Ig hit)": "#b71c1c",
    "BLAST ambiguous": "#827717",
    "BLAST pending": "#4e342e",
    "Not submitted (length < 9)": "#8d6e63",
    "in CDR1/2/3": "#2e7d32",
    "framework only": "#558b2f",
}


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


def static_tree_plot(counts: pd.DataFrame, total: int, outpath: Path, score_cutoff: float) -> None:
    """Render a horizontal hierarchical tree of the leaf counts."""
    paths = [(tuple(v for c in LEAF_PATH_COLS if (v := r[c])), int(r["n_rows"])) for _, r in counts.iterrows()]
    leaves = sorted(paths, key=lambda p: (p[0][:2], -p[1]))
    leaf_y = {chain: -i for i, (chain, _) in enumerate(leaves)}

    all_nodes: dict[tuple, list[float]] = {}
    all_node_size: dict[tuple, int] = {}
    for chain, n in leaves:
        for d in range(1, len(chain) + 1):
            pref = chain[:d]
            all_nodes.setdefault(pref, []).append(leaf_y[chain])
            all_node_size[pref] = all_node_size.get(pref, 0) + n
    root: tuple = ()
    all_nodes[root] = [leaf_y[c] for c, _ in leaves]
    all_node_size[root] = sum(n for _, n in leaves)

    node_xy: dict[tuple, tuple[float, float]] = {root: (0, sum(all_nodes[root]) / len(all_nodes[root]))}
    for pref in sorted(all_nodes, key=len):
        if pref != root:
            node_xy[pref] = (len(pref) * 4.2, sum(all_nodes[pref]) / len(all_nodes[pref]))

    fig, ax = plt.subplots(figsize=(14, 8))
    for pref, (x1, y1) in node_xy.items():
        if pref != root and pref[:-1] in node_xy:
            x0, y0 = node_xy[pref[:-1]]
            ax.plot([x0 + 0.05, x1 - 0.05], [y0, y1], color="#888", linewidth=0.8, zorder=1)
    for pref, (x, y) in node_xy.items():
        n = all_node_size[pref]
        label = pref[-1] if pref else f"All score>={score_cutoff} peptides"
        w = 1.0 + min(2.5, 0.45 * math.log10(n + 1))
        color = LEVEL_PALETTE.get(label, "#607d8b") if pref else "#0d47a1"
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (x - w / 2, y - 0.35),
                w,
                0.7,
                boxstyle="round,pad=0.05",
                facecolor=color,
                edgecolor="black",
                linewidth=0.6,
                alpha=0.9,
                zorder=2,
            )
        )
        ax.text(
            x,
            y,
            f"{label}\n{n:,} ({n / total * 100:.2f}%)",
            ha="center",
            va="center",
            fontsize=7.0 if pref else 8.5,
            color="white",
            zorder=3,
            fontweight="bold" if pref == () else "normal",
        )
    ax.set_xlim(-1.5, max(p[0] for p in node_xy.values()) + 2.5)
    ax.set_ylim(min(p[1] for p in node_xy.values()) - 1.5, max(p[1] for p in node_xy.values()) + 1.5)
    ax.set_axis_off()
    ax.set_title(f"Origin tree of score >= {score_cutoff} peptides (total {total:,} rows)", fontsize=11)
    fig.tight_layout()
    fig.savefig(outpath, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"saved {outpath}")


def build_plotly_nodes(counts: pd.DataFrame, root_label: str) -> tuple[list[str], list[str], list[str], list[int]]:
    """Build plotly (ids, labels, parents, values) arrays from the leaf counts."""
    nodes: dict[str, dict] = {root_label: {"label": root_label, "parent": "", "value": 0}}
    for _, r in counts.iterrows():
        chain = [root_label] + [r[col] for col in LEAF_PATH_COLS if r[col]]
        for i in range(len(chain)):
            node = " | ".join(chain[: i + 1])
            nodes.setdefault(node, {"label": chain[i], "parent": " | ".join(chain[:i]) if i > 0 else "", "value": 0})
            nodes[node]["value"] += int(r["n_rows"])
    ids = list(nodes)
    return ids, [nodes[n]["label"] for n in ids], [nodes[n]["parent"] for n in ids], [nodes[n]["value"] for n in ids]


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
    min_len: int = typer.Option(DEFAULT_MIN_LEN, "--min-len", help="Minimum peptide length"),
) -> None:
    """Build the origin-hierarchy figures and origin_tree_counts.tsv."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(results_dir / "peptides_classified.parquet")
    df = df[(df["score"] >= score_cutoff) & (df["pep_len"] >= min_len)].copy()
    df["peptide_il"] = df["peptide"].map(il)
    # Collapse I/L variants so every unit is a distinct (individual, peptide_il).
    df = df.drop_duplicates(["individual", "peptide_il"]).reset_index(drop=True)
    logger.info(f"  {len(df):,} distinct (individual, peptide_il) rows")

    h = classify_rows(df, score_cutoff)
    logger.info(f"\n{h['level2'].value_counts().to_string()}")
    counts = h.groupby(list(LEAF_PATH_COLS)).size().reset_index(name="n_rows")
    counts.to_csv(results_dir / "origin_tree_counts.tsv", sep="\t", index=False)

    total = len(h)
    static_tree_plot(counts, total, figures_dir / "fig_origin_tree_static.png", score_cutoff)

    root_label = f"All score>={score_cutoff} peptides\n(n={total:,})"
    ids, labels, parents, values = build_plotly_nodes(counts, root_label)
    common = {"ids": ids, "labels": labels, "parents": parents, "values": values, "branchvalues": "total"}
    _write_fig(
        go.Figure(go.Sunburst(**common, insidetextorientation="radial")),
        figures_dir / "fig_origin_sunburst.html",
        figures_dir / "fig_origin_sunburst.png",
    )
    _write_fig(
        go.Figure(go.Icicle(**common, textinfo="label+value+percent parent", tiling={"orientation": "h"})),
        figures_dir / "fig_origin_icicle.html",
        figures_dir / "fig_origin_icicle.png",
    )
    _write_fig(
        go.Figure(go.Treemap(**common, textinfo="label+value+percent parent")),
        figures_dir / "fig_origin_treemap.html",
        figures_dir / "fig_origin_treemap.png",
    )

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
