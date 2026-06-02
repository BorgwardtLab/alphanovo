"""Visualise validated BCR-V peptides as tracks aligned to their V(D)J reads.

Each track shows a matched read's FR/CDR regions (colour-coded) with the
validated peptide outlined; a density panel shows peptide centre positions.

Pipeline
--------
::

    results/validated_candidates.tsv  +  igblast/sample_S*/airr.tsv
           |
           v
    results/figures/fig_tracks_{IGH,IGK,IGL,CDR3}.png
    results/figures/fig_position_density.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
import typer
from bcr import REGIONS, locate_peptide, region_spans
from loguru import logger
from plasma_bcr_data import BCR_MATCH_DIR, FIGURES_DIR, RESULTS_DIR, load_productive_airr

app = typer.Typer(add_completion=False)

COLORS = {
    "fwr1": "#cfd8dc",
    "fwr2": "#b0bec5",
    "fwr3": "#90a4ae",
    "fwr4": "#78909c",
    "cdr1": "#fdd835",
    "cdr2": "#fb8c00",
    "cdr3": "#e53935",
}
AIRR_COLS = ["sequence_id", "sequence_alignment_aa", *[f"{r}_aa" for r in REGIONS]]


def track_plot(rows: list[dict], title: str, outpath: Path, max_tracks: int = 60) -> None:
    """Draw aligned peptide tracks with FR/CDR region bands."""
    if len(rows) > max_tracks:
        rows = sorted(rows, key=lambda r: (r["v_call"], r["peptide"]))[:max_tracks]
    n = len(rows)
    max_len = max((len(r["seq"]) for r in rows), default=0)
    if max_len == 0:
        logger.warning(f"no usable rows for {title}")
        return
    fig, ax = plt.subplots(figsize=(11.5, max(3.5, 0.18 * n + 1.5)))
    for i, r in enumerate(rows):
        y = n - 1 - i
        for s, e, region in r["spans"]:
            ax.add_patch(mpatches.Rectangle((s, y - 0.32), e - s, 0.64, facecolor=COLORS[region], edgecolor="none"))
        ax.add_patch(
            mpatches.Rectangle((0, y - 0.34), len(r["seq"]), 0.68, facecolor="none", edgecolor="#444", linewidth=0.4)
        )
        ax.add_patch(
            mpatches.Rectangle(
                (r["pep_start"], y - 0.42),
                r["pep_end"] - r["pep_start"],
                0.84,
                facecolor="none",
                edgecolor="#0d47a1",
                linewidth=1.8,
            )
        )
        lab = f"Ind{int(r['individual']):>2} | {r['peptide'][:20]:<20} | {str(r['v_call']).split('*')[0][:14]}"
        ax.text(-2, y, lab, ha="right", va="center", fontsize=6.5, family="monospace")
    ax.set_xlim(-1, max_len + 1)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_yticks([])
    ax.set_xlabel("AA position along V..J alignment", fontsize=9)
    ax.set_title(title, fontsize=11)
    handles = [mpatches.Patch(color=COLORS[r], label=r.upper()) for r in REGIONS]
    handles.append(mpatches.Patch(facecolor="none", edgecolor="#0d47a1", linewidth=1.8, label="validated peptide"))
    ax.legend(handles=handles, loc="upper right", fontsize=7, ncols=4, frameon=False)
    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)
    logger.info(f"saved {outpath} ({n} tracks)")


def density_plot(all_rows: list[dict], outpath: Path) -> None:
    """Plot the distribution of peptide centre positions along V..J, by locus."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for locus, color in [("IGH", "#1976d2"), ("IGK", "#388e3c"), ("IGL", "#e64a19")]:
        sub = [r for r in all_rows if r["locus"] == locus]
        if not sub:
            continue
        centres = [(r["pep_start"] + r["pep_end"]) / 2 / len(r["seq"]) for r in sub]
        ax.hist(
            centres,
            bins=40,
            range=(0, 1),
            alpha=0.5,
            color=color,
            label=f"{locus} (n={len(sub)})",
            edgecolor="white",
            linewidth=0.6,
        )
    ax.set_xlabel("Relative position along V..J alignment (0 = start of V leader, 1 = end of J)")
    ax.set_ylabel("Validated peptide count")
    ax.set_title("Validated BCR-V peptide centre positions, by locus")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)
    logger.info(f"saved {outpath}")


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory"),
    figures_dir: Path = typer.Option(FIGURES_DIR, "--figures-dir", help="Output figures directory"),
) -> None:
    """Render the validated-peptide track and position-density figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    val = pd.read_csv(results_dir / "validated_candidates.tsv", sep="\t")
    matches = pd.read_csv(BCR_MATCH_DIR / "peptides_for_blast.tsv", sep="\t")[["individual", "peptide", "sequence_id"]]
    df = val.merge(matches, on=["individual", "peptide"], how="left")

    logger.info("Loading AIRR records...")
    airr = {
        int(ind): load_productive_airr(int(ind), usecols=AIRR_COLS).set_index("sequence_id")
        for ind in df["individual"].unique()
    }

    rows = []
    for _, r in df.iterrows():
        ind, sid = int(r["individual"]), r["sequence_id"]
        if sid not in airr[ind].index:
            continue
        rec = airr[ind].loc[sid]
        if isinstance(rec, pd.DataFrame):
            rec = rec.iloc[0]
        pos = locate_peptide(r["peptide"], rec["sequence_alignment_aa"])
        if pos is None:
            continue
        rows.append(
            {
                "individual": ind,
                "peptide": r["peptide"],
                "locus": r["locus"],
                "v_call": r["v_call"],
                "seq": rec["sequence_alignment_aa"],
                "spans": region_spans(rec),
                "pep_start": pos[0],
                "pep_end": pos[1],
            }
        )
    logger.info(f"Annotatable peptides: {len(rows)}")

    for loc in ("IGH", "IGK", "IGL"):
        sub = [r for r in rows if r["locus"] == loc]
        track_plot(
            sub,
            f"Validated BCR-V peptides aligned to V(D)J - {loc} (n={len(sub)})",
            figures_dir / f"fig_tracks_{loc}.png",
            max_tracks=60,
        )

    cdr3 = [
        r
        for r in rows
        if any(region == "cdr3" and not (r["pep_end"] <= s or r["pep_start"] >= e) for s, e, region in r["spans"])
    ]
    track_plot(
        cdr3, f"Validated peptides spanning CDR3 (n={len(cdr3)})", figures_dir / "fig_tracks_CDR3.png", max_tracks=80
    )
    density_plot(rows, figures_dir / "fig_position_density.png")


if __name__ == "__main__":
    app()
