"""Recall-vs-coverage curves (AA-level and peptide-level) for the scan-truth HLA-II datasets.

Sort predictions by confidence, sweep the threshold; coverage = fraction of labeled spectra retained
(top-k by score), recall = cumulative fraction of all labeled spectra correctly recovered. Rises to the
overall recall at coverage=1; steep early rise ⇒ confidence is informative. Two standalone panels.

``--deleaked`` renders the same curves on the train/test-deleaked ground truth: recall over the peptides
absent from every training-sequence list, i.e. the only subset on which "de novo" means inferred rather
than recalled.

    uv run python -m experiments.immunopeptidomics.hla_2.make_coverage_curves
    uv run python -m experiments.immunopeptidomics.hla_2.make_coverage_curves --deleaked
"""

import glob
import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer

from experiments.immunopeptidomics.shared import eval as ev
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS, IMMUNO, variant

try:
    from rapidfuzz.distance import Levenshtein

    def editd(a: str, b: str) -> int:
        """Levenshtein distance between two peptide strings."""
        return Levenshtein.distance(a, b)
except ImportError:
    editd = ev.edit_distance

OUTDIR = "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/hla_2/cross_dataset"

BENCH_LABELS = {"hla2_captan": "CAPTAn", "hla2_pxd6939": "PXD006939", "hla2_abelin": "Abelin"}


def datasets(*, deleaked: bool) -> tuple[list[tuple[str, str, str]], str]:
    """Curve inputs per dataset plus the shared output-name suffix.

    Parameters
    ----------
    deleaked : bool
        Whether to select the train/test-deleaked ground truth.

    Returns
    -------
    tuple[list[tuple[str, str, str]], str]
        ``([(label, prediction dir, ground-truth parquet)], name_suffix)``.
    """
    resolved = {key: variant(key, deleaked=deleaked) for key in BENCH_LABELS}
    rows = [
        (BENCH_LABELS[key], BENCHMARKS[key].pred_dirs["alphanovo"], gt_parquet)
        for key, (gt_parquet, _, _) in resolved.items()
    ]
    # Phulphagar timsTOF never got a ground truth built and is not in the registry, so it has no variant of
    # its own; the row stays so the panel picks the dataset up the day the parquet appears, and `curve`
    # returns None until then.
    rows.append(
        ("Phulphagar timsTOF", f"{IMMUNO}/timstof_bench/predictions", f"{IMMUNO}/timstof_bench/timstof_gt.parquet")
    )
    return rows, next(iter(resolved.values()))[2]


def curve(pred_dir: str, gt_parquet: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
    """Confidence-sorted coverage, peptide-recall and AA-recall arrays, or None when inputs are missing."""
    if not os.path.exists(gt_parquet) or not glob.glob(f"{pred_dir}/*_predictions.csv"):
        return None
    gt = pd.read_parquet(gt_parquet)
    gt["gt"] = gt["peptide_unmod"].map(ev.il)
    gt = gt.drop_duplicates(["rawbase", "scan"])[["rawbase", "scan", "gt"]]
    preds = ev.load_predictions(pred_dir)
    pep_col = next(c for c in preds.columns if "detokenized_unmodified" in c)
    preds = preds.rename(columns={"spec_idx": "scan"})
    if "beam_rank" in preds:
        preds = preds[preds["beam_rank"] == 0]
    preds["pred"] = preds[pep_col].map(ev.il)
    preds["score"] = pd.to_numeric(preds["score"], errors="coerce")
    m = preds.merge(gt, on=["rawbase", "scan"]).dropna(subset=["score"])
    if not len(m):
        return None
    m["exact"] = (m["pred"] == m["gt"]).astype(float)
    m["aa"] = [max(0.0, 1.0 - editd(p, g) / max(1, len(g))) for p, g in zip(m["pred"], m["gt"], strict=False)]
    m = m.sort_values("score", ascending=False).reset_index(drop=True)
    n = len(m)
    cov = np.arange(1, n + 1) / n
    pep = np.cumsum(m["exact"].to_numpy()) / n
    aa = np.cumsum(m["aa"].to_numpy()) / n
    idx = np.linspace(0, n - 1, min(n, 500)).astype(int)  # subsample for plotting
    return cov[idx], pep[idx], aa[idx], n


app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the peptide- and AA-recall-vs-coverage panels for one ground-truth variant."""
    os.makedirs(OUTDIR, exist_ok=True)
    rows, suffix = datasets(deleaked=deleaked)
    curves = {}
    for label, pred_dir, gt_parquet in rows:
        c = curve(pred_dir, gt_parquet)
        if c:
            curves[label] = c
            print(f"{label}: n={c[3]} | overall pep={c[1][-1]:.3f} aa={c[2][-1]:.3f}")
    for ylab, j, fname, title in [
        ("peptide recall", 1, f"panel_peptide_recall_vs_coverage{suffix}", "Peptide recall vs coverage"),
        ("AA recall", 2, f"panel_aa_recall_vs_coverage{suffix}", "AA recall vs coverage"),
    ]:
        fig, ax = plt.subplots(figsize=(6.5, 4.3))
        for label, c in curves.items():
            ax.plot(c[0], c[j], label=label, lw=2)
        ax.set_xlabel("coverage (fraction of labeled spectra, by confidence)")
        ax.set_ylabel(ylab)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(f"{OUTDIR}/{fname}.png", dpi=200, bbox_inches="tight")
        fig.savefig(f"{OUTDIR}/{fname}.pdf", bbox_inches="tight")
        plt.close(fig)
        print("  saved", fname)


if __name__ == "__main__":
    app()
