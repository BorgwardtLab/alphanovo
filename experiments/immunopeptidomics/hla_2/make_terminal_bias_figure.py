"""C-/N-terminal residue distribution of de novo HLA-II predictions (tryptic-bias check).

HLA-II ligands are NOT tryptic: their ragged ends reflect diverse extracellular proteases, so the
C-terminal residue distribution should look nothing like trypsin's K/R cleavage signature. A model
carrying a tryptic prior (trained mostly on tryptic data) will over-emit K/R at the C-terminus.

Every model is restricted to the Spectrum-Mill-labeled spectra (inner join on rawbase + spec_idx==scan,
the key eval.py uses), so all models are compared on the *same* real HLA-II spectra against the same
ground truth -- this removes the confound that AlphaNovo scored all ~6M MS2 while the external models
ran only on the ~0.7M MGF-exported subset. The K/R fraction is split into correct vs incorrect
predictions: incorrect predictions sit near the GT baseline for every model (models do not blindly
append K/R), so the aggregate K/R excess is driven mostly by tryptic-trained models disproportionately
*solving* the K/R-ending ligands (their correct-prediction subset is K/R-enriched).

Plain matplotlib data figure (default theme, not restyled). Login-node; no licensed tools.

``--deleaked`` restricts the labelled spectra to the train/test-deleaked ground truth: the peptides absent
from every training-sequence list, i.e. the only subset on which "de novo" means inferred rather than
recalled. The terminal-residue distributions are then read off the same models on that subset.

    uv run python -m experiments.immunopeptidomics.hla_2.make_terminal_bias_figure
    uv run python -m experiments.immunopeptidomics.hla_2.make_terminal_bias_figure --deleaked
"""

import glob
import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer

from experiments.immunopeptidomics.shared.deleak import variant

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
ALPHANOVO_DIR = f"{IMMUNO}/monoallelic_bench/predictions/captan"
EXT_DIR = f"{IMMUNO}/external_bench/captan/predictions"
OUTDIR = "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures/hla_2/captan"

PRED_COL = "peptide_prediction_detokenized_unmodified"
AA = list("ACDEFGHIKLMNPQRSTVWY")
STD = set(AA)
MIN_LEN, MAX_LEN = 9, 25  # canonical HLA-II range; matches binder_validation filtering

MODELS = [
    ("alphanovo", "AlphaNovo", "#1f77b4"),
    ("instanovoplus", "InstaNovo+", "#2ca02c"),
    ("instanovo", "InstaNovo", "#ff7f0e"),
    ("casanovo", "Casanovo", "#d62728"),
    ("modanovo", "Modanovo", "#9467bd"),
    ("primenovo", "π-PrimeNovo", "#17becf"),
]
GT_COLOR = "#333333"


def il(s: pd.Series) -> pd.Series:
    return s.astype(str).str.upper().str.replace("I", "L")


def is_valid(seqs: pd.Series) -> pd.Series:
    """Boolean mask: standard-AA-only peptides within the HLA-II length window."""
    s = seqs.astype(str).str.upper()
    return s.str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+") & s.str.len().between(MIN_LEN, MAX_LEN)


def cterm_freqs(seqs: pd.Series) -> pd.Series:
    c = seqs.str.upper().str[-1].value_counts()
    return (c / c.sum()).reindex(AA, fill_value=0.0)


def nterm_freqs(seqs: pd.Series) -> pd.Series:
    n = seqs.str.upper().str[0].value_counts()
    return (n / n.sum()).reindex(AA, fill_value=0.0)


def load_model(key: str) -> pd.DataFrame:
    """Top-beam predictions with columns rawbase, scan, pep. rawbase/scan match GT."""
    directory = ALPHANOVO_DIR if key == "alphanovo" else f"{EXT_DIR}/{key}"
    frames = []
    for f in glob.glob(f"{directory}/*_predictions.csv"):
        d = pd.read_csv(f, usecols=lambda c: c in (PRED_COL, "spec_idx", "beam_rank"))
        if "beam_rank" in d:
            d = d[d["beam_rank"] == 0]
        d = d.rename(columns={"spec_idx": "scan", PRED_COL: "pep"})
        d["rawbase"] = os.path.basename(f)[: -len("_predictions.csv")]
        frames.append(d[["rawbase", "scan", "pep"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["rawbase", "scan", "pep"])


app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(  # noqa: PLR0915
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the CAPTAn terminal-residue panels for one ground-truth variant."""
    os.makedirs(OUTDIR, exist_ok=True)
    gt_parquet, _, suffix = variant("hla2_captan", deleaked=deleaked)
    gt = pd.read_parquet(gt_parquet, columns=["rawbase", "scan", "peptide_unmod"])
    gt = gt.drop_duplicates(["rawbase", "scan"])
    gt["gt_il"] = il(gt["peptide_unmod"])

    gt_valid = gt.loc[is_valid(gt["peptide_unmod"]), "peptide_unmod"]
    gt_c, gt_n = cterm_freqs(gt_valid), nterm_freqs(gt_valid)
    gt_kr = gt_c[["K", "R"]].sum()

    cfreqs, nfreqs = {"GT": gt_c}, {"GT": gt_n}
    kr_split = {}  # label -> (kr_correct, kr_wrong, kr_all, frac_correct)
    print(f"{'model':14s} {'n_labeled':>10s}  {'exact':>6s}  {'KR_all':>6s}  {'KR_correct':>10s}  {'KR_wrong':>8s}")
    for key, label, _ in MODELS:
        p = load_model(key)
        if p.empty:
            continue
        m = p.merge(gt[["rawbase", "scan", "gt_il"]], on=["rawbase", "scan"], how="inner")
        m = m[is_valid(m["pep"])].copy()
        if m.empty:
            continue
        m["pep"] = m["pep"].str.upper()
        m["exact"] = il(m["pep"]) == m["gt_il"]
        cfreqs[label], nfreqs[label] = cterm_freqs(m["pep"]), nterm_freqs(m["pep"])

        last = m["pep"].str[-1]
        kr = last.isin(["K", "R"])
        kr_all = kr.mean()
        kr_correct = kr[m["exact"]].mean() if m["exact"].any() else float("nan")
        kr_wrong = kr[~m["exact"]].mean() if (~m["exact"]).any() else float("nan")
        kr_split[label] = (kr_correct, kr_wrong, kr_all, m["exact"].mean())
        print(
            f"{label:14s} {len(m):>10,d}  {m['exact'].mean():>6.3f}  {kr_all:>6.3f}  "
            f"{kr_correct:>10.3f}  {kr_wrong:>8.3f}"
        )
    print(f"{'GT':14s} {len(gt_valid):>10,d}  {1.0:>6.3f}  {gt_kr:>6.3f}       (reference)")

    for f in list(cfreqs.values()) + list(nfreqs.values()):
        assert abs(f.sum() - 1.0) < 1e-6

    labels = ["GT"] + [lbl for _, lbl, _ in MODELS if lbl in cfreqs]
    model_labels = [lbl for lbl in labels if lbl != "GT"]
    colors = {"GT": GT_COLOR, **{lbl: c for _, lbl, c in MODELS}}
    order = gt_c.sort_values(ascending=False).index.tolist()

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[2.3, 1.0], hspace=0.34, wspace=0.2)
    ax_c = fig.add_subplot(gs[0, :])
    ax_n = fig.add_subplot(gs[1, 0])
    ax_kr = fig.add_subplot(gs[1, 1])

    x = np.arange(len(order))
    w = 0.8 / len(labels)

    def grouped(ax: plt.Axes, freqs: dict, xlabel: str, title: str) -> None:
        for j, lbl in enumerate(labels):
            ax.bar(x + j * w, freqs[lbl].reindex(order).values, w, label=lbl, color=colors[lbl], edgecolor="none")
        ax.set_xticks(x + w * (len(labels) - 1) / 2)
        ax.set_xticklabels(order)
        ax.set_ylabel("fraction of peptides")
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        for res in ("K", "R"):
            ax.axvspan(order.index(res) - 0.5, order.index(res) + 0.5, color="#bf616a", alpha=0.08, zorder=0)

    grouped(
        ax_c,
        cfreqs,
        "C-terminal residue (ordered by ground-truth usage)",
        "C-terminal residue distribution on labeled CAPTAn HLA-II spectra",
    )
    ax_c.legend(ncol=2, fontsize=9)
    grouped(ax_n, nfreqs, "N-terminal residue (control: not constrained by trypsin)", "N-terminal residue distribution")

    # K/R fraction split by correct vs incorrect prediction
    y = np.arange(len(model_labels))
    kr_c = [kr_split[lbl][0] for lbl in model_labels]
    kr_w = [kr_split[lbl][1] for lbl in model_labels]
    ax_kr.barh(y - 0.2, kr_c, 0.38, color=[colors[lbl] for lbl in model_labels], alpha=0.55, label="correct")
    ax_kr.barh(y + 0.2, kr_w, 0.38, color=[colors[lbl] for lbl in model_labels], label="incorrect")
    ax_kr.set_yticks(y)
    ax_kr.set_yticklabels(model_labels)
    ax_kr.invert_yaxis()
    ax_kr.axvline(gt_kr, ls="--", color=GT_COLOR, lw=1.2)
    ax_kr.text(gt_kr, len(model_labels) - 0.3, f" GT {gt_kr:.2f}", color=GT_COLOR, fontsize=9, va="top")
    ax_kr.set_xlabel("fraction ending in K or R")
    ax_kr.set_title("Tryptic C-terminus (K/R): correct vs incorrect", fontweight="bold")
    ax_kr.grid(axis="x", alpha=0.3)
    ax_kr.legend(fontsize=8, loc="lower right")
    for i in range(len(model_labels)):
        ax_kr.text(kr_w[i] + 0.01, i + 0.2, f"{kr_w[i]:.2f}", va="center", fontsize=8)

    fig.savefig(f"{OUTDIR}/panel_captan_terminal_bias{suffix}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{OUTDIR}/panel_captan_terminal_bias{suffix}.pdf", bbox_inches="tight")
    plt.close(fig)

    table = pd.DataFrame({lbl: cfreqs[lbl].reindex(AA) for lbl in labels}).T
    table.insert(0, "C_KR", [cfreqs[lbl][["K", "R"]].sum() for lbl in labels])
    table.to_csv(f"{OUTDIR}/captan_terminal_freqs{suffix}.csv")
    print(f"\nsaved panel_captan_terminal_bias{suffix}.{{png,pdf}} + captan_terminal_freqs{suffix}.csv to {OUTDIR}")


if __name__ == "__main__":
    app()
