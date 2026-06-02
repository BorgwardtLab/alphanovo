"""Peptide-recovery curves for the observed-mz ablation.

Parses every prediction CSV under the fan-out base once (cached to a pickle so
re-plots are instant), then emits, per scope (metaptcm / nine-species / ALL):

* recovery vs raw confidence threshold        (recovery_<scope>_exact.png)
* recovery vs mass-equivalent threshold       (recovery_<scope>_masseq.png)
* recovery vs min-max NORMALIZED score [0,1]   (recovery_<scope>_normthresh.png)
* recovery vs COVERAGE (top-fraction kept)      (recovery_<scope>_coverage.png)

The coverage curve is the scale-free, cross-mode-comparable view: each mode is
ranked by its own confidence and we sweep the fraction of spectra retained.
"""

from __future__ import annotations

import glob
import os
import pickle

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from alphanovo.tokenizers import Alphabet

BASE = os.environ.get(
    "ABLATION_OUTPUT",
    "/fs/pool/pool-mann-borgwardt/alphanovo/inference/isolation_window_ablation/observed_fanout",
)
FIG = os.path.join(BASE, "figures")
CACHE = os.path.join(BASE, "parse_cache.pkl")
MODES = ["no_penalty", "ppm", "window"]
STYLE = {"no_penalty": ("#555555", "--"), "ppm": ("#d1495b", "-"), "window": ("#2e86ab", "-")}
SCOPES = {"metaptcm": "/metaptcm_v08_observed/", "ninespecies": "/ninespecies_filtered_observed/", "ALL": "/"}

AB = Alphabet()
SPECIAL = set(AB.special_indices)
MEQ = AB.mass_equivalences_idx

Cache = dict[str, tuple[str, np.ndarray, np.ndarray, np.ndarray]]


def _ids(s: str) -> np.ndarray:
    inner = s[s.index("[") + 1 : s.rindex("]")]
    return np.fromstring(inner, dtype=int, sep=",") if inner.strip() else np.empty(0, int)


def _clean(ids: np.ndarray, *, mass_equiv: bool) -> tuple[int, ...]:
    if mass_equiv:
        return tuple(MEQ.get(int(x), int(x)) for x in ids if x not in SPECIAL)
    return tuple(int(x) for x in ids if x not in SPECIAL)


def parse_file(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    scores = df["score"].to_numpy(dtype=float)
    ce = np.empty(len(df), bool)
    cm = np.empty(len(df), bool)
    for i, (tr, pr) in enumerate(zip(df["truth"].values, df["peptide_prediction"].values, strict=False)):
        t, p = _ids(tr), _ids(pr)
        ce[i] = _clean(t, mass_equiv=False) == _clean(p, mass_equiv=False)
        cm[i] = _clean(t, mass_equiv=True) == _clean(p, mass_equiv=True)
    return scores, ce, cm


def build_cache() -> Cache:
    files = sorted(glob.glob(f"{BASE}/**/full_decoding/*/*_predictions.csv", recursive=True))
    cache = {}
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as fh:
            cache = pickle.load(fh)  # noqa: S301
    new = 0
    for f in files:
        if f in cache:
            continue
        mode = f.split(os.sep)[-2]
        cache[f] = (mode, *parse_file(f))
        new += 1
    if new:
        with open(CACHE, "wb") as fh:
            pickle.dump(cache, fh)
    print(f"{len(files)} files ({new} newly parsed, {len(files) - new} cached)\n")
    return {f: cache[f] for f in files}


def thr_curve(scores: np.ndarray, correct: np.ndarray, grid: np.ndarray) -> np.ndarray:
    order = np.argsort(scores)
    s = scores[order]
    tail = np.cumsum(correct[order][::-1])[::-1]
    idx = np.searchsorted(s, grid, side="left")
    n = len(scores)
    return np.where(idx < n, tail[np.clip(idx, 0, n - 1)], 0) / n


def cov_curve(scores: np.ndarray, correct: np.ndarray, cov: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores)
    cum = np.cumsum(correct[order])
    n = len(scores)
    ks = np.clip((cov * n).astype(int), 1, n)
    return cum[ks - 1] / n


def gather(cache: Cache, needle: str, *, mass_equiv: bool) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    per = {m: ([], []) for m in MODES}
    for f, (mode, sc, ce, cm) in cache.items():
        if needle in f:
            per[mode][0].append(sc)
            per[mode][1].append(cm if mass_equiv else ce)
    out = {}
    for m in MODES:
        if per[m][0]:
            out[m] = (np.concatenate(per[m][0]), np.concatenate(per[m][1]))
    return out


def facet_species(cache: Cache, dataset: str, kind: str) -> str | None:
    """Small-multiples grid: one panel per species, 3 mode curves each."""
    sp = {}
    for f, (mode, sc, ce, _cm) in cache.items():
        parts = f.split(os.sep)
        if parts[-6] != dataset:
            continue
        species = parts[-5]
        sp.setdefault(species, {}).setdefault(mode, ([], []))
        sp[species][mode][0].append(sc)
        sp[species][mode][1].append(ce)
    species = sorted(sp)
    if not species:
        return None
    ncol = 3
    nrow = -(-len(species) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.2 * nrow), squeeze=False)
    allsc = np.concatenate([np.concatenate(sp[s][m][0]) for s in species for m in sp[s]])
    grid = np.linspace(float(allsc.min()), float(allsc.max()), 300)
    covg = np.linspace(0.0, 1.0, 300)
    for i, s in enumerate(species):
        ax = axes[i // ncol][i % ncol]
        n = 0
        for m in MODES:
            if m not in sp[s]:
                continue
            sc = np.concatenate(sp[s][m][0])
            c = np.concatenate(sp[s][m][1])
            n = len(sc)
            x, y = (grid, thr_curve(sc, c, grid)) if kind == "exact" else (covg, cov_curve(sc, c, covg))
            ax.plot(x, y, STYLE[m][1], color=STYLE[m][0], lw=1.8, label=m)
        ax.set_title(f"{s} (n={n:,})", fontsize=9)
        ax.grid(alpha=0.3)
        if i == 0:
            ax.legend(fontsize=8, title="mode")
    for j in range(len(species), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.supxlabel("confidence score threshold" if kind == "exact" else "coverage (fraction of spectra kept)")
    fig.supylabel("peptide recovery (correct / all spectra)")
    fig.suptitle(f"{dataset} — recovery vs {'threshold' if kind == 'exact' else 'coverage'}, by species")
    fig.tight_layout()
    png = f"{FIG}/byspecies_{dataset}_{kind}.png"
    fig.savefig(png, dpi=140)
    plt.close(fig)
    return png


def _save(fig: Figure, ax: Axes, title: str, xlabel: str, png: str) -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("peptide recovery (correct / all spectra)")
    ax.grid(alpha=0.3)
    ax.legend(title="precursor match mode")
    fig.tight_layout()
    fig.savefig(png, dpi=140)
    plt.close(fig)


def main() -> None:
    cache = build_cache()
    for scope, needle in SCOPES.items():
        ex = gather(cache, needle, mass_equiv=False)
        if not ex:
            continue
        n = len(next(iter(ex.values()))[0])
        allsc = np.concatenate([s for s, _ in ex.values()])
        lo, hi = float(allsc.min()), float(allsc.max())
        grid = np.linspace(lo, hi, 400)
        cov = np.linspace(0.0, 1.0, 400)

        # raw threshold
        fig, ax = plt.subplots(figsize=(7.4, 5))
        for m, (s, c) in ex.items():
            ax.plot(grid, thr_curve(s, c, grid), STYLE[m][1], color=STYLE[m][0], lw=2.2, label=m)
        _save(
            fig,
            ax,
            f"Recovery vs raw score — {scope} (n={n:,})",
            "confidence score threshold",
            f"{FIG}/recovery_{scope}_exact.png",
        )

        # coverage (scale-free, per-mode self-ranked)
        fig, ax = plt.subplots(figsize=(7.4, 5))
        rows = []
        for m, (s, c) in ex.items():
            rc = cov_curve(s, c, cov)
            ax.plot(cov, rc, STYLE[m][1], color=STYLE[m][0], lw=2.2, label=f"{m} (max={rc.max():.3f})")
            rows.extend(
                {"mode": m, "coverage": q, "recovery": round(float(cov_curve(s, c, np.array([q]))[0]), 4)}
                for q in (0.25, 0.5, 0.75, 1.0)
            )
        _save(
            fig,
            ax,
            f"Recovery vs coverage — {scope} (n={n:,})",
            "coverage  (fraction of spectra kept, ranked by each mode's score)",
            f"{FIG}/recovery_{scope}_coverage.png",
        )
        pd.DataFrame(rows).to_csv(f"{FIG}/recovery_{scope}_coverage_table.csv", index=False)

        # mass-equiv raw threshold
        me = gather(cache, needle, mass_equiv=True)
        fig, ax = plt.subplots(figsize=(7.4, 5))
        for m, (s, c) in me.items():
            ax.plot(grid, thr_curve(s, c, grid), STYLE[m][1], color=STYLE[m][0], lw=2.2, label=m)
        _save(
            fig,
            ax,
            f"Recovery vs raw score (mass-equiv) — {scope} (n={n:,})",
            "confidence score threshold",
            f"{FIG}/recovery_{scope}_masseq.png",
        )

        piv = pd.DataFrame(rows).pivot_table(index="coverage", columns="mode", values="recovery")
        print(f"### {scope} — recovery vs coverage (n={n:,})")
        print(piv[[m for m in MODES if m in piv.columns]].to_string(), "\n")

    for dataset in ("metaptcm_v08_observed", "ninespecies_filtered_observed"):
        for kind in ("exact", "coverage"):
            png = facet_species(cache, dataset, kind)
            if png:
                print("by-species ->", png)
    print("\nfigures in", FIG)


if __name__ == "__main__":
    main()
