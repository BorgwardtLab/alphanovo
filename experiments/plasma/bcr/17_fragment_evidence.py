"""MS fragment-ion evidence for the retained BCR-V peptides (E3).

Upgrades the origin claim from "authentic antibody *sequence*" to "experimentally
*observed* antibody peptide": for every retained peptide it pulls the real MS2
spectrum that produced its de novo call and measures how strongly the spectrum
supports the sequence -- backbone b/y fragment coverage, the number of annotated
fragment ions, and the fraction of total ion current explained by annotated peaks.

Everything comes from the per-run alphabase ``.hdf`` SpecLib that sits next to each
``*_predictions.csv``; no raw ``.raw``/``.d`` file is needed. The SpecLib is a
*fragment-annotation* library, so its fragment stores hold the **observed** spectrum:

- ``precursor_df``           de novo ``sequence`` + ``score`` + the precomputed
                             ``sequence_coverage``; ``flat_frag_*_idx`` and
                             ``frag_*_idx`` index the two fragment stores.
- ``fragment_df`` (flat)     the full observed peak list (``mz``, ``intensity``).
- ``fragment_mz_df`` (matrix) annotated fragment m/z; rows are site-aligned (row
                             ``j`` is cleavage site ``j+1`` for both b and y).
- ``fragment_intensity_df``  the matched observed intensity on the same grid; a zero
                             entry means that ion was not confidently annotated.

Pipeline
--------
::

    results/validated_candidates.tsv  +  <hdf-dir>/*_Ind{n}_*.hdf
           |
           v
    results/17_fragment_evidence/fragment_evidence.tsv   per-peptide coverage / ions / explained
    results/figures/hero_*.{png,svg}                     best mirror spectra (observed up vs predicted down)
    results/figures/median_*.{png,svg}                   representative (median-score) mirror spectra

Each mirror plot shows the observed spectrum upward and the AlphaPeptDeep-predicted
b/y spectrum downward on the shared fragment grid; the collision energy is calibrated
per peptide (the SpecLibs store ``nce=0``) by maximizing spectral-contrast-angle
similarity to the observed b/y intensities.
"""

from __future__ import annotations

import glob
import re
from pathlib import Path

import h5py
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import panels
import peptdeep_predict
import typer
from bcr import il
from loguru import logger
from matplotlib.lines import Line2D
from plasma_bcr_data import ALPHANOVO_DIR, RESULTS_DIR

app = typer.Typer(add_completion=False)

BY_COLS = ["b_z1", "b_z2", "y_z1", "y_z2"]


def parse_nce_grid(spec: str) -> list[float]:
    """Parse a ``"start,stop,step"`` NCE spec into an inclusive list of values.

    Example
    -------
    >>> parse_nce_grid("20,40,5")
    [20.0, 25.0, 30.0, 35.0, 40.0]
    """
    start, stop, step = (float(x) for x in spec.split(","))
    count = round((stop - start) / step) + 1
    return [round(start + i * step, 3) for i in range(max(count, 1))]


def hdf_for_individual(hdf_dir: Path, ind: int) -> Path:
    """Locate the per-run SpecLib ``.hdf`` for one individual via its ``_Ind{n}_`` token."""
    hits = [p for p in glob.glob(str(hdf_dir / "*.hdf")) if re.search(rf"_Ind{ind}_", Path(p).name)]
    if not hits:
        raise FileNotFoundError(f"No .hdf for individual {ind} under {hdf_dir}")
    if len(hits) > 1:
        raise RuntimeError(f"Ambiguous .hdf for individual {ind}: {hits}")
    return Path(hits[0])


def by_matrix(lib: h5py.Group, ms: int, me: int) -> dict[str, np.ndarray]:
    """Annotated b/y m/z and intensity matrices ``(sites, 4)`` for one precursor."""
    fmz, fint = lib["fragment_mz_df"], lib["fragment_intensity_df"]
    return {
        "mz": np.stack([fmz[c][ms:me].astype(np.float64) for c in BY_COLS], axis=1),
        "intensity": np.stack([fint[c][ms:me].astype(np.float64) for c in BY_COLS], axis=1),
    }


def psm_evidence(lib: h5py.Group, n_aa: int, ms: int, me: int, fs: int, fe: int) -> dict:
    """Fragment-evidence metrics for one PSM from the observed annotation."""
    obs_int = lib["fragment_df"]["intensity"][fs:fe].astype(np.float64)
    obs_type = lib["fragment_df"]["type"][fs:fe]
    tic = float(obs_int.sum())
    annotated = obs_type != 255  # 255 = unannotated peak
    by = by_matrix(lib, ms, me)["intensity"]
    site_has_by = np.any(by > 0, axis=1)
    n_sites = max(n_aa - 1, 1)
    return {
        "by_coverage": round(int(site_has_by.sum()) / n_sites, 4),
        "n_annotated_by": int((by > 0).sum()),
        "n_peaks": int(obs_int.size),
        "explained_intensity": round(float(obs_int[annotated].sum()) / tic, 4) if tic else 0.0,
        "by_intensity_frac": round(float(by.sum()) / tic, 4) if tic else 0.0,
    }


B_COLOUR = "#1f4e9c"
Y_COLOUR = "#c0392b"


def _fragment_ladder(ax: plt.Axes, peptide: str, by_int: np.ndarray) -> None:
    """Draw the peptide with b/y cleavage flags above/below each covered bond.

    A blue flag above bond ``i`` marks an observed ``b_i`` ion; a red flag below marks
    the complementary ``y`` ion. This shows backbone coverage at a glance, independent
    of how crowded the spectrum labels are.
    """
    n = len(peptide)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(-1.05, 1.05)
    ax.axis("off")
    for i, aa in enumerate(peptide):
        ax.text(i, 0, aa, ha="center", va="center", fontsize=11, family="monospace", fontweight="bold")
    for site in range(n - 1):  # bond after residue site+1
        x = site + 0.5
        if by_int[site, 0] > 0 or by_int[site, 1] > 0:  # b_z1 / b_z2
            ax.plot([x, x, x - 0.18], [0.30, 0.72, 0.92], color=B_COLOUR, lw=1.3)
        if by_int[site, 2] > 0 or by_int[site, 3] > 0:  # y_z1 / y_z2
            ax.plot([x, x, x + 0.18], [-0.30, -0.72, -0.92], color=Y_COLOUR, lw=1.3)


def draw_mirror(
    peptide: str,
    obs_mz: np.ndarray,
    obs_int: np.ndarray,
    obs_by: dict[str, np.ndarray],
    pred_mz: np.ndarray,
    pred_int: np.ndarray,
    title: str,
    out_base: Path,
    formats: list[str],
) -> None:
    """Mirror MS2: observed spectrum upward, AlphaPeptDeep-predicted b/y downward.

    Both halves share the same m/z axis. The top keeps the sequence/fragment ladder
    and the de-cluttered observed b/y annotation; the bottom draws every predicted b/y
    ion at its theoretical m/z, each half scaled to its own base peak.

    Parameters
    ----------
    peptide : str
        Peptide sequence for the ladder.
    obs_mz, obs_int : numpy.ndarray
        Observed peak list (m/z and intensity) for the matched precursor.
    obs_by : dict of str to numpy.ndarray
        Observed annotated b/y ``"mz"`` and ``"intensity"`` matrices, shape
        ``(n_sites, 4)`` in :data:`BY_COLS` order.
    pred_mz, pred_int : numpy.ndarray
        Predicted theoretical b/y m/z and intensities on the same ``(n_sites, 4)`` grid.
    title : str
        Axis title (peptide, charge, region, calibrated NCE, similarity, metrics).
    out_base : pathlib.Path
        Output path without extension.
    formats : list of str
        Image formats to write.
    """
    obs_base = obs_int.max() or 1.0
    pred_base = pred_int.max() or 1.0
    n_sites = obs_by["intensity"].shape[0]

    fig, (axseq, ax) = plt.subplots(2, 1, figsize=(9.2, 5.4), gridspec_kw={"height_ratios": [1.0, 5.2], "hspace": 0.05})
    _fragment_ladder(axseq, peptide, obs_by["intensity"])
    axseq.set_title(title, fontsize=9, pad=6)

    ax.axhline(0, color="black", lw=0.8, zorder=2)
    # Observed (upward): every peak in grey, matched b/y coloured; label only the
    # prominent matched ions (declutter), staggering text so neighbours don't collide.
    ax.vlines(obs_mz, 0, 100 * obs_int / obs_base, color="#d4d4d4", lw=0.6, zorder=1)
    matched = []
    for c, col in enumerate(BY_COLS):
        series, charge = col.split("_z")
        colour = B_COLOUR if series == "b" else Y_COLOUR
        for site in range(n_sites):
            mz, inten = obs_by["mz"][site, c], obs_by["intensity"][site, c]
            if mz > 0 and inten > 0:
                rel = 100 * inten / obs_base
                num = site + 1 if series == "b" else n_sites - site
                ax.vlines(mz, 0, rel, color=colour, lw=1.4, zorder=3)
                matched.append((mz, rel, f"{series}{num}" + ("²⁺" if charge == "2" else ""), colour))
    labelled = [m for m in matched if m[1] >= 4.0]  # label only ions >= 4% base peak
    labelled.sort()
    last_x = -1e9
    for mz, rel, lab, colour in labelled:
        dy = 4.0 if (mz - last_x) < 22 else 1.5  # lift the label if close to the previous one
        ax.text(mz, rel + dy, lab, color=colour, fontsize=6.5, ha="center", va="bottom", rotation=90, zorder=4)
        last_x = mz

    # Predicted (downward): every predicted b/y ion at its theoretical m/z, lighter to
    # read as the model half.
    pred_sites = min(n_sites, pred_int.shape[0])
    for c, col in enumerate(BY_COLS):
        colour = B_COLOUR if col[0] == "b" else Y_COLOUR
        for site in range(pred_sites):
            mz, inten = pred_mz[site, c], pred_int[site, c]
            if mz > 0 and inten > 0:
                ax.vlines(mz, 0, -100 * inten / pred_base, color=colour, lw=1.4, alpha=0.6, zorder=3)

    ax.set_xlabel("m/z")
    ax.set_ylabel("relative intensity (%)")
    ax.set_ylim(-122, 122)
    ax.set_yticks([-100, -50, 0, 50, 100])
    ax.set_yticklabels(["100", "50", "0", "50", "100"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.012, 0.97, "observed", transform=ax.transAxes, fontsize=7.5, va="top", ha="left", color="#444")
    ax.text(0.012, 0.03, "AlphaPeptDeep", transform=ax.transAxes, fontsize=7.5, va="bottom", ha="left", color="#444")
    handles = [Line2D([0], [0], color=B_COLOUR, lw=2), Line2D([0], [0], color=Y_COLOUR, lw=2)]
    ax.legend(handles, ["b ions", "y ions"], frameon=False, fontsize=8, loc="upper right")
    for fmt in formats:
        fig.savefig(f"{out_base}.{fmt}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def render_mirror_set(
    picks: list[tuple[int, str]],
    ev: pd.DataFrame,
    psm_meta: dict[tuple[int, str], dict],
    fig_dir: Path,
    prefix: str,
    nce_grid: list[float],
    instrument: str,
    device: str,
    formats: list[str],
) -> None:
    """Render a mirror plot for each picked (individual, peptide) PSM.

    Loads the observed spectrum from the SpecLib, calibrates the AlphaPeptDeep NCE
    against it, and writes ``<prefix>_<n>_Ind<NN>_<peptide>`` figures.
    """
    for n, (ind, pep) in enumerate(picks, start=1):
        r = ev[(ev["individual"] == ind) & (ev["peptide"] == pep)].iloc[0]
        reg = r.get("consensus_region", "")
        reg = "" if pd.isna(reg) else reg
        meta = psm_meta[(ind, pep)]
        with h5py.File(meta["hdf"], "r") as f:
            lib = f["library"]
            obs_mz = lib["fragment_df"]["mz"][meta["fs"] : meta["fe"]].astype(np.float64)
            obs_int = lib["fragment_df"]["intensity"][meta["fs"] : meta["fe"]].astype(np.float64)
            obs_by = by_matrix(lib, meta["ms"], meta["me"])
        cal = peptdeep_predict.calibrate_nce(
            meta["sequence"],
            meta["mods"],
            meta["mod_sites"],
            meta["charge"],
            obs_by["intensity"],
            nce_grid,
            instrument,
            device,
        )
        title = (
            f"Ind{ind:02d}  {pep}  (z={int(r['charge'])}, {reg})  "
            f"score={r['score']:.2f}  by-cov={r['by_coverage']:.2f}  ions={int(r['n_annotated_by'])}  "
            f"NCE={cal['nce']:.0f}  SA={cal['similarity']:.2f}"
        )
        out_base = fig_dir / f"{prefix}_{n}_Ind{ind:02d}_{pep}"
        draw_mirror(pep, obs_mz, obs_int, obs_by, cal["mz"], cal["intensity"], title, out_base, formats)
        logger.info(f"  {prefix} {n}: Ind{ind:02d} {pep} ({reg}) NCE={cal['nce']:.0f} SA={cal['similarity']:.2f}")


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory (input and output)"),
    hdf_dir: Path = typer.Option(ALPHANOVO_DIR, "--hdf-dir", help="Directory of per-run SpecLib .hdf files"),
    figures_dir: Path = typer.Option(
        None, "--figures-dir", help="Output figures directory (default <results-dir>/figures)"
    ),
    n_hero: int = typer.Option(2, "--n-hero", help="Number of best-coverage hero mirror spectra to render"),
    n_median: int = typer.Option(3, "--n-median", help="Number of representative (median-score) mirror spectra"),
    min_median_ions: int = typer.Option(6, "--min-median-ions", help="Minimum annotated b/y ions for a median pick"),
    nce_grid: str = typer.Option("20,45,2.5", "--nce-grid", help="NCE calibration grid as start,stop,step"),
    instrument: str = typer.Option("Lumos", "--instrument", help="AlphaPeptDeep instrument key for prediction"),
    device: str = typer.Option("cpu", "--device", help="Torch device for AlphaPeptDeep inference"),
    formats: str = typer.Option("png,pdf,svg", "--formats", help="Mirror-spectrum output formats (comma list)"),
) -> None:
    """Measure fragment-ion evidence for each retained peptide from the per-run SpecLibs."""
    panels.apply_style()  # match the A-E figure style (fonts, thin spines, pdf.fonttype 42 for vector output)
    out_dir = results_dir / "17_fragment_evidence"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = figures_dir or results_dir / "figures"  # mirror spectra live with the other figures, not next to the TSV
    fig_dir.mkdir(parents=True, exist_ok=True)
    fmts = [f.strip() for f in formats.split(",") if f.strip()]
    nce_values = parse_nce_grid(nce_grid)

    val = pd.read_csv(results_dir / "validated_candidates.tsv", sep="\t")
    val["peptide_il"] = val["peptide"].map(il)
    region = None
    cdr_path = results_dir / "cdr_overlap.tsv"
    if cdr_path.exists():
        region = pd.read_csv(cdr_path, sep="\t")[["individual", "peptide", "consensus_region"]]

    rows = []
    psm_meta: dict[tuple[int, str], dict] = {}
    for ind_value in sorted(val["individual"].unique()):
        ind = int(ind_value)
        want = dict(zip(val.loc[val["individual"] == ind, "peptide_il"], val.loc[val["individual"] == ind, "peptide"]))
        hdf = hdf_for_individual(hdf_dir, ind)
        with h5py.File(hdf, "r") as f:
            lib = f["library"]
            pre = lib["precursor_df"]
            seq_raw = np.array([s.decode() for s in pre["sequence"][:]])
            seq_il = np.array([il(s) for s in seq_raw])
            mods_raw = np.array([s.decode() for s in pre["mods"][:]])
            modsite_raw = np.array([s.decode() for s in pre["mod_sites"][:]])
            keep = np.flatnonzero(np.isin(seq_il, list(want)))
            cols = {
                c: pre[c][:]
                for c in [
                    "nAA",
                    "charge",
                    "score",
                    "sequence_coverage",
                    "frag_start_idx",
                    "frag_stop_idx",
                    "flat_frag_start_idx",
                    "flat_frag_stop_idx",
                ]
            }
            spec_idx = pre["_spec_idx"][:] if "_spec_idx" in pre else pre["spec_idx"][:]
            best: dict[str, dict] = {}
            for i in keep.tolist():
                pep = want[seq_il[i]]
                ms, me = int(cols["frag_start_idx"][i]), int(cols["frag_stop_idx"][i])
                fs, fe = int(cols["flat_frag_start_idx"][i]), int(cols["flat_frag_stop_idx"][i])
                ev = psm_evidence(lib, int(cols["nAA"][i]), ms, me, fs, fe)
                cand = {
                    "individual": ind,
                    "peptide": pep,
                    "spec_idx": int(spec_idx[i]),
                    "charge": int(cols["charge"][i]),
                    "nAA": int(cols["nAA"][i]),
                    "score": round(float(cols["score"][i]), 4),
                    "sequence_coverage": round(float(cols["sequence_coverage"][i]), 4),
                    **ev,
                }
                key = (cand["by_coverage"], cand["n_annotated_by"], cand["explained_intensity"])
                prev = best.get(pep)
                if prev is None or key > (prev["by_coverage"], prev["n_annotated_by"], prev["explained_intensity"]):
                    cand["_meta"] = {
                        "hdf": str(hdf),
                        "ms": ms,
                        "me": me,
                        "fs": fs,
                        "fe": fe,
                        "sequence": str(seq_raw[i]),
                        "mods": str(mods_raw[i]),
                        "mod_sites": str(modsite_raw[i]),
                        "charge": int(cols["charge"][i]),
                    }
                    best[pep] = cand
            for pep, cand in best.items():
                psm_meta[(ind, pep)] = cand.pop("_meta")
                cand["n_psms"] = int((seq_il[keep] == il(pep)).sum())
                rows.append(cand)
        logger.info(f"  Ind{ind:02d}: {len(best)}/{len(want)} retained peptides found in SpecLib")

    ev = pd.DataFrame(rows)
    if region is not None and not ev.empty:
        ev = ev.merge(region, on=["individual", "peptide"], how="left")
    ev.to_csv(out_dir / "fragment_evidence.tsv", sep="\t", index=False)

    if ev.empty:
        logger.warning("No retained peptides matched a SpecLib precursor; nothing to render.")
        return
    logger.info(
        "median sequence_coverage={:.3f} by_coverage={:.3f} n_annotated_by={:.0f} explained_intensity={:.3f}".format(
            ev["sequence_coverage"].median(),
            ev["by_coverage"].median(),
            ev["n_annotated_by"].median(),
            ev["explained_intensity"].median(),
        )
    )

    has_region = "consensus_region" in ev.columns

    def diverse_pick(frame: pd.DataFrame, n: int, taken: set[tuple[int, str]]) -> list[tuple[int, str]]:
        """Pick up to ``n`` (individual, peptide) keys in ``frame`` order, one per region first."""
        out: list[tuple[int, str]] = []
        for target in ["cdr2", "cdr3", "cdr1", "framework"]:
            if len(out) >= n:
                break
            sub = frame[frame["consensus_region"] == target] if has_region else frame
            for _, r in sub.iterrows():
                key = (int(r["individual"]), r["peptide"])
                if key not in taken and key not in out:
                    out.append(key)
                    break
        for _, r in frame.iterrows():
            if len(out) >= n:
                break
            key = (int(r["individual"]), r["peptide"])
            if key not in taken and key not in out:
                out.append(key)
        return out[:n]

    # Hero spectra: best b/y coverage, one per region for variety.
    ranked = ev.sort_values(["by_coverage", "n_annotated_by", "explained_intensity"], ascending=False)
    hero_picks = diverse_pick(ranked, n_hero, set())

    # Median spectra: representative PSMs at the middle of the composite evidence
    # distribution (coverage, ion count, explained intensity) -- deliberately not the
    # best -- among peptides whose b/y spectrum is not degenerate, so the prediction
    # comparison still has ions to land on. De novo score is ~0.99 for every retained
    # peptide, so it cannot rank "typical" vs "best"; fragment evidence can.
    evidence_order = ranked.reset_index(drop=True)
    evidence_order["_rank"] = evidence_order.index
    center = (len(evidence_order) - 1) / 2.0
    eligible = evidence_order[evidence_order["n_annotated_by"] >= min_median_ions].copy()
    eligible["_d"] = (eligible["_rank"] - center).abs()
    eligible = eligible.sort_values(["_d", "by_coverage"], ascending=[True, False])
    median_picks = diverse_pick(eligible, n_median, set(hero_picks))
    if len(median_picks) < n_median:
        logger.warning(f"only {len(median_picks)}/{n_median} median picks meet min_median_ions={min_median_ions}")

    render_mirror_set(hero_picks, ev, psm_meta, fig_dir, "hero", nce_values, instrument, device, fmts)
    render_mirror_set(median_picks, ev, psm_meta, fig_dir, "median", nce_values, instrument, device, fmts)

    logger.info(f"Wrote {out_dir / 'fragment_evidence.tsv'} ({len(ev)} peptides)")


if __name__ == "__main__":
    app()
