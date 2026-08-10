# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "peptdeep==1.4.2",
#     "torch==2.11.0",
#     "pandas==2.3.3",
#     "typer==0.24.1",
#     "loguru==0.7.3",
#     "h5py==3.12.1",
#     "matplotlib==3.9.2",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu130"
# url = "https://download.pytorch.org/whl/cu130"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu130" }
# ///
"""Score de novo peptides against their own spectra by predicted-vs-observed cosine.

Genomic category says where a peptide could come from, not whether the spectrum
supports the sequence. A cryptic peptide that never occurs in the reference proteome is
either a real non-canonical translation product or a de novo sequencing error, and a
target-decoy search cannot separate those: the decoy asks "is this match coincidental",
not "does this spectrum say this sequence". This asks the second question directly by
predicting each peptide's fragment spectrum with AlphaPeptDeep and correlating it with
the spectrum that produced the call.

The number is only interpretable against a control, so canonical CDS peptides from the
same runs are scored identically and sampled to match the non-CDS length and charge
distribution. Non-CDS peptides agreeing as well as CDS peptides are as spectrum-supported
as the peptides nobody doubts; a distribution shifted low is de novo error.

Run via ``uv run --script``: peptdeep pins numpy<2 on Python 3.11 and cannot share the
repository's Python 3.13 environment.
"""

import sys
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from alphabase.peptide.fragment import create_fragment_mz_dataframe, get_charged_frag_types
from loguru import logger
from peptdeep.pretrained_models import ModelManager

# Headless: this runs as a SLURM batch job with no display.
mpl.use("Agg")

app = typer.Typer(add_completion=False)

# b/y singly and doubly charged. Higher series exist but peptdeep predicts them poorly for
# HCD, and including channels the model cannot predict depresses every cosine equally,
# which hides the difference this measurement is looking for.
FRAGMENT_TYPES = ["b", "y"]
MAX_FRAGMENT_CHARGE = 2
# Orbitrap HCD MS2 accuracy. Wide enough for real peaks, tight enough that a random peak
# in a dense spectrum rarely lands inside the window.
MATCH_TOLERANCE_PPM = 20.0


def observed_spectrum(handle: h5py.File, row: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the (m/z, intensity) peak arrays for one precursor row of a spectrum HDF."""
    lib = handle["library"]
    start = int(lib["precursor_df"]["flat_frag_start_idx"][row])
    stop = int(lib["precursor_df"]["flat_frag_stop_idx"][row])
    return lib["fragment_df"]["mz"][start:stop], lib["fragment_df"]["intensity"][start:stop]


def cosine_against_observed(
    predicted_mz: np.ndarray,
    predicted_intensity: np.ndarray,
    observed_mz: np.ndarray,
    observed_intensity: np.ndarray,
    tolerance_ppm: float = MATCH_TOLERANCE_PPM,
) -> tuple[float, int]:
    """Return cosine similarity and the number of predicted fragments found observed.

    Every predicted fragment contributes a term. One that finds no observed peak
    contributes zero rather than being dropped, so a prediction whose ions are absent
    scores low instead of scoring well on the two ions that happened to match.

    Parameters
    ----------
    predicted_mz, predicted_intensity : np.ndarray
        Predicted fragment m/z and relative intensity, same length.
    observed_mz, observed_intensity : np.ndarray
        Observed peaks, sorted by m/z.
    tolerance_ppm : float
        Half-width of the match window, relative to the predicted m/z.

    Returns
    -------
    tuple[float, int]
        Cosine similarity in [0, 1] and the matched-fragment count.
    """
    keep = predicted_intensity > 0
    predicted_mz, predicted_intensity = predicted_mz[keep], predicted_intensity[keep]
    if predicted_mz.size == 0 or observed_mz.size == 0:
        return float("nan"), 0

    order = np.argsort(observed_mz)
    observed_mz, observed_intensity = observed_mz[order], observed_intensity[order]

    matched = np.zeros_like(predicted_intensity)
    tolerance = predicted_mz * tolerance_ppm * 1e-6
    left = np.searchsorted(observed_mz, predicted_mz - tolerance, side="left")
    right = np.searchsorted(observed_mz, predicted_mz + tolerance, side="right")
    for i, (lo, hi) in enumerate(zip(left, right, strict=True)):
        if hi > lo:
            # Several peaks can fall inside the window; the most intense is the match.
            matched[i] = observed_intensity[lo:hi].max()

    denominator = np.linalg.norm(predicted_intensity) * np.linalg.norm(matched)
    if denominator == 0:
        return 0.0, 0
    return float(np.dot(predicted_intensity, matched) / denominator), int((matched > 0).sum())


def sample_matched_control(
    candidates: pd.DataFrame,
    target: pd.DataFrame,
    seed: int = 0,
) -> pd.DataFrame:
    """Draw a control matching the target's (length, charge) composition.

    Cosine agreement depends on peptide length and charge, so an unmatched CDS control
    would compare different peptide populations rather than different origins.
    """
    rng = np.random.default_rng(seed)
    wanted = target.groupby(["nAA", "charge"]).size()
    picks = []
    for (n_aa, charge), count in wanted.items():
        pool = candidates[(candidates["nAA"] == n_aa) & (candidates["charge"] == charge)]
        if pool.empty:
            continue
        take = min(count, len(pool))
        picks.append(pool.iloc[rng.choice(len(pool), size=take, replace=False)])
    if not picks:
        return candidates.iloc[:0]
    return pd.concat(picks, ignore_index=True)


def score_frame(frame: pd.DataFrame, model_manager: ModelManager, hdf_dir: Path) -> pd.DataFrame:
    """Predict MS2 for every row and score it against that row's observed spectrum."""
    charged_types = get_charged_frag_types(FRAGMENT_TYPES, MAX_FRAGMENT_CHARGE)
    precursor_df = frame[["sequence", "mods", "mod_sites", "charge", "nAA"]].copy().reset_index(drop=True)

    logger.info(f"predicting MS2 for {len(precursor_df):,} precursors")
    predicted = model_manager.predict_all(
        precursor_df, predict_items=["ms2"], frag_types=charged_types, multiprocessing=False
    )
    intensity_df = predicted["fragment_intensity_df"]
    precursor_df = predicted["precursor_df"]
    mz_df = create_fragment_mz_dataframe(precursor_df, charged_types)

    cosines, matched_counts = np.full(len(frame), np.nan), np.zeros(len(frame), dtype=int)
    for source_file, block in frame.reset_index(drop=True).groupby("source_file"):
        path = hdf_dir / f"{source_file}.hdf"
        if not path.exists():
            logger.warning(f"no spectrum HDF for {source_file}; skipping {len(block):,} rows")
            continue
        with h5py.File(path, "r") as handle:
            hdf_spec_idx = handle["library"]["precursor_df"]["spec_idx"][:]
            row_of_spec = {int(s): i for i, s in enumerate(hdf_spec_idx)}
            for position, row in block.iterrows():
                hdf_row = row_of_spec.get(int(row["spec_idx"]))
                if hdf_row is None:
                    continue
                obs_mz, obs_int = observed_spectrum(handle, hdf_row)
                start = int(precursor_df.loc[position, "frag_start_idx"])
                stop = int(precursor_df.loc[position, "frag_stop_idx"])
                cosines[position], matched_counts[position] = cosine_against_observed(
                    mz_df.iloc[start:stop].to_numpy().ravel(),
                    intensity_df.iloc[start:stop].to_numpy().ravel(),
                    obs_mz,
                    obs_int,
                )
    out = frame.reset_index(drop=True).copy()
    out["cosine"] = cosines
    out["matched_fragments"] = matched_counts
    return out


def plot_histogram(scored: pd.DataFrame, out_path: Path) -> None:
    """Draw overlaid cosine distributions for each peptide group."""
    fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=200)
    bins = np.linspace(0, 1, 41)
    for group, colour in (("non-CDS", "#bf616a"), ("CDS control", "#5e81ac")):
        values = scored.loc[scored["group"] == group, "cosine"].dropna()
        if values.empty:
            continue
        ax.hist(
            values,
            bins=bins,
            alpha=0.55,
            color=colour,
            density=True,
            label=f"{group} (n={len(values):,}, median {values.median():.2f})",
        )
    ax.set_xlabel("cosine similarity, predicted vs observed MS2")
    ax.set_ylabel("density")
    ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    logger.info(f"wrote {out_path}")


@app.command()
def run(  # noqa: PLR0913
    peptides_tsv: Path = typer.Option(..., help="TSV with columns peptide and category."),
    predictions_dir: Path = typer.Option(..., help="Directory of *_predictions.csv for the cohort."),
    hdf_dir: Path = typer.Option(..., help="Directory of <source_file>.hdf spectrum files."),
    out_dir: Path = typer.Option(..., help="Destination directory."),
    min_score: float = typer.Option(0.9, help="Confidence cutoff on the de novo call."),
    max_per_group: int = typer.Option(4000, help="Cap per group; predicting MS2 is the slow step."),
) -> None:
    """Compare predicted and observed MS2 for non-CDS peptides against a CDS control."""
    logger.remove()
    logger.add(sys.stdout, level="INFO")

    wanted = pd.read_csv(peptides_tsv, sep="\t")
    non_cds = set(wanted.loc[wanted["category"] != "CDS", "peptide"].astype(str))
    cds = set(wanted.loc[wanted["category"] == "CDS", "peptide"].astype(str))
    logger.info(f"{len(non_cds):,} non-CDS and {len(cds):,} CDS peptides requested")

    frames = []
    for path in sorted(predictions_dir.glob("*_predictions.csv")):
        d = pd.read_csv(path, usecols=["peptide_prediction_detokenized_unmodified", "score", "spec_idx", "prec_charge"])
        d = d[d["score"] >= min_score]
        d["sequence"] = d["peptide_prediction_detokenized_unmodified"].astype(str)
        d["source_file"] = path.name.replace("_predictions.csv", "")
        frames.append(d[d["sequence"].isin(non_cds | cds)])
    d = pd.concat(frames, ignore_index=True)
    # One spectrum per peptide: the highest-scoring call, so a peptide seen many times is
    # judged once and abundant peptides do not dominate the histogram.
    d = d.sort_values("score", ascending=False).drop_duplicates("sequence", keep="first")
    d["group"] = np.where(d["sequence"].isin(non_cds), "non-CDS", "CDS control")
    d = d.rename(columns={"prec_charge": "charge"})
    d["nAA"] = d["sequence"].str.len()
    d["mods"] = ""
    d["mod_sites"] = ""

    target = d[d["group"] == "non-CDS"]
    if len(target) > max_per_group:
        target = target.sample(max_per_group, random_state=0)
    control = sample_matched_control(d[d["group"] == "CDS control"], target)
    logger.info(f"scoring {len(target):,} non-CDS and {len(control):,} length/charge-matched CDS peptides")

    model_manager = ModelManager(mask_modloss=True)
    model_manager.load_installed_models()
    scored = score_frame(pd.concat([target, control], ignore_index=True), model_manager, hdf_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out_dir / "spectral_agreement.tsv", sep="\t", index=False)
    plot_histogram(scored, out_dir / "spectral_agreement.png")

    summary = scored.groupby("group")["cosine"].describe()[["count", "25%", "50%", "75%"]]
    logger.info(f"cosine by group:\n{summary.to_string()}")


if __name__ == "__main__":
    app()
