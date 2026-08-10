# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "peptdeep[hla]==1.4.2",
#     "torch==2.11.0",
#     "pandas==2.3.3",
#     "typer==0.24.1",
#     "loguru==0.7.3",
#     "matplotlib==3.9.2",
# ]
# ///
"""Draw mirror plots of a peptide's observed spectrum against its predicted one.

The cosine histogram says the cryptic peptides agree with prediction as well as canonical
ones do, but a distribution cannot show *why* a match is convincing. A mirror plot can:
observed peaks upward, predicted downward, annotated with the b/y ions that carry the
sequence. A reader can walk the ladder and see which residues the spectrum actually fixes.

Run via ``uv run --script --python 3.11``. The interpreter must be pinned; unpinned, script
mode resolves across the whole requires-python range and falls back to the numpy source
distribution, which needs GCC >= 8.4 and builds on no node in this cluster. torch comes
from PyPI rather than the cu130 index for the same reason. matplotlib is safe to include
here because this script is only ever run interactively on a node that already has the
resolved environment cached.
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

mpl.use("Agg")

app = typer.Typer(add_completion=False)

FRAGMENT_TYPES = ["b", "y"]
MAX_FRAGMENT_CHARGE = 2
MATCH_TOLERANCE_PPM = 20.0
# Peaks below this share of the base peak are noise at HLA-I depth and clutter the mirror.
MIN_RELATIVE_INTENSITY = 0.01
OBSERVED_COLOUR = "#4477AA"
PREDICTED_COLOUR = "#CC6677"
MATCHED_COLOUR = "#228833"


def observed_spectrum(handle: h5py.File, row: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the (m/z, intensity) peak arrays for one precursor row of a spectrum HDF."""
    lib = handle["library"]
    start = int(lib["precursor_df"]["flat_frag_start_idx"][row])
    stop = int(lib["precursor_df"]["flat_frag_stop_idx"][row])
    return lib["fragment_df"]["mz"][start:stop], lib["fragment_df"]["intensity"][start:stop]


def predict_fragments(sequence: str, charge: int, model_manager: ModelManager) -> pd.DataFrame:
    """Predict one peptide's b/y fragment m/z and relative intensity.

    Returns
    -------
    pd.DataFrame
        Columns ``mz``, ``intensity``, ``ion`` where ion is like ``b3+`` or ``y7++``.
    """
    charged_types = get_charged_frag_types(FRAGMENT_TYPES, MAX_FRAGMENT_CHARGE)
    precursor_df = pd.DataFrame(
        {"sequence": [sequence], "mods": [""], "mod_sites": [""], "charge": [charge], "nAA": [len(sequence)]}
    )
    predicted = model_manager.predict_all(
        precursor_df, predict_items=["ms2"], frag_types=charged_types, multiprocessing=False
    )
    out_precursors = predicted["precursor_df"]
    mz_df = create_fragment_mz_dataframe(out_precursors, charged_types)
    intensity_df = predicted["fragment_intensity_df"][mz_df.columns]
    start = int(out_precursors.loc[0, "frag_start_idx"])
    stop = int(out_precursors.loc[0, "frag_stop_idx"])

    rows = []
    for position in range(start, stop):
        # Row index within the peptide gives the ion ordinal: b ions count from the N
        # terminus, y ions from the C terminus, so the same row is b(i+1) and y(n-1-i).
        ordinal_b = position - start + 1
        ordinal_y = len(sequence) - ordinal_b
        for column in mz_df.columns:
            mz = float(mz_df.loc[position, column])
            intensity = float(intensity_df.loc[position, column])
            if mz <= 0 or intensity <= 0:
                continue
            series = column[0]
            charge_marks = "+" * int(column.split("_z")[-1]) if "_z" in column else "+"
            ordinal = ordinal_b if series == "b" else ordinal_y
            rows.append({"mz": mz, "intensity": intensity, "ion": f"{series}{ordinal}{charge_marks}"})
    return pd.DataFrame(rows)


def annotate_matches(predicted: pd.DataFrame, observed_mz: np.ndarray, tolerance_ppm: float) -> pd.DataFrame:
    """Flag which predicted fragments have an observed peak within tolerance."""
    matched = []
    for mz in predicted["mz"]:
        window = mz * tolerance_ppm * 1e-6
        matched.append(bool(np.any(np.abs(observed_mz - mz) <= window)))
    return predicted.assign(matched=matched)


def draw_mirror(  # noqa: PLR0913
    sequence: str,
    observed_mz: np.ndarray,
    observed_intensity: np.ndarray,
    predicted: pd.DataFrame,
    cosine: float,
    out_prefix: Path,
) -> None:
    """Draw one mirror plot: observed upward, predicted downward, matches annotated."""
    base = observed_intensity.max() if observed_intensity.size else 1.0
    relative = observed_intensity / base
    keep = relative >= MIN_RELATIVE_INTENSITY
    observed_mz, relative = observed_mz[keep], relative[keep]
    predicted = predicted.assign(intensity=predicted["intensity"] / predicted["intensity"].max())

    fig, ax = plt.subplots(figsize=(5.2, 3.0), dpi=220)
    ax.vlines(observed_mz, 0, relative, color=OBSERVED_COLOUR, linewidth=0.8)
    ax.vlines(
        predicted["mz"],
        0,
        -predicted["intensity"],
        color=[MATCHED_COLOUR if m else PREDICTED_COLOUR for m in predicted["matched"]],
        linewidth=0.8,
    )
    for _, row in predicted[predicted["matched"]].nlargest(10, "intensity").iterrows():
        ax.text(
            row["mz"],
            -row["intensity"] - 0.04,
            row["ion"],
            ha="center",
            va="top",
            fontsize=4.6,
            color=MATCHED_COLOUR,
            rotation=90,
        )

    ax.axhline(0, color="0.2", linewidth=0.6)
    ax.set_ylim(-1.3, 1.15)
    ax.set_xlabel("m/z")
    # A y-label renders bottom-to-top, so the word for the downward half comes first.
    ax.set_ylabel("predicted          observed")
    ax.set_title(f"{sequence}   cosine {cosine:.3f}", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(out_prefix.with_suffix(suffix), bbox_inches="tight")
    plt.close(fig)
    logger.info(f"wrote {out_prefix.with_suffix('.png')}")


@app.command()
def run(
    scored_tsv: Path = typer.Option(..., help="spectral_agreement.tsv from spectral_agreement.py."),
    hdf_dir: Path = typer.Option(..., help="Directory of <source_file>.hdf spectrum files."),
    out_dir: Path = typer.Option(..., help="Destination directory for the panels."),
    peptides: str = typer.Option("", help="Comma-separated sequences; default picks exemplars."),
    n_each: int = typer.Option(3, help="When picking automatically, how many per group."),
) -> None:
    """Draw mirror plots for chosen peptides, or for the clearest examples of each group."""
    logger.remove()
    logger.add(sys.stdout, level="INFO")

    scored = pd.read_csv(scored_tsv, sep="\t")
    scored = scored[scored["matched_fragments"] >= 6]
    if peptides:
        wanted = set(peptides.split(","))
        chosen = scored[scored["sequence"].isin(wanted)]
    else:
        # Best of each group, plus the weakest cryptic case so the figure is not a
        # selection of successes only.
        best = scored.sort_values("cosine", ascending=False).groupby("group").head(n_each)
        worst = scored[scored["group"] == "non-CDS"].nsmallest(1, "cosine")
        chosen = pd.concat([best, worst]).drop_duplicates("sequence")
    logger.info(f"drawing {len(chosen)} mirror plots")

    model_manager = ModelManager(mask_modloss=True)
    model_manager.load_installed_models()

    for _, row in chosen.iterrows():
        path = hdf_dir / f"{row['source_file']}.hdf"
        if not path.exists():
            logger.warning(f"no HDF for {row['source_file']}")
            continue
        with h5py.File(path, "r") as handle:
            spec_idx = handle["library"]["precursor_df"]["spec_idx"][:]
            match = np.where(spec_idx == int(row["spec_idx"]))[0]
            if match.size == 0:
                logger.warning(f"spec_idx {row['spec_idx']} absent from {path.name}")
                continue
            observed_mz, observed_intensity = observed_spectrum(handle, int(match[0]))
        predicted = predict_fragments(str(row["sequence"]), int(row["charge"]), model_manager)
        predicted = annotate_matches(predicted, observed_mz, MATCH_TOLERANCE_PPM)
        tag = "cryptic" if row["group"] == "non-CDS" else "canonical"
        draw_mirror(
            str(row["sequence"]),
            observed_mz,
            observed_intensity,
            predicted,
            float(row["cosine"]),
            out_dir / f"mirror_{tag}_{row['sequence']}",
        )


if __name__ == "__main__":
    app()
