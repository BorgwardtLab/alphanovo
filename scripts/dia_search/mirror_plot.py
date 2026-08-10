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
"""Mirror-plot cryptic peptides against the spectra that produced their de novo call.

The cosine histogram from ``spectral_agreement.py`` shows that non-CDS peptides agree with
their predicted spectra about as well as canonical ones, but a distribution cannot show
*why* any single match is convincing. A mirror plot can: a reader walks the b/y ladder and
sees which residues the spectrum actually fixes.

Plotting is delegated to ``alphanovo.utils.spectrum_mirror``, which already does peak
extraction, b/y matching and the spectral-angle score. This script only chooses the
peptides and runs the AlphaPeptDeep prediction.

Run via ``uv run --script --python 3.11``. Pinning the interpreter is required: unpinned,
script mode resolves across the whole requires-python range and falls back to the numpy
source distribution, which needs GCC >= 8.4 and builds on no node in this cluster.
"""

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import typer
from alphabase.peptide.fragment import create_fragment_mz_dataframe, get_charged_frag_types
from loguru import logger
from matplotlib.backends.backend_pdf import PdfPages
from peptdeep.pretrained_models import ModelManager

# spectrum_mirror is part of the repository package but imports nothing from it, so the
# peptdeep environment can use it directly. `uv run --script` puts this file's directory on
# sys.path rather than the repository root, hence the insert before the import below.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from alphanovo.utils.spectrum_mirror import extract_experimental_peaks, mirror_plot

mpl.use("Agg")

app = typer.Typer(add_completion=False)

FRAGMENT_TYPES = ["b", "y"]
MAX_FRAGMENT_CHARGE = 2
MATCH_TOLERANCE_PPM = 20.0
# Below this many matched fragments a similarity score is not meaningful, so such peptides
# are poor illustrations whichever way they score.
MIN_MATCHED_FRAGMENTS = 6


def predict_fragment_frames(
    sequence: str, charge: int, model_manager: ModelManager
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predict one peptide's b/y fragments in the alphabase wide layout.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Fragment m/z and intensity frames, one row per backbone cleavage, columns per
        charged fragment type, aligned on the same columns so callers can pair them.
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
    return mz_df.iloc[start:stop].reset_index(drop=True), intensity_df.iloc[start:stop].reset_index(drop=True)


def choose_peptides(scored: pd.DataFrame, n_each: int) -> pd.DataFrame:
    """Pick the clearest example of each group, plus the weakest cryptic one.

    Including the worst cryptic case keeps the figure from being a selection of successes:
    a reader can see what a failing match looks like in the same units.
    """
    usable = scored[scored["matched_fragments"] >= MIN_MATCHED_FRAGMENTS]
    best = usable.sort_values("cosine", ascending=False).groupby("group").head(n_each)
    worst = usable[usable["group"] == "non-CDS"].nsmallest(1, "cosine")
    return pd.concat([best, worst]).drop_duplicates("sequence")


@app.command()
def run(  # noqa: PLR0913  a CLI entry point: every argument is a distinct user-facing option
    scored_tsv: Path = typer.Option(..., help="spectral_agreement.tsv from spectral_agreement.py."),
    hdf_dir: Path = typer.Option(..., help="Directory of <source_file>.hdf spectrum files."),
    out_dir: Path = typer.Option(..., help="Destination directory for the panels."),
    peptides: str = typer.Option("", help="Comma-separated sequences; overrides other selection."),
    group: str = typer.Option("", help="Draw every peptide of one group, e.g. 'non-CDS'."),
    min_matched: int = typer.Option(
        0,
        help="Skip peptides with fewer matched fragments. Zero keeps every call, including "
        "the ones with no usable evidence, so a whole-group sheet stays complete.",
    ),
    n_each: int = typer.Option(3, help="Exemplar mode only: how many per group."),
    width: float = typer.Option(
        11.0,
        help="Figure width in inches. This renderer needs far more room than a paper panel: "
        "the title carries the scores and the y-label spells out both halves of the mirror. "
        "11 x 5 is what the utility's own figures use and is known to render unclipped.",
    ),
    height: float = typer.Option(5.0, help="Figure height in inches."),
) -> None:
    """Draw mirror plots: chosen peptides, a whole group, or automatic exemplars."""
    logger.remove()
    logger.add(sys.stdout, level="INFO")

    scored = pd.read_csv(scored_tsv, sep="\t")
    if peptides:
        chosen = scored[scored["sequence"].isin(set(peptides.split(",")))]
    elif group:
        chosen = scored[(scored["group"] == group) & (scored["matched_fragments"] >= min_matched)]
        # Worst first: a reader scanning the sheet meets the weak evidence before the strong,
        # which is the honest order for a set being offered as proof.
        chosen = chosen.sort_values("cosine")
    else:
        chosen = choose_peptides(scored, n_each)
    if chosen.empty:
        raise typer.Exit(code=1)
    logger.info(f"drawing {len(chosen)} mirror plots")

    model_manager = ModelManager(mask_modloss=True)
    model_manager.load_installed_models()
    out_dir.mkdir(parents=True, exist_ok=True)

    # A whole group is too many files to open one by one, so they also go into one
    # multi-page PDF in the same order.
    sheet_path = out_dir / (f"mirror_sheet_{group.replace('-', '')}.pdf" if group else "mirror_sheet.pdf")
    angles = []
    with PdfPages(sheet_path) as sheet:
        for _, row in chosen.iterrows():
            hdf_path = hdf_dir / f"{row['source_file']}.hdf"
            if not hdf_path.exists():
                logger.warning(f"no spectrum HDF for {row['source_file']}")
                continue
            sequence, charge = str(row["sequence"]), int(row["charge"])
            exp_mz, exp_intensity = extract_experimental_peaks(str(hdf_path), int(row["spec_idx"]))
            mz_df, intensity_df = predict_fragment_frames(sequence, charge, model_manager)

            fig, ax = plt.subplots(figsize=(width, height), dpi=220)
            _, match = mirror_plot(
                exp_mz,
                exp_intensity,
                mz_df,
                intensity_df,
                sequence,
                charge,
                ax=ax,
                tolerance_ppm=MATCH_TOLERANCE_PPM,
            )
            tag = "cryptic" if row["group"] == "non-CDS" else "canonical"
            prefix = out_dir / f"mirror_{tag}_{sequence}"
            fig.tight_layout()
            for suffix in (".pdf", ".png"):
                fig.savefig(prefix.with_suffix(suffix), bbox_inches="tight")
            sheet.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            angles.append(match.spectral_angle)
            logger.info(
                f"{sequence}: spectral angle {match.spectral_angle:.3f}, "
                f"matched intensity {100 * match.matched_intensity_fraction:.0f}%"
            )

    series = pd.Series(angles).dropna()
    if not series.empty:
        logger.info(
            f"{len(series)} drawn | spectral angle median {series.median():.3f}, "
            f"quartiles {series.quantile(0.25):.3f}-{series.quantile(0.75):.3f}, "
            f">=0.7: {100 * (series >= 0.7).mean():.0f}%"
        )
    logger.info(f"contact sheet: {sheet_path}")


if __name__ == "__main__":
    app()
