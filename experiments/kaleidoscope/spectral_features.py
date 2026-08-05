"""Score predicted spectra against observed ones and report their separation.

Consumes the parquet written by ``predict_spectra.py`` in the peptdeep environment and the
source spectrum HDF, and produces the two model-backed features per spectrum: the normalized
spectral contrast angle, and the calibrated absolute retention-time error.

Reported alongside the raw de novo score so the question stays the one that matters — whether
prediction supplies evidence the score does not already carry.
"""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import typer
from loguru import logger

from kaleidoscope.separation import feature_separation
from kaleidoscope.spectral import match_fragment_intensities, retention_time_delta, spectral_angle

app = typer.Typer(add_completion=False)

# Retention-time calibration is fitted on confidently competed targets. Using every spectrum
# would fit the gradient partly to wrong identifications.
RT_ANCHOR_STATE = "target"


def _observed_spectra(spectrum_hdf: Path, rt_field: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return the precursor frame and the flat observed fragment arrays.

    The retention-time field is named rather than guessed. Enriched HDFs carry merge-suffixed
    variants such as ``rt_x`` and ``rt_y``, one of which can be entirely NaN, so picking one
    silently would calibrate against nothing.
    """
    with h5py.File(spectrum_hdf, "r") as handle:
        precursor = handle["library/precursor_df"]
        if rt_field not in precursor:
            available = sorted(name for name in precursor if name.startswith("rt"))
            raise ValueError(f"retention-time field {rt_field!r} absent; candidates are {available}")
        frame = pd.DataFrame(
            {
                "spec_idx": precursor["spec_idx"][:],
                "rt": precursor[rt_field][:],
                "peak_start": precursor["flat_frag_start_idx"][:],
                "peak_stop": precursor["flat_frag_stop_idx"][:],
            }
        )
        if not np.isfinite(frame["rt"]).any():
            raise ValueError(f"retention-time field {rt_field!r} carries no finite values")
        fragment = handle["library/fragment_df"]
        return frame, fragment["mz"][:], fragment["intensity"][:]


def _angles(
    joined: pd.DataFrame,
    observed_mz: np.ndarray,
    observed_intensity: np.ndarray,
    predicted_mz: np.ndarray,
    predicted_intensity: np.ndarray,
) -> np.ndarray:
    """Score one angle per row of an already-aligned join."""
    assert len(predicted_mz) == len(predicted_intensity), "predicted arrays must be paired"
    angles = np.full(len(joined), np.nan)
    columns = ("peak_start", "peak_stop", "frag_start_idx", "frag_stop_idx")
    for position, (peak_start, peak_stop, frag_start, frag_stop) in enumerate(
        zip(*(joined[column].to_numpy() for column in columns), strict=True)
    ):
        predicted_slice_mz = predicted_mz[frag_start:frag_stop].ravel()
        predicted_slice_intensity = predicted_intensity[frag_start:frag_stop].ravel()
        keep = predicted_slice_intensity > 0
        if not keep.any():
            continue
        order = np.argsort(observed_mz[peak_start:peak_stop])
        matched, expected = match_fragment_intensities(
            observed_mz[peak_start:peak_stop][order],
            observed_intensity[peak_start:peak_stop][order],
            predicted_slice_mz[keep],
            predicted_slice_intensity[keep],
        )
        angles[position] = spectral_angle(matched, expected)
    return angles


@app.command()
def main(
    psm_results: str = typer.Option(..., help="psm_results.parquet from a published run"),
    predicted_dir: str = typer.Option(..., help="directory written by predict_spectra.py"),
    spectrum_hdf: str = typer.Option(..., help="source spectrum HDF for the same sample"),
    out_csv: str = typer.Option(..., help="where to write the separation report"),
    rt_field: str = typer.Option("rt", help="observed retention-time dataset; enriched HDFs use rt_x"),
) -> None:
    """Compute spectral and retention-time features, then report their separation."""
    psms = pd.read_parquet(psm_results)
    predicted_root = Path(predicted_dir)
    precursors = pd.read_parquet(predicted_root / "predicted_precursors.parquet")
    predicted_mz = pd.read_parquet(predicted_root / "predicted_fragment_mz.parquet").to_numpy()
    predicted_intensity = pd.read_parquet(predicted_root / "predicted_fragment_intensity.parquet").to_numpy()
    observed, observed_mz, observed_intensity = _observed_spectra(Path(spectrum_hdf), rt_field)

    joined = (
        psms.merge(precursors[["spec_idx", "rt_pred", "frag_start_idx", "frag_stop_idx"]], on="spec_idx", how="inner")
        .merge(observed, on="spec_idx", how="inner")
        .reset_index(drop=True)
    )
    logger.info("scored {} of {} spectra carrying a prediction", len(joined), len(psms))
    joined["spectral_angle"] = _angles(joined, observed_mz, observed_intensity, predicted_mz, predicted_intensity)
    anchors = joined["competition_state"].eq(RT_ANCHOR_STATE).to_numpy()
    joined["rt_delta"] = retention_time_delta(joined["rt_pred"].to_numpy(), joined["rt"].to_numpy(), anchors)
    scored = joined["spectral_angle"].notna()
    logger.info(
        "spectral angle scored for {} spectra; median {:.3f}",
        int(scored.sum()),
        float(joined.loc[scored, "spectral_angle"].median()),
    )
    report = feature_separation(joined, ("Score", "spectral_angle", "rt_delta"))
    ok = report.loc[report["reason"].eq("ok")]
    if not ok.empty:
        logger.info(
            "separation strength\n{}",
            ok.pivot_table(index="length", columns="feature", values="auc_strength").round(3).to_string(),
        )
    destination = Path(out_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(destination, index=False)
    logger.info("wrote {} rows to {}", len(report), destination)


if __name__ == "__main__":
    app()
