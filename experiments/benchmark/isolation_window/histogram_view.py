"""Plan centred histogram display ranges without filtering reference spectra."""

import numpy as np
import pandas as pd


def histogram_view(frame: pd.DataFrame) -> dict:
    """Choose shared symmetric views and count reference spectra in cropped tails.

    Parameters
    ----------
    frame : pandas.DataFrame
        Complete saved Th histogram bins for the displayed datasets.

    Returns
    -------
    dict
        Main and ppm-detail limits, shared intensity limits and per-dataset
        spectrum counts. Proportions retain each complete cohort denominator.
    """
    assert not frame.empty
    extents, zoom_extents, populations = [], [], {}
    for dataset, selected in frame.groupby("dataset", sort=False):
        reference = selected.loc[selected.quantity.eq("reference_minus_input")]
        assert reference.bin_left.is_monotonic_increasing
        counts = reference["count"].to_numpy()
        n_spectra = int(reference.n_spectra.iloc[0])
        assert counts.sum() == n_spectra
        cumulative = np.cumsum(counts)
        low, high = np.searchsorted(cumulative, np.array([0.005, 0.995]) * n_spectra, side="left")
        extents.extend([abs(float(reference.bin_left.iloc[low])), abs(float(reference.bin_right.iloc[high]))])
        boundaries = selected.loc[selected.quantity.str.startswith("window_") & selected["count"].gt(0)]
        extents.extend([abs(float(boundaries.bin_left.min())), abs(float(boundaries.bin_right.max()))])
        ppm = selected.loc[selected.quantity.str.startswith("ppm_") & selected["count"].gt(0)]
        zoom_extents.extend([abs(float(ppm.bin_left.min())), abs(float(ppm.bin_right.max()))])
        populations[dataset] = reference
    half_span = max(extents)
    bin_width = float(np.median(frame.bin_right - frame.bin_left))
    zoom_half_span = max(zoom_extents) + bin_width
    assert 0 < zoom_half_span < half_span
    tails = {}
    for dataset, reference in populations.items():
        left = int(reference.loc[reference.bin_right.le(-half_span), "count"].sum())
        right = int(reference.loc[reference.bin_left.ge(half_span), "count"].sum())
        n_spectra = int(reference.n_spectra.iloc[0])
        visible = n_spectra - left - right
        assert visible / n_spectra >= 0.99
        tails[dataset] = {
            "left_spectra": left,
            "right_spectra": right,
            "visible_spectra": visible,
            "reference_spectra": n_spectra,
            "visible_fraction": visible / n_spectra,
        }
    return {
        "main_limits_th": [-half_span, half_span],
        "zoom_limits_th": [-zoom_half_span, zoom_half_span],
        "y_limits": [
            float(frame.loc[frame.proportion.gt(0), "proportion"].min() / 1.5),
            float(frame.proportion.max() * 1.02),
        ],
        "selection": "symmetric union of enclosing 0.5th to 99.5th percentile reference bins and all isolation boundary bins",
        "normalization": "complete reference spectrum count in each displayed dataset",
        "tails": tails,
    }
