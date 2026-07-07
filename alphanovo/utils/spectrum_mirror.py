"""spectrum_mirror.py.

Mirror-plot an experimental MS2 spectrum against a predicted fragment spectrum.

The experimental peaks are read from an alphabase speclib HDF, and the predicted
spectrum is supplied as alphabase-style fragment dataframes (``frag_mz_df`` /
``frag_intensity_df`` with columns such as ``b_z1``, ``y_z1``, ...). Any
fragment-intensity predictor that emits this representation (e.g. AlphaPeptDeep)
can therefore drive the plot without this module depending on it.

The top half of the mirror shows the experimental spectrum with matched b/y ions
annotated; the bottom half shows the predicted spectrum. A normalized spectral
contrast angle quantifies how well the two agree.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

ION_COLORS = {"b": "#1f77b4", "y": "#d62728"}
UNMATCHED_COLOR = "0.75"


def extract_experimental_peaks(speclib_hdf: str, spec_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Read the peaks of one spectrum from an alphabase speclib HDF.

    Parameters
    ----------
    speclib_hdf : str
        Path to a speclib HDF holding ``library/precursor_df`` (with ``spec_idx``,
        ``flat_frag_start_idx``, ``flat_frag_stop_idx``) and flat
        ``library/fragment_df`` ``mz`` / ``intensity`` arrays.
    spec_idx : int
        Value of ``precursor_df.spec_idx`` identifying the spectrum.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Peak m/z and intensity arrays, both empty if ``spec_idx`` is not present.

    Example
    -------
    >>> import h5py, numpy as np, tempfile, os
    >>> path = os.path.join(tempfile.mkdtemp(), "lib.hdf")
    >>> with h5py.File(path, "w") as h:
    ...     g = h.create_group("library/precursor_df")
    ...     _ = g.create_dataset("spec_idx", data=np.array([7]))
    ...     _ = g.create_dataset("flat_frag_start_idx", data=np.array([0]))
    ...     _ = g.create_dataset("flat_frag_stop_idx", data=np.array([2]))
    ...     _ = h.create_dataset("library/fragment_df/mz", data=np.array([100.0, 200.0]))
    ...     _ = h.create_dataset("library/fragment_df/intensity", data=np.array([1.0, 0.5]))
    >>> mz, intensity = extract_experimental_peaks(path, 7)
    >>> mz.tolist(), intensity.tolist()
    ([100.0, 200.0], [1.0, 0.5])
    """
    with h5py.File(speclib_hdf, "r") as handle:
        precursors = handle["library/precursor_df"]
        rows = np.flatnonzero(precursors["spec_idx"][:] == spec_idx)
        if rows.size == 0:
            return np.empty(0), np.empty(0)
        row = int(rows[0])
        start = int(precursors["flat_frag_start_idx"][row])
        stop = int(precursors["flat_frag_stop_idx"][row])
        mz = handle["library/fragment_df/mz"][start:stop]
        intensity = handle["library/fragment_df/intensity"][start:stop]
    return np.asarray(mz), np.asarray(intensity)


def spectral_angle(observed: np.ndarray, predicted: np.ndarray) -> float:
    """Normalized spectral contrast angle between two intensity vectors.

    Parameters
    ----------
    observed : np.ndarray
        Observed intensities.
    predicted : np.ndarray
        Predicted intensities, aligned element-wise with ``observed``.

    Returns
    -------
    float
        ``1.0`` for identical (up to scale) vectors, ``0.0`` for orthogonal ones.

    Example
    -------
    >>> import numpy as np
    >>> round(spectral_angle(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0])), 6)
    1.0
    >>> round(spectral_angle(np.array([1.0, 0.0]), np.array([0.0, 1.0])), 6)
    0.0
    """
    norm_observed = float(np.linalg.norm(observed))
    norm_predicted = float(np.linalg.norm(predicted))
    if norm_observed == 0.0 or norm_predicted == 0.0:
        return 0.0
    cosine = np.clip(float(observed @ predicted) / (norm_observed * norm_predicted), 0.0, 1.0)
    return float(1.0 - 2.0 * np.arccos(cosine) / np.pi)


def _ion_label(column: str, position: int, n_aa: int) -> tuple[str, str]:
    """Translate an alphabase fragment column + row into an ion label and series."""
    series, charge = column.split("_z")
    number = position + 1 if series == "b" else n_aa - 1 - position
    suffix = "" if charge == "1" else f"$^{{{charge}+}}$"
    return f"{series}{number}{suffix}", series


def iter_predicted_fragments(
    frag_mz_df: pd.DataFrame, frag_intensity_df: pd.DataFrame
) -> Iterator[tuple[float, float, str, str]]:
    """Yield ``(mz, intensity, label, series)`` for every non-zero predicted b/y ion.

    ``frag_mz_df`` / ``frag_intensity_df`` follow the alphabase convention: one row
    per backbone cleavage (``n_aa - 1`` rows) and columns like ``b_z1``, ``y_z1``.
    """
    n_aa = len(frag_mz_df) + 1
    for column in frag_mz_df.columns:
        mz_col = frag_mz_df[column].to_numpy()
        intensity_col = frag_intensity_df[column].to_numpy()
        for position in range(len(mz_col)):
            mz = float(mz_col[position])
            intensity = float(intensity_col[position])
            if mz <= 0.0 or intensity <= 0.0:
                continue
            label, series = _ion_label(column, position, n_aa)
            yield mz, intensity, label, series


@dataclass
class FragmentMatch:
    """Result of matching experimental peaks to predicted b/y fragments."""

    labels: dict[int, tuple[str, str]] = field(default_factory=dict)
    spectral_angle: float = float("nan")
    matched_intensity_fraction: float = 0.0


def match_fragments(
    exp_mz: np.ndarray,
    exp_intensity: np.ndarray,
    frag_mz_df: pd.DataFrame,
    frag_intensity_df: pd.DataFrame,
    tolerance_ppm: float = 20.0,
) -> FragmentMatch:
    """Match experimental peaks to predicted b/y ions and score the agreement.

    Parameters
    ----------
    exp_mz : np.ndarray
        Experimental peak m/z.
    exp_intensity : np.ndarray
        Experimental peak intensities (same length as ``exp_mz``).
    frag_mz_df : pd.DataFrame
        Predicted fragment m/z, alphabase layout.
    frag_intensity_df : pd.DataFrame
        Predicted fragment intensities, aligned with ``frag_mz_df``.
    tolerance_ppm : float
        Match tolerance in parts-per-million.

    Returns
    -------
    FragmentMatch
        Per-peak ion labels, the spectral contrast angle, and the fraction of
        experimental intensity that was annotated.
    """
    labels: dict[int, tuple[str, str]] = {}
    observed, predicted = [], []
    for mz, intensity, label, series in iter_predicted_fragments(frag_mz_df, frag_intensity_df):
        predicted.append(intensity)
        if exp_mz.size == 0:
            observed.append(0.0)
            continue
        nearest = int(np.argmin(np.abs(exp_mz - mz)))
        if abs(exp_mz[nearest] - mz) <= mz * tolerance_ppm * 1e-6:
            labels[nearest] = (label, series)
            observed.append(float(exp_intensity[nearest]))
        else:
            observed.append(0.0)
    angle = spectral_angle(np.asarray(observed), np.asarray(predicted)) if predicted else float("nan")
    total = exp_intensity.sum()
    matched_fraction = float(exp_intensity[list(labels)].sum() / total) if labels and total > 0 else 0.0
    return FragmentMatch(labels=labels, spectral_angle=angle, matched_intensity_fraction=matched_fraction)


def mirror_plot(  # noqa: PLR0913 # Too many arguments
    exp_mz: np.ndarray,
    exp_intensity: np.ndarray,
    frag_mz_df: pd.DataFrame,
    frag_intensity_df: pd.DataFrame,
    peptide: str,
    charge: int,
    ax: Axes | None = None,
    tolerance_ppm: float = 20.0,
    title: str | None = None,
    annotate_threshold: float = 0.05,
) -> tuple[Axes, FragmentMatch]:
    """Mirror-plot an experimental spectrum against a predicted one.

    The experimental spectrum is drawn upward (matched b/y ions coloured and
    labelled, unmatched peaks grey) and the predicted spectrum downward.

    Parameters
    ----------
    exp_mz, exp_intensity : np.ndarray
        Experimental peaks; intensities are normalized to their maximum internally.
    frag_mz_df, frag_intensity_df : pd.DataFrame
        Predicted fragment m/z and intensities (alphabase layout).
    peptide : str
        Peptide sequence, used only for the title.
    charge : int
        Precursor charge, used only for the title.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure/axes is created when omitted.
    tolerance_ppm : float
        Fragment match tolerance in ppm.
    title : str, optional
        Custom title; a default with the spectral angle is used when omitted.
    annotate_threshold : float
        Minimum normalized intensity for an experimental peak to be labelled.

    Returns
    -------
    tuple[matplotlib.axes.Axes, FragmentMatch]
        The axes and the match/score result.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 5))
    exp_norm = exp_intensity / exp_intensity.max() if exp_intensity.size and exp_intensity.max() > 0 else exp_intensity
    match = match_fragments(exp_mz, exp_norm, frag_mz_df, frag_intensity_df, tolerance_ppm=tolerance_ppm)

    for peak in range(exp_mz.size):
        if peak in match.labels:
            label, series = match.labels[peak]
            color = ION_COLORS[series]
            ax.vlines(exp_mz[peak], 0, exp_norm[peak], color=color, lw=1.3)
            if exp_norm[peak] >= annotate_threshold:
                ax.annotate(label, (exp_mz[peak], exp_norm[peak]), fontsize=7, color=color, ha="center", va="bottom")
        else:
            ax.vlines(exp_mz[peak], 0, exp_norm[peak], color=UNMATCHED_COLOR, lw=0.8)

    for mz, intensity, _label, series in iter_predicted_fragments(frag_mz_df, frag_intensity_df):
        ax.vlines(mz, 0, -intensity, color=ION_COLORS[series], lw=1.3, alpha=0.9)

    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("m/z")
    ax.set_ylabel("relative intensity  (up: experimental / down: predicted)")
    ax.set_ylim(-1.15, 1.25)
    if title is None:
        title = (
            f"{peptide}  {charge}+   spectral angle = {match.spectral_angle:.2f}   "
            f"matched-intensity fraction = {match.matched_intensity_fraction:.2f}"
        )
    ax.set_title(title, fontsize=10)
    ax.legend(
        handles=[
            Line2D([0], [0], color=ION_COLORS["b"], lw=2, label="b ions"),
            Line2D([0], [0], color=ION_COLORS["y"], lw=2, label="y ions"),
            Line2D([0], [0], color=UNMATCHED_COLOR, lw=2, label="unannotated"),
        ],
        fontsize=8,
        loc="upper right",
    )
    return ax, match


PROTON_MASS = 1.007276
WATER_MONO_MASS = 18.010565
RESIDUE_MONO_MASS = {
    "G": 57.02146,
    "A": 71.03711,
    "S": 87.03203,
    "P": 97.05276,
    "V": 99.06841,
    "T": 101.04768,
    "C": 103.00919,
    "L": 113.08406,
    "I": 113.08406,
    "N": 114.04293,
    "D": 115.02694,
    "Q": 128.05858,
    "K": 128.09496,
    "E": 129.04259,
    "M": 131.04049,
    "H": 137.05891,
    "F": 147.06841,
    "R": 156.10111,
    "Y": 163.06333,
    "W": 186.07931,
}


def theoretical_by_ions(sequence: str, max_charge: int = 2) -> dict[tuple[str, int, int], float]:
    """Monoisotopic b/y fragment m/z for a bare (unmodified) peptide sequence.

    Parameters
    ----------
    sequence : str
        One-letter peptide sequence.
    max_charge : int
        Highest fragment charge to enumerate.

    Returns
    -------
    dict[tuple[str, int, int], float]
        Maps ``(series, index, charge)`` (e.g. ``("b", 3, 1)``, ``("y", 5, 2)``) to m/z.

    Example
    -------
    >>> ions = theoretical_by_ions("AK", max_charge=1)
    >>> round(ions[("b", 1, 1)], 4)
    72.0444
    >>> round(ions[("y", 1, 1)], 4)
    147.1128
    """
    residues = [RESIDUE_MONO_MASS[aa] for aa in sequence]
    n = len(sequence)
    ions: dict[tuple[str, int, int], float] = {}
    cumulative = 0.0
    for i in range(1, n):
        cumulative += residues[i - 1]
        for charge in range(1, max_charge + 1):
            ions[("b", i, charge)] = (cumulative + charge * PROTON_MASS) / charge
    cumulative = 0.0
    for j in range(1, n):
        cumulative += residues[n - j]
        for charge in range(1, max_charge + 1):
            ions[("y", j, charge)] = (cumulative + WATER_MONO_MASS + charge * PROTON_MASS) / charge
    return ions


@dataclass
class VariantLocalization:
    """Result of localizing a single-residue variant from one spectrum."""

    called: str
    alternative: str
    variant_position: int
    called_spanning_matches: int = 0
    alternative_spanning_matches: int = 0
    supported: str = "ambiguous"
    per_ion: list[tuple[str, int, str, float]] = field(default_factory=list)


def localize_variant(  # noqa: PLR0913, C901 # analysis entry point: many hypotheses/knobs
    exp_mz: np.ndarray,
    exp_intensity: np.ndarray,
    called: str,
    alternative: str,
    variant_position: int,
    tolerance_ppm: float = 15.0,
) -> VariantLocalization:
    """Localize a single-residue variant by comparing two sequence hypotheses on one spectrum.

    The two sequences must be equal length and differ only at ``variant_position``.
    Only the fragment ions that *span* that position discriminate the two (their masses
    differ by the residue-mass difference), so the call rests on how many spanning b/y
    ions match the ``called`` vs the ``alternative`` residue mass.

    Parameters
    ----------
    exp_mz, exp_intensity : np.ndarray
        Experimental peak m/z and intensity (``exp_intensity`` is accepted for API
        symmetry; matching uses m/z only).
    called : str
        The de novo (called) sequence.
    alternative : str
        The competing sequence, differing only at ``variant_position``.
    variant_position : int
        1-indexed position of the differing residue.
    tolerance_ppm : float
        Match tolerance in ppm.

    Returns
    -------
    VariantLocalization
        Spanning-ion match counts for each hypothesis and which one the spectrum supports.
    """
    if len(called) != len(alternative):
        raise ValueError("called and alternative sequences must be the same length")
    differing = [i for i in range(len(called)) if called[i] != alternative[i]]
    if differing != [variant_position - 1]:
        raise ValueError(f"sequences must differ only at position {variant_position} (1-indexed)")

    n = len(called)
    called_ions = theoretical_by_ions(called)
    alternative_ions = theoretical_by_ions(alternative)

    def spans(series: str, index: int) -> bool:
        return index >= variant_position if series == "b" else index >= n - variant_position + 1

    def nearest_ppm(mz: float) -> float | None:
        if exp_mz.size == 0:
            return None
        j = int(np.argmin(np.abs(exp_mz - mz)))
        error = (exp_mz[j] - mz) / mz * 1e6
        return error if abs(error) <= tolerance_ppm else None

    result = VariantLocalization(called=called, alternative=alternative, variant_position=variant_position)
    for key, called_mz in called_ions.items():
        series, index, charge = key
        if abs(called_mz - alternative_ions[key]) < 1e-4 or not spans(series, index):
            continue
        ppm_called = nearest_ppm(called_mz)
        ppm_alt = nearest_ppm(alternative_ions[key])
        if ppm_called is not None and (ppm_alt is None or abs(ppm_called) <= abs(ppm_alt)):
            result.called_spanning_matches += 1
            result.per_ion.append((f"{series}{index}", charge, "called", ppm_called))
        elif ppm_alt is not None:
            result.alternative_spanning_matches += 1
            result.per_ion.append((f"{series}{index}", charge, "alternative", ppm_alt))
    if result.called_spanning_matches > result.alternative_spanning_matches:
        result.supported = "called"
    elif result.alternative_spanning_matches > result.called_spanning_matches:
        result.supported = "alternative"
    return result
