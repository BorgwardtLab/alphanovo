"""Rescoring features from Koina-hosted spectrum and retention-time predictors.

The de novo ``Score`` in ``psm_results.parquet`` is the sequencing model's own
confidence. It is produced before any genome search, so a target peptide and a
decoy peptide never compete on it. This module adds two features that do depend
on the proposed sequence explaining the observed data, following pXg (Choi &
Paek, *Mol Cell Proteomics* 2024;23(4):100743):

``feat_spectral_angle``
    How well the peptide's *predicted* fragmentation pattern matches the peaks
    actually recorded for that spectrum. Prosit predicts, for a given peptide
    sequence, precursor charge and collision energy, the relative intensity of
    every b- and y-ion (the two fragment series produced when a peptide
    backbone breaks). We compare that prediction to the observed peak list.

``feat_neg_abs_delta_rt``
    How far the peptide eluted from where a retention-time model says it should
    have. DeepLC predicts an *indexed* retention time in arbitrary units; it is
    calibrated to this run's chromatographic gradient before differencing.

Both models are served remotely by Koina (https://koina.wilhelmlab.org). Every
call is treated as fallible: requests are batched, retried with exponential
backoff, and a service that stays unreachable raises
:class:`kaleidoscope.koina_client.KoinaUnreachableError` rather than returning
a column of nulls that a downstream rescorer would read as "bad peptide".

Domain terms used below, each defined once:

precursor charge
    Number of protons on the intact peptide ion. Determines which fragment
    charge states are possible and is a required Prosit input.
normalized collision energy (NCE)
    Instrument setting controlling how hard peptides are fragmented. Prosit is
    conditioned on it; the wrong value shifts the whole predicted intensity
    pattern. Neither cohort's HDF records a usable value, so it is calibrated
    from the data (see :func:`calibrate_collision_energy`).
spectral contrast angle (SA)
    ``1 - 2 * arccos(cosine) / pi`` where ``cosine`` is the cosine similarity
    between the predicted and observed intensity vectors. This maps a cosine of
    1 to SA 1 and a cosine of 0 to SA 0, but spreads the high-similarity region
    out, which is why the field prefers it to raw cosine. pXg accepted
    synthetic-peptide validation at SA > 0.75.
CDS
    Protein-coding sequence. Peptides annotated ``CDS`` are the canonical,
    high-prior-probability identifications; they are used here as the anchor
    set for both calibrations.

Feature values follow the shared table contract: higher is more target-like, so
the retention-time error is negated.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import typer

from kaleidoscope import koina_client

PROSIT_MIN_LENGTH = 7
PROSIT_MAX_LENGTH = 30
PROSIT_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWY")

DEFAULT_TOLERANCE_PPM = 20.0

# Table 1 of the pXg paper lists NCE 25-35 for comparable Orbitrap HCD data; the
# grid brackets that range because neither cohort records the true setting.
DEFAULT_CE_GRID = (20.0, 23.0, 26.0, 28.0, 30.0, 32.0, 35.0, 38.0)
DEFAULT_CE_ANCHORS = 300
MIN_RT_ANCHORS = 25

FEATURE_COLUMNS = ("feat_spectral_angle", "feat_neg_abs_delta_rt")
IDENTITY_COLUMNS = (
    "sample",
    "spec_idx",
    "Sequence",
    "Decoy",
    "Annotation",
    "competition_state",
)


@dataclass(frozen=True)
class KoinaSettings:
    """How predictions are conditioned, matched against peaks and cached.

    Attributes
    ----------
    collision_energy
        NCE to condition Prosit on. ``None`` calibrates it over ``ce_grid``.
    cache_dir
        Directory holding the cross-run prediction cache. ``None`` disables it.
    tolerance_ppm
        Half-width of the fragment m/z match window.
    ce_grid
        Collision energies tried when ``collision_energy`` is ``None``.
    ce_anchors
        Most anchor spectra scored per grid point. Every anchor costs one
        Prosit prediction at each energy in ``ce_grid``, so the calibration
        subsamples the CDS targets rather than scoring all of them.
    """

    collision_energy: float | None = None
    cache_dir: Path | None = None
    tolerance_ppm: float = DEFAULT_TOLERANCE_PPM
    ce_grid: Sequence[float] = DEFAULT_CE_GRID
    ce_anchors: int = DEFAULT_CE_ANCHORS


DEFAULT_KOINA_SETTINGS = KoinaSettings()


@dataclass(frozen=True)
class RetentionTimeCalibration:
    """Affine map from DeepLC indexed retention time to this run's minutes.

    Attributes
    ----------
    slope, intercept
        ``observed_rt ~= slope * indexed_rt + intercept``.
    n_anchors
        Number of anchor peptides surviving outlier trimming.
    residual_mad
        Median absolute residual of the fit, in minutes. This is the scale of
        ``feat_neg_abs_delta_rt`` for a correct identification.
    """

    slope: float
    intercept: float
    n_anchors: int
    residual_mad: float

    def apply(self, indexed_rt: np.ndarray) -> np.ndarray:
        """Map indexed retention times onto the run's gradient, in minutes."""
        return self.slope * indexed_rt + self.intercept


@dataclass
class KoinaFeatureReport:
    """Everything needed to judge whether the features are trustworthy."""

    n_rows: int
    collision_energy: float
    collision_energy_source: str
    collision_energy_grid: list[tuple[float, float]] = field(default_factory=list)
    retention_calibration: RetentionTimeCalibration | None = None
    n_out_of_domain: int = 0
    n_prosit_peptides: int = 0
    n_deeplc_peptides: int = 0
    n_prosit_cached: int = 0
    seconds_prosit: float = 0.0
    seconds_deeplc: float = 0.0
    seconds_spectra: float = 0.0
    seconds_matching: float = 0.0


@dataclass
class ObservedRun:
    """Peak lists and metadata for one LC-MS/MS run, read from its HDF.

    ``mz`` and ``intensity`` are flat concatenations of every spectrum's peaks;
    ``start``/``stop`` slice one spectrum out of them. Peaks are ascending in
    m/z within each spectrum, which the matcher relies on.
    """

    spec_idx: np.ndarray
    charge: np.ndarray
    retention_time: np.ndarray
    start: np.ndarray
    stop: np.ndarray
    mz: np.ndarray
    intensity: np.ndarray

    def peaks(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(mz, intensity)`` for the spectrum at table position ``row``."""
        lo, hi = self.start[row], self.stop[row]
        return self.mz[lo:hi], self.intensity[lo:hi]


# Equality is left as identity: an ndarray field makes a generated ``__eq__``
# raise on the ambiguous truth value of the elementwise comparison.
@dataclass(frozen=True, eq=False)
class PsmSpectra:
    """PSM rows paired with the spectra they claim, aligned element for element.

    Attributes
    ----------
    sequences, charges
        Peptide and precursor charge, the two per-row Prosit inputs.
    positions
        Row of the :class:`ObservedRun` holding each PSM's spectrum, so row
        ``i``'s peaks are ``run.peaks(positions[i])`` while its peptide is
        ``sequences[i]``. These are run rows, not PSM rows.
    anchors
        Rows trusted enough to calibrate on: CDS targets Prosit can predict.
    """

    sequences: np.ndarray
    charges: np.ndarray
    positions: np.ndarray
    anchors: np.ndarray


def build_koina_features(
    psm: pd.DataFrame,
    hdf_path: Path,
    *,
    settings: KoinaSettings = DEFAULT_KOINA_SETTINGS,
    clients: koina_client.KoinaClients = koina_client.DEFAULT_KOINA_CLIENTS,
) -> tuple[pd.DataFrame, KoinaFeatureReport]:
    """Compute both Koina features for one run.

    Parameters
    ----------
    psm
        ``psm_results.parquet`` for the run. Must carry the identity columns.
    hdf_path
        Spectrum HDF for the same run.
    settings
        Collision energy, cache location, match tolerance and NCE grid. The
        defaults calibrate the collision energy and cache nothing.
    clients
        Prosit and DeepLC clients. The default constructs each bounded client
        only when an uncached prediction needs it.

    Returns
    -------
    features
        One row per input row, with the identity columns and both ``feat_``
        columns. A feature is ``NaN`` only where the model cannot speak to the
        peptide at all (see Notes); it is never ``NaN`` because of a network
        problem.
    report
        Calibration outcome, coverage and timings.

    Raises
    ------
    koina_client.KoinaUnreachableError
        The service failed every retry.
    ValueError
        The PSM table and the HDF disagree on which spectra exist, or too few
        anchor peptides remain for retention-time calibration.

    Notes
    -----
    Prosit accepts 7-30 residues over the 20 standard amino acids. Longer or
    non-standard peptides get ``NaN`` for ``feat_spectral_angle``; they are
    counted in ``report.n_out_of_domain``. Downstream rescoring must decide
    explicitly what to do with them rather than treating ``NaN`` as a low score.
    """
    missing = [c for c in IDENTITY_COLUMNS if c not in psm.columns]
    if missing:
        raise ValueError(f"psm table is missing identity columns: {missing}")

    started = time.monotonic()
    run = read_observed_run(hdf_path)
    seconds_spectra = time.monotonic() - started

    row_of_spec = pd.Series(np.arange(run.spec_idx.size), index=run.spec_idx)
    positions = row_of_spec.reindex(psm["spec_idx"].to_numpy())
    if positions.isna().any():
        n_missing = int(positions.isna().sum())
        raise ValueError(f"{n_missing} spec_idx values in the PSM table are absent from {hdf_path}")
    positions = positions.to_numpy(dtype=np.int64)

    sequences = psm["Sequence"].astype(str).to_numpy()
    in_domain = np.array([is_prosit_compatible(s) for s in sequences])

    # DeepLC predicts any peptide, so retention time calibrates on every CDS
    # target; the collision-energy grid only sees the ones Prosit accepts.
    cds_targets = anchor_mask(psm)
    spectra = PsmSpectra(
        sequences=sequences,
        charges=run.charge[positions],
        positions=positions,
        anchors=cds_targets & in_domain,
    )
    cache = koina_client.FragmentCache(settings.cache_dir)

    collision_energy = settings.collision_energy
    if collision_energy is None:
        collision_energy, grid_scores = calibrate_collision_energy(
            spectra=spectra,
            run=run,
            client=clients.fragment,
            cache=cache,
            settings=settings,
        )
        ce_source = "grid-calibrated on CDS target anchors"
    else:
        grid_scores = []
        ce_source = "supplied by caller"

    started = time.monotonic()
    fragments, n_cached = cache.fetch(
        keys=zip(spectra.sequences[in_domain], spectra.charges[in_domain], strict=True),
        collision_energy=collision_energy,
        client=clients.fragment,
    )
    seconds_prosit = time.monotonic() - started

    started = time.monotonic()
    angles = np.full(len(psm), np.nan)
    for i in np.flatnonzero(in_domain):
        predicted = fragments[(spectra.sequences[i], int(spectra.charges[i]))]
        observed_mz, observed_intensity = run.peaks(spectra.positions[i])
        angles[i] = spectral_angle(
            predicted_mz=predicted[0],
            predicted_intensity=predicted[1],
            observed_mz=observed_mz,
            observed_intensity=observed_intensity,
            tolerance_ppm=settings.tolerance_ppm,
        )
    seconds_matching = time.monotonic() - started
    cache.flush()

    started = time.monotonic()
    indexed_rt = koina_client.predict_indexed_rt(
        sequences=spectra.sequences,
        client=clients.retention,
        cache_dir=settings.cache_dir,
    )
    seconds_deeplc = time.monotonic() - started

    predicted_irt = np.array([indexed_rt[s] for s in spectra.sequences])
    observed_rt = run.retention_time[spectra.positions]
    calibration = calibrate_retention_time(
        indexed_rt=predicted_irt[cds_targets],
        observed_rt=observed_rt[cds_targets],
    )
    delta_rt = calibration.apply(predicted_irt) - observed_rt

    features = psm.loc[:, list(IDENTITY_COLUMNS)].copy()
    features["feat_spectral_angle"] = angles
    features["feat_neg_abs_delta_rt"] = -np.abs(delta_rt)

    report = KoinaFeatureReport(
        n_rows=len(features),
        collision_energy=collision_energy,
        collision_energy_source=ce_source,
        collision_energy_grid=grid_scores,
        retention_calibration=calibration,
        n_out_of_domain=int((~in_domain).sum()),
        n_prosit_peptides=len(fragments),
        n_deeplc_peptides=len(indexed_rt),
        n_prosit_cached=n_cached,
        seconds_prosit=seconds_prosit,
        seconds_deeplc=seconds_deeplc,
        seconds_spectra=seconds_spectra,
        seconds_matching=seconds_matching,
    )
    return features, report


def spectral_angle(
    predicted_mz: np.ndarray,
    predicted_intensity: np.ndarray,
    observed_mz: np.ndarray,
    observed_intensity: np.ndarray,
    tolerance_ppm: float = DEFAULT_TOLERANCE_PPM,
) -> float:
    """Normalized spectral contrast angle between a predicted and an observed spectrum.

    The comparison runs over the *predicted* ion list: each predicted b/y ion is
    paired with the most intense observed peak inside ``+/- tolerance_ppm`` of
    its m/z, or with zero if the spectrum has no peak there. Observed peaks that
    no predicted ion claims are ignored, which is the usual convention and the
    reason a noisy spectrum is not penalised for its noise.

    Both intensity vectors are L2-normalised, so only the *shape* of the
    fragmentation pattern is compared, then

    ``SA = 1 - 2 * arccos(cosine) / pi``

    which is 1 for identical shapes and 0 for disjoint ones.

    Parameters
    ----------
    predicted_mz, predicted_intensity
        Prosit's b/y ion series for the peptide.
    observed_mz, observed_intensity
        The recorded peak list, ascending in m/z.
    tolerance_ppm
        Half-width of the match window.

    Returns
    -------
    float
        SA in ``[0, 1]``, or ``NaN`` if the peptide has no predicted ions.
    """
    if predicted_mz.size == 0:
        return float("nan")
    matched = match_intensities(observed_mz, observed_intensity, predicted_mz, tolerance_ppm)
    predicted_norm = float(np.linalg.norm(predicted_intensity))
    matched_norm = float(np.linalg.norm(matched))
    if predicted_norm == 0.0 or matched_norm == 0.0:
        return 0.0
    cosine = float(predicted_intensity @ matched) / (predicted_norm * matched_norm)
    cosine = min(1.0, max(0.0, cosine))
    return 1.0 - 2.0 * float(np.arccos(cosine)) / np.pi


def match_intensities(
    observed_mz: np.ndarray,
    observed_intensity: np.ndarray,
    predicted_mz: np.ndarray,
    tolerance_ppm: float,
) -> np.ndarray:
    """Intensity of the tallest observed peak near each predicted ion, else zero.

    ``observed_mz`` must be ascending; the two binary searches per ion make this
    O(n_ions * log n_peaks) rather than a full outer comparison, which matters
    because spectra here carry a median of 2,600 peaks.
    """
    tolerance = predicted_mz * (tolerance_ppm * 1e-6)
    lower = np.searchsorted(observed_mz, predicted_mz - tolerance, side="left")
    upper = np.searchsorted(observed_mz, predicted_mz + tolerance, side="right")
    matched = np.zeros(predicted_mz.size)
    for k in range(predicted_mz.size):
        if upper[k] > lower[k]:
            matched[k] = observed_intensity[lower[k] : upper[k]].max()
    return matched


def calibrate_retention_time(
    indexed_rt: np.ndarray,
    observed_rt: np.ndarray,
    *,
    min_anchors: int = MIN_RT_ANCHORS,
    trim_rounds: int = 2,
    trim_sigmas: float = 3.0,
) -> RetentionTimeCalibration:
    """Fit ``observed_rt ~ a * indexed_rt + b`` on anchor peptides, robustly.

    DeepLC returns an indexed retention time on an arbitrary scale, so the
    difference against a real gradient is meaningless until the scale is fixed.
    The fit is ordinary least squares followed by ``trim_rounds`` rounds of
    dropping points more than ``trim_sigmas`` robust standard deviations
    (1.4826 * MAD) from the line, which keeps a handful of badly mispredicted or
    misidentified anchors from tilting it.

    Parameters
    ----------
    indexed_rt, observed_rt
        Paired values for the anchor peptides only.
    min_anchors
        Refuse to fit fewer than this many surviving points.
    trim_rounds, trim_sigmas
        Outlier rejection schedule.

    Returns
    -------
    RetentionTimeCalibration

    Raises
    ------
    ValueError
        Too few anchors, or the anchors carry no spread in ``indexed_rt``.
    """
    keep = np.isfinite(indexed_rt) & np.isfinite(observed_rt)
    x, y = indexed_rt[keep], observed_rt[keep]
    if x.size < min_anchors:
        raise ValueError(f"retention-time calibration needs >= {min_anchors} anchors, got {x.size}")
    if np.ptp(x) == 0:
        raise ValueError("anchor peptides all share one predicted retention time")

    slope, intercept = np.polyfit(x, y, 1)
    for _ in range(trim_rounds):
        residual = y - (slope * x + intercept)
        centred = residual - np.median(residual)
        # 1.4826 * MAD is the robust standard deviation. A handful of anchors
        # sitting exactly on the line drives MAD to zero, which would leave the
        # outliers in, so fall back to the plain standard deviation there.
        mad = float(np.median(np.abs(centred)))
        scale = 1.4826 * mad if mad > 0.0 else float(np.std(centred))
        if scale == 0.0:
            break
        inliers = np.abs(centred) <= trim_sigmas * scale
        if inliers.sum() < min_anchors:
            break
        x, y = x[inliers], y[inliers]
        slope, intercept = np.polyfit(x, y, 1)

    residual = y - (slope * x + intercept)
    return RetentionTimeCalibration(
        slope=float(slope),
        intercept=float(intercept),
        n_anchors=int(x.size),
        residual_mad=float(np.median(np.abs(residual))),
    )


def calibrate_collision_energy(
    *,
    spectra: PsmSpectra,
    run: ObservedRun,
    client: koina_client.PredictionClient | None,
    cache: koina_client.FragmentCache,
    settings: KoinaSettings = DEFAULT_KOINA_SETTINGS,
) -> tuple[float, list[tuple[float, float]]]:
    """Pick the NCE that best explains known-good spectra.

    Neither cohort's HDF records a usable collision energy (the MPNST files
    carry ``nce == 0`` for every spectrum; the plasma files have no such field),
    so the setting is recovered from the data: predict ``spectra.anchors`` at
    every energy in ``settings.ce_grid`` and keep the one with the highest
    median spectral angle. Anchors are CDS-annotated targets, which are the
    identifications least likely to be wrong.

    Returns
    -------
    best_energy, grid_scores
        The chosen NCE and every ``(energy, median SA)`` pair, so the curve can
        be inspected for a flat or bimodal optimum.

    Raises
    ------
    ValueError
        No usable anchor spectra.
    """
    candidates = np.flatnonzero(spectra.anchors)
    if candidates.size == 0:
        raise ValueError("no CDS target anchors available for collision-energy calibration")
    if candidates.size > settings.ce_anchors:
        rng = np.random.default_rng(0)
        candidates = np.sort(rng.choice(candidates, size=settings.ce_anchors, replace=False))

    anchor_sequences = spectra.sequences[candidates]
    anchor_charges = spectra.charges[candidates]
    grid_scores: list[tuple[float, float]] = []
    for energy in settings.ce_grid:
        fragments, _ = cache.fetch(
            keys=zip(anchor_sequences, anchor_charges, strict=True),
            collision_energy=energy,
            client=client,
        )
        angles = np.array(
            [
                spectral_angle(
                    *fragments[(spectra.sequences[i], int(spectra.charges[i]))],
                    *run.peaks(spectra.positions[i]),
                    tolerance_ppm=settings.tolerance_ppm,
                )
                for i in candidates
            ]
        )
        grid_scores.append((float(energy), float(np.nanmedian(angles))))

    best_energy = max(grid_scores, key=lambda pair: pair[1])[0]
    return best_energy, grid_scores


def read_observed_run(hdf_path: Path) -> ObservedRun:
    """Load one run's peak lists, precursor charges and retention times.

    The two cohorts were converted by different tool versions: the plasma HDFs
    name the retention time ``rt``, the unenriched MPNST HDFs name it ``rt_x``.
    Both are minutes since injection. Peaks are loaded in blocks and cast to
    float32 so a 139-million-peak run stays near 1 GB.
    """
    with h5py.File(hdf_path, "r") as handle:
        precursors = handle["library/precursor_df"]
        rt_name = next((name for name in ("rt", "rt_x") if name in precursors), None)
        if rt_name is None:
            raise ValueError(f"{hdf_path} has no retention-time column (tried rt, rt_x)")
        spec_idx = np.asarray(precursors["spec_idx"][()], dtype=np.int64)
        charge = np.asarray(precursors["charge"][()], dtype=np.int64)
        retention_time = np.asarray(precursors[rt_name][()], dtype=float)
        start = np.asarray(precursors["flat_frag_start_idx"][()], dtype=np.int64)
        stop = np.asarray(precursors["flat_frag_stop_idx"][()], dtype=np.int64)
        mz = _read_float32(handle["library/fragment_df/mz"])
        intensity = _read_float32(handle["library/fragment_df/intensity"])

    return ObservedRun(
        spec_idx=spec_idx,
        charge=charge,
        retention_time=retention_time,
        start=start,
        stop=stop,
        mz=mz,
        intensity=intensity,
    )


def anchor_mask(psm: pd.DataFrame) -> np.ndarray:
    """Rows used to calibrate collision energy and retention time.

    CDS-annotated targets that won their genome-search competition: the subset
    whose sequences are most likely to be correct, and therefore the only subset
    whose spectra and elution times can teach us about the instrument.
    """
    return (
        (psm["competition_state"].astype("string") == "target") & (psm["Annotation"].astype("string") == "CDS")
    ).to_numpy(dtype=bool)


def is_prosit_compatible(sequence: str) -> bool:
    """Whether Prosit can predict this peptide at all.

    The 2020 HCD model was trained on tryptic peptides of 7-30 residues over the
    20 standard amino acids; anything else is outside its domain and gets a
    missing feature rather than a fabricated one.
    """
    return PROSIT_MIN_LENGTH <= len(sequence) <= PROSIT_MAX_LENGTH and set(sequence) <= PROSIT_ALPHABET


def _read_float32(dataset: h5py.Dataset, block: int = 1 << 23) -> np.ndarray:
    """Read a large 1-D HDF dataset into float32 without a float64 temporary."""
    out = np.empty(dataset.shape[0], dtype=np.float32)
    for start in range(0, out.size, block):
        out[start : start + block] = dataset[start : start + block]
    return out


app = typer.Typer(
    add_completion=False,
    help="Prosit spectral-angle and DeepLC retention-time features from Koina.",
)


@app.command()
def run(
    psm_path: Path = typer.Option(..., help="psm_results.parquet for one run."),
    hdf_path: Path = typer.Option(..., help="Spectrum HDF for the same run."),
    output_path: Path = typer.Option(..., help="Where to write koina_features.parquet."),
    cache_dir: Path = typer.Option(Path(".context/dark/koina_cache"), help="Cross-run prediction cache."),
    collision_energy: float | None = typer.Option(None, help="Fixed NCE; omit to calibrate on CDS target anchors."),
) -> None:
    """Write the Koina feature table for one run and print the calibration report."""
    psm = pd.read_parquet(psm_path, columns=list(IDENTITY_COLUMNS))
    features, report = build_koina_features(
        psm,
        hdf_path,
        settings=KoinaSettings(collision_energy=collision_energy, cache_dir=cache_dir),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(output_path, index=False)
    typer.echo(
        f"rows={report.n_rows} nce={report.collision_energy} ({report.collision_energy_source})\n"
        f"grid={report.collision_energy_grid}\n"
        f"rt={report.retention_calibration}\n"
        f"out_of_domain={report.n_out_of_domain} "
        f"prosit_peptides={report.n_prosit_peptides} cached={report.n_prosit_cached}\n"
        f"seconds spectra={report.seconds_spectra:.1f} prosit={report.seconds_prosit:.1f} "
        f"match={report.seconds_matching:.1f} deeplc={report.seconds_deeplc:.1f}"
    )


def main() -> None:
    """Entry point for ``python -m kaleidoscope.koina_features``."""
    app()


if __name__ == "__main__":
    main()
