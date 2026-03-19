"""Shared utilities for calibration strategies.

Consolidates duplicated code from scoring scripts: HDF I/O, spectral
matching, sequence handling, beam features, FASTA label loading, and
MLP / TabPFN training.
"""

from __future__ import annotations

import bisect
import dataclasses
import json
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------

WORKTREE = Path("/fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat_new_benchmark")
SCRIPT_DIR = WORKTREE / "experiments" / "new_benchmark"
DATA_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/calibration_benchmark/data")

# Shared resources (dataset-independent)
KOINA_DIR = DATA_ROOT / "shared" / "koina_server"

# PeptDeepPTCM paths
PTCM_REPO = Path("/fs/pool/pool-hartout/Documents/Git/peptdeepptcm")
PTCM_VENV = PTCM_REPO / ".venv"
PTCM_MODEL_DIR = PTCM_REPO / "PTCM_631"
CONTEXT_PATH = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.7/context/contexts_PTCM598.json")

# SLURM settings
PARTITION_CPU = "p.hpcl8"
PARTITION_GPU = "p.hpcl91"


# ---------------------------------------------------------------------------
# DatasetPaths
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class DatasetPaths:
    """Canonical directory layout for a single dataset.

    All downstream scripts should derive paths from an instance of this
    class instead of importing module-level ``DATA_DIR`` etc.

    Directory structure::

        data/<dataset>/
        ├── hdf/                  # De novo input spectra (RAW → mzML → HDF)
        ├── search_engine_hdf/    # MetaPTCM speclib HDFs with ground-truth
        │                           sequences from database search engines
        │                           (MaxQuant / MSFragger)
        ├── search_results/       # Raw search engine output (evidence.txt etc.)
        ├── raw_data/             # Thermo .raw files
        ├── cache/
        ├── predictions_winnow/   # AlphaNovo predictions
        ├── predictions_instanovo/
        └── logs/
    """

    dataset: str
    root: Path
    hdf: Path
    search_engine_hdf: Path
    search_results: Path
    cache: Path
    raw_data: Path
    predictions: Path
    predictions_instanovo: Path
    logs: Path


_DATASET_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


def dataset_paths(dataset: str) -> DatasetPaths:
    """Build a :class:`DatasetPaths` for *dataset*.

    Parameters
    ----------
    dataset : str
        Dataset name (directory under ``data/``), e.g. ``"monodelphis"``.

    Returns
    -------
    DatasetPaths

    Raises
    ------
    ValueError
        If *dataset* contains path separators or other unsafe characters.
    """
    if not _DATASET_RE.match(dataset):
        raise ValueError(
            f"Invalid dataset name: {dataset!r}. Must contain only alphanumeric characters, hyphens, and underscores."
        )
    root = DATA_ROOT / dataset
    return DatasetPaths(
        dataset=dataset,
        root=root,
        hdf=root / "hdf",
        search_engine_hdf=root / "search_engine_hdf",
        search_results=root / "search_results",
        cache=root / "cache",
        raw_data=root / "raw_data",
        predictions=root / "predictions_winnow",
        predictions_instanovo=root / "predictions_instanovo",
        logs=root / "logs",
    )


def discover_datasets() -> list[str]:
    """Auto-discover datasets by listing ``data/*/raw_data/`` directories.

    Returns
    -------
    list[str]
        Sorted dataset names.
    """
    datasets = sorted(d.parent.name for d in DATA_ROOT.glob("*/raw_data") if d.is_dir() and d.parent.name != "shared")
    return datasets


# Valid parameter values (single source of truth for validation).
VALID_PREDICTORS = ("prosit", "ptcm")
VALID_CLASSIFIERS = ("mlp", "tabpfn")
VALID_MODELS = ("alphanovo", "instanovo")

# Valid amino acids
VALID_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
_UNIMOD_RE = re.compile(r"\[UNIMOD:\d+\]")

# All 24 fragment types supported by PTCM_631
CHARGED_FRAG_TYPES = [
    "a_z1",
    "a_z2",
    "b_z1",
    "b_z2",
    "c_z1",
    "c_z2",
    "x_z1",
    "x_z2",
    "y_z1",
    "y_z2",
    "z_z1",
    "z_z2",
    "b_H2O_z1",
    "b_H2O_z2",
    "b_NH3_z1",
    "b_NH3_z2",
    "c_lossH_z1",
    "c_lossH_z2",
    "y_H2O_z1",
    "y_H2O_z2",
    "y_NH3_z1",
    "y_NH3_z2",
    "z_addH_z1",
    "z_addH_z2",
]


# ---------------------------------------------------------------------------
# HDF I/O
# ---------------------------------------------------------------------------


def get_sorted_hdf_files(hdf_dir: Path) -> list[Path]:
    """Get sorted list of HDF files.

    Parameters
    ----------
    hdf_dir : Path
        Directory containing HDF files.

    Returns
    -------
    list[Path]
        Sorted list of ``.hdf`` file paths.
    """
    return sorted(hdf_dir.glob("*.hdf"))


def load_spectrum_from_hdf(
    hdf_path: Path,
    spec_idx: int,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Load a single spectrum from an HDF file.

    Parameters
    ----------
    hdf_path : Path
        Path to the experimental HDF file.
    spec_idx : int
        Spectrum index within the file.

    Returns
    -------
    mz : np.ndarray
        Fragment m/z values.
    intensity : np.ndarray
        Fragment intensities.
    precursor_mz : float
        Precursor m/z.
    charge : int
        Precursor charge state.
    """
    with h5py.File(hdf_path, "r") as f:
        precursor_df = f["library"]["precursor_df"]
        fragment_df = f["library"]["fragment_df"]

        start = int(precursor_df["flat_frag_start_idx"][spec_idx])
        stop = int(precursor_df["flat_frag_stop_idx"][spec_idx])

        mz = np.array(fragment_df["mz"][start:stop])
        intensity = np.array(fragment_df["intensity"][start:stop])
        precursor_mz = float(precursor_df["precursor_mz"][spec_idx])
        charge = int(precursor_df["charge"][spec_idx])

        return mz, intensity, precursor_mz, charge


# ---------------------------------------------------------------------------
# Spectral matching
# ---------------------------------------------------------------------------


def compute_spectral_features(
    pred_mz: np.ndarray,
    pred_int: np.ndarray,
    exp_mz: np.ndarray,
    exp_int: np.ndarray,
    tolerance: float = 0.02,
) -> tuple[float, int, float, float]:
    """Compute spectral matching features between predicted and experimental spectra.

    Parameters
    ----------
    pred_mz : np.ndarray
        Predicted fragment m/z values.
    pred_int : np.ndarray
        Predicted fragment intensities.
    exp_mz : np.ndarray
        Experimental fragment m/z values.
    exp_int : np.ndarray
        Experimental fragment intensities.
    tolerance : float
        m/z matching tolerance in Da.

    Returns
    -------
    ion_match_rate : float
        Fraction of predicted peaks that matched experimental peaks.
    n_matched : int
        Number of matched peaks.
    intensity_fraction : float
        Fraction of experimental intensity covered by matches.
    spectral_angle : float
        Normalized spectral angle between matched peak intensities (0-1).
    """
    if len(pred_mz) == 0 or len(exp_mz) == 0:
        return 0.0, 0, 0.0, 0.0

    if len(exp_mz) > 1 and exp_mz[0] > exp_mz[-1]:
        sort_idx = np.argsort(exp_mz)
        exp_mz = exp_mz[sort_idx]
        exp_int = exp_int[sort_idx]

    n_matched = 0
    matched_intensity = 0.0
    total_exp_intensity = np.sum(exp_int)

    matched_pred_intensities: list[float] = []
    matched_exp_intensities: list[float] = []

    for i, mz in enumerate(pred_mz):
        idx = bisect.bisect_left(exp_mz, mz)
        match_found = False
        matched_exp_idx = None

        if idx < len(exp_mz) and exp_mz[idx] - mz < tolerance:
            match_found = True
            matched_exp_idx = idx
        elif idx > 0 and mz - exp_mz[idx - 1] < tolerance:
            match_found = True
            matched_exp_idx = idx - 1

        if match_found:
            n_matched += 1
            matched_intensity += exp_int[matched_exp_idx]
            matched_pred_intensities.append(pred_int[i])
            matched_exp_intensities.append(exp_int[matched_exp_idx])

    ion_match_rate = n_matched / len(pred_mz) if len(pred_mz) > 0 else 0.0
    intensity_fraction = matched_intensity / total_exp_intensity if total_exp_intensity > 0 else 0.0

    spectral_angle = 0.0
    if len(matched_pred_intensities) >= 3:
        pred_vec = np.array(matched_pred_intensities)
        exp_vec = np.array(matched_exp_intensities)

        pred_norm = np.linalg.norm(pred_vec)
        exp_norm = np.linalg.norm(exp_vec)

        if pred_norm > 1e-10 and exp_norm > 1e-10:
            dot_product = np.dot(pred_vec / pred_norm, exp_vec / exp_norm)
            dot_product = np.clip(dot_product, 0.0, 1.0)
            spectral_angle = 1.0 - (2.0 * np.arccos(dot_product) / np.pi)

    return ion_match_rate, n_matched, intensity_fraction, spectral_angle


# ---------------------------------------------------------------------------
# Sequence handling
# ---------------------------------------------------------------------------


def clean_sequence(seq: str) -> str:
    """Remove modifications and keep only valid amino-acid letters.

    Parameters
    ----------
    seq : str
        Raw peptide sequence (may contain UNIMOD annotations).

    Returns
    -------
    str
        Upper-case amino-acid-only string.
    """
    if pd.isna(seq):
        return ""
    seq = _UNIMOD_RE.sub("", str(seq))
    return "".join(c.upper() for c in seq if c.upper() in VALID_AA)


def normalize_sequence(seq: str) -> str:
    """Remove modifications and normalize I→L for sequence matching.

    Parameters
    ----------
    seq : str
        Raw peptide sequence.

    Returns
    -------
    str
        Upper-case amino-acid-only string with I replaced by L.
    """
    return clean_sequence(seq).replace("I", "L")


# ---------------------------------------------------------------------------
# Mass computation
# ---------------------------------------------------------------------------

# Standard monoisotopic residue masses (matching AlphaNovo's Alphabet via
# alphabase).  Used to recompute delta_mass_ppm for InstaNovo predictions.
RESIDUE_MASSES: dict[str, float] = {
    "A": 71.03711,
    "C": 103.00919,
    "D": 115.02694,
    "E": 129.04259,
    "F": 147.06841,
    "G": 57.02146,
    "H": 137.05891,
    "I": 113.08406,
    "K": 128.09496,
    "L": 113.08406,
    "M": 131.04049,
    "N": 114.04293,
    "P": 97.05276,
    "Q": 128.05858,
    "R": 156.10111,
    "S": 87.03203,
    "T": 101.04768,
    "V": 99.06841,
    "W": 186.07931,
    "Y": 163.06333,
}
PROTON_MASS = 1.007276467
WATER_MASS = 18.01056468403


def compute_theoretical_mz(sequence: str, charge: int) -> float:
    """Compute theoretical precursor m/z from amino acid sequence.

    Parameters
    ----------
    sequence : str
        Raw peptide sequence (may contain UNIMOD annotations).
    charge : int
        Precursor charge state.

    Returns
    -------
    float
        Theoretical m/z, or 0.0 if the sequence contains unknown residues.
    """
    clean = clean_sequence(sequence)
    if not clean:
        return 0.0
    mass = sum(RESIDUE_MASSES.get(aa, 0.0) for aa in clean) + WATER_MASS
    return (mass + charge * PROTON_MASS) / charge


def compute_delta_mass_ppm(sequence: str, precursor_mz: float, charge: int) -> float:
    """Compute precursor mass error in parts per million.

    Parameters
    ----------
    sequence : str
        Raw peptide sequence (may contain UNIMOD annotations).
    precursor_mz : float
        Observed precursor m/z.
    charge : int
        Precursor charge state.

    Returns
    -------
    float
        ``(observed - theoretical) / theoretical * 1e6``, or ``nan`` if the
        theoretical m/z cannot be computed.
    """
    theoretical_mz = compute_theoretical_mz(sequence, charge)
    if theoretical_mz <= 0:
        return float("nan")
    return (precursor_mz - theoretical_mz) / theoretical_mz * 1e6


# ---------------------------------------------------------------------------
# Beam features
# ---------------------------------------------------------------------------


def compute_beam_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute beam search features from beam log-probability columns.

    Dynamically detects all ``log_probs_beam_*`` columns (1-indexed after
    re-indexing) and computes ``margin``, ``median_margin``, and ``entropy``.
    Works with any number of beams (5, 50, etc.).

    The ``log_probs`` column is NOT used -- this avoids double-counting
    (AlphaNovo, where ``log_probs == log_probs_beam_1``) and model-mixing
    (InstaNovo, where ``log_probs`` comes from InstaNovo+ while beam
    columns come from raw InstaNovo).

    All features are computed in probability space for consistency.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain at least ``log_probs_beam_1`` and ``log_probs_beam_2``.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with beam features added/updated.
    """
    df = df.copy()

    beam_log_cols = sorted(
        [c for c in df.columns if re.match(r"log_probs_beam_\d+$", c)],
        key=lambda c: int(c.split("_")[-1]),
    )
    if len(beam_log_cols) < 2:
        raise ValueError(f"Need at least 2 log_probs_beam_* columns, found {len(beam_log_cols)}: {beam_log_cols}")

    beam_probs = np.column_stack([np.exp(np.clip(df[c].values, -50, 0)) for c in beam_log_cols])

    # beam_1 is always the top beam candidate
    top_probs = beam_probs[:, 0]

    # margin: beam_1 - beam_2 (top vs second-best, same model)
    df["margin"] = top_probs - beam_probs[:, 1]

    # median_margin: beam_1 - median(beam_2..N) (exclude top from comparison)
    df["median_margin"] = top_probs - np.median(beam_probs[:, 1:], axis=1)

    # entropy: vectorised Shannon entropy over all beam probs (normalised)
    beam_sum = beam_probs.sum(axis=1, keepdims=True)
    beam_sum = np.where(beam_sum < 1e-30, 1.0, beam_sum)
    beam_normed = beam_probs / beam_sum
    # H = -sum(p * log(p)), with 0*log(0) = 0
    log_probs = np.where(beam_normed > 0, np.log(beam_normed), 0.0)
    df["entropy"] = -(beam_normed * log_probs).sum(axis=1)

    return df


# ---------------------------------------------------------------------------
# FASTA labels
# ---------------------------------------------------------------------------


def load_fasta_labels(
    cache_name: str,
    cache_dir: Path,
) -> pd.DataFrame:
    """Load FASTA mapping labels from cached parquet (deduplicated by sequence).

    Parameters
    ----------
    cache_name : str
        Cache file prefix, e.g. ``"alphanovo_raw"`` or ``"instanovo_raw"``.
    cache_dir : Path
        Directory containing cached parquet files.

    Returns
    -------
    pd.DataFrame
        Columns: ``sequence``, ``maps_to_fasta`` (one row per unique sequence).
    """
    path = cache_dir / f"{cache_name}_with_fasta_mapping.parquet"
    if not path.exists():
        raise FileNotFoundError(f"FASTA mapping cache not found: {path}")
    df = pd.read_parquet(path)[["sequence", "maps_to_fasta"]]
    # Normalize I→L in cached sequences to match normalize_sequence() output
    df["sequence"] = df["sequence"].str.replace("I", "L", regex=False)
    # Deduplicate: if any occurrence maps to FASTA, mark the sequence as True
    return df.groupby("sequence", as_index=False)["maps_to_fasta"].max()


# ---------------------------------------------------------------------------
# Context key mapping (for PeptDeepPTCM)
# ---------------------------------------------------------------------------


def build_context_key_mapping(
    context_path: Path,
    raw_names: list[str],
) -> dict[str, tuple[str, str, str]]:
    """Build mapping from raw_name to (project, partition, raw_name) indicators.

    Parameters
    ----------
    context_path : Path
        Path to contexts_PTCM598.json.
    raw_names : list[str]
        Raw file names to find context entries for.

    Returns
    -------
    dict[str, tuple[str, str, str]]
        Mapping from raw_name to (metadata_project_name,
        metadata_partition_name, metadata_raw_name).
    """
    with open(context_path) as f:
        ctx = json.load(f)

    mapping: dict[str, tuple[str, str, str]] = {}
    for raw_name in raw_names:
        matches = [k for k in ctx if k.endswith(f"/{raw_name}")]
        if not matches:
            logger.warning(f"No context entry found for raw_name: {raw_name}")
            continue

        best_match = sorted(matches, key=lambda k: "muller_2024_5" not in k)[0]
        parts = best_match.split("/")
        if len(parts) >= 3:
            project = parts[0]
            partition = "/".join(parts[1:-1])
            mapping[raw_name] = (project, partition, raw_name)
        else:
            logger.warning(f"Unexpected context key format: {best_match}")

    return mapping


# ---------------------------------------------------------------------------
# Winnow MLP training
# ---------------------------------------------------------------------------


def train_winnow_mlp(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    n_folds: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """Train Winnow-style MLP(50,50) with 5-fold stratified CV.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape (n_samples, n_features).
    y : np.ndarray
        Binary labels of shape (n_samples,).
    feature_names : list[str]
        Feature column names (for logging).
    n_folds : int
        Number of cross-validation folds.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Out-of-fold predictions of shape (n_samples,).
    """
    # Guard: need enough positive/negative samples for stratified k-fold
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    min_per_class = n_folds
    if n_pos < min_per_class or n_neg < min_per_class:
        logger.warning(
            f"Too few samples for {n_folds}-fold stratified CV "
            f"(positives={n_pos}, negatives={n_neg}, need >= {min_per_class} each). "
            f"Returning raw scores unchanged."
        )
        return np.full(len(y), np.nan)

    # Replace NaN/inf with 0
    mask = ~np.isfinite(X)
    if mask.any():
        logger.warning(f"Replacing {mask.sum()} non-finite feature values with 0")
        X = X.copy()
        X[mask] = 0.0

    logger.info(f"Feature matrix: {X.shape}, label balance: {y.mean():.3f}, features: {feature_names}")

    oof_predictions = np.full(len(y), np.nan)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    for fold_i, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        logger.info(f"Fold {fold_i + 1}/{n_folds}: train={len(train_idx):,}, val={len(val_idx):,}")

        X_train, X_val = X[train_idx], X[val_idx]
        y_train = y[train_idx]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        clf = MLPClassifier(
            hidden_layer_sizes=(50, 50),
            learning_rate_init=0.001,
            alpha=0.0001,
            max_iter=1000,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=random_state,
        )
        clf.fit(X_train_scaled, y_train)

        proba = clf.predict_proba(X_val_scaled)[:, 1]
        oof_predictions[val_idx] = proba

        val_acc = ((proba >= 0.5) == y[val_idx]).mean()
        logger.info(f"  Fold {fold_i + 1} val accuracy: {val_acc:.4f}")

    return oof_predictions


# ---------------------------------------------------------------------------
# TabPFN training
# ---------------------------------------------------------------------------


def train_tabpfn(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    n_folds: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """Train TabPFN with 5-fold stratified CV, return OOF predictions.

    No StandardScaler needed — TabPFN handles preprocessing internally.
    Uses subsampling + ensembling for datasets > 50K rows.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape (n_samples, n_features).
    y : np.ndarray
        Binary labels of shape (n_samples,).
    feature_names : list[str]
        Feature column names (for logging).
    n_folds : int
        Number of cross-validation folds.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Out-of-fold predictions of shape (n_samples,).
    """
    from tabpfn import TabPFNClassifier

    # Guard: need enough positive/negative samples for stratified k-fold
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    min_per_class = n_folds
    if n_pos < min_per_class or n_neg < min_per_class:
        logger.warning(
            f"Too few samples for {n_folds}-fold stratified CV "
            f"(positives={n_pos}, negatives={n_neg}, need >= {min_per_class} each). "
            f"Returning raw scores unchanged."
        )
        return np.full(len(y), np.nan)

    # Replace NaN/inf with 0
    mask = ~np.isfinite(X)
    if mask.any():
        logger.warning(f"Replacing {mask.sum()} non-finite feature values with 0")
        X = X.copy()
        X[mask] = 0.0

    logger.info(f"Feature matrix: {X.shape}, label balance: {y.mean():.3f}, features: {feature_names}")

    oof_predictions = np.full(len(y), np.nan)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    for fold_i, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        logger.info(f"Fold {fold_i + 1}/{n_folds}: train={len(train_idx):,}, val={len(val_idx):,}")

        X_train, X_val = X[train_idx], X[val_idx]
        y_train = y[train_idx]

        clf = TabPFNClassifier(
            ignore_pretraining_limits=True,
            inference_config={"SUBSAMPLE_SAMPLES": 50000},
            n_estimators=16,
            memory_saving_mode=True,
            fit_mode="low_memory",
            random_state=random_state,
        )
        clf.fit(X_train, y_train)

        proba = clf.predict_proba(X_val)[:, 1]
        oof_predictions[val_idx] = proba

        val_acc = ((proba >= 0.5) == y[val_idx]).mean()
        logger.info(f"  Fold {fold_i + 1} val accuracy: {val_acc:.4f}")

    return oof_predictions


# ---------------------------------------------------------------------------
# Full-retrain prediction for unlabeled spectra
# ---------------------------------------------------------------------------


def predict_unlabeled(
    classifier: str,
    X_labeled: np.ndarray,
    y_labeled: np.ndarray,
    X_unlabeled: np.ndarray,
    random_state: int = 42,
) -> np.ndarray:
    """Train on all labeled data and predict unlabeled spectra.

    Called after 5-fold CV to produce calibrated scores for spectra
    that lack search engine ground truth.

    Parameters
    ----------
    classifier : str
        ``"mlp"`` or ``"tabpfn"``.
    X_labeled : np.ndarray
        Feature matrix of shape (n_labeled, n_features).
    y_labeled : np.ndarray
        Binary labels of shape (n_labeled,).
    X_unlabeled : np.ndarray
        Feature matrix of shape (n_unlabeled, n_features).
    random_state : int
        Random seed.

    Returns
    -------
    np.ndarray
        Predictions of shape (n_unlabeled,).
    """
    # Clean non-finite values
    for arr in (X_labeled, X_unlabeled):
        mask = ~np.isfinite(arr)
        if mask.any():
            arr[mask] = 0.0

    if classifier == "mlp":
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_labeled)
        X_pred = scaler.transform(X_unlabeled)
        clf = MLPClassifier(
            hidden_layer_sizes=(50, 50),
            learning_rate_init=0.001,
            alpha=0.0001,
            max_iter=1000,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=random_state,
        )
        clf.fit(X_train, y_labeled)
        return clf.predict_proba(X_pred)[:, 1]

    # TabPFN
    from tabpfn import TabPFNClassifier

    clf = TabPFNClassifier(
        ignore_pretraining_limits=True,
        inference_config={"SUBSAMPLE_SAMPLES": 50000},
        n_estimators=16,
        memory_saving_mode=True,
        fit_mode="low_memory",
        random_state=random_state,
    )
    clf.fit(X_labeled, y_labeled)
    return clf.predict_proba(X_unlabeled)[:, 1]


# ---------------------------------------------------------------------------
# SLURM helpers
# ---------------------------------------------------------------------------


_URL_RE = re.compile(r"^https?://[a-zA-Z0-9._:/-]+$")


def validate_url(url: str, name: str = "URL") -> None:
    """Validate that *url* looks like a safe HTTP(S) URL.

    Raises
    ------
    ValueError
        If the URL contains unexpected characters.
    """
    if not _URL_RE.match(url):
        raise ValueError(f"Invalid {name}: {url!r}. Must be an http(s) URL with no special characters.")


def sbatch_submit(script: str, dependency: str | None = None) -> str | None:
    """Submit a SLURM job and return the job ID.

    Parameters
    ----------
    script : str
        SLURM job script content.
    dependency : str | None
        SLURM dependency string, e.g. ``"afterok:12345"``.

    Returns
    -------
    str | None
        SLURM job ID, or None on failure.
    """
    import subprocess

    from rich.console import Console

    console = Console()

    cmd = ["sbatch"]
    if dependency:
        cmd.append(f"--dependency={dependency}")

    result = subprocess.run(
        cmd,
        input=script,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode == 0:
        return result.stdout.strip().split()[-1]
    console.print(f"  [red]sbatch failed: {result.stderr.strip()}[/red]")
    return None


def submit_job(
    script: str,
    description: str,
    *,
    after: str | list[str] | None = None,
) -> str | None:
    """Submit a SLURM job with dependency formatting and console logging.

    Higher-level wrapper around :func:`sbatch_submit` that handles the
    common pattern of converting raw job ID(s) to an ``afterok:`` dependency
    string and printing the outcome.

    Parameters
    ----------
    script : str
        SLURM job script content.
    description : str
        Human-readable label for log messages (e.g. ``"Score array"``).
    after : str | list[str] | None
        Job ID(s) this job should wait for.  A single string or list of
        strings are automatically wrapped in ``afterok:``.

    Returns
    -------
    str | None
        SLURM job ID on success, ``None`` on failure.
    """
    from rich.console import Console

    console = Console()

    if isinstance(after, list):
        dep_str = f"afterok:{':'.join(after)}" if after else None
    elif after is not None:
        dep_str = f"afterok:{after}"
    else:
        dep_str = None

    job_id = sbatch_submit(script, dependency=dep_str)
    if job_id:
        console.print(f"  [green]{description}: {job_id}[/green]")
    else:
        console.print(f"  [red]{description}: failed to submit[/red]")
    return job_id


def get_num_hdf_files(hdf_dir: Path) -> int:
    """Count the number of HDF files in *hdf_dir*.

    Parameters
    ----------
    hdf_dir : Path
        Directory containing HDF files.
    """
    return len(list(hdf_dir.glob("*.hdf")))
