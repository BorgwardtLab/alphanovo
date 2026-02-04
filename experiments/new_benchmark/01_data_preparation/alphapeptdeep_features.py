"""AlphaPeptDeep-based calibration features for Winnow.

This module provides AlphaPeptDeep-based features for the Winnow calibration
pipeline, using AlphaPeptDeep for MS2 spectrum prediction.

Usage:
    from utils.alphapeptdeep_features import AlphaPeptDeepFeatures

    calibrator = ProbabilityCalibrator()
    calibrator.add_feature(AlphaPeptDeepFeatures(mz_tolerance=0.02))
    # ... use calibrator as normal
"""

from __future__ import annotations

import bisect
from collections.abc import Iterator
from math import isnan
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from loguru import logger

if TYPE_CHECKING:
    from winnow.datasets.calibration_dataset import CalibrationDataset

# Lazy import to avoid loading heavy models at import time
_model_manager = None


def _get_model_manager():
    """Lazily load AlphaPeptDeep model manager."""
    global _model_manager
    if _model_manager is None:
        from peptdeep.pretrained_models import ModelManager

        logger.info("Loading AlphaPeptDeep model...")
        _model_manager = ModelManager()
        _model_manager.load_installed_models()
        logger.info("AlphaPeptDeep model loaded")
    return _model_manager


def map_modification(peptide: list[str]) -> list[str]:
    """Convert carbamidomethylated Cysteine to unmodified token representation.

    This ensures compatibility with AlphaPeptDeep models.

    Parameters
    ----------
    peptide : List[str]
        A list of residues representing the peptide sequence.

    Returns
    -------
    List[str]
        A list of residues with modifications mapped to standard notation.
    """
    return ["C" if residue == "C[UNIMOD:4]" else residue for residue in peptide]


def clean_sequence(seq: str) -> str:
    """Clean sequence for AlphaPeptDeep - keep only valid amino acids.

    Parameters
    ----------
    seq : str
        The peptide sequence, potentially containing modifications or invalid characters.

    Returns
    -------
    str
        Cleaned sequence with only standard amino acid characters.
    """
    valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
    cleaned = "".join(c.upper() for c in seq if c.upper() in valid_aa)
    return cleaned


def find_matching_ions(
    source_mz: list[float],
    target_mz: list[float],
    target_intensities: list[float],
    mz_tolerance: float,
) -> tuple[float, float]:
    """Find matching ions between source and target spectra based on m/z.

    Parameters
    ----------
    source_mz : List[float]
        List of m/z values from the source (predicted) spectrum.
    target_mz : List[float]
        List of m/z values from the target (experimental) spectrum.
    target_intensities : List[float]
        List of intensities corresponding to target m/z values.
    mz_tolerance : float
        Tolerance for matching m/z values.

    Returns
    -------
    Tuple[float, float]
        Fraction of matched ions and average intensity of matched ions.
    """
    if isinstance(source_mz, float) and isnan(source_mz):
        return 0.0, 0.0
    if len(source_mz) == 0 or len(target_mz) == 0:
        return 0.0, 0.0

    num_matches, match_intensity = 0, 0.0
    total_intensity = sum(target_intensities)
    if total_intensity == 0:
        return 0.0, 0.0

    for ion_mz in source_mz:
        nearest = bisect.bisect_left(target_mz, ion_mz)
        if nearest < len(target_mz):
            if target_mz[nearest] - ion_mz < mz_tolerance:
                num_matches += 1
                match_intensity += target_intensities[nearest]
                continue
        if nearest > 0:
            if ion_mz - target_mz[nearest - 1] < mz_tolerance:
                num_matches += 1
                match_intensity += target_intensities[nearest - 1]

    return num_matches / len(source_mz), match_intensity / total_intensity


def compute_ion_identifications(
    dataset: pd.DataFrame, source_column: str, mz_tolerance: float
) -> Iterator[tuple[list[float], list[float]]]:
    """Compute ion match rate and match intensity for each spectrum.

    Parameters
    ----------
    dataset : pd.DataFrame
        DataFrame containing mass spectrum data with mz_array and intensity_array columns.
    source_column : str
        Column name containing theoretical/predicted m/z values.
    mz_tolerance : float
        Mass tolerance for matching ions.

    Returns
    -------
    Iterator[Tuple[List[float], List[float]]]
        Iterator of (ion_match_rate, match_intensity) pairs.
    """
    matches = [
        find_matching_ions(
            source_mz=row[source_column],
            target_mz=row["mz_array"],
            target_intensities=row["intensity_array"],
            mz_tolerance=mz_tolerance,
        )
        for _, row in dataset.iterrows()
    ]
    return zip(*matches, strict=False)


def predict_ms2_batch_alphapeptdeep(
    sequences: list[str],
    charges: list[int],
    nce: float = 30.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Predict MS2 spectra for peptides using AlphaPeptDeep.

    Parameters
    ----------
    sequences : List[str]
        List of peptide sequences.
    charges : List[int]
        List of precursor charges.
    nce : float, optional
        Normalized collision energy, by default 30.0.

    Returns
    -------
    List[Tuple[np.ndarray, np.ndarray]]
        List of (mz_array, intensity_array) tuples for each peptide.
    """
    model_mgr = _get_model_manager()

    try:
        # Clean sequences
        cleaned_sequences = [clean_sequence(s) for s in sequences]

        # Filter out short sequences
        valid_indices = [i for i, s in enumerate(cleaned_sequences) if len(s) >= 6]
        if not valid_indices:
            return [(np.array([]), np.array([]))] * len(sequences)

        valid_sequences = [cleaned_sequences[i] for i in valid_indices]
        valid_charges = [charges[i] for i in valid_indices]

        precursor_df = pd.DataFrame(
            {
                "sequence": valid_sequences,
                "mods": [""] * len(valid_sequences),
                "mod_sites": [""] * len(valid_sequences),
                "charge": valid_charges,
                "nce": [nce] * len(valid_sequences),
            }
        )

        result = model_mgr.predict_all(precursor_df, predict_items=["ms2"])

        # Initialize results
        results = [(np.array([]), np.array([]))] * len(sequences)

        if "fragment_mz_df" in result and "fragment_intensity_df" in result:
            frag_mz_df = result["fragment_mz_df"]
            frag_int_df = result["fragment_intensity_df"]
            pred_df = result["precursor_df"]

            for result_idx, orig_idx in enumerate(valid_indices):
                try:
                    start_idx = int(pred_df["frag_start_idx"].iloc[result_idx])
                    stop_idx = int(pred_df["frag_stop_idx"].iloc[result_idx])
                    mz_slice = frag_mz_df.iloc[start_idx:stop_idx].values.flatten()
                    int_slice = frag_int_df.iloc[start_idx:stop_idx].values.flatten()

                    # Filter valid peaks and sort by m/z
                    mask = (mz_slice > 0) & (int_slice > 0) & np.isfinite(mz_slice) & np.isfinite(int_slice)
                    mz_valid = mz_slice[mask]
                    int_valid = int_slice[mask]

                    # Sort by m/z
                    sort_idx = np.argsort(mz_valid)
                    results[orig_idx] = (mz_valid[sort_idx], int_valid[sort_idx])
                except Exception:
                    pass

        return results
    except Exception as e:
        logger.debug(f"AlphaPeptDeep batch prediction failed: {e}")
        return [(np.array([]), np.array([]))] * len(sequences)


class AlphaPeptDeepFeatures:
    """AlphaPeptDeep-based features for Winnow calibration.

    This class provides MS2 spectrum prediction using AlphaPeptDeep.

    Parameters
    ----------
    mz_tolerance : float
        Mass tolerance in Da for matching predicted to experimental peaks.
    nce : float, optional
        Normalized collision energy for predictions, by default 30.0.
    batch_size : int, optional
        Batch size for predictions, by default 500.

    Example
    -------
    >>> from utils.alphapeptdeep_features import AlphaPeptDeepFeatures
    >>> from winnow.calibration.calibrator import ProbabilityCalibrator
    >>>
    >>> calibrator = ProbabilityCalibrator()
    >>> calibrator.add_feature(AlphaPeptDeepFeatures(mz_tolerance=0.02))
    """

    def __init__(
        self,
        mz_tolerance: float,
        nce: float = 30.0,
        batch_size: int = 500,
    ) -> None:
        self.mz_tolerance = mz_tolerance
        self.nce = nce
        self.batch_size = batch_size

    @property
    def dependencies(self) -> list:
        """Return list of feature dependencies.

        AlphaPeptDeepFeatures has no dependencies.

        Returns
        -------
        list
            Empty list since there are no dependencies.
        """
        return []

    @property
    def name(self) -> str:
        """Return the feature name.

        Returns
        -------
        str
            The feature identifier.
        """
        return "AlphaPeptDeep Features"

    @property
    def columns(self) -> list[str]:
        """Return column names for computed features.

        Returns
        -------
        List[str]
            Column names: ["ion_matches", "ion_match_intensity"].
        """
        return ["ion_matches", "ion_match_intensity"]

    def prepare(self, dataset: CalibrationDataset) -> None:
        """Prepare dataset for feature computation.

        Parameters
        ----------
        dataset : CalibrationDataset
            The dataset to prepare.
        """
        # Pre-load the model
        _get_model_manager()

    def compute(self, dataset: CalibrationDataset) -> None:
        """Compute AlphaPeptDeep features for the dataset.

        Uses AlphaPeptDeep to predict MS2 spectra for peptide sequences,
        then computes ion matches between predicted and experimental spectra.

        Parameters
        ----------
        dataset : CalibrationDataset
            The dataset containing metadata for predictions.
        """
        # Extract sequences and charges
        sequences = ["".join(peptide) for peptide in dataset.metadata["prediction"].apply(map_modification)]
        charges = dataset.metadata["precursor_charge"].tolist()

        all_mz = []
        all_intensity = []

        # Process in batches
        n_samples = len(sequences)
        for i in range(0, n_samples, self.batch_size):
            batch_end = min(i + self.batch_size, n_samples)
            batch_seqs = sequences[i:batch_end]
            batch_charges = charges[i:batch_end]

            predictions = predict_ms2_batch_alphapeptdeep(batch_seqs, batch_charges, self.nce)

            for mz, intensity in predictions:
                all_mz.append(mz.tolist() if len(mz) > 0 else [])
                all_intensity.append(intensity.tolist() if len(intensity) > 0 else [])

        # Store predictions in dataset
        dataset.metadata["alphapeptdeep_mz"] = all_mz
        dataset.metadata["alphapeptdeep_intensity"] = all_intensity

        # Compute ion matches with AlphaPeptDeep predictions
        ion_matches, match_intensity = compute_ion_identifications(
            dataset=dataset.metadata,
            source_column="alphapeptdeep_mz",
            mz_tolerance=self.mz_tolerance,
        )
        dataset.metadata["ion_matches"] = ion_matches
        dataset.metadata["ion_match_intensity"] = match_intensity

        # Log summary
        scored = sum(1 for mz in all_mz if len(mz) > 0)
        logger.info(f"AlphaPeptDeep scored {scored}/{n_samples} peptides")


class AlphaPeptDeepChimericFeatures:
    """AlphaPeptDeep-based chimeric features for Winnow calibration.

    This class provides a drop-in replacement for ChimericFeatures,
    using AlphaPeptDeep for MS2 spectrum prediction of runner-up sequences.

    Parameters
    ----------
    mz_tolerance : float
        Mass tolerance in Da for matching predicted to experimental peaks.
    nce : float, optional
        Normalized collision energy for predictions, by default 30.0.
    """

    def __init__(self, mz_tolerance: float, nce: float = 30.0) -> None:
        self.mz_tolerance = mz_tolerance
        self.nce = nce

    @property
    def dependencies(self) -> list:
        """Return list of feature dependencies."""
        return []

    @property
    def name(self) -> str:
        """Return the feature name."""
        return "AlphaPeptDeep Chimeric Features"

    @property
    def columns(self) -> list[str]:
        """Return column names for computed features."""
        return ["chimeric_ion_matches", "chimeric_ion_match_intensity"]

    def prepare(self, dataset: CalibrationDataset) -> None:
        """Prepare dataset for feature computation."""

    def compute(self, dataset: CalibrationDataset) -> None:
        """Compute chimeric features using AlphaPeptDeep.

        Uses AlphaPeptDeep to predict MS2 spectra for runner-up peptide sequences.

        Parameters
        ----------
        dataset : CalibrationDataset
            The dataset containing beam search predictions.
        """
        if dataset.predictions is None:
            raise ValueError("dataset.predictions cannot be None")

        # Get runner-up sequences
        sequences = [
            "".join(map_modification(items[1].sequence)) if len(items) > 1 else "" for items in dataset.predictions
        ]
        charges = dataset.metadata["precursor_charge"].tolist()

        predictions = predict_ms2_batch_alphapeptdeep(sequences, charges, self.nce)

        all_mz = []
        all_intensity = []
        for mz, intensity in predictions:
            all_mz.append(mz.tolist() if len(mz) > 0 else [])
            all_intensity.append(intensity.tolist() if len(intensity) > 0 else [])

        dataset.metadata["runner_up_alphapeptdeep_mz"] = all_mz
        dataset.metadata["runner_up_alphapeptdeep_intensity"] = all_intensity

        ion_matches, match_intensity = compute_ion_identifications(
            dataset=dataset.metadata,
            source_column="runner_up_alphapeptdeep_mz",
            mz_tolerance=self.mz_tolerance,
        )
        dataset.metadata["chimeric_ion_matches"] = ion_matches
        dataset.metadata["chimeric_ion_match_intensity"] = match_intensity
