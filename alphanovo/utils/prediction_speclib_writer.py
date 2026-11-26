"""Annotate predicted peptides and optionally export their spectra.

Each candidate is one predicted peptide; beam search produces several candidates
per spectrum, ranked by ``beam_rank``. Spectra are identified by
``(source_file, spec_idx)``, and candidates by that pair plus ``beam_rank``.
Matching and metric definitions come from alphabase. Observed peaks are retained
per candidate only when a spectral-library export is requested.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from alphabase.peptide.fragment import (
    FRAGMENT_TYPES,
    UNANNOTATED_TYPE,
    parse_charged_frag_type,
)
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphanovo.constants import CHARGED_FRAG_TYPES
from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.anchor_bag import format_anchor_bag
from alphanovo.utils.data import PREDICTION_COLUMN_BAGS, PREDICTION_COLUMN_PEPTIDE_MODIFIED, Results
from alphanovo.utils.fragment_annotation import (
    FragmentAnnotations,
    ObservedSpectra,
    TheoreticalFragments,
    annotate_fragments,
)

SPECTRUM_IDENTITY = ["source_file", "spec_idx"]
CANDIDATE_IDENTITY = [*SPECTRUM_IDENTITY, "beam_rank"]
PRECURSOR_METRICS = ("pif", "sequence_coverage", "sequence_gini", "normalized_count", "mass_accuracy")
ANNOTATION_COLUMNS = (PREDICTION_COLUMN_BAGS, *PRECURSOR_METRICS)


def decode_prediction_table(predictions: pd.DataFrame, alphabet: Alphabet) -> pd.DataFrame:
    """Decode the peptide strings and modification sites shared by CSV and spectral-library export.

    Parameters
    ----------
    predictions : pd.DataFrame
        Candidates with a ``peptide_prediction`` token sequence per row.
    alphabet : Alphabet
        Checkpoint token vocabulary.

    Returns
    -------
    pd.DataFrame
        Modified peptide, unmodified sequence, modification names and sites, indexed like the predictions.
    """
    return pd.DataFrame(
        predictions["peptide_prediction"].map(alphabet.decode_peptidoform).tolist(),
        columns=[PREDICTION_COLUMN_PEPTIDE_MODIFIED, "sequence", "mods", "mod_sites"],
        index=predictions.index,
    )


def _prepare_predictions_table(predictions: pd.DataFrame, decoded: pd.DataFrame) -> pd.DataFrame:
    """Retain AlphaNovo's peptide-length restriction and candidate identity."""
    decoded = decoded[["sequence", "mods", "mod_sites"]].copy()
    decoded["nAA"] = decoded["sequence"].str.len()
    valid = decoded["nAA"].between(1, 50)
    if not valid.all():
        logger.warning(
            f"Dropping {int((~valid).sum())} candidates outside AlphaNovo's peptide-length range of 1 to 50."
        )
    return predictions[CANDIDATE_IDENTITY].join(decoded).loc[valid].reset_index(drop=True)


def _attach_source_metadata(predictions: pd.DataFrame, source_precursor: pd.DataFrame) -> pd.DataFrame:
    """Attach required source fields and available acquisition metadata by spectrum identity."""
    ColumnConfig.require_precursor_mz_observed(source_precursor.columns, source="source spectra")
    columns = [
        *SPECTRUM_IDENTITY,
        "flat_frag_start_idx",
        "flat_frag_stop_idx",
        "charge",
        ColumnConfig.precursor_mz_observed_col,
        *source_precursor.columns.intersection(["rt", "rt_norm", "rt_max", "nce", "activation"]),
    ]
    joined = predictions.merge(source_precursor[columns], on=SPECTRUM_IDENTITY, how="left", validate="many_to_one")
    unmatched = joined[["flat_frag_start_idx", "flat_frag_stop_idx"]].isna().any(axis=1)
    if unmatched.any():
        missing = joined.loc[unmatched, SPECTRUM_IDENTITY].drop_duplicates().head(5).to_dict("records")
        raise ValueError(f"No spectrum for {int(unmatched.sum())} predictions, e.g. {missing}")
    return joined


def _offsets(lengths: np.ndarray) -> np.ndarray:
    return np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))


def _theoretical_fragments(candidates: pd.DataFrame) -> tuple[TheoreticalFragments, np.ndarray]:
    """Reuse mass matrices in AlphaBase's peptide-length-sorted precursor order."""
    # AlphaBase masks fragment charges above the precursor charge.
    keys = ["sequence", "mods", "mod_sites", "charge"]
    groups = candidates.groupby(keys, sort=False).ngroup().to_numpy()
    unique = SpecLibFlat(charged_frag_types=CHARGED_FRAG_TYPES)
    unique.precursor_df = candidates[[*keys, "nAA"]].drop_duplicates(ignore_index=True)
    unique.calc_fragment_mz_df()
    fragments = TheoreticalFragments(
        np.ascontiguousarray(unique.fragment_mz_df),
        unique.precursor_df[["frag_start_idx", "frag_stop_idx"]].to_numpy(),
        np.argsort(groups),
        _offsets(np.bincount(groups)),
    )
    return fragments, groups


def _gather_indices(starts: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Expand source ranges in their destination order."""
    return np.repeat(starts - offsets[:-1], np.diff(offsets)) + np.arange(offsets[-1])


def _flat_peak_table(
    source: SpecLibFlat,
    candidates: pd.DataFrame,
    peak_offsets: np.ndarray,
    matches: FragmentAnnotations,
) -> pd.DataFrame:
    counts = np.diff(peak_offsets)
    peak_indices = _gather_indices(candidates["peak_start_idx"].to_numpy(), peak_offsets)
    peaks = source.fragment_df.iloc[peak_indices].reset_index(drop=True)
    matched = matches.matched_cells >= 0
    position, col = np.divmod(matches.matched_cells, len(CHARGED_FRAG_TYPES))
    types, charges = zip(*(parse_charged_frag_type(name) for name in CHARGED_FRAG_TYPES), strict=True)
    ions = [FRAGMENT_TYPES[name] for name in types]
    for name, values in (
        ("type", [ion.series_id for ion in ions]),
        ("loss_type", [ion.loss_id for ion in ions]),
        ("charge", charges),
    ):
        peaks[name] = np.where(matched, np.asarray(values, dtype=np.uint8)[col], UNANNOTATED_TYPE)
    forward = np.array([ion.direction_id == 1 for ion in ions])[col]
    n_bonds = np.repeat(candidates["nAA"].to_numpy() - 1, counts)
    number = np.where(forward, position + 1, n_bonds - position)
    peaks["number"] = np.where(matched, number, UNANNOTATED_TYPE).astype(np.uint8)
    peaks["position"] = np.where(matched, position, UNANNOTATED_TYPE).astype(np.uint8)
    peaks["error"] = matches.mass_errors
    peaks["precursor_idx"] = np.repeat(candidates["precursor_idx"].to_numpy(), counts)
    return peaks


def _populate_library(
    library: SpecLibFlat,
    source: SpecLibFlat,
    matches: FragmentAnnotations,
    mz: np.ndarray,
    offsets: tuple[np.ndarray, np.ndarray],
) -> None:
    bond_offsets, peak_offsets = offsets
    precursors = library.precursor_df
    peaks = _flat_peak_table(source, precursors, peak_offsets, matches)
    precursors.drop(columns=["peak_start_idx", "peak_stop_idx"], inplace=True)
    precursors["frag_start_idx"], precursors["frag_stop_idx"] = bond_offsets[:-1], bond_offsets[1:]
    precursors["flat_frag_start_idx"], precursors["flat_frag_stop_idx"] = peak_offsets[:-1], peak_offsets[1:]
    intensity = np.zeros_like(mz)
    matched = matches.matched_cells >= 0
    row, col = np.divmod(matches.matched_cells[matched], len(CHARGED_FRAG_TYPES))
    starts = np.repeat(bond_offsets[:-1], np.diff(peak_offsets))
    intensity[starts[matched] + row, col] = peaks["intensity"].to_numpy()[matched]
    library._fragment_mz_df = pd.DataFrame(mz, columns=CHARGED_FRAG_TYPES)
    library._fragment_intensity_df = pd.DataFrame(intensity, columns=CHARGED_FRAG_TYPES)
    library._fragment_df = peaks
    library._protein_df = source.protein_df.copy() if hasattr(source, "protein_df") else pd.DataFrame()


def attach_annotations(predictions: pd.DataFrame, annotations: pd.DataFrame) -> pd.DataFrame:
    """Join annotations onto predictions by candidate identity.

    Parameters
    ----------
    predictions : pd.DataFrame
        Predictions with ``source_file``, ``spec_idx`` and ``beam_rank``.
    annotations : pd.DataFrame
        Annotation table returned by ``annotate_predictions``.

    Returns
    -------
    pd.DataFrame
        Predictions with annotation columns; skipped candidates receive NaN.
    """
    return predictions.join(annotations.set_index(CANDIDATE_IDENTITY), on=CANDIDATE_IDENTITY, validate="one_to_one")


def annotate_predictions(
    *,
    results: Results,
    alphabet: Alphabet,
    speclib_flat: SpecLibFlat,
    build_speclib: bool = False,
) -> tuple[pd.DataFrame, SpecLibFlat | None]:
    """Match each predicted peptide once and derive its bag and precursor metrics.

    Dense cells retain the last matching peak in source order. Bags use the
    positive cleavage-site intensities from the sequence coverage metric.

    Parameters
    ----------
    results : Results
        Predictions containing candidate identity and ``peptide_prediction``.
    alphabet : Alphabet
        Token decoder for the predicted peptides.
    speclib_flat : SpecLibFlat
        Source spectra with identity, peak ranges, charge and ``precursor_mz_observed``.
    build_speclib : bool, optional
        Retain annotated peaks for export. The default retains only annotations.

    Returns
    -------
    pd.DataFrame
        Candidate identity, ``sequence_with_bags`` and ``PRECURSOR_METRICS``.
    SpecLibFlat or None
        Annotated library with dense matrices, or None when not requested or when
        no candidates meet the peptide-length restriction.
    """
    return annotate_decoded_predictions(
        results.predictions,
        decode_prediction_table(results.predictions, alphabet),
        speclib_flat=speclib_flat,
        build_speclib=build_speclib,
    )


def annotate_decoded_predictions(
    predictions: pd.DataFrame, decoded: pd.DataFrame, *, speclib_flat: SpecLibFlat, build_speclib: bool = False
) -> tuple[pd.DataFrame, SpecLibFlat | None]:
    """Annotate candidates using the same decoded peptides that populate their CSV columns.

    Parameters
    ----------
    predictions : pd.DataFrame
        Predictions keyed by source file, spectrum index and beam rank.
    decoded : pd.DataFrame
        Peptide table from ``decode_prediction_table`` with the same candidate index.
    speclib_flat : SpecLibFlat
        Source precursor metadata and observed peaks.
    build_speclib : bool, optional
        Retain flat peaks and dense fragment matrices for HDF export.

    Returns
    -------
    tuple of pd.DataFrame and optional SpecLibFlat
        Annotations in candidate order and the requested spectral library.
    """
    predictions = _prepare_predictions_table(predictions, decoded)
    if predictions.empty:
        if build_speclib:
            logger.warning("No predictions within the peptide-length range; skipping SpecLib export.")
        return pd.DataFrame(columns=[*CANDIDATE_IDENTITY, *ANNOTATION_COLUMNS]), None
    candidates = _attach_source_metadata(predictions, speclib_flat.precursor_df).rename(
        columns={"flat_frag_start_idx": "peak_start_idx", "flat_frag_stop_idx": "peak_stop_idx"}
    )
    candidates["precursor_idx"] = np.arange(len(candidates))
    library = SpecLibFlat(charged_frag_types=CHARGED_FRAG_TYPES)
    library.precursor_df = candidates
    candidates = library.precursor_df
    fragments, groups = _theoretical_fragments(candidates)
    bounds = candidates[["peak_start_idx", "peak_stop_idx"]].to_numpy()
    peaks = speclib_flat.fragment_df
    intensity = peaks["intensity"].to_numpy()
    # NumPy accumulates half-precision intensities in float32 and integer counts
    # in the platform integer width before returning the result in its output dtype.
    source_dtype = intensity.dtype
    if source_dtype == np.float16:
        intensity = intensity.astype(np.float32)
    elif source_dtype.kind in "bui":
        intensity = intensity.astype(np.uint64 if source_dtype.kind == "u" else np.int64, copy=False)
    spectra = ObservedSpectra(peaks["mz"].to_numpy(), intensity, bounds)
    bond_offsets = _offsets(candidates["nAA"].to_numpy() - 1)
    peak_offsets = _offsets(bounds[:, 1] - bounds[:, 0]) if build_speclib else np.array([], dtype=np.int64)
    matches = annotate_fragments(fragments, spectra, bond_offsets, peak_offsets)
    if build_speclib:
        rows = _gather_indices(fragments.bounds[groups, 0], bond_offsets)
        _populate_library(library, speclib_flat, matches, fragments.mz[rows], (bond_offsets, peak_offsets))
    candidates["pif"] = matches.pif(source_dtype)
    candidates[list(PRECURSOR_METRICS[1:])] = matches.metrics
    # An unmatched precursor promotes AlphaBase's entire mass-accuracy column to float64.
    if np.isfinite(matches.metrics[:, -1]).all():
        candidates["mass_accuracy"] = candidates["mass_accuracy"].astype(np.float32)
    candidates[PREDICTION_COLUMN_BAGS] = [
        format_anchor_bag(sequence, matches.covered_bonds[start:stop])
        for sequence, start, stop in zip(candidates["sequence"], bond_offsets[:-1], bond_offsets[1:], strict=True)
    ]
    annotations = attach_annotations(
        predictions[CANDIDATE_IDENTITY], candidates[[*CANDIDATE_IDENTITY, *ANNOTATION_COLUMNS]]
    )
    return annotations, library if build_speclib else None


def export_predictions_as_speclib(*, results: Results, library: SpecLibFlat, output_path: Path) -> None:
    """Write an annotated candidate library without repeating fragment matching.

    Parameters
    ----------
    results : Results
        Predictions with attached annotations and scores. Serializable prediction
        columns are joined by candidate identity; prepared source fields take precedence.
    library : SpecLibFlat
        Prepared library returned by ``annotate_predictions(build_speclib=True)``.
    output_path : Path
        Destination HDF file. Only actual source metadata is carried through;
        acquisition defaults and duplicate observed masses are not generated.
    """
    columns = results.predictions.columns.difference(
        [*library.precursor_df.columns, "peptide_prediction", "aa_scores", "truth"]
    )
    library._precursor_df = library.precursor_df.join(
        results.predictions.set_index(CANDIDATE_IDENTITY)[columns],
        on=CANDIDATE_IDENTITY,
        validate="one_to_one",
    ).sort_values([*SPECTRUM_IDENTITY, "score"], ascending=[True, True, False], ignore_index=True)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    library.save_hdf(str(output_path))
    logger.info(
        f"Saved SpecLib with {len(library.precursor_df)} precursors and {len(library.fragment_df)} fragments to {output_path}"
    )
