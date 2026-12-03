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
from alphabase.io.hdf import HDF_File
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
from alphanovo.utils.data import (
    PREDICTION_COLUMN_BAGS,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_UNCALIBRATED_SCORE,
)
from alphanovo.utils.fragment_annotation import (
    CandidateOffsets,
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
    return pd.concat([predictions[CANDIDATE_IDENTITY], decoded], axis=1).loc[valid].reset_index(drop=True)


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
    offsets: CandidateOffsets,
) -> None:
    precursors = library.precursor_df
    peaks = _flat_peak_table(source, precursors, offsets.peaks, matches)
    precursors.drop(columns=["peak_start_idx", "peak_stop_idx"], inplace=True)
    precursors["frag_start_idx"], precursors["frag_stop_idx"] = offsets.bonds[:-1], offsets.bonds[1:]
    precursors["flat_frag_start_idx"], precursors["flat_frag_stop_idx"] = offsets.peaks[:-1], offsets.peaks[1:]
    intensity = np.zeros_like(mz)
    matched = matches.matched_cells >= 0
    row, col = np.divmod(matches.matched_cells[matched], len(CHARGED_FRAG_TYPES))
    starts = np.repeat(offsets.bonds[:-1], np.diff(offsets.peaks))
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
    predictions: pd.DataFrame,
    decoded: pd.DataFrame,
    speclib_flat: SpecLibFlat,
    workers: int,
    build_speclib: bool = False,
) -> tuple[pd.DataFrame, SpecLibFlat | None]:
    """Match each predicted peptide once and derive its bag and precursor metrics.

    Dense cells retain the last matching peak in source order. Bags use the
    positive cleavage-site intensities from the sequence coverage metric.
    Matching, bags and metric values follow AlphaBase's annotation and precursor
    metrics exactly for float32 intensities, which ``InMemoryDataset`` holds, and
    for float64 intensities. Metric dtypes do not depend on which candidates are
    annotated together, so blocks of spectra give the same values as one call:
    PIF keeps the intensity precision and the other metrics are float64. AlphaBase
    instead promotes PIF to float64 when a spectrum has no intensity and rounds mass
    accuracy to float32 when every candidate matches a peak.

    Parameters
    ----------
    predictions : pd.DataFrame
        Predictions containing candidate identity.
    decoded : pd.DataFrame
        Output of ``decode_prediction_table`` for ``predictions``, with the same index and row order.
    speclib_flat : SpecLibFlat
        Source spectra with identity, peak ranges, charge and ``precursor_mz_observed``.
    workers : int
        Threads that annotate independent peptidoforms concurrently.
    build_speclib : bool, optional
        Retain annotated peaks and the prediction columns for export. The default retains only annotations.

    Returns
    -------
    pd.DataFrame
        Candidate identity, ``sequence_with_bags`` and ``PRECURSOR_METRICS``.
    SpecLibFlat or None
        Annotated library with dense matrices and the serializable prediction columns,
        where source fields take precedence over prediction columns of the same name,
        or None when not requested or when no candidates meet the peptide-length
        restriction. Candidates are numbered from zero in ``precursor_idx``.
    """
    if not decoded.index.equals(predictions.index):
        raise ValueError("Decoded peptides must have the same index and row order as the predictions")
    prepared = _prepare_predictions_table(predictions, decoded)
    if prepared.empty:
        if build_speclib:
            logger.warning("No predictions within the peptide-length range; skipping SpecLib export.")
        return pd.DataFrame(columns=[*CANDIDATE_IDENTITY, *ANNOTATION_COLUMNS]), None
    candidates = _attach_source_metadata(prepared, speclib_flat.precursor_df).rename(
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
    if intensity.dtype not in (np.float32, np.float64):
        raise TypeError(f"Fragment intensities must be float32 or float64, got {intensity.dtype}.")
    spectra = ObservedSpectra(peaks["mz"].to_numpy(), intensity, bounds)
    offsets = CandidateOffsets(
        bonds=_offsets(candidates["nAA"].to_numpy() - 1),
        peaks=_offsets(bounds[:, 1] - bounds[:, 0]) if build_speclib else np.array([], dtype=np.int64),
    )
    matches = annotate_fragments(fragments, spectra, offsets, workers=workers)
    if build_speclib:
        rows = _gather_indices(fragments.bounds[groups, 0], offsets.bonds)
        _populate_library(library, speclib_flat, matches, fragments.mz[rows], offsets)
    candidates["pif"] = matches.pif(intensity.dtype)
    candidates[list(PRECURSOR_METRICS[1:])] = matches.metrics
    candidates[PREDICTION_COLUMN_BAGS] = [
        format_anchor_bag(sequence, matches.covered_bonds[start:stop])
        for sequence, start, stop in zip(candidates["sequence"], offsets.bonds[:-1], offsets.bonds[1:], strict=True)
    ]
    annotations = attach_annotations(
        prepared[CANDIDATE_IDENTITY], candidates[[*CANDIDATE_IDENTITY, *ANNOTATION_COLUMNS]]
    )
    if not build_speclib:
        return annotations, None
    columns = predictions.columns.difference([*candidates.columns, "peptide_prediction", "aa_scores", "truth"])
    library._precursor_df = candidates.join(
        predictions.set_index(CANDIDATE_IDENTITY)[columns], on=CANDIDATE_IDENTITY, validate="one_to_one"
    )
    return annotations, library


class SpecLibWriter:
    """Write the annotated candidate libraries of consecutive blocks of spectra into one HDF.

    The first block creates the file and later blocks are appended to its tables, so
    memory holds one block's library at a time. Candidate and fragment indices continue
    after the rows already written, as one library of all blocks would number them.
    Rows are sorted by spectrum identity and score within each block, and blocks keep
    the order in which they are written. Only actual source metadata is carried
    through; acquisition defaults and duplicate observed masses are not generated.

    Parameters
    ----------
    output_path : Path
        Destination HDF file, replaced by the first block.
    """

    def __init__(self, output_path: Path) -> None:
        self.output_path = Path(output_path)
        self._rows_written: tuple[int, int, int] | None = None

    def write(self, library: SpecLibFlat) -> None:
        """Write one block's library returned by ``annotate_predictions(build_speclib=True)``."""
        precursors, dense, peaks = len(library.precursor_df), len(library.fragment_mz_df), len(library.fragment_df)
        if self._rows_written is None:
            self._sort(library)
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            library.save_hdf(str(self.output_path))
            written = (precursors, dense, peaks)
        else:
            self._append(library, self._rows_written)
            written = (
                self._rows_written[0] + precursors,
                self._rows_written[1] + dense,
                self._rows_written[2] + peaks,
            )
        self._rows_written = written
        logger.info(
            f"Wrote {precursors} precursors and {peaks} fragments to {self.output_path}, "
            f"{written[0]} precursors in total"
        )

    def _append(self, library: SpecLibFlat, rows_written: tuple[int, int, int]) -> None:
        precursors, dense, peaks = rows_written
        library.precursor_df["precursor_idx"] += precursors
        library.fragment_df["precursor_idx"] += precursors
        library.precursor_df[["frag_start_idx", "frag_stop_idx"]] += dense
        library.precursor_df[["flat_frag_start_idx", "flat_frag_stop_idx"]] += peaks
        self._sort(library)
        library.hash_precursor_df()
        tables = HDF_File(str(self.output_path), read_only=False).library
        columns = list(tables.precursor_df.dataset_names)
        if set(columns) != set(library.precursor_df.columns):
            raise ValueError(
                f"Precursor columns {sorted(library.precursor_df.columns)} differ from the columns "
                f"{sorted(columns)} already written to {self.output_path}."
            )
        tables.precursor_df.append(library.precursor_df[columns])
        for name in ("fragment_df", "fragment_mz_df", "fragment_intensity_df"):
            getattr(tables, name).append(getattr(library, name))

    @staticmethod
    def _sort(library: SpecLibFlat) -> None:
        library._precursor_df = library.precursor_df.sort_values(
            [*SPECTRUM_IDENTITY, PREDICTION_COLUMN_UNCALIBRATED_SCORE], ascending=[True, True, False], ignore_index=True
        )
