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
    filter_valid_charged_frag_types,
    flatten_fragments,
    get_charged_frag_types,
)
from alphabase.spectral_library.annotate import annotate_fragments_flat
from alphabase.spectral_library.flat import SpecLibFlat
from alphabase.spectral_library.metrics import apply_precursor_metrics
from loguru import logger

from alphanovo.constants import MODIFICATION_ALIASES, normalize_mod_names
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.anchor_bag import compute_anchor_bag
from alphanovo.utils.data import PREDICTION_COLUMN_BAGS, Results

CHARGED_FRAG_TYPES = filter_valid_charged_frag_types(
    get_charged_frag_types(
        ["a", "x", "b", "y", "c", "z", "b_NH3", "y_NH3", "b_H2O", "y_H2O", "c_lossH", "z_addH"],
        max_frag_charge=2,
    )
)
SPECTRUM_IDENTITY = ["source_file", "spec_idx"]
CANDIDATE_IDENTITY = [*SPECTRUM_IDENTITY, "beam_rank"]
PRECURSOR_METRICS = ("pif", "sequence_coverage", "sequence_gini", "normalized_count", "mass_accuracy")
ANNOTATION_COLUMNS = (PREDICTION_COLUMN_BAGS, *PRECURSOR_METRICS)


def _prepare_predictions_table(results: Results, alphabet: Alphabet) -> pd.DataFrame:
    """Decode candidate sequences, retaining AlphaNovo's peptide-length restriction."""
    predictions = results.predictions
    decoded = pd.DataFrame(
        predictions["peptide_prediction"].map(alphabet.tokens_to_mod_annotations).tolist(),
        columns=["sequence", "mods", "mod_sites"],
        index=predictions.index,
    )
    decoded["mods"] = decoded["mods"].map(lambda mods: normalize_mod_names(mods, aliases=MODIFICATION_ALIASES))
    decoded["nAA"] = decoded["sequence"].str.len()
    valid = decoded["nAA"].between(1, 50)
    if not valid.all():
        logger.warning(
            f"Dropping {int((~valid).sum())} candidates outside AlphaNovo's peptide-length range of 1 to 50."
        )
    return predictions[CANDIDATE_IDENTITY].join(decoded).loc[valid].reset_index(drop=True)


def _attach_source_metadata(predictions: pd.DataFrame, source_precursor: pd.DataFrame) -> pd.DataFrame:
    """Attach required source fields and available acquisition metadata by spectrum identity."""
    columns = [
        *SPECTRUM_IDENTITY,
        "flat_frag_start_idx",
        "flat_frag_stop_idx",
        "charge",
        "precursor_mz",
        *source_precursor.columns.intersection(["rt", "rt_norm", "rt_max", "nce", "activation"]),
    ]
    joined = predictions.merge(source_precursor[columns], on=SPECTRUM_IDENTITY, how="left", validate="many_to_one")
    unmatched = joined[["flat_frag_start_idx", "flat_frag_stop_idx"]].isna().any(axis=1)
    if unmatched.any():
        missing = joined.loc[unmatched, SPECTRUM_IDENTITY].drop_duplicates().head(5).to_dict("records")
        raise ValueError(f"No spectrum for {int(unmatched.sum())} predictions, e.g. {missing}")
    return joined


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
    batch_size: int = 1024,
) -> tuple[pd.DataFrame, SpecLibFlat | None]:
    """Match each predicted peptide once and derive its bag and precursor metrics.

    Matching, dense conversion and metrics use the existing alphabase functions.
    Dense cells retain the last matching peak. Bags use the same cleavage-site
    coverage as alphabase's sequence coverage metric.

    Parameters
    ----------
    results : Results
        Predictions containing candidate identity and ``peptide_prediction``.
    alphabet : Alphabet
        Token decoder for the predicted peptides.
    speclib_flat : SpecLibFlat
        Source spectra with identity, peak ranges, charge and precursor m/z.
    build_speclib : bool, optional
        Retain annotated peaks for export. The default retains only annotations.
    batch_size : int, optional
        Maximum candidates whose annotated peaks are materialized at once when
        no spectral-library export is requested.

    Returns
    -------
    pd.DataFrame
        Candidate identity, ``sequence_with_bags`` and ``PRECURSOR_METRICS``.
    SpecLibFlat or None
        Prepared flat library for export, or None when not requested or when
        no candidates meet the peptide-length restriction. Dense matrices are
        created by ``export_predictions_as_speclib``.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    predictions = _prepare_predictions_table(results, alphabet)
    if predictions.empty:
        if build_speclib:
            logger.warning("No predictions within the peptide-length range; skipping SpecLib export.")
        return pd.DataFrame(columns=[*CANDIDATE_IDENTITY, *ANNOTATION_COLUMNS]), None
    candidates = _attach_source_metadata(predictions, speclib_flat.precursor_df).rename(
        columns={"flat_frag_start_idx": "peak_start_idx", "flat_frag_stop_idx": "peak_stop_idx"}
    )
    candidates["precursor_idx"] = np.arange(len(candidates))
    annotation_tables = []
    precursor_tables = []
    peak_tables = [] if build_speclib else None
    for start in range(0, len(candidates), batch_size):
        batch = SpecLibFlat(charged_frag_types=CHARGED_FRAG_TYPES)
        batch.precursor_df = candidates.iloc[start : start + batch_size].copy()
        batch.calc_fragment_mz_df()
        batch._precursor_df, batch._fragment_df = flatten_fragments(
            batch.precursor_df, batch.fragment_mz_df, pd.DataFrame()
        )
        batch = annotate_fragments_flat(batch, speclib_flat.fragment_df)
        batch.charged_frag_types = CHARGED_FRAG_TYPES
        # Explicit identities also support batches with no observed peaks.
        batch._fragment_df["precursor_idx"] = np.repeat(
            batch.precursor_df["precursor_idx"].to_numpy(),
            batch.precursor_df["flat_frag_stop_idx"] - batch.precursor_df["flat_frag_start_idx"],
        )
        batch.calc_dense_fragments()
        apply_precursor_metrics(batch)
        coverage = batch.fragment_intensity_df.sum(axis=1).to_numpy() > 0
        batch.precursor_df[PREDICTION_COLUMN_BAGS] = [
            compute_anchor_bag(
                candidate.sequence, coverage[candidate.frag_start_idx : candidate.frag_stop_idx]
            ).to_string()
            for candidate in batch.precursor_df.itertuples(index=False)
        ]
        annotation_tables.append(batch.precursor_df[[*CANDIDATE_IDENTITY, *ANNOTATION_COLUMNS]])
        if peak_tables is not None:
            precursor_tables.append(batch.precursor_df.drop(columns=["frag_start_idx", "frag_stop_idx"]))
            peak_tables.append(batch.fragment_df)
    annotations = attach_annotations(predictions[CANDIDATE_IDENTITY], pd.concat(annotation_tables, ignore_index=True))
    library = None
    if peak_tables is not None:
        library = SpecLibFlat(charged_frag_types=CHARGED_FRAG_TYPES)
        library._precursor_df = pd.concat(precursor_tables, ignore_index=True)
        counts = library.precursor_df["flat_frag_stop_idx"] - library.precursor_df["flat_frag_start_idx"]
        library.precursor_df["flat_frag_stop_idx"] = counts.cumsum()
        library.precursor_df["flat_frag_start_idx"] = library.precursor_df["flat_frag_stop_idx"] - counts
        library._fragment_df = pd.concat(peak_tables, ignore_index=True)
        library._protein_df = speclib_flat.protein_df.copy() if hasattr(speclib_flat, "protein_df") else pd.DataFrame()
    return annotations, library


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
    library.calc_dense_fragments()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    library.save_hdf(str(output_path))
    logger.info(
        f"Saved SpecLib with {len(library.precursor_df)} precursors and {len(library.fragment_df)} fragments to {output_path}"
    )
