"""Annotate predicted peptides and optionally export their spectra.

Each candidate is one predicted peptide; beam search produces several candidates
per spectrum, ranked by ``beam_rank``. Spectra are identified by
``(source_file, spec_idx)``, and candidates by that pair plus ``beam_rank``.
Matching and metric definitions come from alphabase. Observed peaks are retained
per candidate only when a spectral-library export is requested.
"""

from pathlib import Path

import pandas as pd
from alphabase.peptide.fragment import (
    create_dense_fragment_arrays,
    create_fragment_mz_dataframe,
    filter_valid_charged_frag_types,
    flatten_fragments,
    get_charged_frag_types,
    init_fragment_by_precursor_dataframe,
)
from alphabase.spectral_library.annotate import annotate_spectrum
from alphabase.spectral_library.flat import SpecLibFlat
from alphabase.spectral_library.metrics import PRECURSOR_METRICS, calculate_precursor_metrics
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
) -> tuple[pd.DataFrame, SpecLibFlat | None]:
    """Match each predicted peptide once and derive its bag and precursor metrics.

    Matching uses alphabase's default tolerance. Dense cells use the strongest
    matching peak, and a cleavage site is covered when any fragment has positive
    intensity. PIF uses all observed intensities; mass accuracy uses finite matching errors.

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

    Returns
    -------
    pd.DataFrame
        Candidate identity, ``sequence_with_bags`` and ``PRECURSOR_METRICS``.
    SpecLibFlat or None
        Prepared flat library for export, or None when not requested or when
        no candidates meet the peptide-length restriction. Dense matrices are
        created by ``export_predictions_as_speclib``.
    """
    predictions = _prepare_predictions_table(results, alphabet)
    if predictions.empty:
        if build_speclib:
            logger.warning("No predictions within the peptide-length range; skipping SpecLib export.")
        return pd.DataFrame(columns=[*CANDIDATE_IDENTITY, *ANNOTATION_COLUMNS]), None
    candidates = _attach_source_metadata(predictions, speclib_flat.precursor_df)
    source_ranges = candidates[["flat_frag_start_idx", "flat_frag_stop_idx"]].to_numpy(copy=True)
    theoretical_mz = init_fragment_by_precursor_dataframe(candidates, CHARGED_FRAG_TYPES)
    theoretical_mz = create_fragment_mz_dataframe(
        candidates,
        CHARGED_FRAG_TYPES,
        reference_fragment_df=theoretical_mz,
        inplace_in_reference=True,
    )
    candidates, theoretical = flatten_fragments(candidates, theoretical_mz, pd.DataFrame())
    fragments = {column: theoretical[column].to_numpy() for column in theoretical.columns}
    source = speclib_flat.fragment_df
    observed_mz, observed_intensity = source["mz"].to_numpy(), source["intensity"].to_numpy()
    rows = []
    peak_tables = [] if build_speclib else None
    for candidate, (start, stop) in zip(candidates.itertuples(index=False), source_ranges, strict=True):
        fragment_range = slice(candidate.flat_frag_start_idx, candidate.flat_frag_stop_idx)
        types, losses, charges, numbers, positions, errors = annotate_spectrum(
            spectrum_mz=observed_mz[start:stop],
            fragment_mz=fragments["mz"][fragment_range],
            fragment_type=fragments["type"][fragment_range],
            fragment_loss_type=fragments["loss_type"][fragment_range],
            fragment_charge=fragments["charge"][fragment_range],
            fragment_number=fragments["number"][fragment_range],
            fragment_position=fragments["position"][fragment_range],
        )
        peaks = {
            "intensity": observed_intensity[start:stop],
            "type": types,
            "loss_type": losses,
            "charge": charges,
            "number": numbers,
            "position": positions,
            "error": errors,
        }
        dense = create_dense_fragment_arrays(peaks, candidate.nAA - 1, CHARGED_FRAG_TYPES)
        coverage, metrics = calculate_precursor_metrics(peaks["intensity"], types, errors, dense["intensity"])
        rows.append({PREDICTION_COLUMN_BAGS: compute_anchor_bag(candidate.sequence, coverage).to_string(), **metrics})
        if peak_tables is not None:
            peak_tables.append(source.iloc[start:stop].assign(**peaks))
    annotations = pd.concat([candidates[CANDIDATE_IDENTITY], pd.DataFrame(rows)], axis=1)
    library = None
    if peak_tables is not None:
        library = SpecLibFlat(charged_frag_types=CHARGED_FRAG_TYPES)
        library._precursor_df = candidates.drop(columns=["frag_start_idx", "frag_stop_idx"])
        counts = source_ranges[:, 1] - source_ranges[:, 0]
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
