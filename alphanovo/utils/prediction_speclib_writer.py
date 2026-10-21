"""Spectrum annotation of de novo predictions and spectral-library export.

``annotate_predictions`` matches each candidate's observed peaks against its theoretical
fragments and derives the cleavage-site coverage string (``sequence_with_bags``) that
``extend_fasta`` reads, together with the precursor metrics alphabase defines for dense
libraries (``pif``, ``sequence_coverage``, ``sequence_gini``, ``normalized_count`` and
``mass_accuracy``). ``export_predictions_as_speclib`` writes the candidates with their spectra as
an alphabase SpecLibFlat HDF with dense fragment matrices; every prediction column, including
attached annotations, goes into the precursor table.

A spectrum is identified by ``(source_file, spec_idx)``: ``spec_idx`` is the index the converter
stored, which repeats across files, and ``source_file`` names the file it came from.
"""

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from alphabase.peptide.fragment import (
    UNANNOTATED_TYPE,
    create_fragment_mz_dataframe,
    filter_valid_charged_frag_types,
    flatten_fragments,
    get_charged_frag_types,
    init_fragment_by_precursor_dataframe,
)
from alphabase.spectral_library.annotate import add_dense_lib, annotate_spectrum
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphanovo.constants import MODIFICATION_ALIASES, normalize_mod_names
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.anchor_bag import compute_anchor_bag
from alphanovo.utils.data import PREDICTION_COLUMN_BAGS, Results

FRAGMENT_MATCH_PPM = 20.0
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


def _prepare_source_tables(speclib_flat: SpecLibFlat) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract and index precursor/fragment tables from source SpecLibFlat.

    Parameters
    ----------
    speclib_flat : SpecLibFlat
        Source spectral library with precursor and fragment data.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Tuple of (precursor_df indexed by ``(source_file, spec_idx)``, the source fragment_df).

    Raises
    ------
    ValueError
        If a ``(source_file, spec_idx)`` pair repeats, because a candidate could then not be
        matched to one spectrum.

    Examples
    --------
    >>> import pandas as pd
    >>> from alphabase.spectral_library.flat import SpecLibFlat
    >>> speclib = SpecLibFlat()
    >>> speclib._precursor_df = pd.DataFrame({
    ...     'source_file': ['a.hdf', 'a.hdf', 'b.hdf'],
    ...     'spec_idx': [0, 1, 1],  # spec_idx repeats across files, not within one
    ...     'flat_frag_start_idx': [0, 5, 8],
    ...     'flat_frag_stop_idx': [5, 8, 10],
    ...     'precursor_mz': [400.0, 500.0, 500.0],
    ... })
    >>> speclib._fragment_df = pd.DataFrame({'mz': [100.0] * 10, 'intensity': [1.0] * 10})
    >>> prec_df, frag_df = _prepare_source_tables(speclib)
    >>> list(prec_df.index)
    [('a.hdf', 0), ('a.hdf', 1), ('b.hdf', 1)]
    >>> len(frag_df)
    10
    """
    source_precursor = speclib_flat.precursor_df
    required = [*SPECTRUM_IDENTITY, "flat_frag_start_idx", "flat_frag_stop_idx"]
    missing_source = set(required) - set(source_precursor.columns)
    if missing_source:
        raise KeyError(f"Source precursor DataFrame missing required columns: {sorted(missing_source)}")

    precursor_columns = [*required, *(c for c in ("precursor_mz", "charge", "rt", "rt_norm") if c in source_precursor)]
    source_precursor = source_precursor[precursor_columns]
    duplicated = source_precursor.duplicated(SPECTRUM_IDENTITY)
    if duplicated.any():
        examples = source_precursor.loc[duplicated, SPECTRUM_IDENTITY].head(3).to_dict("records")
        raise ValueError(
            f"{int(duplicated.sum())} spectra repeat their (source_file, spec_idx) identity, e.g. {examples}."
        )
    return source_precursor.set_index(SPECTRUM_IDENTITY), speclib_flat.fragment_df


def _prepare_predictions_table(results: Results, alphabet: Alphabet) -> pd.DataFrame:
    """Convert predictions to alphabase format with sequence/mods/mod_sites columns.

    Decodes token predictions to sequence strings and extracts modification
    annotations. Drops empty sequences and those exceeding alphabase's length limit,
    so the result can be empty.

    Parameters
    ----------
    results : Results
        Results object containing predictions DataFrame with peptide_prediction column.
    alphabet : Alphabet
        Alphabet for decoding tokens to sequences and modifications.

    Returns
    -------
    pd.DataFrame
        DataFrame with sequence, mods, mod_sites, nAA columns added.

    Examples
    --------
    >>> import pandas as pd
    >>> import torch
    >>> from alphanovo.tokenizers import Alphabet
    >>> from alphanovo.utils.data import Results
    >>> alphabet = Alphabet()
    >>> # Create tokens for 'PEP' and 'AC' with BOS/EOS
    >>> pep_tokens = torch.tensor([alphabet.cls_idx, *alphabet.encode('PEP', '', ''), alphabet.eos_idx])
    >>> ac_tokens = torch.tensor([alphabet.cls_idx, *alphabet.encode('AC', '', ''), alphabet.eos_idx])
    >>> results = Results(metrics=None, predictions=pd.DataFrame({
    ...     'spec_idx': [0, 1],
    ...     'beam_rank': [0, 0],
    ...     'peptide_prediction': [pep_tokens, ac_tokens],
    ... }))
    >>> df = _prepare_predictions_table(results, alphabet)
    >>> df['sequence'].tolist()
    ['PEP', 'AC']
    >>> df['nAA'].tolist()
    [3, 2]
    """
    predictions = results.predictions.copy()
    predictions[["spec_idx", "beam_rank"]] = predictions[["spec_idx", "beam_rank"]].astype(int)

    annotations = predictions["peptide_prediction"].map(alphabet.tokens_to_mod_annotations)
    annotations_list = annotations.tolist()
    sequences, mods, mod_sites = zip(*annotations_list, strict=False) if annotations_list else ([], [], [])

    predictions["sequence"] = list(sequences)
    predictions["mods"] = list(mods)
    predictions["mod_sites"] = list(mod_sites)
    predictions["sequence"] = predictions["sequence"].fillna("").astype(str)
    predictions["mods"] = (
        predictions["mods"].fillna("").astype(str).apply(partial(normalize_mod_names, aliases=MODIFICATION_ALIASES))
    )
    predictions["mod_sites"] = predictions["mod_sites"].fillna("").astype(str)
    predictions["nAA"] = predictions["sequence"].apply(len).astype(int)

    max_peptide_length = 50
    long_mask = predictions["nAA"] > max_peptide_length
    if long_mask.any():
        logger.warning(f"Dropping {int(long_mask.sum())} candidates with nAA > {max_peptide_length} (alphabase limit).")
        predictions = predictions.loc[~long_mask].copy()

    dropped_mask = predictions["nAA"] == 0
    if dropped_mask.any():
        logger.warning(f"Dropping {int(dropped_mask.sum())} candidates with empty decoded sequences.")
        predictions = predictions.loc[~dropped_mask].copy()
    return predictions


def _attach_source_metadata(predictions: pd.DataFrame, source_precursor: pd.DataFrame) -> pd.DataFrame:
    """Merge source precursor metadata into predictions DataFrame.

    Joins predictions with source precursor data on ``(source_file, spec_idx)`` to attach
    precursor_mz, charge, and fragment index ranges needed for spectral library construction.

    Parameters
    ----------
    predictions : pd.DataFrame
        Predictions DataFrame with ``source_file`` and ``spec_idx`` columns.
    source_precursor : pd.DataFrame
        Source precursor DataFrame indexed by ``(source_file, spec_idx)``.

    Returns
    -------
    pd.DataFrame
        Joined DataFrame with source_flat_frag_start/stop_idx, charge, precursor_mz.

    Raises
    ------
    ValueError
        If any prediction has no spectrum in source_precursor.

    Examples
    --------
    >>> import pandas as pd
    >>> predictions = pd.DataFrame({
    ...     'source_file': ['a.hdf', 'a.hdf'],
    ...     'spec_idx': [0, 1],
    ...     'sequence': ['PEPTIDE', 'TIDE'],
    ...     'prec_charge': [2, 3],
    ...     'prec_mz': [400.0, 300.0],
    ... })
    >>> source_prec = pd.DataFrame(
    ...     {'flat_frag_start_idx': [0, 10], 'flat_frag_stop_idx': [10, 20]},
    ...     index=pd.MultiIndex.from_arrays([['a.hdf', 'a.hdf'], [0, 1]], names=['source_file', 'spec_idx']),
    ... )
    >>> joined = _attach_source_metadata(predictions, source_prec)
    >>> joined['source_flat_frag_start_idx'].tolist()
    [0, 10]
    >>> joined['charge'].tolist()  # inherited from prec_charge
    [2, 3]
    """
    joined = predictions.merge(
        source_precursor.reset_index(),
        on=SPECTRUM_IDENTITY,
        how="left",
        suffixes=("", "_source"),
    )
    joined.rename(
        columns={
            "flat_frag_start_idx": "source_flat_frag_start_idx",
            "flat_frag_stop_idx": "source_flat_frag_stop_idx",
        },
        inplace=True,
    )

    unmatched = joined["source_flat_frag_start_idx"].isna() | joined["source_flat_frag_stop_idx"].isna()
    if unmatched.any():
        missing = joined.loc[unmatched, SPECTRUM_IDENTITY].drop_duplicates().head(5).to_dict("records")
        raise ValueError(f"No spectrum for {int(unmatched.sum())} predictions, e.g. {missing}")
    joined[["source_flat_frag_start_idx", "source_flat_frag_stop_idx"]] = joined[
        ["source_flat_frag_start_idx", "source_flat_frag_stop_idx"]
    ].astype(int)

    joined["charge"] = joined.get("charge", joined["prec_charge"]).fillna(joined["prec_charge"])
    joined["charge"] = pd.to_numeric(joined["charge"], errors="raise").astype(int)

    joined["precursor_mz"] = joined.get("precursor_mz", joined["prec_mz"]).fillna(joined["prec_mz"])
    joined["precursor_mz"] = pd.to_numeric(joined["precursor_mz"], errors="raise")
    return joined


def _reindex_fragment_data(joined: pd.DataFrame, source_fragment: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a contiguous fragment table holding each spectrum once and point candidates at it.

    Parameters
    ----------
    joined : pd.DataFrame
        Candidates with ``source_file``, ``spec_idx`` and source fragment index ranges.
    source_fragment : pd.DataFrame
        Source fragment DataFrame to slice from.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        The candidates with ``flat_frag_start_idx``/``flat_frag_stop_idx`` into the new table,
        and that contiguous fragment table.

    Examples
    --------
    >>> import pandas as pd
    >>> joined = pd.DataFrame({
    ...     'source_file': ['a.hdf', 'a.hdf', 'a.hdf'],
    ...     'spec_idx': [1, 0, 1],  # spectrum 1 carries two candidates
    ...     'source_flat_frag_start_idx': [5, 0, 5],
    ...     'source_flat_frag_stop_idx': [8, 5, 8],
    ... })
    >>> source_frag = pd.DataFrame({'mz': range(8)})
    >>> result, frag_df = _reindex_fragment_data(joined, source_frag)
    >>> result['flat_frag_start_idx'].tolist()
    [0, 3, 0]
    >>> result['flat_frag_stop_idx'].tolist()
    [3, 8, 3]
    >>> len(frag_df)  # each spectrum's peaks once
    8
    """
    spectra = joined.drop_duplicates(SPECTRUM_IDENTITY)
    fragment_blocks: list[pd.DataFrame] = []
    starts: list[int] = []
    stops: list[int] = []
    current_idx = 0
    for start, stop in zip(spectra["source_flat_frag_start_idx"], spectra["source_flat_frag_stop_idx"], strict=True):
        block = source_fragment.iloc[start:stop]
        fragment_blocks.append(block.reset_index(drop=True))
        starts.append(current_idx)
        current_idx += len(block)
        stops.append(current_idx)

    fragment_df = (
        pd.concat(fragment_blocks, ignore_index=True)
        if fragment_blocks
        else pd.DataFrame(columns=source_fragment.columns)
    )
    spectra = spectra[SPECTRUM_IDENTITY].assign(flat_frag_start_idx=starts, flat_frag_stop_idx=stops)
    joined = joined.drop(columns=["source_flat_frag_start_idx", "source_flat_frag_stop_idx"]).merge(
        spectra, on=SPECTRUM_IDENTITY, how="left", validate="many_to_one"
    )
    return joined, fragment_df


def _finalize_precursor_table(joined: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns, compute nAA, and sort precursor table.

    Ensures all columns required by SpecLibFlat are present and sorts by spectrum
    identity (and score descending if available) for consistent output.

    Parameters
    ----------
    joined : pd.DataFrame
        Precursor DataFrame to finalize.

    Returns
    -------
    pd.DataFrame
        Validated and sorted DataFrame ready for SpecLibFlat construction.

    Raises
    ------
    KeyError
        If required columns are missing.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({
    ...     'sequence': ['PEPTIDE', 'TIDE'],
    ...     'mods': ['', ''],
    ...     'mod_sites': ['', ''],
    ...     'charge': [2, 2],
    ...     'source_file': ['a.hdf', 'a.hdf'],
    ...     'spec_idx': [1, 0],
    ...     'flat_frag_start_idx': [0, 10],
    ...     'flat_frag_stop_idx': [10, 20],
    ...     'precursor_mz': [400.0, 300.0],
    ... })
    >>> result = _finalize_precursor_table(df)
    >>> result['spec_idx'].tolist()
    [0, 1]
    >>> result['nAA'].tolist()
    [4, 7]
    """
    if "nAA" in joined.columns:
        joined["nAA"] = pd.to_numeric(joined["nAA"], errors="coerce").fillna(0).astype(int)
    else:
        joined["nAA"] = joined["sequence"].apply(len).astype(int)

    required_columns = [
        "sequence",
        "mods",
        "mod_sites",
        "charge",
        *SPECTRUM_IDENTITY,
        "flat_frag_start_idx",
        "flat_frag_stop_idx",
        "precursor_mz",
    ]
    missing_cols = [col for col in required_columns if col not in joined.columns]
    if missing_cols:
        raise KeyError(f"Precursor DataFrame missing required columns: {missing_cols}")

    if "score" in joined.columns:
        joined.sort_values(
            by=[*SPECTRUM_IDENTITY, "score"], ascending=[True, True, False], inplace=True, ignore_index=True
        )
    else:
        joined.sort_values(by=SPECTRUM_IDENTITY, inplace=True, ignore_index=True)
    return joined


def _build_enriched_library(
    precursor_df: pd.DataFrame,
    fragment_df: pd.DataFrame,
    speclib_flat: SpecLibFlat,
) -> SpecLibFlat:
    """Build SpecLibFlat with dense fragment matrices and precursor metrics.

    alphabase keeps ``spec_idx`` through ``add_dense_lib`` and needs it unique, so the
    candidates pass through it numbered by row and get their columns back from
    ``precursor_df`` afterwards. Prediction columns win over the columns alphabase
    computes, so attached annotations stay the values the predictions CSV holds.

    Parameters
    ----------
    precursor_df : pd.DataFrame
        Finalized precursor DataFrame with sequence/mods/indices.
    fragment_df : pd.DataFrame
        Contiguous fragment DataFrame.
    speclib_flat : SpecLibFlat
        Original SpecLibFlat (for protein_df if available).

    Returns
    -------
    SpecLibFlat
        Enriched SpecLibFlat with dense matrices and ``frag_start_idx``/``frag_stop_idx``.
    """
    precursor_df = precursor_df.reset_index(drop=True)
    library = precursor_df.drop(columns=["peptide_prediction", "aa_scores", "truth"], errors="ignore")
    library["spec_idx"] = np.arange(len(library))

    flatlib = SpecLibFlat()
    flatlib._precursor_df = library
    flatlib._fragment_df = fragment_df
    if hasattr(speclib_flat, "protein_df") and speclib_flat.protein_df is not None:
        flatlib._protein_df = speclib_flat.protein_df.copy()
    else:
        flatlib._protein_df = pd.DataFrame()

    enriched = add_dense_lib(flatlib, CHARGED_FRAG_TYPES)

    candidate_columns = precursor_df.drop(
        columns=["peptide_prediction", "aa_scores", "truth", "flat_frag_start_idx", "flat_frag_stop_idx"],
        errors="ignore",
    )
    candidate_columns["candidate"] = np.arange(len(candidate_columns))
    enriched_precursor = enriched.precursor_df.rename(columns={"spec_idx": "candidate"})
    enriched_precursor = enriched_precursor.drop(
        columns=[c for c in candidate_columns.columns if c in enriched_precursor.columns and c != "candidate"]
    )
    enriched_precursor = enriched_precursor.merge(
        candidate_columns, on="candidate", how="left", validate="one_to_one"
    ).drop(columns="candidate")

    for col in [c for c in enriched_precursor.columns if enriched_precursor[c].dtype == object]:
        enriched_precursor[col] = enriched_precursor[col].fillna("").astype("S")

    enriched._precursor_df = enriched_precursor
    if not hasattr(enriched, "_protein_df"):
        enriched._protein_df = getattr(flatlib, "_protein_df", pd.DataFrame())
    return enriched


def _fragment_column_lookup(theoretical: pd.DataFrame) -> np.ndarray:
    """Map every ``(type, loss_type, charge)`` of the theoretical fragments to a dense-matrix column."""
    keys = theoretical[["type", "loss_type", "charge"]].drop_duplicates().to_numpy()
    lookup = np.full(tuple(keys.max(axis=0) + 1), -1, dtype=np.int64)
    lookup[keys[:, 0], keys[:, 1], keys[:, 2]] = np.arange(len(keys))
    return lookup


def _gini(values: np.ndarray) -> float:
    """Gini coefficient as alphabase computes it over a candidate's dense intensity cells."""
    total = values.sum()
    if len(values) == 0 or total == 0:
        return 1.0
    ordered = np.sort(values)
    n = len(ordered)
    weighted = np.sum(np.arange(1, n + 1) * ordered)
    return float(2 * weighted / (n * total) - (n + 1) / n)


def attach_annotations(predictions: pd.DataFrame, annotations: pd.DataFrame) -> pd.DataFrame:
    """Join the annotation columns onto the predictions by candidate identity.

    Parameters
    ----------
    predictions : pd.DataFrame
        Predictions with ``source_file``, ``spec_idx`` and ``beam_rank``.
    annotations : pd.DataFrame
        Output of ``annotate_predictions``.

    Returns
    -------
    pd.DataFrame
        ``predictions`` with the annotation columns; candidates without an annotation get NaN.
    """
    annotated = annotations.set_index(CANDIDATE_IDENTITY)
    return predictions.join(annotated, on=CANDIDATE_IDENTITY, validate="one_to_one")


def annotate_predictions(*, results: Results, alphabet: Alphabet, speclib_flat: SpecLibFlat) -> pd.DataFrame:
    """Derive ``sequence_with_bags`` and the precursor metrics for every prediction from its spectrum.

    Each candidate's observed peaks are matched to its theoretical fragments
    (``CHARGED_FRAG_TYPES``) within ``FRAGMENT_MATCH_PPM``. A cleavage site counts as observed
    when any peak with positive intensity matches one of its fragments; the anchor-bag string
    then keeps the residues between unobserved sites as a bag. The metrics follow alphabase's
    dense-library definitions: ``pif`` is the annotated share of the total intensity,
    ``sequence_coverage`` the share of observed cleavage sites, ``sequence_gini`` and
    ``normalized_count`` are computed over the dense cells (one per cleavage site and charged
    fragment type, holding the most intense matching peak), and ``mass_accuracy`` is the median
    ppm error of the annotated peaks (infinite when none matched).

    Parameters
    ----------
    results : Results
        Results whose predictions hold ``source_file``, ``spec_idx``, ``beam_rank``,
        ``peptide_prediction``, ``prec_charge`` and ``prec_mz``.
    alphabet : Alphabet
        Alphabet for decoding the predicted tokens.
    speclib_flat : SpecLibFlat
        Observed spectra; ``precursor_df`` maps ``(source_file, spec_idx)`` to peak ranges in
        ``fragment_df``.

    Returns
    -------
    pd.DataFrame
        ``source_file``, ``spec_idx``, ``beam_rank``, ``sequence_with_bags`` and the
        ``PRECURSOR_METRICS`` for every prediction that ``_prepare_predictions_table`` keeps.
    """
    predictions = _prepare_predictions_table(results, alphabet)
    source_precursor, source_fragment = _prepare_source_tables(speclib_flat)
    candidates = _attach_source_metadata(predictions, source_precursor)[
        [
            *CANDIDATE_IDENTITY,
            "sequence",
            "mods",
            "mod_sites",
            "charge",
            "nAA",
            "source_flat_frag_start_idx",
            "source_flat_frag_stop_idx",
        ]
    ].reset_index(drop=True)
    if candidates.empty:
        return pd.DataFrame(columns=[*CANDIDATE_IDENTITY, *ANNOTATION_COLUMNS])

    theoretical_mz = init_fragment_by_precursor_dataframe(candidates, CHARGED_FRAG_TYPES)
    theoretical_mz = create_fragment_mz_dataframe(
        candidates, CHARGED_FRAG_TYPES, reference_fragment_df=theoretical_mz, inplace_in_reference=True
    )
    candidates, theoretical = flatten_fragments(candidates, theoretical_mz, pd.DataFrame())
    fragment = {column: theoretical[column].to_numpy() for column in theoretical.columns}
    column_of = _fragment_column_lookup(theoretical)
    n_columns = len(CHARGED_FRAG_TYPES)
    observed_mz = source_fragment["mz"].to_numpy()
    observed_intensity = source_fragment["intensity"].to_numpy()

    rows = []
    for candidate in candidates.itertuples(index=False):
        peaks = slice(candidate.source_flat_frag_start_idx, candidate.source_flat_frag_stop_idx)
        fragments = slice(candidate.flat_frag_start_idx, candidate.flat_frag_stop_idx)
        types, loss_types, charges, _, positions, errors = annotate_spectrum(
            spectrum_mz=observed_mz[peaks],
            fragment_mz=fragment["mz"][fragments],
            fragment_type=fragment["type"][fragments],
            fragment_loss_type=fragment["loss_type"][fragments],
            fragment_charge=fragment["charge"][fragments],
            fragment_number=fragment["number"][fragments],
            fragment_position=fragment["position"][fragments],
            mass_error_ppm=FRAGMENT_MATCH_PPM,
        )
        intensity = observed_intensity[peaks]
        annotated = types != UNANNOTATED_TYPE
        sites = candidate.nAA - 1

        cells = np.zeros((sites, n_columns))
        if annotated.any():
            columns = column_of[types[annotated], loss_types[annotated], charges[annotated]]
            np.maximum.at(cells, (positions[annotated], columns), intensity[annotated])
        observed = annotated & (intensity > 0)
        bond_coverage = np.zeros(sites, dtype=bool)
        bond_coverage[positions[observed]] = True
        total_intensity = intensity.sum()

        rows.append(
            (
                compute_anchor_bag(candidate.sequence, bond_coverage).to_string(),
                float(intensity[annotated].sum() / total_intensity) if total_intensity > 0 else 0.0,
                float(bond_coverage.mean()) if sites else 0.0,
                _gini(cells.ravel()),
                float(np.count_nonzero(cells) / sites) if sites else 0.0,
                float(np.median(errors[annotated])) if annotated.any() else np.inf,
            )
        )
    annotations = pd.DataFrame(rows, columns=list(ANNOTATION_COLUMNS))
    return pd.concat([candidates[CANDIDATE_IDENTITY].reset_index(drop=True), annotations], axis=1)


def export_predictions_as_speclib(
    *,
    results: Results,
    alphabet: Alphabet,
    speclib_flat: SpecLibFlat,
    output_path: Path,
) -> None:
    """Export AlphaNovo predictions with their spectra as an alphabase SpecLibFlat HDF file.

    Parameters
    ----------
    results : Results
        Results whose predictions hold ``source_file``, ``spec_idx``, ``beam_rank``,
        ``peptide_prediction``, ``prec_charge`` and ``prec_mz``; every other column is written
        to the precursor table.
    alphabet : Alphabet
        Alphabet for decoding the predicted tokens.
    speclib_flat : SpecLibFlat
        Observed spectra; ``precursor_df`` maps ``(source_file, spec_idx)`` to peak ranges in
        ``fragment_df``.
    output_path : Path
        Destination ``.hdf`` file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    predictions = _prepare_predictions_table(results, alphabet)
    if predictions.empty:
        logger.warning("No predictions with a decoded sequence; skipping SpecLib export.")
        return

    source_precursor, source_fragment = _prepare_source_tables(speclib_flat)

    joined = _attach_source_metadata(predictions, source_precursor)
    joined, fragment_df = _reindex_fragment_data(joined, source_fragment)
    joined = _finalize_precursor_table(joined)

    enriched = _build_enriched_library(joined, fragment_df, speclib_flat)
    enriched.save_hdf(str(output_path))
    logger.info(
        f"Saved SpecLib with {len(enriched.precursor_df)} precursors and {len(enriched.fragment_df)} fragments to {output_path}"
    )
