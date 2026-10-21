"""Cleavage-site coverage of de novo predictions and spectral-library export.

``compute_sequence_with_bags`` annotates each candidate's observed peaks against its theoretical
fragments and derives the anchor-bag string (``sequence_with_bags``) that ``extend_fasta`` reads.
``export_predictions_as_speclib`` writes the candidates with their spectra as an alphabase
SpecLibFlat HDF with dense fragment matrices and precursor metrics; the file carries
``sequence_with_bags`` when the predictions already hold the column.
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


def _prepare_source_tables(speclib_flat: SpecLibFlat) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract and index precursor/fragment tables from source SpecLibFlat.

    Parameters
    ----------
    speclib_flat : SpecLibFlat
        Source spectral library with precursor and fragment data.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Tuple of (precursor_df indexed by spec_idx, the source fragment_df).

    Examples
    --------
    >>> import pandas as pd
    >>> from alphabase.spectral_library.flat import SpecLibFlat
    >>> speclib = SpecLibFlat()
    >>> speclib._precursor_df = pd.DataFrame({
    ...     'spec_idx': [0, 1, 1],  # spec_idx=1 duplicated
    ...     'flat_frag_start_idx': [0, 5, 5],
    ...     'flat_frag_stop_idx': [5, 10, 10],
    ...     'precursor_mz': [400.0, 500.0, 500.0],
    ... })
    >>> speclib._fragment_df = pd.DataFrame({'mz': [100.0] * 10, 'intensity': [1.0] * 10})
    >>> prec_df, frag_df = _prepare_source_tables(speclib)
    >>> list(prec_df.index)  # duplicates removed, indexed by spec_idx
    [0, 1]
    >>> len(frag_df)
    10
    """
    source_precursor = speclib_flat.precursor_df
    if "spec_idx" not in source_precursor.columns:
        raise KeyError("Source precursor DataFrame is missing 'spec_idx'.")

    precursor_columns = ["spec_idx", "flat_frag_start_idx", "flat_frag_stop_idx"]
    precursor_columns.extend(
        col for col in ("precursor_mz", "charge", "rt", "rt_norm") if col in source_precursor.columns
    )
    precursor_columns = [col for col in precursor_columns if col in source_precursor.columns]
    missing_source = {"flat_frag_start_idx", "flat_frag_stop_idx"} - set(precursor_columns)
    if missing_source:
        raise KeyError(f"Source precursor DataFrame missing required columns: {missing_source}")

    source_precursor = source_precursor[precursor_columns].drop_duplicates(subset="spec_idx")
    source_precursor.set_index("spec_idx", inplace=True)
    source_precursor.index = source_precursor.index.astype(int)
    return source_precursor, speclib_flat.fragment_df


def _prepare_predictions_table(results: Results, alphabet: Alphabet) -> pd.DataFrame | None:
    """Convert predictions to alphabase format with sequence/mods/mod_sites columns.

    Decodes token predictions to sequence strings and extracts modification
    annotations. Filters out empty sequences and those exceeding alphabase limits.

    Parameters
    ----------
    results : Results
        Results object containing predictions DataFrame with peptide_prediction column.
    alphabet : Alphabet
        Alphabet for decoding tokens to sequences and modifications.

    Returns
    -------
    pd.DataFrame | None
        DataFrame with sequence, mods, mod_sites, nAA columns added, or None if all empty.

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
        dropped_long = predictions.loc[long_mask, "spec_idx"].nunique()
        logger.warning(f"Dropping {dropped_long} predictions with nAA > {max_peptide_length} (alphabase limit).")
        predictions = predictions.loc[~long_mask].copy()

    dropped_mask = predictions["nAA"] == 0
    if dropped_mask.any():
        dropped = predictions.loc[dropped_mask, "spec_idx"].nunique()
        logger.warning(f"Dropping {dropped} predictions with empty decoded sequences before SpecLib export.")
        predictions = predictions.loc[~dropped_mask].copy()

    if predictions.empty:
        logger.warning("All decoded sequences are empty; skipping SpecLib export.")
        return None
    return predictions


def _attach_source_metadata(predictions: pd.DataFrame, source_precursor: pd.DataFrame) -> pd.DataFrame:
    """Merge source precursor metadata into predictions DataFrame.

    Joins predictions with source precursor data to attach precursor_mz, charge,
    and fragment index ranges needed for spectral library construction.

    Parameters
    ----------
    predictions : pd.DataFrame
        Predictions DataFrame with spec_idx column.
    source_precursor : pd.DataFrame
        Source precursor DataFrame indexed by spec_idx.

    Returns
    -------
    pd.DataFrame
        Joined DataFrame with source_flat_frag_start/stop_idx, charge, precursor_mz.

    Raises
    ------
    ValueError
        If any spec_idx is missing from source_precursor.

    Examples
    --------
    >>> import pandas as pd
    >>> predictions = pd.DataFrame({
    ...     'spec_idx': [0, 1],
    ...     'sequence': ['PEPTIDE', 'TIDE'],
    ...     'prec_charge': [2, 3],
    ...     'prec_mz': [400.0, 300.0],
    ... })
    >>> source_prec = pd.DataFrame({
    ...     'flat_frag_start_idx': [0, 10],
    ...     'flat_frag_stop_idx': [10, 20],
    ... }, index=pd.Index([0, 1], name='spec_idx'))
    >>> joined = _attach_source_metadata(predictions, source_prec)
    >>> joined['source_flat_frag_start_idx'].tolist()
    [0, 10]
    >>> joined['charge'].tolist()  # inherited from prec_charge
    [2, 3]
    """
    joined = predictions.merge(
        source_precursor.reset_index(),
        on="spec_idx",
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

    if joined["source_flat_frag_start_idx"].isna().any() or joined["source_flat_frag_stop_idx"].isna().any():
        missing = joined[joined["source_flat_frag_start_idx"].isna() | joined["source_flat_frag_stop_idx"].isna()][
            "spec_idx"
        ].unique()
        raise ValueError(f"Missing fragment indices for spec_idx values: {missing}")

    joined["charge"] = joined.get("charge", joined["prec_charge"]).fillna(joined["prec_charge"])
    joined["charge"] = pd.to_numeric(joined["charge"], errors="raise").astype(int)

    joined["precursor_mz"] = joined.get("precursor_mz", joined["prec_mz"]).fillna(joined["prec_mz"])
    joined["precursor_mz"] = pd.to_numeric(joined["precursor_mz"], errors="raise")
    return joined


def _reindex_fragment_data(
    joined: pd.DataFrame,
    source_precursor: pd.DataFrame,
    source_fragment: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build contiguous fragment table and update precursor indices.

    Extracts fragment data for each unique spectrum and concatenates into a
    contiguous table. Updates flat_frag_start/stop_idx in joined to point
    to the new positions.

    Parameters
    ----------
    joined : pd.DataFrame
        Predictions DataFrame with spec_idx and source fragment indices.
    source_precursor : pd.DataFrame
        Source precursor DataFrame indexed by spec_idx.
    source_fragment : pd.DataFrame
        Source fragment DataFrame to slice from.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Tuple of (updated joined DataFrame, contiguous fragment DataFrame).

    Examples
    --------
    >>> import pandas as pd
    >>> joined = pd.DataFrame({
    ...     'spec_idx': [1, 0],  # note: out of order
    ...     'source_flat_frag_start_idx': [5, 0],
    ...     'source_flat_frag_stop_idx': [8, 5],
    ... })
    >>> source_prec = pd.DataFrame({
    ...     'flat_frag_start_idx': [0, 5],
    ...     'flat_frag_stop_idx': [5, 8],
    ... }, index=pd.Index([0, 1], name='spec_idx'))
    >>> source_frag = pd.DataFrame({'mz': range(8)})  # 8 fragments total
    >>> result, frag_df = _reindex_fragment_data(joined, source_prec, source_frag)
    >>> result['flat_frag_start_idx'].tolist()  # reindexed contiguously
    [0, 3]
    >>> result['flat_frag_stop_idx'].tolist()
    [3, 8]
    >>> len(frag_df)  # fragments concatenated
    8
    """
    unique_spec_idxs = [int(idx) for idx in joined["spec_idx"].drop_duplicates().tolist()]
    fragment_blocks: list[pd.DataFrame] = []
    index_map: dict[int | float, tuple[int, int]] = {}
    current_idx = 0

    for spec_idx in unique_spec_idxs:
        start = int(source_precursor.loc[spec_idx, "flat_frag_start_idx"])
        stop = int(source_precursor.loc[spec_idx, "flat_frag_stop_idx"])
        fragment_slice = source_fragment.iloc[start:stop].copy()
        slice_len = len(fragment_slice)
        index_map[spec_idx] = (current_idx, current_idx + slice_len)
        fragment_blocks.append(fragment_slice.reset_index(drop=True))
        current_idx += slice_len

    fragment_df = (
        pd.concat(fragment_blocks, ignore_index=True)
        if fragment_blocks
        else pd.DataFrame(columns=source_fragment.columns)
    )

    joined = joined.copy()
    joined["flat_frag_start_idx"] = joined["spec_idx"].map(lambda idx: index_map[int(idx)][0]).astype(int)
    joined["flat_frag_stop_idx"] = joined["spec_idx"].map(lambda idx: index_map[int(idx)][1]).astype(int)
    joined.drop(columns=["source_flat_frag_start_idx", "source_flat_frag_stop_idx"], inplace=True)
    joined["source_spec_idx"] = joined["spec_idx"].astype(int)
    joined["spec_idx"] = pd.RangeIndex(len(joined))
    return joined, fragment_df


def _finalize_precursor_table(joined: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns, compute nAA, and sort precursor table.

    Ensures all columns required by SpecLibFlat are present and sorts by
    spec_idx (and score descending if available) for consistent output.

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
        "spec_idx",
        "flat_frag_start_idx",
        "flat_frag_stop_idx",
        "precursor_mz",
    ]
    missing_cols = [col for col in required_columns if col not in joined.columns]
    if missing_cols:
        raise KeyError(f"Precursor DataFrame missing required columns: {missing_cols}")

    if "score" in joined.columns:
        joined.sort_values(by=["spec_idx", "score"], ascending=[True, False], inplace=True, ignore_index=True)
    else:
        joined.sort_values(by="spec_idx", inplace=True, ignore_index=True)
    return joined


def _build_enriched_library(
    precursor_df: pd.DataFrame,
    fragment_df: pd.DataFrame,
    speclib_flat: SpecLibFlat,
) -> SpecLibFlat:
    """Build SpecLibFlat with dense fragment matrices and precursor metrics.

    Creates a new SpecLibFlat from precursor/fragment data and adds dense fragment
    matrices via alphabase's add_dense_lib(). Every other column of ``precursor_df``
    is carried into the precursor table.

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
    flatlib = SpecLibFlat()
    flatlib._precursor_df = precursor_df.copy()
    flatlib._fragment_df = fragment_df
    if hasattr(speclib_flat, "protein_df") and speclib_flat.protein_df is not None:
        flatlib._protein_df = speclib_flat.protein_df.copy()
    else:
        flatlib._protein_df = pd.DataFrame()

    enriched = add_dense_lib(flatlib, CHARGED_FRAG_TYPES)

    candidate_metadata = ["source_spec_idx", "beam_rank"]
    enriched_precursor = enriched.precursor_df.drop(columns=candidate_metadata, errors="ignore")
    metadata = precursor_df.drop(
        columns=["peptide_prediction", "aa_scores", "truth", "peak_start_idx", "peak_stop_idx"],
        errors="ignore",
    )
    metadata_columns = metadata.columns.difference(enriched_precursor.columns, sort=False).union(
        ["spec_idx"], sort=False
    )
    enriched_precursor = enriched_precursor.merge(
        metadata[metadata_columns],
        on="spec_idx",
        how="left",
        validate="one_to_one",
    )
    enriched_precursor[candidate_metadata] = enriched_precursor[candidate_metadata].astype(int)
    enriched_precursor["spec_idx"] = enriched_precursor["source_spec_idx"]

    for col in [c for c in enriched_precursor.columns if enriched_precursor[c].dtype == object]:
        enriched_precursor[col] = enriched_precursor[col].fillna("").astype("S")

    enriched._precursor_df = enriched_precursor
    if not hasattr(enriched, "_protein_df"):
        enriched._protein_df = getattr(flatlib, "_protein_df", pd.DataFrame())
    return enriched


def _attach_sequence_with_bags(predictions: pd.DataFrame, sequence_with_bags: pd.DataFrame) -> pd.DataFrame:
    bags = sequence_with_bags.set_index(["spec_idx", "beam_rank"])[PREDICTION_COLUMN_BAGS]
    return predictions.join(bags, on=["spec_idx", "beam_rank"], validate="one_to_one")


def compute_sequence_with_bags(*, results: Results, alphabet: Alphabet, speclib_flat: SpecLibFlat) -> pd.DataFrame:
    """Derive ``sequence_with_bags`` for every prediction from its spectrum.

    Each candidate's observed peaks are matched to its theoretical fragments
    (``CHARGED_FRAG_TYPES``) within ``FRAGMENT_MATCH_PPM``. A cleavage site counts as
    observed when any peak with positive intensity matches one of its fragments; the
    anchor-bag string then keeps the residues between unobserved sites as a bag.

    Parameters
    ----------
    results : Results
        Results whose predictions hold ``spec_idx``, ``beam_rank``, ``peptide_prediction``,
        ``prec_charge`` and ``prec_mz``.
    alphabet : Alphabet
        Alphabet for decoding the predicted tokens.
    speclib_flat : SpecLibFlat
        Observed spectra; ``precursor_df`` maps ``spec_idx`` to peak ranges in ``fragment_df``.

    Returns
    -------
    pd.DataFrame
        ``spec_idx``, ``beam_rank`` and ``sequence_with_bags`` for every prediction that
        ``_prepare_predictions_table`` keeps.
    """
    predictions = _prepare_predictions_table(results, alphabet)
    if predictions is None:
        return pd.DataFrame(columns=["spec_idx", "beam_rank", PREDICTION_COLUMN_BAGS])
    source_precursor, source_fragment = _prepare_source_tables(speclib_flat)
    candidates = _attach_source_metadata(predictions, source_precursor)[
        [
            "spec_idx",
            "beam_rank",
            "sequence",
            "mods",
            "mod_sites",
            "charge",
            "nAA",
            "source_flat_frag_start_idx",
            "source_flat_frag_stop_idx",
        ]
    ].reset_index(drop=True)

    theoretical_mz = init_fragment_by_precursor_dataframe(candidates, CHARGED_FRAG_TYPES)
    theoretical_mz = create_fragment_mz_dataframe(
        candidates, CHARGED_FRAG_TYPES, reference_fragment_df=theoretical_mz, inplace_in_reference=True
    )
    candidates, theoretical = flatten_fragments(candidates, theoretical_mz, pd.DataFrame())
    fragment = {column: theoretical[column].to_numpy() for column in theoretical.columns}
    observed_mz = source_fragment["mz"].to_numpy()
    observed_intensity = source_fragment["intensity"].to_numpy()

    bags = []
    for candidate in candidates.itertuples(index=False):
        peaks = slice(candidate.source_flat_frag_start_idx, candidate.source_flat_frag_stop_idx)
        fragments = slice(candidate.flat_frag_start_idx, candidate.flat_frag_stop_idx)
        types, _, _, _, positions, _ = annotate_spectrum(
            spectrum_mz=observed_mz[peaks],
            fragment_mz=fragment["mz"][fragments],
            fragment_type=fragment["type"][fragments],
            fragment_loss_type=fragment["loss_type"][fragments],
            fragment_charge=fragment["charge"][fragments],
            fragment_number=fragment["number"][fragments],
            fragment_position=fragment["position"][fragments],
            mass_error_ppm=FRAGMENT_MATCH_PPM,
        )
        observed = (types != UNANNOTATED_TYPE) & (observed_intensity[peaks] > 0)
        bond_coverage = np.zeros(candidate.nAA - 1, dtype=bool)
        bond_coverage[positions[observed]] = True
        bags.append(compute_anchor_bag(candidate.sequence, bond_coverage).to_string())
    return candidates[["spec_idx", "beam_rank"]].assign(**{PREDICTION_COLUMN_BAGS: bags})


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
        Results whose predictions hold ``spec_idx``, ``beam_rank``, ``peptide_prediction``,
        ``prec_charge`` and ``prec_mz``; every other column is written to the precursor table.
    alphabet : Alphabet
        Alphabet for decoding the predicted tokens.
    speclib_flat : SpecLibFlat
        Observed spectra; ``precursor_df`` maps ``spec_idx`` to peak ranges in ``fragment_df``.
    output_path : Path
        Destination ``.hdf`` file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if results.predictions.empty:
        logger.warning("No predictions available; skipping SpecLib export.")
        return

    source_precursor, source_fragment = _prepare_source_tables(speclib_flat)
    predictions = _prepare_predictions_table(results, alphabet)
    if predictions is None:
        return

    joined = _attach_source_metadata(predictions, source_precursor)
    joined, fragment_df = _reindex_fragment_data(joined, source_precursor, source_fragment)
    joined = _finalize_precursor_table(joined)

    enriched = _build_enriched_library(joined, fragment_df, speclib_flat)
    enriched.save_hdf(str(output_path))
    logger.info(
        f"Saved SpecLib with {len(enriched.precursor_df)} precursors and {len(enriched.fragment_df)} fragments to {output_path}"
    )
