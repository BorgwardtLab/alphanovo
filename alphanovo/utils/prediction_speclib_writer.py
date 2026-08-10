"""Export de novo predictions as alphabase flat spectral libraries.

This module converts model output into precursor and observed-fragment tables and writes the final
library. :mod:`alphanovo.utils.spectral_evidence` owns theoretical fragment annotation,
mass-equivalent candidate comparison, and anchor-bag construction.
"""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphanovo.constants import MODIFICATION_ALIASES
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import Results
from alphanovo.utils.spectral_evidence import FragmentConfig, build_enriched_library
from alphanovo.utils.windows import ISOLATION_WINDOW_COLUMNS

ALPHABASE_MAX_PEPTIDE_LENGTH = 50


def _ensure_tensor(tokens: Iterable[int] | torch.Tensor) -> torch.Tensor:
    """Convert token sequence to a detached tensor.

    Parameters
    ----------
    tokens : Iterable[int] | torch.Tensor
        Token IDs as iterable or tensor.

    Returns
    -------
    torch.Tensor
        Detached tensor of token IDs (long when built from a non-tensor
        iterable; input dtype preserved for tensor inputs).

    Examples
    --------
    >>> import torch
    >>> _ensure_tensor([1, 2, 3])
    tensor([1, 2, 3])
    >>> _ensure_tensor(torch.tensor([4, 5])).tolist()
    [4, 5]
    """
    if torch.is_tensor(tokens):
        return tokens.detach()
    return torch.tensor(list(tokens), dtype=torch.long)


def _prepare_source_tables(speclib_flat: SpecLibFlat) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract and index precursor/fragment tables from source SpecLibFlat.

    Parameters
    ----------
    speclib_flat : SpecLibFlat
        Source spectral library with precursor and fragment data.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Precursor table indexed by ``spec_idx`` and the source fragment table.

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
        col
        for col in ("precursor_mz", "precursor_mz_observed", "charge", "rt", "rt_norm", *ISOLATION_WINDOW_COLUMNS)
        if col in source_precursor.columns
    )
    precursor_columns = [col for col in precursor_columns if col in source_precursor.columns]
    missing_source = {"flat_frag_start_idx", "flat_frag_stop_idx"} - set(precursor_columns)
    if missing_source:
        raise KeyError(f"Source precursor DataFrame missing required columns: {missing_source}")

    source_precursor = source_precursor[precursor_columns].drop_duplicates(subset="spec_idx")
    source_precursor.set_index("spec_idx", inplace=True)
    source_precursor.index = source_precursor.index.astype(int)
    source_fragment = speclib_flat.fragment_df
    return source_precursor, source_fragment


def _alphabase_mod_names(mods: str) -> str:
    """Rename modifications to the names alphabase computes masses under.

    The model vocabulary names the ubiquitination remnant ``GlyGly@K``, while Alphabase's
    mass calculator requires ``GG@K``. Translation must happen before export because the
    calculator raises ``KeyError`` for unknown names.
    """
    if not mods:
        return mods
    return ";".join(MODIFICATION_ALIASES.get(name, name) for name in mods.split(";"))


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
    """
    predictions = results.predictions.copy(deep=False)
    if "spec_idx" not in predictions.columns:
        raise KeyError("Predictions DataFrame is missing 'spec_idx'.")
    predictions["spec_idx"] = predictions["spec_idx"].astype(int)

    cached_columns = {
        "peptide_prediction_detokenized",
        "peptide_prediction_detokenized_unmodified",
        "_prediction_mods",
        "_prediction_mod_sites",
    }
    if cached_columns <= set(predictions.columns):
        sequences = predictions["peptide_prediction_detokenized_unmodified"]
        mods = predictions["_prediction_mods"]
        mod_sites = predictions["_prediction_mod_sites"]
    else:
        sequences: list[str] = []
        mods: list[str] = []
        mod_sites: list[str] = []
        for tokens in predictions["peptide_prediction"]:
            _, sequence, row_mods, row_mod_sites = alphabet.tokens_to_prediction_annotations(_ensure_tensor(tokens))
            sequences.append(sequence)
            mods.append(row_mods)
            mod_sites.append(row_mod_sites)

    # Alphabase calls ``Series.values.astype("U")``; pandas StringArray preserves object dtype there,
    # while a native-string Series produces the fixed-width Unicode array its mass kernel requires.
    predictions["sequence"] = pd.Series(sequences, index=predictions.index).fillna("").astype(str)
    predictions["mods"] = pd.Series(mods, index=predictions.index).fillna("").astype(str).map(_alphabase_mod_names)
    predictions["mod_sites"] = pd.Series(mod_sites, index=predictions.index).fillna("").astype(str)
    predictions["nAA"] = predictions["sequence"].str.len().astype(int)

    long_mask = predictions["nAA"] > ALPHABASE_MAX_PEPTIDE_LENGTH
    if long_mask.any():
        dropped_long = predictions.loc[long_mask, "spec_idx"].nunique()
        logger.warning(
            "Dropping {} predictions with nAA > {} (alphabase limit).",
            dropped_long,
            ALPHABASE_MAX_PEPTIDE_LENGTH,
        )
        predictions = predictions.loc[~long_mask]

    dropped_mask = predictions["nAA"] == 0
    if dropped_mask.any():
        dropped = predictions.loc[dropped_mask, "spec_idx"].nunique()
        logger.warning(f"Dropping {dropped} predictions with empty decoded sequences before SpecLib export.")
        predictions = predictions.loc[~dropped_mask]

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

    precursor_mz = pd.Series(np.nan, index=joined.index, dtype=float)
    mz_columns = (
        "prec_mz",
        "precursor_mz_observed",
        "precursor_mz_observed_source",
        "precursor_mz",
        "precursor_mz_source",
    )
    available_mz_columns = [column for column in mz_columns if column in joined.columns]
    if not available_mz_columns:
        raise KeyError("No observed or theoretical precursor m/z column is available")
    for column in available_mz_columns:
        precursor_mz = precursor_mz.fillna(pd.to_numeric(joined[column], errors="raise"))
    if precursor_mz.isna().any():
        raise ValueError("Precursor m/z is missing for one or more predictions")
    joined["precursor_mz"] = precursor_mz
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
        fragment_slice = source_fragment.iloc[start:stop]
        slice_len = len(fragment_slice)
        index_map[spec_idx] = (current_idx, current_idx + slice_len)
        fragment_blocks.append(fragment_slice)
        current_idx += slice_len

    fragment_df = (
        pd.concat(fragment_blocks, ignore_index=True)
        if fragment_blocks
        else pd.DataFrame(columns=source_fragment.columns)
    )

    joined["flat_frag_start_idx"] = joined["spec_idx"].map(lambda idx: index_map[int(idx)][0]).astype(int)
    joined["flat_frag_stop_idx"] = joined["spec_idx"].map(lambda idx: index_map[int(idx)][1]).astype(int)
    joined.drop(columns=["source_flat_frag_start_idx", "source_flat_frag_stop_idx"], inplace=True)
    joined["source_spec_idx"] = joined["spec_idx"]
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
    """
    if "nAA" in joined.columns:
        joined["nAA"] = pd.to_numeric(joined["nAA"], errors="coerce").fillna(0).astype(int)
    else:
        joined["nAA"] = joined["sequence"].str.len().astype(int)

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

    sort_columns = ["spec_idx"]
    ascending = [True]
    if "beam_rank" in joined.columns:
        sort_columns.append("beam_rank")
        ascending.append(True)
    if "score" in joined.columns:
        sort_columns.append("score")
        ascending.append(False)
    joined.sort_values(by=sort_columns, ascending=ascending, inplace=True, ignore_index=True)

    identity = ["spec_idx", "sequence", "mods", "mod_sites", "charge"]
    if "beam_rank" in joined.columns:
        identity.append("beam_rank")
    duplicates = int(joined.duplicated(identity).sum())
    if duplicates:
        logger.info(f"Collapsing {duplicates} duplicate spectral-library row identities before export.")
        joined = joined.drop_duplicates(identity, ignore_index=True)
    return joined


def export_predictions_as_speclib(
    *,
    results: Results,
    alphabet: Alphabet,
    dataset: InMemoryDataset,
    output_path: Path,
    fragment_config: FragmentConfig | None = None,
) -> tuple[Path, SpecLibFlat | None]:
    """Export predictions and observed fragments as an Alphabase flat library.

    Parameters
    ----------
    results : Results
        Prediction rows to export.
    alphabet : Alphabet
        Vocabulary used to decode prediction tokens.
    dataset : InMemoryDataset
        Spectrum source supplying precursor and fragment tables.
    output_path : pathlib.Path
        Destination HDF path.
    fragment_config : FragmentConfig, optional
        Fragment annotation settings.

    Returns
    -------
    tuple[pathlib.Path, SpecLibFlat or None]
        Destination path and enriched library, or ``None`` when there are no rows.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if results.predictions.empty:
        logger.warning("No predictions available; skipping SpecLib export.")
        return output_path, None

    fragment_config = fragment_config or FragmentConfig()

    speclib_flat = dataset.speclib_flat
    if speclib_flat is None:
        raise ValueError("InMemoryDataset does not expose a SpecLibFlat instance.")
    source_precursor, source_fragment = _prepare_source_tables(speclib_flat)

    predictions = _prepare_predictions_table(results, alphabet)
    if predictions is None:
        return output_path, None

    joined = _attach_source_metadata(predictions, source_precursor)
    joined, fragment_df = _reindex_fragment_data(joined, source_precursor, source_fragment)
    joined = _finalize_precursor_table(joined)

    enriched = build_enriched_library(
        joined,
        fragment_df,
        speclib_flat,
        fragment_config,
    )
    enriched.save_hdf(str(output_path))
    logger.info(
        "Saved SpecLib with "
        f"{len(enriched.precursor_df)} precursors and {len(enriched.fragment_df)} fragments to {output_path}"
    )
    return output_path, enriched
