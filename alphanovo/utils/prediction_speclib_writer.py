"""Export de novo predictions as spectral libraries with fragment coverage analysis.

Dense vs Flat Spectral Libraries
--------------------------------
This module works with two spectral library representations from alphabase:

- **Flat (SpecLibFlat)**: Sparse storage where each observed fragment is a separate row
  with columns (precursor_idx, fragment_type, mz, intensity). Memory-efficient for
  sparse spectra, used for I/O and storage.

- **Dense**: Matrix representation of shape (nAA-1, n_fragment_types) per precursor.
  Created by `add_dense_lib()`, enables vectorized fragment coverage analysis.
  Used internally for computing anchor-bag representations.

The `export_predictions_as_speclib()` function converts flat to dense via `add_dense_lib()`
to compute fragment coverage, then exports results back to flat format for storage.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from alphabase.peptide.fragment import (
    create_fragment_mz_dataframe,
    flatten_fragments,
    get_charged_frag_types,
    init_fragment_by_precursor_dataframe,
)
from alphabase.peptide.precursor import update_precursor_mz
from alphabase.spectral_library.annotate import add_dense_lib, annotate_spectrum
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphanovo.constants import MODIFICATION_ALIASES
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.anchor_bag import (
    MassEquivalentCandidateCoverage,
    PartiallyResolvedSequence,
    build_anchor_bag,
    compute_anchor_bag_for_library,
    resolve_mass_equivalent_candidates,
)
from alphanovo.utils.data import Results
from alphanovo.utils.mass_equivalent import (
    MassEquivalentVariant,
    generate_variant_occurrences,
    peptide_neutral_mass,
    swap_table_for_precursor,
)
from alphanovo.utils.windows import (
    ISOLATION_WINDOW_COLUMNS,
    PrecursorMatchMode,
    compute_isotope_adjusted_precursor_bounds,
    validate_precursor_match_mode,
)


@dataclass(slots=True)
class FragmentConfig:
    """Mass-evidence configuration for spectral-library export.

    Parameters
    ----------
    base_fragment_types : Sequence of str or None, optional
        Fragment series included in theoretical annotation.
    max_fragment_charge : int, optional
        Maximum fragment charge state.
    precursor_mass_tol : float, optional
        Precursor tolerance in ppm when ``precursor_match_mode="ppm"``.
    precursor_match_mode : {"ppm", "window"}, optional
        Match theoretical candidate m/z against the reported precursor or
        isolation window.
    isotope_error_range : tuple of int, optional
        Inclusive isotope-error range.
    candidate_batch_size : int, optional
        Maximum candidate precursor rows annotated together.
    """

    base_fragment_types: Sequence[str] | None = None
    max_fragment_charge: int = 2
    precursor_mass_tol: float = 50.0
    precursor_match_mode: PrecursorMatchMode = "ppm"
    isotope_error_range: tuple[int, int] = (0, 1)
    candidate_batch_size: int = 1024

    def __post_init__(self) -> None:
        self.precursor_match_mode = validate_precursor_match_mode(self.precursor_match_mode)
        if self.max_fragment_charge < 1:
            raise ValueError("max_fragment_charge must be at least 1")
        if not math.isfinite(self.precursor_mass_tol) or self.precursor_mass_tol < 0:
            raise ValueError("precursor_mass_tol must be finite and non-negative")
        if (
            len(self.isotope_error_range) != 2
            or any(not isinstance(value, int) or isinstance(value, bool) for value in self.isotope_error_range)
            or self.isotope_error_range[0] > self.isotope_error_range[1]
        ):
            raise ValueError("isotope_error_range must contain two integers in ascending order")
        if not isinstance(self.candidate_batch_size, int) or isinstance(self.candidate_batch_size, bool):
            raise TypeError("candidate_batch_size must be an integer")
        if self.candidate_batch_size < 1:
            raise ValueError("candidate_batch_size must be at least 1")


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
        return tokens.clone().detach()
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
        Tuple of (precursor_df indexed by spec_idx, fragment_df copy).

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
    source_precursor = speclib_flat.precursor_df.copy()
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
    source_fragment = speclib_flat.fragment_df.copy()
    return source_precursor, source_fragment


def _alphabase_mod_names(mods: str) -> str:
    """Rename modifications to the names alphabase computes masses under.

    The model's vocabulary and alphabase disagree on one name: the ubiquitination remnant is
    ``GlyGly@K`` here and ``GG@K`` there. Everything downstream of this function hands ``mods`` to
    alphabase's mass calculator, which raises ``KeyError`` on a name it does not know, so the
    translation has to happen before the export rather than at the token table alone. Single-beam
    runs never reached this: the remnant appears only in lower-ranked candidates.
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
    ...     'peptide_prediction': [pep_tokens, ac_tokens],
    ... }))
    >>> df = _prepare_predictions_table(results, alphabet)
    >>> df['sequence'].tolist()
    ['PEP', 'AC']
    >>> df['nAA'].tolist()
    [3, 2]
    """
    predictions = results.predictions.copy()
    if "spec_idx" not in predictions.columns:
        raise KeyError("Predictions DataFrame is missing 'spec_idx'.")
    predictions["spec_idx"] = predictions["spec_idx"].astype(int)

    def _annotations(row_tokens: Iterable[int] | torch.Tensor) -> tuple[str, str, str]:
        return alphabet.tokens_to_mod_annotations(_ensure_tensor(row_tokens))

    annotations = predictions["peptide_prediction"].apply(_annotations)
    annotations_list = annotations.tolist()
    sequences, mods, mod_sites = zip(*annotations_list, strict=False) if annotations_list else ([], [], [])

    predictions["sequence"] = list(sequences)
    predictions["mods"] = list(mods)
    predictions["mod_sites"] = list(mod_sites)
    predictions["sequence"] = predictions["sequence"].fillna("").astype(str)
    predictions["mods"] = predictions["mods"].fillna("").astype(str).map(_alphabase_mod_names)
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

    # A spectral library row is one (spectrum, peptide) pair, and alphabase's dense build keeps only
    # its own schema, so two candidates of one spectrum that decode to the same annotated peptide
    # cannot be told apart downstream. They are also not two interpretations of anything: a bag is a
    # function of the peptide and the spectrum. Collapse them, keeping the best-scoring row, which
    # the sort above has already put first.
    identity = ["spec_idx", "sequence", "mods", "mod_sites", "charge"]
    duplicates = int(joined.duplicated(identity).sum())
    if duplicates:
        logger.info(f"Collapsing {duplicates} duplicate (spectrum, peptide) candidate rows before SpecLib export.")
        joined = joined.drop_duplicates(identity, ignore_index=True)
    return joined


def _charged_fragment_types(fragment_config: FragmentConfig) -> list[str]:
    base_fragment_types = fragment_config.base_fragment_types
    return get_charged_frag_types(
        list(base_fragment_types)
        if base_fragment_types is not None
        else ["a", "x", "b", "y", "c", "z", "b_NH3", "y_NH3", "b_H2O", "y_H2O", "c_lossH", "z_addH"],
        fragment_config.max_fragment_charge,
    )


def _terminal_modified_residue_position(sequence: str, modification: str, site: int) -> int | None:
    terminal = {0: "N-term", -1: "C-term"}.get(site)
    if terminal is None:
        return None
    specificity = modification.rpartition("@")[2]
    for scope in ("Any", "Protein"):
        residue = specificity.removesuffix(f"^{scope}_{terminal}")
        if residue == specificity or len(residue) != 1:
            continue
        position = 0 if site == 0 else len(sequence) - 1
        if sequence[position] != residue:
            raise ValueError(
                f"modification {modification!r} requires terminal residue {residue!r}, found {sequence[position]!r}"
            )
        return position
    return None


def _modified_residue_positions(sequence: str, mods: str, mod_sites: str) -> set[int]:
    """Return zero-based residue positions chemically constrained by modifications."""
    if not mods and not mod_sites:
        return set()
    mod_tokens = mods.split(";") if mods else []
    site_tokens = mod_sites.split(";") if mod_sites else []
    if len(mod_tokens) != len(site_tokens):
        raise ValueError("mods and mod_sites must contain the same number of entries")

    positions: set[int] = set()
    for modification, site_token in zip(mod_tokens, site_tokens, strict=True):
        site = int(site_token)
        if site > 0:
            position = site - 1
            if position >= len(sequence):
                raise ValueError(f"modification site {site} exceeds sequence length {len(sequence)}")
            positions.add(position)
            continue
        position = _terminal_modified_residue_position(sequence, modification, site)
        if position is not None:
            positions.add(position)
    return positions


def _adjust_variant_mod_sites(
    mods: str,
    mod_sites: str,
    source_sequence: str,
    variant: MassEquivalentVariant,
) -> str | None:
    protected_positions = _modified_residue_positions(source_sequence, mods, mod_sites)
    if any(variant.start <= position < variant.stop for position in protected_positions):
        return None
    if not mod_sites:
        return ""
    adjusted: list[str] = []
    shift = len(variant.replacement) - len(variant.original)
    for token in mod_sites.split(";"):
        site = int(token)
        if site > variant.stop:
            site += shift
        adjusted.append(str(site))
    return ";".join(adjusted)


def _precursor_bounds(
    precursor_df: pd.DataFrame,
    fragment_config: FragmentConfig,
) -> tuple[np.ndarray, np.ndarray]:
    isolation_windows = None
    if fragment_config.precursor_match_mode == "window":
        missing = set(ISOLATION_WINDOW_COLUMNS) - set(precursor_df.columns)
        if missing:
            raise KeyError(f"Source precursors are missing isolation-window columns: {sorted(missing)}")
        isolation_windows = torch.as_tensor(
            precursor_df[ISOLATION_WINDOW_COLUMNS].to_numpy(dtype=np.float64),
        )
    precursors = torch.zeros((len(precursor_df), 3), dtype=torch.float64)
    precursors[:, 1] = torch.as_tensor(precursor_df["charge"].to_numpy(dtype=np.float64))
    precursors[:, 2] = torch.as_tensor(precursor_df["precursor_mz"].to_numpy(dtype=np.float64))
    lower, upper = compute_isotope_adjusted_precursor_bounds(
        precursors,
        isolation_windows,
        fragment_config.precursor_mass_tol,
        fragment_config.isotope_error_range,
        fragment_config.precursor_match_mode,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    return lower.numpy(), upper.numpy()


def _anchor_modified_residues(
    anchor_bag: PartiallyResolvedSequence,
    source_sequence: str,
    mods: str,
    mod_sites: str,
    candidates: list[MassEquivalentCandidateCoverage],
) -> PartiallyResolvedSequence:
    if not mod_sites:
        return anchor_bag
    adjusted_sites = mod_sites
    if anchor_bag.original_sequence != source_sequence:
        selected = next(
            candidate.variant for candidate in candidates if candidate.variant.sequence == anchor_bag.original_sequence
        )
        adjusted_sites = _adjust_variant_mod_sites(mods, mod_sites, source_sequence, selected)
        assert adjusted_sites is not None
    positions = sorted(_modified_residue_positions(anchor_bag.original_sequence, mods, adjusted_sites))
    if not positions:
        return anchor_bag
    resolved_mask = anchor_bag.resolved_mask.copy()
    resolved_mask[positions] = True
    return PartiallyResolvedSequence(
        elements=build_anchor_bag(anchor_bag.original_sequence, resolved_mask, anchor_bag.bond_coverage),
        original_sequence=anchor_bag.original_sequence,
        bond_coverage=anchor_bag.bond_coverage,
        resolved_mask=resolved_mask,
    )


def _annotate_candidate_batch(  # noqa: PLR0913
    records: list[tuple[int, MassEquivalentVariant, dict[str, object]]],
    precursor_df: pd.DataFrame,
    fragment_df: pd.DataFrame,
    charged_fragment_types: list[str],
    fragment_config: FragmentConfig,
    precursor_lower: np.ndarray,
    precursor_upper: np.ndarray,
    candidates_by_source: dict[int, list[MassEquivalentCandidateCoverage]],
) -> None:
    if not records:
        return
    candidate_precursors = pd.DataFrame([row for _source, _variant, row in records])
    update_precursor_mz(candidate_precursors)
    # One gather per bound instead of a pandas row per candidate. This filter reads a single float
    # from each candidate, and doing that through `iterrows` measured as 21.8 s of a 160 s export
    # profile. Bounds are (precursor, isotope), so the isotope axis is reduced after broadcasting.
    source_positions = np.fromiter((source for source, _variant, _row in records), dtype=np.intp, count=len(records))
    candidate_mz = candidate_precursors["precursor_mz"].to_numpy(dtype=np.float64)[:, None]
    compatible = (
        (precursor_lower[source_positions] <= candidate_mz) & (candidate_mz <= precursor_upper[source_positions])
    ).any(axis=1)
    if not compatible.any():
        return
    compatible_records = [record for record, keep in zip(records, compatible, strict=True) if keep]
    candidate_precursors = candidate_precursors.loc[compatible].reset_index(drop=True)
    fragment_mz_df = init_fragment_by_precursor_dataframe(candidate_precursors, charged_fragment_types)
    fragment_mz_df = create_fragment_mz_dataframe(
        candidate_precursors,
        charged_fragment_types,
        reference_fragment_df=fragment_mz_df,
        inplace_in_reference=True,
    )
    candidate_precursors, theoretical_fragments = flatten_fragments(
        candidate_precursors,
        fragment_mz_df,
        pd.DataFrame(),
    )

    assert len(candidate_precursors) == len(compatible_records), (
        "flatten_fragments must preserve one row per compatible candidate, in order"
    )

    # Read every column once as an array and slice views inside the loop. The loop needs three
    # integers and six fragment columns per candidate; taking them through `iterrows` and per-row
    # `.iloc[...].to_numpy()` rebuilt pandas objects hundreds of thousands of times.
    source_starts = precursor_df["flat_frag_start_idx"].to_numpy(dtype=np.int64)
    source_stops = precursor_df["flat_frag_stop_idx"].to_numpy(dtype=np.int64)
    observed_mz_all = fragment_df["mz"].to_numpy()
    observed_intensity_all = fragment_df["intensity"].to_numpy()
    candidate_starts = candidate_precursors["flat_frag_start_idx"].to_numpy(dtype=np.int64)
    candidate_stops = candidate_precursors["flat_frag_stop_idx"].to_numpy(dtype=np.int64)
    candidate_n_aa = candidate_precursors["nAA"].to_numpy(dtype=np.int64)
    theoretical_mz = theoretical_fragments["mz"].to_numpy()
    theoretical_type = theoretical_fragments["type"].to_numpy()
    theoretical_loss_type = theoretical_fragments["loss_type"].to_numpy()
    theoretical_charge = theoretical_fragments["charge"].to_numpy()
    theoretical_number = theoretical_fragments["number"].to_numpy()
    theoretical_position = theoretical_fragments["position"].to_numpy()

    # Keyed by fragment block, not by candidate: every candidate of one spectrum was annotated
    # against the same observed peaks, so a per-row key repeated the same filter ten times.
    observed_by_block: dict[tuple[int, int], np.ndarray] = {}
    for annotation_id, (source_position, variant, _row) in enumerate(compatible_records):
        block = (int(source_starts[source_position]), int(source_stops[source_position]))
        observed_mz = observed_by_block.get(block)
        if observed_mz is None:
            intensity = observed_intensity_all[block[0] : block[1]]
            observed_mz = observed_mz_all[block[0] : block[1]][intensity > 0]
            observed_by_block[block] = observed_mz
        # Any annotated ion at a position covers that cleavage, matching the dense anchor-bag
        # rule. Scoring candidates more strictly than the source peptide would bias every
        # competition toward keeping the original.
        observed_bonds = np.zeros(int(candidate_n_aa[annotation_id]) - 1, dtype=bool)
        if observed_mz.size:
            start = int(candidate_starts[annotation_id])
            stop = int(candidate_stops[annotation_id])
            annotated = annotate_spectrum(
                observed_mz,
                theoretical_mz[start:stop],
                theoretical_type[start:stop],
                theoretical_loss_type[start:stop],
                theoretical_charge[start:stop],
                theoretical_number[start:stop],
                theoretical_position[start:stop],
                mass_error_ppm=20.0,
            )
            positions = annotated[4]
            observed_bonds[positions[positions < len(observed_bonds)]] = True
        candidates_by_source[source_position].append(
            MassEquivalentCandidateCoverage(
                variant=variant,
                bond_coverage=observed_bonds,
            )
        )


def _candidate_fragment_coverages(
    precursor_df: pd.DataFrame,
    fragment_df: pd.DataFrame,
    charged_fragment_types: list[str],
    fragment_config: FragmentConfig,
) -> dict[int, list[MassEquivalentCandidateCoverage]]:
    """Annotate positional mass-equivalent candidates against their source spectra."""
    candidates_by_source: dict[int, list[MassEquivalentCandidateCoverage]] = {
        position: [] for position in range(len(precursor_df))
    }
    precursor_lower, precursor_upper = _precursor_bounds(precursor_df, fragment_config)
    batch: list[tuple[int, MassEquivalentVariant, dict[str, object]]] = []

    for source_position, row in enumerate(precursor_df.itertuples(index=False)):
        sequence = str(row.sequence)
        swaps = swap_table_for_precursor(peptide_neutral_mass(sequence))
        mods = str(row.mods)
        mod_sites = str(row.mod_sites)
        for variant in generate_variant_occurrences(sequence, swaps):
            adjusted_sites = _adjust_variant_mod_sites(mods, mod_sites, sequence, variant)
            if adjusted_sites is None:
                continue
            batch.append(
                (
                    source_position,
                    variant,
                    {
                        "sequence": variant.sequence,
                        "mods": mods,
                        "mod_sites": adjusted_sites,
                        "charge": int(row.charge),
                        "nAA": len(variant.sequence),
                    },
                )
            )
            if len(batch) == fragment_config.candidate_batch_size:
                _annotate_candidate_batch(
                    batch,
                    precursor_df,
                    fragment_df,
                    charged_fragment_types,
                    fragment_config,
                    precursor_lower,
                    precursor_upper,
                    candidates_by_source,
                )
                batch.clear()

    _annotate_candidate_batch(
        batch,
        precursor_df,
        fragment_df,
        charged_fragment_types,
        fragment_config,
        precursor_lower,
        precursor_upper,
        candidates_by_source,
    )
    return candidates_by_source


def _source_positions_for_enriched(
    enriched_precursor: pd.DataFrame, precursor_df: pd.DataFrame, identity_columns: list[str]
) -> list[int]:
    """Map every enriched precursor row back to the source row it came from.

    ``add_dense_lib`` groups precursors by peptide length, so the table it returns is a permutation
    of the one it was given. Anything the caller then reads positionally out of the source table --
    mods, mod sites, mass-equivalent candidates -- would belong to a different peptide.

    Parameters
    ----------
    enriched_precursor : pd.DataFrame
        Precursor table returned by ``add_dense_lib``, after metadata is merged back on.
    precursor_df : pd.DataFrame
        Source precursor table, in the order the per-row candidate coverages were built in.
    identity_columns : list of str
        Columns that identify a row in both tables.

    Returns
    -------
    list of int
        Source row position for each enriched row, in enriched row order.
    """
    position_by_identity = {
        identity: position
        for position, identity in enumerate(precursor_df[identity_columns].itertuples(index=False, name=None))
    }
    positions = [
        position_by_identity.get(identity)
        for identity in enriched_precursor[identity_columns].itertuples(index=False, name=None)
    ]
    if len(position_by_identity) != len(precursor_df):
        raise ValueError(f"Precursor rows are not uniquely identified by {identity_columns}")
    unmatched = positions.count(None)
    if unmatched:
        raise ValueError(f"{unmatched} enriched precursor rows have no source row keyed by {identity_columns}")
    return [position for position in positions if position is not None]


def _build_enriched_library(
    precursor_df: pd.DataFrame,
    fragment_df: pd.DataFrame,
    speclib_flat: SpecLibFlat,
    fragment_config: FragmentConfig,
) -> SpecLibFlat:
    """Build SpecLibFlat with dense fragment annotation and anchor-bag coverage.

    Creates a new SpecLibFlat from precursor/fragment data, adds dense fragment
    matrices via alphabase's add_dense_lib(), and computes anchor-bag sequence
    representations from fragment coverage.

    Parameters
    ----------
    precursor_df : pd.DataFrame
        Finalized precursor DataFrame with sequence/mods/indices.
    fragment_df : pd.DataFrame
        Contiguous fragment DataFrame.
    speclib_flat : SpecLibFlat
        Original SpecLibFlat (for protein_df if available).
    fragment_config : FragmentConfig
        Fragment ion type configuration.

    Returns
    -------
    SpecLibFlat
        Enriched SpecLibFlat with sequence_with_bags column added.

    Examples
    --------
    >>> enriched = _build_enriched_library(prec_df, frag_df, src, cfg)  # doctest: +SKIP
    >>> 'sequence_with_bags' in enriched.precursor_df.columns  # doctest: +SKIP
    True
    """
    flatlib = SpecLibFlat()
    # Hand over a copy: add_dense_lib overwrites `spec_idx` on the frame it is given, and this one
    # belongs to the caller.
    flatlib._precursor_df = precursor_df.copy()
    flatlib._fragment_df = fragment_df
    if hasattr(speclib_flat, "protein_df") and speclib_flat.protein_df is not None:
        flatlib._protein_df = speclib_flat.protein_df.copy()
    else:
        flatlib._protein_df = pd.DataFrame()

    charged_frag_types = _charged_fragment_types(fragment_config)
    enriched = add_dense_lib(flatlib, charged_frag_types)

    # add_dense_lib rewrites the flat fragment indices and returns rows grouped by peptide length,
    # so neither those indices nor row position survive it. What does survive is the peptide's own
    # identity, and that is what has to carry the join: every decoded candidate of one spectrum
    # shares its spectrum, its charge and the fragment block it was annotated against, differing
    # only in the peptide itself.
    identity_columns = ["spec_idx", "sequence", "mods", "mod_sites", "charge"]
    non_serializable = {"peptide_prediction", "aa_scores", "truth"}
    stale_after_reindex = {"peak_start_idx", "peak_stop_idx", "flat_frag_start_idx", "flat_frag_stop_idx"}
    # Columns the dense build already owns keep its values; re-merging them would only produce
    # _x/_y pairs that later lookups would miss.
    carried_columns = [
        col
        for col in precursor_df.columns
        if col not in identity_columns
        and col not in enriched.precursor_df.columns
        and col not in stale_after_reindex
        and col not in non_serializable
    ]
    metadata_df = precursor_df[identity_columns + carried_columns].copy()
    if metadata_df.duplicated(identity_columns).any():
        raise ValueError(f"Precursor rows are not uniquely identified by {identity_columns}")
    enriched_precursor = enriched.precursor_df.merge(metadata_df, on=identity_columns, how="left")
    # Resolve the permutation while both tables still hold comparable Python values: the loop below
    # reads mods and mass-equivalent candidates out of `precursor_df` by position.
    source_positions = _source_positions_for_enriched(enriched_precursor, precursor_df, identity_columns)

    for col in [c for c in enriched_precursor.columns if enriched_precursor[c].dtype == object]:
        enriched_precursor[col] = enriched_precursor[col].fillna("").astype("S")

    enriched._precursor_df = enriched_precursor
    if not hasattr(enriched, "_protein_df"):
        enriched._protein_df = getattr(flatlib, "_protein_df", pd.DataFrame())

    anchor_bags = compute_anchor_bag_for_library(enriched)
    candidate_coverages = _candidate_fragment_coverages(
        precursor_df,
        fragment_df,
        charged_frag_types,
        fragment_config,
    )
    mass_aware_bags = []
    for enriched_position, anchor_bag in enumerate(anchor_bags):
        source_position = source_positions[enriched_position]
        candidates = candidate_coverages[source_position]
        resolved = resolve_mass_equivalent_candidates(
            anchor_bag.original_sequence,
            anchor_bag.bond_coverage,
            candidates,
        )
        source = precursor_df.iloc[source_position]
        mass_aware_bags.append(
            _anchor_modified_residues(
                resolved,
                anchor_bag.original_sequence,
                str(source["mods"]),
                str(source["mod_sites"]),
                candidates,
            )
        )
    enriched._precursor_df["sequence_with_bags"] = [anchor_bag.to_string() for anchor_bag in mass_aware_bags]
    enriched._precursor_df["fragment_resolved_sequence"] = [
        anchor_bag.original_sequence for anchor_bag in mass_aware_bags
    ]

    return enriched


def export_predictions_as_speclib(
    *,
    results: Results,
    alphabet: Alphabet,
    dataset: InMemoryDataset,
    output_path: Path,
    fragment_config: FragmentConfig | None = None,
) -> tuple[Path, SpecLibFlat | None]:
    """Export AlphaNovo predictions as an alphabase SpecLibFlat HDF file.

    Returns:
        Tuple of (output_path, enriched_speclib). The enriched_speclib contains
        sequence_with_bags column and can be used to propagate this to other outputs.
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

    enriched = _build_enriched_library(
        joined,
        fragment_df,
        speclib_flat,
        fragment_config,
    )
    enriched.save_hdf(str(output_path))
    logger.info(
        f"Saved SpecLib with {len(enriched.precursor_df)} precursors and {len(enriched.fragment_df)} fragments to {output_path}"
    )
    return output_path, enriched
