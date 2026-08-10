"""Build fragment-ion evidence and anchor-bag annotations for spectral libraries."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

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

from alphanovo.utils.anchor_bag import (
    MassEquivalentCandidateCoverage,
    PartiallyResolvedSequence,
    build_anchor_bag,
    compute_anchor_bag_for_library,
    resolve_mass_equivalent_candidates,
)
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
    enriched_precursor: pd.DataFrame,
    precursor_df: pd.DataFrame,
    identity_columns: list[str],
) -> list[int]:
    """Map dense-library rows back to their source precursor positions.

    Alphabase replaces ``spec_idx`` with each input row's position during dense annotation and
    retains that position as ``_spec_idx`` after restoring the caller's spectrum identifier. The
    positional key remains unique even when two beam candidates decode to the same peptide.

    Parameters
    ----------
    enriched_precursor : pd.DataFrame
        Precursor table returned by ``add_dense_lib``.
    precursor_df : pd.DataFrame
        Source precursor table in the order passed to ``add_dense_lib``.
    identity_columns : list of str
        Stable peptide fields used to verify the positional mapping.

    Returns
    -------
    list of int
        Source row position for each enriched row, in enriched row order.
    """
    if "_spec_idx" not in enriched_precursor.columns:
        raise ValueError("Dense fragment annotation did not retain the source row position")

    numeric_positions = pd.to_numeric(enriched_precursor["_spec_idx"], errors="coerce").to_numpy(dtype=np.float64)
    source_positions = numeric_positions.astype(np.int64)
    n_precursors = len(precursor_df)
    valid_permutation = (
        len(source_positions) == n_precursors
        and np.isfinite(numeric_positions).all()
        and np.array_equal(numeric_positions, source_positions)
        and (n_precursors == 0 or ((source_positions >= 0) & (source_positions < n_precursors)).all())
        and np.array_equal(np.bincount(source_positions, minlength=n_precursors), np.ones(n_precursors, dtype=int))
    )
    if not valid_permutation:
        raise ValueError("Dense fragment annotation source positions are not a precursor-row permutation")

    source_identities = precursor_df.iloc[source_positions][identity_columns].itertuples(index=False, name=None)
    enriched_identities = enriched_precursor[identity_columns].itertuples(index=False, name=None)
    if not all(source == enriched for source, enriched in zip(source_identities, enriched_identities, strict=True)):
        raise ValueError(f"Dense fragment annotation changed precursor identity columns: {identity_columns}")
    return source_positions.tolist()


def build_enriched_library(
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

    identity_columns = ["spec_idx", "sequence", "mods", "mod_sites", "charge"]
    source_positions = _source_positions_for_enriched(enriched.precursor_df, precursor_df, identity_columns)

    non_serializable = {"peptide_prediction", "aa_scores", "truth"}
    stale_after_reindex = {"peak_start_idx", "peak_stop_idx", "flat_frag_start_idx", "flat_frag_stop_idx"}
    # Alphabase keeps only its schema during annotation. Restore caller metadata by its retained
    # source-row position rather than peptide identity, which need not be unique across beam ranks.
    carried_columns = [
        col
        for col in precursor_df.columns
        if col not in enriched.precursor_df.columns and col not in stale_after_reindex and col not in non_serializable
    ]
    enriched_precursor = enriched.precursor_df
    source_rows = precursor_df.iloc[source_positions]
    for column in carried_columns:
        enriched_precursor[column] = source_rows[column].to_numpy(copy=False)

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
