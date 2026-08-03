"""Spectrum-level target/decoy competition and calibration."""

import hashlib
import json
from collections.abc import Mapping
from typing import cast

import numpy as np
import pandas as pd

from kaleidoscope.annotate import CATEGORY_PRIORITY, collapse_priority
from kaleidoscope.fdr import (
    CALIBRATION_ALPHA,
    MIN_CALIBRATION_DECOYS,
    MIN_CALIBRATION_TARGETS,
    ecdf_fdr,
    empirical_replicate_fdr,
)

AIRR_NULL_SEED = 12_345
AIRR_NULL_REPLICATES = 1_000

AIRR_NULL_SCORE_DTYPES = {
    "sample": "string",
    "null_replicate": "int64",
    "spec_idx": "int64",
    "Sequence": "string",
    "Score": "float64",
}


def airr_null_summary_metrics(summary: Mapping[str, object]) -> dict[str, int]:
    """Project an AIRR null summary into mapping-summary metrics.

    Parameters
    ----------
    summary : collections.abc.Mapping[str, object]
        Validated fixed-replicate AIRR null summary.

    Returns
    -------
    dict[str, int]
        Scalar and per-length diagnostics keyed by their published metric names.
    """
    null_matches = summary["null_matches_by_length"]
    target_counts = summary["target_counts_by_length"]
    tested_lengths = summary["tested_lengths"]
    if (
        not isinstance(null_matches, dict)
        or not isinstance(target_counts, dict)
        or not isinstance(
            tested_lengths,
            list,
        )
    ):
        raise TypeError("AIRR null summary collections have invalid types")
    null_matches = cast("dict[object, int]", null_matches)
    target_counts = cast("dict[object, int]", target_counts)
    tested_lengths = cast("list[int]", tested_lengths)
    zero_match_lengths = sum(null_matches.get(str(length), 0) == 0 for length in tested_lengths)
    return {
        "airr_null_source_records": cast("int", summary["source_records"]),
        "airr_null_distinct_source_sequences": cast("int", summary["distinct_source_sequences"]),
        "airr_null_permutable_source_sequences": cast("int", summary["permutable_source_sequences"]),
        "airr_null_eligible_spectra": cast("int", summary["eligible_spectra"]),
        "airr_null_replicates_searched": cast("int", summary["replicates_searched"]),
        "airr_null_total_matches": sum(null_matches.values()),
        "airr_null_tested_lengths": len(tested_lengths),
        "airr_null_zero_match_lengths": zero_match_lengths,
        **{f"airr_null_length_{length}_targets": count for length, count in target_counts.items()},
        **{f"airr_null_length_{length}_matches": count for length, count in null_matches.items()},
    }


COMPETITION_STATES = frozenset(
    {
        "unmapped",
        "target",
        "decoy",
        "target_decoy_collision",
        "cross_pool_decoy",
    }
)

_COMPETITION_DTYPES = {
    "candidate_set_id": "string",
    "competition_state": "string",
    "calibration_pool": "string",
    "Annotation": "string",
    "Decoy": "string",
    "has_target": "bool",
    "has_decoy": "bool",
    "n_target_realizations": "int64",
    "n_decoy_realizations": "int64",
    "compatible_origins": "string",
    "precursor_origins": "string",
    "fragment_unresolved_origins": "string",
    "primary_origin": "string",
}

PSM_RESULT_DTYPES = {
    **dict.fromkeys(
        (
            "sample",
            "Sequence",
            "FragmentSequence",
            "Pattern",
            "candidate_set_id",
            "competition_state",
            "calibration_pool",
            "Annotation",
            "Decoy",
            "compatible_origins",
            "precursor_origins",
            "fragment_unresolved_origins",
            "primary_origin",
            "calibration_reason",
            "primary_physical_locus_id",
        ),
        "string",
    ),
    **dict.fromkeys(
        (
            "spec_idx",
            "n_target_realizations",
            "n_decoy_realizations",
            "calibration_n_targets",
            "calibration_n_decoys",
            "calibration_n_anchor_decoys",
            "n_target_mappings",
            "n_target_physical_loci",
            "n_primary_mappings",
            "n_primary_physical_loci",
        ),
        "int64",
    ),
    **dict.fromkeys(
        (
            "Score",
            "fdr_score",
            "pi",
            "pi_lower",
            "PEP",
            "Q",
            "calibration_target_decoy_auc",
            "calibration_target_decoy_pvalue",
            "calibration_component_separation",
            "calibration_gof_distance",
            "calibration_gof_bound",
        ),
        "float64",
    ),
    **dict.fromkeys(
        (
            "has_target",
            "has_decoy",
            "calibration_valid",
            "accepted",
            "locus_ambiguous",
            "variant_compatible",
            "variant_dependent",
        ),
        "bool",
    ),
}

CALIBRATION_RESULT_COLUMNS = (
    "pi",
    "pi_lower",
    "PEP",
    "Q",
    "calibration_valid",
    "calibration_reason",
    "calibration_n_targets",
    "calibration_n_decoys",
    "calibration_n_anchor_decoys",
    "calibration_target_decoy_auc",
    "calibration_target_decoy_pvalue",
    "calibration_component_separation",
    "calibration_gof_distance",
    "calibration_gof_bound",
)


def cast_psm_result_schema(table: pd.DataFrame) -> pd.DataFrame:
    """Cast annotated PSM results to their stable published schema."""
    missing = set(PSM_RESULT_DTYPES) - set(table.columns)
    if missing:
        raise ValueError(f"PSM results are missing published columns: {sorted(missing)}")
    return table.astype(PSM_RESULT_DTYPES)


def _empty_competition_table(psms: pd.DataFrame) -> pd.DataFrame:
    table = psms.copy()
    for column, dtype in _COMPETITION_DTYPES.items():
        table[column] = pd.Series(index=table.index, dtype=dtype)
    return table


def _ordered_json(values: pd.Series) -> str:
    rank = {category: position for position, category in enumerate(CATEGORY_PRIORITY)}
    ordered = sorted(set(values), key=lambda value: (rank.get(value, len(rank)), value))
    return json.dumps(ordered)


def _candidate_set_id(group: pd.DataFrame) -> str:
    members = sorted(
        {
            (
                str(row.resolved_seq),
                "decoy" if row.is_decoy else "target",
                "airr" if row.locus_type == "airr" else "genomic",
                str(row.category),
            )
            for row in group.itertuples()
        }
    )
    payload = json.dumps(members, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def compatible_realizations(psms: pd.DataFrame, realizations: pd.DataFrame) -> pd.DataFrame:
    """Return candidate realizations supported by each spectrum's own evidence.

    Parameters
    ----------
    psms : pandas.DataFrame
        One row per spectrum with ``spec_idx``, source sequence, fragment
        realization, anchor-bag pattern, and raw score.
    realizations : pandas.DataFrame
        Target and decoy realizations emitted by the searched tracks.

    Returns
    -------
    pandas.DataFrame
        Spectrum-realization membership rows. Multiple unresolved bag
        realizations remain members of one spectrum candidate set; they are not
        independent FDR observations.
    """
    required_psms = {"spec_idx", "Sequence", "FragmentSequence", "Pattern", "Score"}
    missing_psms = required_psms - set(psms.columns)
    if missing_psms:
        raise ValueError(f"PSMs are missing required columns: {sorted(missing_psms)}")
    if psms["spec_idx"].duplicated().any():
        raise ValueError("PSMs must contain exactly one row per spec_idx")

    required_realizations = {
        "pattern",
        "query_sequence",
        "resolved_seq",
        "match_mode",
        "fragment_exact",
        "bag_seeded",
        "category",
        "is_decoy",
        "locus_type",
        "allele_path",
    }
    missing_realizations = required_realizations - set(realizations.columns)
    if missing_realizations:
        raise ValueError(f"realizations are missing required columns: {sorted(missing_realizations)}")
    if realizations.empty:
        return pd.DataFrame(columns=[*psms.columns, *sorted(required_realizations), "source_supported"])

    candidates = realizations.copy()
    candidates["source_supported"] = candidates["match_mode"].isin(("resolved_sequence", "both"))
    identity = [
        "pattern",
        "query_sequence",
        "resolved_seq",
        "category",
        "is_decoy",
        "locus_type",
        "allele_path",
    ]
    candidates = (
        candidates.groupby(identity, dropna=False, sort=False)
        .agg(
            source_supported=("source_supported", "any"),
            fragment_exact=("fragment_exact", "any"),
            bag_seeded=("bag_seeded", "any"),
        )
        .reset_index()
        .rename(columns={"pattern": "Pattern", "query_sequence": "Sequence"})
    )
    expanded = psms.merge(candidates, on=["Pattern", "Sequence"], how="inner", validate="many_to_many")
    fragment_supported = expanded["fragment_exact"] & expanded["resolved_seq"].eq(expanded["FragmentSequence"])
    expanded["fragment_exact"] = fragment_supported
    supported = expanded["source_supported"] | expanded["bag_seeded"] | fragment_supported
    return expanded.loc[supported].drop_duplicates(["spec_idx", *identity[2:]])


def _competition_row(psm: pd.Series, group: pd.DataFrame) -> dict[str, object]:
    targets = group.loc[~group["is_decoy"]]
    decoys = group.loc[group["is_decoy"]]
    target_pools = {"airr" if locus == "airr" else "genomic" for locus in targets["locus_type"]}
    decoy_pools = {"airr" if locus == "airr" else "genomic" for locus in decoys["locus_type"]}

    if targets.empty and decoys.empty:
        state = "unmapped"
    elif not targets.empty and not decoys.empty:
        state = "target_decoy_collision"
    elif not decoys.empty and len(decoy_pools) > 1:
        state = "cross_pool_decoy"
    elif not targets.empty:
        state = "target"
    else:
        state = "decoy"

    pool: object = pd.NA
    label: object = pd.NA
    annotation: object = pd.NA
    if state == "target":
        categories = set(targets["category"])
        pool = "genomic" if "CDS" in categories or "airr" not in target_pools else "airr"
        label = "T"
        annotation = collapse_priority(categories)
    elif state == "decoy":
        pool = next(iter(decoy_pools))
        label = "D"
        annotation = collapse_priority(decoys["category"])

    primary_origin: object = pd.NA
    if not targets.empty:
        primary_origin = collapse_priority(targets["category"])
    precursor_targets = targets.loc[targets["source_supported"]]
    fragment_targets = targets.loc[targets["fragment_exact"] | targets["bag_seeded"]]

    return {
        **psm.to_dict(),
        "candidate_set_id": _candidate_set_id(group),
        "competition_state": state,
        "calibration_pool": pool,
        "Annotation": annotation,
        "Decoy": label,
        "has_target": not targets.empty,
        "has_decoy": not decoys.empty,
        "n_target_realizations": targets["resolved_seq"].nunique(),
        "n_decoy_realizations": decoys["resolved_seq"].nunique(),
        "compatible_origins": _ordered_json(targets["category"]),
        "precursor_origins": _ordered_json(precursor_targets["category"]),
        "fragment_unresolved_origins": _ordered_json(fragment_targets["category"]),
        "primary_origin": primary_origin,
    }


def build_competition_table(
    psms: pd.DataFrame,
    realizations: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build one target/decoy competition row per spectrum.

    Target and decoy membership is evaluated across every compatible realization
    in the unresolved candidate set. A set containing both labels is an explicit
    no-call; target membership never silently wins.

    Parameters
    ----------
    psms : pandas.DataFrame
        Unique rank-zero, length-eligible spectrum predictions.
    realizations : pandas.DataFrame
        Search realizations from genomic and optional AIRR tracks.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        One-row-per-spectrum competition table and its expanded compatible
        spectrum-realization memberships.
    """
    compatible = compatible_realizations(psms, realizations)
    groups = dict(iter(compatible.groupby("spec_idx", sort=False)))
    empty = compatible.iloc[0:0]
    rows = [_competition_row(psm, groups.get(psm["spec_idx"], empty)) for _, psm in psms.iterrows()]
    competitions = pd.DataFrame(rows) if rows else _empty_competition_table(psms)
    if len(competitions) != len(psms) or competitions["spec_idx"].duplicated().any():
        raise RuntimeError("competition construction did not preserve one row per spectrum")
    unknown_states = set(competitions["competition_state"]) - COMPETITION_STATES
    if unknown_states:
        raise RuntimeError(f"unknown competition states: {sorted(unknown_states)}")
    return competitions, compatible


def statistical_control_contract(
    q_cutoff: float,
    *,
    score_population_complete: bool,
) -> dict[str, object]:
    """Build the versioned spectrum-level statistical control contract.

    Parameters
    ----------
    q_cutoff : float
        Inclusive PSM Q-value threshold.
    score_population_complete : bool
        Whether the input is certified to contain the full eligible score
        population.

    Returns
    -------
    dict[str, object]
        Machine-readable calibration and acceptance contract.
    """
    if not np.isfinite(q_cutoff) or not 0 <= q_cutoff <= 1:
        raise ValueError("q_cutoff must be finite and between 0 and 1")
    if not isinstance(score_population_complete, bool):
        raise TypeError("score_population_complete must be boolean")
    return {
        "version": 9,
        "unit": "one rank-zero, supported-residue, length-valid AlphaNovo prediction per spec_idx",
        "candidate": "one composite unresolved realization set",
        "reported_score": "raw AlphaNovo score",
        "calibration_score": "raw AlphaNovo score",
        "target_decoy_collision": "no-call",
        "mixed_target_pool_routing": "CDS target to genomic; otherwise AIRR target to airr; retain every origin",
        "cross_pool_decoy": "no-call",
        "calibration_pools": ["genomic", "airr"],
        "pooling": "separate",
        "calibration_grouping": "pool and peptide length",
        "genomic_calibration": "CDS-anchored ECDF mixture against genomic decoys",
        "airr_calibration": "finite-null-corrected empirical expected FDR against independent composition-preserving AIRR null repertoires",
        "airr_null_policy": {
            "seed": AIRR_NULL_SEED,
            "replicates": AIRR_NULL_REPLICATES,
            "minimum_targets_per_length": 1,
            "minimum_null_matches_per_length": 0,
        },
        "genomic_minimum_targets": MIN_CALIBRATION_TARGETS,
        "genomic_minimum_decoys": MIN_CALIBRATION_DECOYS,
        "genomic_minimum_target_decoy_auc_exclusive": 0.5,
        "genomic_target_decoy_alpha": CALIBRATION_ALPHA,
        "genomic_anchor_reference": "requires at least one CDS decoy and positive target-minus-decoy count",
        "genomic_uncertainty_method": "family-wise Bonferroni-DKW bands evaluated at every observed score",
        "genomic_mixture_target_fraction": "lower confidence bound",
        "airr_expected_false_discoveries": "(null tail matches + 1) / complete null replicates",
        "airr_q_value": "cumulative minimum of expected false discoveries / target discoveries",
        "airr_target_null_diagnostics": "descriptive only; not acceptance gates",
        "airr_uncertainty_method": "finite-null +1 estimate without a confidence upper bound",
        "invalid_calibration": "Q=NA and rejected",
        "incomplete_score_population": "Q=NA and rejected",
        "acceptance_rule": "target and calibration_valid and Q <= q_cutoff",
        "q_cutoff": q_cutoff,
        "post_calibration_score_gate": False,
        "score_population_complete": score_population_complete,
    }


def calibrate_competition_table(  # noqa: C901
    competitions: pd.DataFrame,
    q_cutoff: float,
    *,
    score_population_complete: bool = True,
    airr_null_scores: pd.DataFrame | None = None,
    airr_null_replicates: int = 0,
) -> pd.DataFrame:
    """Calibrate genomic competitions and AIRR targets against separate nulls.

    Parameters
    ----------
    competitions : pandas.DataFrame
        Output of :func:`build_competition_table`.
    q_cutoff : float
        Inclusive spectrum-level Q-value threshold in ``[0, 1]``.
    score_population_complete : bool, optional
        Whether the input contains the complete eligible score population.
        Incomplete populations are returned fail-closed without Q-values.
    airr_null_scores : pandas.DataFrame or None, optional
        Spectrum matches from repeated equal-size shuffled AIRR repertoires.
    airr_null_replicates : int, optional
        Total AIRR null repertoires searched, including zero-match replicates.

    Returns
    -------
    pandas.DataFrame
        Competition rows with unchanged raw ``Score``/``fdr_score``, FDR
        diagnostics, Q-values, and a fail-closed ``accepted`` flag.
    """
    if not np.isfinite(q_cutoff) or not 0 <= q_cutoff <= 1:
        raise ValueError("q_cutoff must be finite and between 0 and 1")
    if not isinstance(score_population_complete, bool):
        raise TypeError("score_population_complete must be boolean")
    if (
        isinstance(airr_null_replicates, bool)
        or not isinstance(airr_null_replicates, int)
        or airr_null_replicates not in {0, AIRR_NULL_REPLICATES}
    ):
        raise ValueError(f"airr_null_replicates must be zero or the fixed policy count of {AIRR_NULL_REPLICATES}")
    if airr_null_replicates == 0 and airr_null_scores is not None and not airr_null_scores.empty:
        raise ValueError("AIRR null scores require the fixed null replicate count")
    result = competitions.copy().reset_index(drop=True)
    result["fdr_score"] = result["Score"].astype(float)
    result["pi"] = np.nan
    result["pi_lower"] = np.nan
    result["PEP"] = np.nan
    result["Q"] = np.nan
    result["calibration_valid"] = False
    result["calibration_reason"] = result["competition_state"]
    result["calibration_n_targets"] = 0
    result["calibration_n_decoys"] = 0
    result["calibration_n_anchor_decoys"] = 0
    result["calibration_target_decoy_auc"] = np.nan
    result["calibration_target_decoy_pvalue"] = np.nan
    result["calibration_component_separation"] = np.nan
    result["calibration_gof_distance"] = np.nan
    result["calibration_gof_bound"] = np.nan
    if not score_population_complete:
        result["calibration_reason"] = "score_population_incomplete"
        result["accepted"] = False
        return result

    diagnostic_columns = list(CALIBRATION_RESULT_COLUMNS)
    eligible = result["competition_state"].isin(("target", "decoy"))
    genomic_index = result.index[eligible & result["calibration_pool"].eq("genomic")]
    if len(genomic_index):
        genomic_input = result.loc[genomic_index].assign(
            Score=result.loc[genomic_index, "fdr_score"],
            _competition_index=genomic_index,
        )
        genomic = ecdf_fdr(
            genomic_input,
            seq_col="Sequence",
            out_col="Q",
            anchor_annotation="CDS",
        ).set_index("_competition_index")
        result.loc[genomic_index, diagnostic_columns] = genomic.loc[
            genomic_index,
            diagnostic_columns,
        ].to_numpy()

    airr_index = result.index[result["competition_state"].eq("target") & result["calibration_pool"].eq("airr")]
    if len(airr_index):
        if airr_null_scores is None:
            result.loc[airr_index, "calibration_reason"] = "airr_null_unavailable"
        elif airr_null_replicates == 0:
            for length_index in (
                result.loc[airr_index].groupby(result.loc[airr_index, "Sequence"].str.len()).groups.values()
            ):
                result.loc[length_index, "calibration_n_targets"] = len(length_index)
                result.loc[length_index, "calibration_reason"] = "airr_null_unavailable"
        else:
            airr_input = result.loc[airr_index].assign(
                Score=result.loc[airr_index, "fdr_score"],
                _competition_index=airr_index,
            )
            airr = empirical_replicate_fdr(
                airr_input,
                airr_null_scores,
                airr_null_replicates,
                seq_col="Sequence",
                out_col="Q",
            ).set_index("_competition_index")
            result.loc[airr_index, diagnostic_columns] = airr.loc[
                airr_index,
                diagnostic_columns,
            ].to_numpy()

    result["calibration_valid"] = result["calibration_valid"].astype(bool)
    if (result.loc[result["calibration_valid"], "Q"] <= 0).any():
        raise RuntimeError("finite-decoy correction produced a non-positive Q-value")
    result["accepted"] = (
        result["competition_state"].eq("target") & result["calibration_valid"] & result["Q"].le(q_cutoff)
    )
    return result
