"""Spectrum-level target/decoy competition and calibration."""

import hashlib
import json

import numpy as np
import pandas as pd

from kaleidoscope.annotate import CATEGORY_PRIORITY, collapse_priority
from kaleidoscope.fdr import (
    CALIBRATION_ALPHA,
    MIN_CALIBRATION_DECOYS,
    MIN_CALIBRATION_TARGETS,
    ecdf_fdr,
)

COMPETITION_STATES = frozenset(
    {
        "unmapped",
        "target",
        "decoy",
        "target_decoy_collision",
        "cross_pool_target",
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
    elif not targets.empty and len(target_pools) > 1:
        state = "cross_pool_target"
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
        pool = next(iter(target_pools))
        label = "T"
        annotation = collapse_priority(targets["category"])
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
        "version": 6,
        "unit": "one rank-zero, supported-residue, length-valid AlphaNovo prediction per spec_idx",
        "candidate": "one composite unresolved realization set",
        "reported_score": "raw AlphaNovo score",
        "calibration_score": "raw AlphaNovo score",
        "target_decoy_collision": "no-call",
        "cross_pool_membership": "no-call",
        "calibration_pools": ["genomic", "airr"],
        "pooling": "separate",
        "calibration_grouping": "pool and peptide length; annotation-specific mixture fit",
        "anchor_target": "CDS target for genomic; IG target for AIRR",
        "minimum_anchor_targets": MIN_CALIBRATION_TARGETS,
        "minimum_decoys": MIN_CALIBRATION_DECOYS,
        "minimum_target_decoy_auc_exclusive": 0.5,
        "anchor_target_decoy_alpha": CALIBRATION_ALPHA,
        "anchor_reference": "requires at least one anchor decoy and positive target-minus-decoy count",
        "uncertainty_method": "family-wise Bonferroni-DKW bands evaluated at every observed score",
        "mixture_target_fraction": "lower confidence bound",
        "finite_decoy_correction": "one decoy count before null-scale projection",
        "invalid_calibration": "Q=NA and rejected",
        "incomplete_score_population": "Q=NA and rejected",
        "acceptance_rule": "target and calibration_valid and Q <= q_cutoff",
        "q_cutoff": q_cutoff,
        "post_calibration_score_gate": False,
        "score_population_complete": score_population_complete,
    }


def calibrate_competition_table(
    competitions: pd.DataFrame,
    q_cutoff: float,
    *,
    score_population_complete: bool = True,
) -> pd.DataFrame:
    """Calibrate eligible competitions independently by genomic/AIRR pool.

    Parameters
    ----------
    competitions : pandas.DataFrame
        Output of :func:`build_competition_table`.
    q_cutoff : float
        Inclusive spectrum-level Q-value threshold in ``[0, 1]``.
    score_population_complete : bool, optional
        Whether the input contains the complete eligible score population.
        Incomplete populations are returned fail-closed without Q-values.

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

    eligible = result["competition_state"].isin(("target", "decoy"))
    for pool in ("genomic", "airr"):
        pool_index = result.index[eligible & result["calibration_pool"].eq(pool)]
        if len(pool_index) == 0:
            continue
        fdr_input = result.loc[pool_index].assign(
            Score=result.loc[pool_index, "fdr_score"],
            _competition_index=pool_index,
        )
        calibrated = ecdf_fdr(
            fdr_input,
            seq_col="Sequence",
            out_col="Q",
            anchor_annotation="CDS" if pool == "genomic" else "IG",
        ).set_index("_competition_index")
        columns = [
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
        ]
        result.loc[pool_index, columns] = calibrated.loc[pool_index, columns].to_numpy()

    result["calibration_valid"] = result["calibration_valid"].astype(bool)
    if (result.loc[result["calibration_valid"], "Q"] <= 0).any():
        raise RuntimeError("finite-decoy correction produced a non-positive Q-value")
    result["accepted"] = (
        result["competition_state"].eq("target") & result["calibration_valid"] & result["Q"].le(q_cutoff)
    )
    return result
