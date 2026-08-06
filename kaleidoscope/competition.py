"""Spectrum-level target/decoy competition and calibration."""

import hashlib
import json
from collections.abc import Collection, Mapping
from functools import lru_cache
from itertools import compress
from typing import NamedTuple, cast

import numpy as np
import pandas as pd
from pandas.api.types import infer_dtype

from kaleidoscope.annotate import CATEGORY_PRIORITY, collapse_priority
from kaleidoscope.fdr import (
    CALIBRATION_ALPHA,
    CALIBRATION_DECOYS_MIN,
    CALIBRATION_TARGETS_MIN,
    NULL_TAIL_ALPHA,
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


_CATEGORY_RANK = {category: position for position, category in enumerate(CATEGORY_PRIORITY)}
_UNRANKED_CATEGORY = len(CATEGORY_PRIORITY)
_MEMBER_KINDS = ("target", "decoy")
_MEMBER_POOLS = ("genomic", "airr")


@lru_cache(maxsize=4096)
def _ordered_json(values: frozenset[object]) -> str:
    """Serialise distinct origin categories in annotation-priority order.

    Downstream consumers compare origin sets by string equality, so the encoding
    has to be canonical rather than reflect candidate row order. Origins are
    drawn from a closed vocabulary, so memoising collapses one serialisation per
    spectrum into one per distinct origin set.
    """
    assert isinstance(values, frozenset), "an order-free hashable key keeps the cache sound"
    ordered = sorted(values, key=lambda value: (_CATEGORY_RANK.get(value, _UNRANKED_CATEGORY), value))
    assert len(ordered) == len(values), "ordering must not drop a category"
    return json.dumps(ordered)


def _candidate_set_id(members: Collection[tuple[str, str, str, str]]) -> str:
    """Hash the distinct candidate identities backing one spectrum.

    Spectra resolving to the same unresolved candidate set must share an id so
    audits can group them without re-deriving membership from the search output.
    """
    assert not isinstance(members, str), "members must be candidate identity tuples"
    ordered = sorted(set(members))
    assert len(ordered) <= len(members), "deduplication cannot invent candidates"
    payload = json.dumps(ordered, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _as_text(values: np.ndarray, listed: list[object]) -> list[str]:
    """Render a candidate column as text, reusing ``listed`` when it is already all strings.

    ``str`` is idempotent on text, so the common all-string column skips a second
    multi-million entry list while still matching the stringified identity that
    the candidate-set hash is defined over.
    """
    assert values.ndim == 1, "a candidate column is one-dimensional"
    assert len(values) == len(listed), "the rendered column must match its source"
    if infer_dtype(values, skipna=False) == "string":
        return cast("list[str]", listed)
    return [value if type(value) is str else str(value) for value in listed]


class _CandidateColumns(NamedTuple):
    """Candidate evidence flattened so every spectrum occupies one contiguous range.

    Constructing a DataFrame slice costs a few hundred microseconds of
    block-manager overhead whatever its size, which is the entire cost of this
    stage at spectrum scale. Every target/decoy split is precomputed here as a
    row selector so the per-spectrum body reduces to C-level ``compress`` calls.
    """

    starts: list[int]
    stops: list[int]
    target: list[bool]
    decoy: list[bool]
    target_precursor: list[bool]
    target_fragment: list[bool]
    target_present: list[bool]
    decoy_present: list[bool]
    target_airr: list[bool]
    decoy_airr: list[bool]
    decoy_genomic: list[bool]
    category: list[object]
    resolved: list[object]
    member_seq: list[str]
    member_kind: list[str]
    member_pool: list[str]
    member_category: list[str]


def _candidate_columns(psms: pd.DataFrame, compatible: pd.DataFrame) -> _CandidateColumns:
    """Extract candidate columns once and group their rows by spectrum.

    ``build_competition_table`` publishes ``compatible`` unchanged, so contiguity
    comes from an argsort permutation applied to the extracted columns instead of
    from sorting the frame itself.
    """
    assert "spec_idx" in compatible.columns, "candidate rows must carry their spectrum key"
    positions = pd.Index(psms["spec_idx"]).get_indexer(compatible["spec_idx"])
    assert positions.min(initial=0) >= 0, "no candidate row may reference an unknown spectrum"
    counts = np.bincount(positions, minlength=len(psms))
    stops = np.cumsum(counts)
    order = np.argsort(positions, kind="stable")
    decoy = compatible["is_decoy"].to_numpy(dtype=bool)
    target = ~decoy
    airr = compatible["locus_type"].to_numpy(dtype=object) == "airr"
    raw_resolved = compatible["resolved_seq"].to_numpy(dtype=object)
    present = ~pd.isna(raw_resolved)
    precursor = compatible["source_supported"].to_numpy(dtype=bool)
    fragment = compatible["fragment_exact"].to_numpy(dtype=bool) | compatible["bag_seeded"].to_numpy(dtype=bool)
    ordered_decoy = decoy[order].tolist()
    ordered_airr = airr[order].tolist()
    ordered_category = compatible["category"].to_numpy(dtype=object)[order]
    ordered_resolved = raw_resolved[order]
    category = ordered_category.tolist()
    resolved = ordered_resolved.tolist()
    return _CandidateColumns(
        starts=(stops - counts).tolist(),
        stops=stops.tolist(),
        target=target[order].tolist(),
        decoy=ordered_decoy,
        target_precursor=(target & precursor)[order].tolist(),
        target_fragment=(target & fragment)[order].tolist(),
        target_present=(target & present)[order].tolist(),
        decoy_present=(decoy & present)[order].tolist(),
        target_airr=(target & airr)[order].tolist(),
        decoy_airr=(decoy & airr)[order].tolist(),
        decoy_genomic=(decoy & ~airr)[order].tolist(),
        category=category,
        resolved=resolved,
        member_seq=_as_text(ordered_resolved, resolved),
        member_kind=[_MEMBER_KINDS[flag] for flag in ordered_decoy],
        member_pool=[_MEMBER_POOLS[flag] for flag in ordered_airr],
        member_category=_as_text(ordered_category, category),
    )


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


class _GroupEvidence(NamedTuple):
    """One spectrum's candidate aggregates, derived without constructing a pandas object."""

    members: set[tuple[str, str, str, str]]
    target_categories: frozenset[object]
    decoy_categories: frozenset[object]
    precursor_categories: frozenset[object]
    fragment_categories: frozenset[object]
    target_resolved: set[object]
    decoy_resolved: set[object]
    has_target: bool
    has_decoy: bool
    target_airr: bool
    decoy_airr: bool
    decoy_genomic: bool


def _group_evidence(columns: _CandidateColumns, start: int, stop: int) -> _GroupEvidence:
    """Aggregate one spectrum's candidate range into the sets the competition needs.

    Materialising a frame per spectrum, and three more per target/decoy split, is
    what pinned this stage to a single core. Selecting through precomputed row
    masks keeps every aggregate inside a C loop over one contiguous range.
    """
    assert start >= 0, "a candidate range cannot start before the first row"
    assert stop >= start, "a candidate range cannot end before it starts"
    category = columns.category[start:stop]
    resolved = columns.resolved[start:stop]
    target = columns.target[start:stop]
    decoy = columns.decoy[start:stop]
    return _GroupEvidence(
        members=set(
            zip(
                columns.member_seq[start:stop],
                columns.member_kind[start:stop],
                columns.member_pool[start:stop],
                columns.member_category[start:stop],
                strict=True,
            )
        ),
        target_categories=frozenset(compress(category, target)),
        decoy_categories=frozenset(compress(category, decoy)),
        precursor_categories=frozenset(compress(category, columns.target_precursor[start:stop])),
        fragment_categories=frozenset(compress(category, columns.target_fragment[start:stop])),
        target_resolved=set(compress(resolved, columns.target_present[start:stop])),
        decoy_resolved=set(compress(resolved, columns.decoy_present[start:stop])),
        has_target=True in target,
        has_decoy=True in decoy,
        target_airr=True in columns.target_airr[start:stop],
        decoy_airr=True in columns.decoy_airr[start:stop],
        decoy_genomic=True in columns.decoy_genomic[start:stop],
    )


def _competition_state(evidence: _GroupEvidence) -> str:
    """Resolve the five-way competition state in strict precedence order.

    Target membership never silently wins: a candidate set carrying both labels
    is an explicit no-call, so collisions are decided before any single-label
    state can be assigned.
    """
    assert evidence.has_decoy or not evidence.decoy_airr, "a decoy pool requires a decoy"
    assert evidence.has_target or not evidence.target_airr, "a target pool requires a target"
    if not evidence.has_target and not evidence.has_decoy:
        return "unmapped"
    if evidence.has_target and evidence.has_decoy:
        return "target_decoy_collision"
    if evidence.decoy_airr and evidence.decoy_genomic:
        return "cross_pool_decoy"
    if evidence.has_target:
        return "target"
    return "decoy"


def _competition_row(psm_fields: dict[str, object], evidence: _GroupEvidence) -> dict[str, object]:
    """Publish one spectrum's competition record.

    Prediction fields are splatted first so the competition columns extend the
    prediction schema in a stable order instead of displacing part of it.
    """
    assert "spec_idx" in psm_fields, "a competition row is keyed by its spectrum"
    state = _competition_state(evidence)
    assert state in COMPETITION_STATES, "the state machine must only emit published states"
    pool: object = pd.NA
    label: object = pd.NA
    annotation: object = pd.NA
    if state == "target":
        pool = "genomic" if "CDS" in evidence.target_categories or not evidence.target_airr else "airr"
        label = "T"
        annotation = collapse_priority(evidence.target_categories)
    elif state == "decoy":
        pool = "airr" if evidence.decoy_airr else "genomic"
        label = "D"
        annotation = collapse_priority(evidence.decoy_categories)
    return {
        **psm_fields,
        "candidate_set_id": _candidate_set_id(evidence.members),
        "competition_state": state,
        "calibration_pool": pool,
        "Annotation": annotation,
        "Decoy": label,
        "has_target": evidence.has_target,
        "has_decoy": evidence.has_decoy,
        "n_target_realizations": len(evidence.target_resolved),
        "n_decoy_realizations": len(evidence.decoy_resolved),
        "compatible_origins": _ordered_json(evidence.target_categories),
        "precursor_origins": _ordered_json(evidence.precursor_categories),
        "fragment_unresolved_origins": _ordered_json(evidence.fragment_categories),
        "primary_origin": collapse_priority(evidence.target_categories) if evidence.has_target else pd.NA,
    }


def _competition_rows(psms: pd.DataFrame, compatible: pd.DataFrame) -> list[dict[str, object]]:
    """Build every competition record from flat columns and integer group bounds.

    Extracting prediction columns once keeps the per-spectrum body free of the
    ``iterrows`` Series construction that dominated this stage.
    """
    assert "spec_idx" in psms.columns, "predictions must carry their spectrum key"
    assert not psms["spec_idx"].duplicated().any(), "predictions must hold one row per spectrum"
    columns = _candidate_columns(psms, compatible)
    names = list(psms.columns)
    fields = [psms[name].to_numpy() for name in names]
    starts, stops = columns.starts, columns.stops
    return [
        _competition_row(
            {name: field[row] for name, field in zip(names, fields, strict=True)},
            _group_evidence(columns, starts[row], stops[row]),
        )
        for row in range(len(psms))
    ]


def build_competition_table(
    psms: pd.DataFrame,
    realizations: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build one target/decoy competition row per spectrum.

    Target and decoy membership is evaluated across every compatible realization
    in the unresolved candidate set. A set containing both labels is an explicit
    no-call; target membership never silently wins.

    Candidate evidence is flattened into plain column sequences once and consumed
    through integer group bounds, because one pandas object per spectrum is what
    made this stage single-core bound at production scale.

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
    rows = _competition_rows(psms, compatible)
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
    """Build the spectrum-level statistical control contract.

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
        "airr_calibration": (
            "empirical expected FDR against independent AIRR null repertoires that keep each "
            "source sequence's residue composition, length and count, and shuffle only the "
            "residue order. The null is random residue order, not absence from the repertoire"
        ),
        "airr_null_policy": {
            "seed": AIRR_NULL_SEED,
            "replicates": AIRR_NULL_REPLICATES,
            "minimum_targets_per_length": 1,
            "minimum_null_matches_per_length": 0,
        },
        "genomic_minimum_targets": CALIBRATION_TARGETS_MIN,
        "genomic_minimum_decoys": CALIBRATION_DECOYS_MIN,
        "genomic_minimum_target_decoy_auc_exclusive": 0.5,
        "genomic_target_decoy_alpha": CALIBRATION_ALPHA,
        "genomic_anchor_reference": "requires at least one CDS decoy and positive target-minus-decoy count",
        "genomic_uncertainty_method": (
            "family-wise Bonferroni-DKW bands evaluated at every observed score. The family is "
            "one calibration group, so the budget covers the bands inside a single peptide "
            "length and groups are not corrected against each other. A run holds G of them and "
            "its coverage is 1 - G * the alpha above; G is 0 to 2 across the 26 published "
            "samples, because only that many lengths clear the minimum target and decoy counts"
        ),
        "genomic_mixture_target_fraction": "lower confidence bound",
        "airr_expected_false_discoveries": (
            f"upper bound on null matches per replicate search, at alpha {NULL_TAIL_ALPHA}"
        ),
        "airr_q_value": "cumulative minimum of expected false discoveries / target discoveries",
        "airr_q_granularity": (
            "per length group, not per peptide. A candidate matches a spectrum by equalling its "
            "de novo call and takes that spectrum's score, so the score cannot tell a real match "
            "from a lucky one. Measured on 18 plasma samples, 222 of 259 groups give every "
            "peptide in them the same Q. Use it for the accepted set and its count, not to rank "
            "peptides, take a top N, or compare groups, since Q falls as 1 / group size on the "
            "same evidence"
        ),
        "airr_target_null_diagnostics": "descriptive only; not acceptance gates",
        "airr_acceptance_meaning": (
            "an accepted AIRR target means the de novo call appears verbatim in this donor's own "
            "sequenced repertoire and is not a residue-order collision. It is not evidence that "
            "the peptide is specific to that donor. Measured on the 18 plasma donors and "
            "published in ig_peptide_prevalence.csv: an accepted peptide is present in 9 of 18 "
            "repertoires at the median, only 480 of 4,544 occur in a single donor, 734 occur in "
            "all 18, and 86% never overlap the junction. Use the prevalence table for donor "
            "specificity, not Q"
        ),
        "calibration_count_semantics": (
            "calibration_n_targets and calibration_n_decoys mean different things per pool. "
            "genomic: anchor-annotation target rows, and the whole decoy pool of the group, each "
            "searched once. airr: every target row of the length group, and null matches added up "
            "over all replicate searches, which is a rate numerator over airr_null_policy."
            "replicates and not a pool size. Do not compare them across pools"
        ),
        "airr_uncertainty_method": (
            "bound on the null rate; a length group whose null never matched is bounded at "
            "ln(1/alpha) per replicate and reports calibration_reason ok_null_unobserved"
        ),
        "invalid_calibration": "Q=NA and rejected",
        "incomplete_score_population": "Q=NA and rejected",
        "q_population": "target rows only; a decoy row is null evidence, never a discovery, and receives Q=NA",
        "reported_count_units": (
            "error control is per spectrum; published peptide, mapping and physical-locus counts are "
            "distinct values among accepted spectra, not counts controlled at their own unit"
        ),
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
