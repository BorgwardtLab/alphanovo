"""Spectrum-level target/decoy competition and calibration.

A **spectrum** is one mass-spectrometry measurement of one peptide: the intact
peptide's mass (its **precursor** mass) plus the masses of the pieces it broke
into (its **fragment** ions). ``spec_idx`` identifies one spectrum. A **PSM**
(peptide-spectrum match) is one spectrum paired with one proposed peptide
sequence; this pipeline keeps exactly one PSM per spectrum, the de novo model's
top-ranked call. A **target** sequence comes from the real reference; a **decoy**
sequence is the same reference read backwards, so a match to it is a match that
cannot be biologically real and is counted as a false-positive draw.

"Competition" here is **not** the classical target/decoy competition of database
search, in which one search scores every candidate from the combined target and
decoy databases and keeps the winner. Nothing is scored against anything: the de
novo model produced its peptide without seeing either database, so the
exchangeability argument that classical competition rests on does not apply.
What this module computes is set membership. Each spectrum's one predicted
peptide is looked up in the target sequences and in the reversed decoy
sequences, and the spectrum is labelled by which lookups hit -- target, decoy,
both, or neither. "Both" (``target_decoy_collision``) is refused rather than
resolved in the target's favour, so a sequence that reads the same forwards and
backwards costs one target observation and one decoy observation instead of
silently becoming a target. Read "competition" as "database membership"
throughout; the word survives only because ``competition_state`` and its five
values are a published column.
"""

import hashlib
import json
from collections.abc import Collection, Mapping
from functools import lru_cache
from itertools import compress
from typing import Literal, NamedTuple, cast, get_args

import numpy as np
import pandas as pd
from pandas.api.types import infer_dtype

from kaleidoscope.annotate import collapse_priority, ordered_origins_json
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

# One row of ``airr_null_scores.parquet`` records that one shuffled AIRR repertoire matched one
# spectrum: the pair ``(null_replicate, spec_idx)`` is the whole observation. ``Sequence`` and
# ``Score`` are copied from that spectrum's own de novo prediction, because a candidate matches a
# spectrum by equalling its de novo call and inherits its score, so nothing in this table describes
# the shuffled sequence that hit it. Trap: ``Score`` here is drawn from the target score
# distribution, not from a null one. Plotting it as "the null scores" plots the targets.
AIRR_NULL_SCORE_DTYPES = {
    "sample": "string",
    "null_replicate": "int64",
    "spec_idx": "int64",
    "Sequence": "string",
    "Score": "float64",
}


def airr_null_summary_metrics(summary: Mapping[str, object]) -> dict[str, int]:
    """Turn an AIRR null summary into mapping-summary metrics.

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


# The five published values of ``competition_state``, and the only source of that vocabulary:
# ``build_competition_table`` refuses any other state, ``experiments/kaleidoscope`` validates
# ``has_decoy`` against this set, and ``statistical_control_contract`` writes ``cross_pool_decoy``
# into the contract embedded in every ``psm_results.parquet``.
#
# ``cross_pool_decoy`` -- one spectrum's decoy evidence realized in both the genomic and the AIRR
# pool -- counts zero in every published slice, because the AIRR track builds no decoy database at
# all: ``ig.map_airr_records`` emits ``is_decoy=False`` for every record. That zero is structural,
# not empirical, and the state stays because it is a fail-closed refusal that goes live the day an
# AIRR decoy database exists.
#
# There is no target twin. A dual-pool *target* is kept and routed by ``_competition_row`` rather
# than refused, so the asymmetry between the two labels is deliberate.
CompetitionState = Literal[
    "unmapped",
    "target",
    "decoy",
    "target_decoy_collision",
    "cross_pool_decoy",
]
COMPETITION_STATES: frozenset[str] = frozenset(get_args(CompetitionState))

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
    "decoy_origins": "string",
    "precursor_origins": "string",
    "fragment_unresolved_origins": "string",
    "primary_origin": "string",
    "decoy_primary_origin": "string",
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
            "decoy_origins",
            "precursor_origins",
            "fragment_unresolved_origins",
            "primary_origin",
            "decoy_primary_origin",
            "calibration_reason",
            "calibration_length_stratum",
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
    "calibration_length_stratum",
    "calibration_n_targets",
    "calibration_n_decoys",
    "calibration_n_anchor_decoys",
    "calibration_target_decoy_auc",
    "calibration_target_decoy_pvalue",
    "calibration_component_separation",
    "calibration_gof_distance",
    "calibration_gof_bound",
)

# What every calibration diagnostic reads before a stratum has been assessed. `calibration_reason`
# is absent because a no-call row publishes its `competition_state` there instead, which is a
# checked contract rather than a default.
_UNCALIBRATED_DEFAULTS: dict[str, object] = {
    "calibration_length_stratum": pd.NA,
    "calibration_n_targets": 0,
    "calibration_n_decoys": 0,
    "calibration_n_anchor_decoys": 0,
    "calibration_target_decoy_auc": np.nan,
    "calibration_target_decoy_pvalue": np.nan,
    "calibration_component_separation": np.nan,
    "calibration_gof_distance": np.nan,
    "calibration_gof_bound": np.nan,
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


# Indexed by a boolean flag, so entry [False] comes first and entry [True] second.
_MEMBER_KINDS = ("target", "decoy")
_MEMBER_POOLS = ("genomic", "airr")


@lru_cache(maxsize=4096)
def _ordered_json(values: frozenset[object]) -> str:
    """Cache ``annotate.ordered_origins_json`` per distinct origin set.

    Origins come from a fixed vocabulary, so caching turns one serialisation per
    spectrum into one per distinct origin set.
    """
    assert isinstance(values, frozenset), "an order-free hashable key keeps the cache sound"
    return ordered_origins_json(values)


def _candidate_set_id(members: Collection[tuple[str, str, str, str]]) -> str:
    """Hash the distinct candidate identities backing one spectrum.

    Spectra with the same candidate set need the same id so audits can group them
    without rebuilding membership from the search output.
    """
    assert not isinstance(members, str), "members must be candidate identity tuples"
    ordered = sorted(set(members))
    assert len(ordered) <= len(members), "deduplication cannot invent candidates"
    payload = json.dumps(ordered, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _as_text(values: np.ndarray, listed: list[object]) -> list[str]:
    """Render a candidate column as text, reusing ``listed`` when it is already all strings.

    ``str`` leaves text alone, so an all-string column skips building a second
    multi-million entry list and still matches the identity the candidate-set hash
    is defined over.
    """
    assert values.ndim == 1, "a candidate column is one-dimensional"
    assert len(values) == len(listed), "the rendered column must match its source"
    if infer_dtype(values, skipna=False) == "string":
        return cast("list[str]", listed)
    return [value if type(value) is str else str(value) for value in listed]


class _CandidateColumns(NamedTuple):
    """Candidate evidence flattened so every spectrum occupies one contiguous range.

    A DataFrame slice costs a few hundred microseconds of block-manager overhead
    whatever its size, which is this stage's whole cost at spectrum scale. Each
    target/decoy split is precomputed as a row selector, so the per-spectrum body
    is only C-level ``compress`` calls.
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

    ``build_competition_table`` publishes ``compatible`` unchanged, so the rows are
    made contiguous by argsorting the extracted columns rather than the frame.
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


def _preserves_protected_residue_counts(
    source: str,
    resolved: str,
    protected_residues: Collection[str],
) -> bool:
    return all(source.count(residue) == resolved.count(residue) for residue in protected_residues)


def compatible_realizations(psms: pd.DataFrame, realizations: pd.DataFrame) -> pd.DataFrame:
    """Return candidate realizations supported by each spectrum's own evidence.

    Parameters
    ----------
    psms : pandas.DataFrame
        One row per spectrum with ``spec_idx``, source sequence, fragment
        realization, anchor-bag pattern, raw score, and optional
        ``ProtectedResidues``.
    realizations : pandas.DataFrame
        Target and decoy realizations emitted by the searched tracks.

    Returns
    -------
    pandas.DataFrame
        Spectrum-realization membership rows. Several unresolved bag realizations
        stay members of one spectrum candidate set; they are not independent FDR
        observations.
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
    bag_supported = expanded["bag_seeded"].to_numpy(dtype=bool, copy=True)
    if "ProtectedResidues" in expanded:
        protected = expanded["ProtectedResidues"]
        constrained = bag_supported & protected.map(bool).to_numpy(dtype=bool)
        constrained_indices = np.flatnonzero(constrained)
        source_sequences = expanded["Sequence"].to_numpy()
        resolved_sequences = expanded["resolved_seq"].to_numpy()
        protected_values = protected.to_numpy()
        bag_supported[constrained_indices] = np.fromiter(
            (
                _preserves_protected_residue_counts(
                    source_sequences[index],
                    resolved_sequences[index],
                    protected_values[index],
                )
                for index in constrained_indices
            ),
            dtype=bool,
            count=len(constrained_indices),
        )
    expanded["bag_seeded"] = bag_supported
    supported = expanded["source_supported"] | bag_supported | fragment_supported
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

    A frame per spectrum, plus three more per target/decoy split, is what pinned
    this stage to one core. Selecting through precomputed row masks keeps every
    aggregate inside a C loop over one contiguous range.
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


def _competition_state(evidence: _GroupEvidence) -> CompetitionState:
    """Resolve the five-way competition state in strict precedence order.

    Target membership never silently wins: a candidate set with both labels is an
    explicit no-call, so collisions are decided before any single-label state.
    """
    assert evidence.has_decoy or not evidence.decoy_airr, "a decoy pool requires a decoy"
    assert evidence.has_target or not evidence.target_airr, "a target pool requires a target"
    if not evidence.has_target and not evidence.has_decoy:
        return "unmapped"
    if evidence.has_target and evidence.has_decoy:
        return "target_decoy_collision"
    if evidence.decoy_airr and evidence.decoy_genomic:
        # Unreachable while no AIRR decoy database exists; see the note on ``CompetitionState``.
        return "cross_pool_decoy"
    if evidence.has_target:
        return "target"
    return "decoy"


def _competition_row(psm_fields: dict[str, object], evidence: _GroupEvidence) -> dict[str, object]:
    """Publish one spectrum's competition record.

    Prediction fields come first so the competition columns extend the prediction
    schema in a stable order instead of displacing part of it.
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
        # The decoy side is published for every state that has decoy evidence, collisions
        # included, while ``Annotation`` stays a no-call for them. A collision's decoy
        # category is what makes the per-category FDR numerator identifiable: without it a
        # spectrum with decoy evidence contributes to no stratum's decoy count at all.
        "decoy_origins": _ordered_json(evidence.decoy_categories),
        "precursor_origins": _ordered_json(evidence.precursor_categories),
        "fragment_unresolved_origins": _ordered_json(evidence.fragment_categories),
        "primary_origin": collapse_priority(evidence.target_categories) if evidence.has_target else pd.NA,
        "decoy_primary_origin": collapse_priority(evidence.decoy_categories) if evidence.has_decoy else pd.NA,
    }


def _competition_rows(psms: pd.DataFrame, compatible: pd.DataFrame) -> list[dict[str, object]]:
    """Build every competition record from flat columns and integer group bounds.

    Extracting prediction columns once keeps the per-spectrum body free of the
    ``iterrows`` Series building that dominated this stage.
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

    Membership is judged across every compatible realization in the candidate set.
    A set with both labels is an explicit no-call; target membership never
    silently wins.

    Candidate evidence is flattened into plain lists once and read through integer
    group bounds, because one pandas object per spectrum is what made this stage
    single-core bound at production scale.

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
    published_psms = psms.drop(columns="ProtectedResidues") if "ProtectedResidues" in psms else psms
    rows = _competition_rows(published_psms, compatible)
    competitions = pd.DataFrame(rows) if rows else _empty_competition_table(published_psms)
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
        Whether the input is certified to hold the full eligible score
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
        # The unit names two of the three screens that decide which predictions are searched:
        # residue alphabet and length bounds. ``_screen_sequences`` (cli.py) also drops
        # low-complexity sequences, and it is that third survivor count which ``deliverables.py``
        # publishes as ``length_valid_psms``. The string is compared for equality against the
        # contract stored in every published run manifest, so correcting it in place would
        # invalidate those runs; the fix belongs in the metric's name.
        "unit": "one rank-zero, supported-residue, length-valid AlphaNovo prediction per spec_idx",
        "candidate": "one composite unresolved realization set",
        "reported_score": "raw AlphaNovo score",
        "calibration_score": "raw AlphaNovo score",
        "target_decoy_collision": "no-call",
        "mixed_target_pool_routing": "CDS target to genomic; otherwise AIRR target to airr; retain every origin",
        # No spectrum can trigger this rule while no AIRR decoy database exists; see the note on
        # ``CompetitionState``. It is published as a rule the pipeline would apply, not as a
        # description of observed rows.
        "cross_pool_decoy": "no-call",
        "calibration_pools": ["genomic", "airr"],
        "pooling": "separate",
        "calibration_grouping": (
            "pool-specific: genomic adjacent peptide lengths merge when their decoy score "
            "distributions are unresolved; AIRR remains exact peptide length"
        ),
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
        "genomic_anchor_reference": (
            "requires positive target-minus-decoy count; zero CDS decoys is the clean "
            "limiting case and pooled genomic decoy gates still apply"
        ),
        "genomic_uncertainty_method": (
            "family-wise Bonferroni-DKW bands evaluated at every observed score within one "
            "calibration group. Groups are not corrected against each other, so the pipeline "
            "does not claim simultaneous coverage across every group in a run"
        ),
        "genomic_mixture_target_fraction": "lower confidence bound",
        "airr_expected_false_discoveries": (
            f"upper bound on null matches per replicate search, at alpha {NULL_TAIL_ALPHA}"
        ),
        "airr_q_value": "cumulative minimum of expected false discoveries / target discoveries",
        "airr_q_granularity": (
            "per length group, not per peptide. Use it for the accepted set and its count, not "
            "to rank peptides, take a top N, or compare groups: its evidence and denominator "
            "belong to the whole length group"
        ),
        "airr_target_null_diagnostics": "descriptive only; not acceptance gates",
        "airr_acceptance_meaning": (
            "an accepted AIRR target means at least one compatible realization of the rank-zero "
            "de novo call matches this donor's retained I/L-normalized repertoire, survives "
            "target/decoy competition, and passes the per-donor AIRR Q threshold. It is not proof "
            "of antibody origin or donor specificity; those are separate attribution questions"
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
        Whether the input holds the complete eligible score population. An
        incomplete population is returned fail-closed, without Q-values.
    airr_null_scores : pandas.DataFrame or None, optional
        Spectrum matches from repeated equal-size shuffled AIRR repertoires.
    airr_null_replicates : int, optional
        Total AIRR null repertoires searched, including zero-match replicates.

    Returns
    -------
    pandas.DataFrame
        Competition rows with the raw ``Score``/``fdr_score`` unchanged, plus FDR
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
    # ``fdr_score`` is the score column the FDR stage ranks on. It is ``Score`` -- the raw de novo
    # score -- copied verbatim, in every row of every published run; there is no transform and never
    # has been. Two names for one number survive because ``ecdf_fdr`` and ``empirical_replicate_fdr``
    # read a column named ``Score``, so the branches below hand them ``Score=fdr_score`` while this
    # frame's published ``Score`` stays untouched, and because the column is consumed:
    # ``kaleidoscope.cohort_validation`` recomputes AIRR calibration and requires the
    # published ``fdr_score`` to equal its own, so deleting it is a schema change to
    # ``psm_results.parquet``. Trap: this is not a calibrated score. Targets and decoys draw their
    # scores from the same distribution here, so no per-row calibrated score exists; ``PEP`` and
    # ``Q`` are the calibrated outputs.
    result["fdr_score"] = result["Score"].astype(float)
    result["pi"] = np.nan
    result["pi_lower"] = np.nan
    result["PEP"] = np.nan
    result["Q"] = np.nan
    result["calibration_valid"] = False
    # ``calibration_reason`` says why a row has no Q-value, or ``ok`` when it has one. Its initial
    # value is the row's ``competition_state``, so a no-call publishes ``unmapped``,
    # ``target_decoy_collision`` or ``cross_pool_decoy`` in a field whose other values are all
    # statistical refusals. That is the intended answer for those rows: only ``target`` and ``decoy``
    # rows are calibration-eligible, so calibration was never attempted, and the state names the
    # membership fact that stopped it. The equality is a checked contract rather than an accident --
    # ``kaleidoscope.cohort_validation`` rejects any published sample whose no-call
    # ``calibration_reason`` differs from its ``competition_state`` -- which is also why the wording
    # cannot be changed here alone. ``fdr.py`` seeds the same column with ``not_evaluated`` for rows
    # it has not reached yet. Trap: the column carries two vocabularies. Tabulate it over eligible
    # rows only, or every unmapped spectrum lands in a bucket that reads like a failed gate.
    result["calibration_reason"] = result["competition_state"]
    # A no-call row was never stratified, so it has no length stratum to name. pd.NA rather than
    # the row's own length: the column records which lengths were merged to calibrate the row, and
    # for a row that was never calibrated that set is empty, not a singleton.
    result = result.assign(**_UNCALIBRATED_DEFAULTS)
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
