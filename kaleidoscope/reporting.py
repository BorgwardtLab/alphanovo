"""Descriptive summaries published beside the spectrum-level statistical results.

Every table here counts or unions rows another module already decided. Nothing in this module
accepts, rejects, calibrates or annotates a spectrum: error control lives in ``competition`` and
``fdr``, mapping identity and PSM location annotation live in ``deliverables``. Cost scales with
published rows, not with search hits.

Two published shapes do not mean what their names suggest. Read these before using them.

``origin_ambiguous`` (one per peptide, set in :func:`peptide_candidates`) is the disjunction of two
unrelated conditions: more than one compatible origin, or a disagreement between the
precursor-supported and fragment-supported category sets. A peptide with exactly one compatible
origin is still flagged when the two evidence routes disagree, including when one route contributes
nothing.

The peptide, mapping and locus counts in :func:`mapping_summary` and
:func:`mapping_location_summary` are collapsed over spectra accepted at the PSM-level cutoff. They
are "distinct X among accepted PSMs", not quantities controlled at their own unit, so their
realized error rate is the PSM rate multiplied by the collapse factor.
"""

import json
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import pandas as pd

from kaleidoscope.annotate import collapse_priority, ordered_origins_json

# Categories that name an annotated feature of the reference. A peptide whose accepted evidence
# avoids all of them is dark: nothing in the annotation predicted it.
_ANNOTATED_ORIGINS = frozenset({"CDS", "IG"})

PEPTIDE_CANDIDATE_COLUMNS = [
    "peptide",
    "n_spectra",
    "max_score",
    "mapped",
    "accepted",
    "origin",
    "compatible_origins",
    "precursor_origins",
    "fragment_unresolved_origins",
    "dark_precursor_exclusive",
    "dark_fragment_exclusive",
    "origin_ambiguous",
]


def _decoded_origins(value: object) -> list[str]:
    """Decode one published origin column into its categories; a missing value decodes to none."""
    return json.loads(value) if isinstance(value, str) and value else []


class _PeptideColumns(NamedTuple):
    """The PSM columns peptide aggregation reads, extracted once as flat arrays.

    ``scored`` is the vectorized "this score is a real measurement" test, so the per-row loop never
    compares a score with itself to detect a NaN. Only NaN is unscored: an infinite score is a real
    measurement and still wins the maximum.
    """

    sequence: np.ndarray
    score: np.ndarray
    scored: np.ndarray
    accepted: np.ndarray
    mapped: np.ndarray
    origin: np.ndarray
    compatible: np.ndarray
    precursor: np.ndarray
    fragment: np.ndarray


def _peptide_columns(psm_results: pd.DataFrame) -> _PeptideColumns:
    """Extract the aggregation columns once, so no pandas object is built per peptide."""
    scores = psm_results["Score"].to_numpy(dtype=float)
    columns = _PeptideColumns(
        sequence=psm_results["Sequence"].to_numpy(dtype=object),
        score=scores,
        scored=~np.isnan(scores),
        accepted=psm_results["accepted"].to_numpy(dtype=bool),
        mapped=psm_results["has_target"].to_numpy(dtype=bool),
        origin=psm_results["primary_origin"].to_numpy(dtype=object),
        compatible=psm_results["compatible_origins"].to_numpy(dtype=object),
        precursor=psm_results["precursor_origins"].to_numpy(dtype=object),
        fragment=psm_results["fragment_unresolved_origins"].to_numpy(dtype=object),
    )
    assert all(len(column) == len(psm_results) for column in columns), "every column covers every spectrum"
    return columns


@dataclass(slots=True)
class _PeptideEvidence:
    """One peptide's aggregates, advanced once per spectrum row.

    Sets rather than JSON text: the published columns are encoded once per peptide at the end, and
    ``origin_ambiguous`` compares the two evidence routes as sets. ``ordered_origins_json`` orders
    a set deterministically, so set equality and encoded-text equality decide the same way.
    """

    n_spectra: int = 0
    max_score: float = float("nan")
    has_score: bool = False
    mapped: bool = False
    accepted: bool = False
    accepted_origins: set[str] = field(default_factory=set)
    target_origins: set[str] = field(default_factory=set)
    compatible: set[str] = field(default_factory=set)
    precursor: set[str] = field(default_factory=set)
    fragment: set[str] = field(default_factory=set)
    accepted_precursor: set[str] = field(default_factory=set)
    accepted_fragment: set[str] = field(default_factory=set)

    def observe(self, columns: _PeptideColumns, index: int) -> None:
        """Fold one spectrum into this peptide, decoding each of its origin columns exactly once.

        An unscored spectrum must neither win the maximum nor erase one. ``origin`` comes from a
        nullable string column, so any non-string value is the missing value. An accepted spectrum
        feeds both the whole-peptide route sets and the accepted-only sets that decide dark
        exclusivity.
        """
        accepted = bool(columns.accepted[index])
        mapped = bool(columns.mapped[index])
        self.n_spectra += 1
        self.accepted |= accepted
        self.mapped |= mapped
        score = columns.score[index]
        if columns.scored[index] and (not self.has_score or score > self.max_score):
            self.max_score = score
            self.has_score = True
        origin = columns.origin[index]
        if isinstance(origin, str):
            if accepted:
                self.accepted_origins.add(origin)
            if mapped:
                self.target_origins.add(origin)
        precursor = _decoded_origins(columns.precursor[index])
        fragment = _decoded_origins(columns.fragment[index])
        self.compatible.update(_decoded_origins(columns.compatible[index]))
        self.precursor.update(precursor)
        self.fragment.update(fragment)
        if accepted:
            self.accepted_precursor.update(precursor)
            self.accepted_fragment.update(fragment)


def _candidate_row(peptide: object, evidence: _PeptideEvidence) -> dict[str, object]:
    """Publish one peptide row, encoding each finished origin set exactly once."""
    assert evidence.n_spectra > 0, "a peptide group holds at least the row that created it"
    # The reported origin comes from accepted spectra; unaccepted mapped spectra are the fallback,
    # so a peptide nothing accepted still names where it could come from.
    origins = evidence.accepted_origins or evidence.target_origins
    return {
        "peptide": peptide,
        "n_spectra": evidence.n_spectra,
        "max_score": evidence.max_score,
        "mapped": evidence.mapped,
        "accepted": evidence.accepted,
        "origin": collapse_priority(origins) if origins else pd.NA,
        "compatible_origins": ordered_origins_json(evidence.compatible),
        "precursor_origins": ordered_origins_json(evidence.precursor),
        "fragment_unresolved_origins": ordered_origins_json(evidence.fragment),
        "dark_precursor_exclusive": bool(evidence.accepted_precursor)
        and evidence.accepted_precursor.isdisjoint(_ANNOTATED_ORIGINS),
        "dark_fragment_exclusive": bool(evidence.accepted_fragment)
        and evidence.accepted_fragment.isdisjoint(_ANNOTATED_ORIGINS),
        # Two conditions in one flag: multi-origin, or evidence-route disagreement. An empty route
        # set differs from a populated one, so a peptide with a single compatible origin is
        # flagged when only one route contributed.
        "origin_ambiguous": len(evidence.compatible) > 1 or evidence.precursor != evidence.fragment,
    }


def peptide_candidates(psm_results: pd.DataFrame) -> pd.DataFrame:
    """Build a peptide-level descriptive handoff from calibrated PSM results.

    One row per distinct ``Sequence``, unioning every spectrum that reported that peptide.
    Statistical confidence stays exclusively in the spectrum-level results.

    Three origin columns describe where the peptide could come from, each a JSON array of
    categories unioned over the peptide's spectra. ``compatible_origins`` lists every category the
    peptide can be read from. ``precursor_origins`` lists the categories reached by candidates the
    predictor's own resolved sequence supports. ``fragment_unresolved_origins`` lists the
    categories reached through fragment-level routes, where residue order is not fully pinned down.
    A category can appear in one route and not the other.

    ``origin_ambiguous`` is the disjunction of two unrelated conditions, so it does not mean "more
    than one origin". It is true when ``compatible_origins`` holds more than one category, and also
    when ``precursor_origins`` and ``fragment_unresolved_origins`` differ. A peptide with exactly
    one compatible origin is therefore flagged whenever the two evidence routes disagree, including
    when only one route contributed anything and the other set is empty. Nothing in the repository
    reads the column, so the two conditions stay fused rather than split into two published columns
    nobody consumes.

    Parameters
    ----------
    psm_results : pandas.DataFrame
        One-row-per-spectrum competition, calibration and FDR results.

    Returns
    -------
    pandas.DataFrame
        One row per distinct peptide, in first-appearance order, with
        :data:`PEPTIDE_CANDIDATE_COLUMNS`.
    """
    # One pass over the rows, one accumulator per peptide. Pandas grouping cost 50 s on 47k rows
    # because every peptide built a group frame, an `accepted` slice and six Series operations, and
    # a pandas slice costs ~100-300 us of block-manager overhead whatever its length.
    columns = _peptide_columns(psm_results)

    # A dict preserves first-appearance order, matching `groupby(..., sort=False)`.
    grouped: dict[object, _PeptideEvidence] = {}
    for index in range(len(psm_results)):
        peptide = columns.sequence[index]
        evidence = grouped.get(peptide)
        if evidence is None:
            evidence = _PeptideEvidence()
            grouped[peptide] = evidence
        evidence.observe(columns, index)

    rows = [_candidate_row(peptide, evidence) for peptide, evidence in grouped.items()]
    assert len(rows) == len(grouped)
    return pd.DataFrame(rows, columns=PEPTIDE_CANDIDATE_COLUMNS)


MAPPING_SUMMARY_COLUMNS = ["metric", "count", "q_cutoff"]


def mapping_summary(
    psm_results: pd.DataFrame,
    *,
    raw_n: int,
    rank0_n: int,
    q_cutoff: float,
) -> pd.DataFrame:
    """Report spectrum-level mapping, competition, and FDR counts.

    Error control is per spectrum. `accepted_peptides_after_fdr` and the other collapsed counts
    are "distinct X among PSMs accepted at the PSM-level q_cutoff", not counts controlled at their
    own unit. Collapsing inflates the realized rate by the spectra-per-peptide multiplicity,
    published implicitly as `accepted_psms_after_fdr / accepted_peptides_after_fdr`; it measured
    1.083 on the eight MPNST samples, so the peptide-level rate is 1.08% at a 1% PSM-level cutoff.

    Parameters
    ----------
    psm_results : pandas.DataFrame
        One-row-per-spectrum competition, calibration and FDR results.
    raw_n : int
        Prediction rows read from the input file.
    rank0_n : int
        Rank-zero predictions among them.
    q_cutoff : float
        Applied PSM Q-value threshold, published on every row.

    Returns
    -------
    pandas.DataFrame
        One metric per row, with :data:`MAPPING_SUMMARY_COLUMNS`.
    """
    target = psm_results["has_target"]
    valid_target = psm_results["competition_state"].eq("target") & psm_results["calibration_valid"]
    accepted = psm_results["accepted"]
    collisions = psm_results["competition_state"].eq("target_decoy_collision")
    # `cross_pool_decoy` is the only cross-pool no-call in `CompetitionState`, and
    # `build_competition_table` raises on any state outside that vocabulary.
    cross_pool_decoy = psm_results["competition_state"].eq("cross_pool_decoy")
    counts = {
        "input_prediction_rows": raw_n,
        "rank0_psms": rank0_n,
        # Survivors of three screens, not the one the name gives: alphabet, length bounds, and
        # composition entropy.
        "length_valid_psms": len(psm_results),
        "mapped_psms_before_fdr": int(target.sum()),
        "target_only_psms_before_fdr": int(psm_results["competition_state"].eq("target").sum()),
        "decoy_only_psms_before_fdr": int(psm_results["competition_state"].eq("decoy").sum()),
        "unmapped_psms": int(psm_results["competition_state"].eq("unmapped").sum()),
        "target_decoy_collision_psms": int(collisions.sum()),
        # Zero while the AIRR track builds no decoy database, so no spectrum can hold decoy
        # evidence in both pools. Published anyway: `cross_pool_decoy` is a fail-closed refusal
        # that has to stay countable the moment AIRR decoys exist.
        "cross_pool_no_call_psms": int(cross_pool_decoy.sum()),
        "validly_calibrated_target_psms": int(valid_target.sum()),
        "calibration_failed_psms": int(
            (psm_results["competition_state"].isin(("target", "decoy")) & ~psm_results["calibration_valid"]).sum()
        ),
        "accepted_psms_after_fdr": int(accepted.sum()),
        "length_valid_peptides": psm_results["Sequence"].nunique(),
        "mapped_peptides_before_fdr": psm_results.loc[target, "Sequence"].nunique(),
        "accepted_peptides_after_fdr": psm_results.loc[accepted, "Sequence"].nunique(),
    }
    return pd.DataFrame(
        [(metric, int(count), q_cutoff) for metric, count in counts.items()],
        columns=MAPPING_SUMMARY_COLUMNS,
    )


def mapping_location_summary(
    psm_results: pd.DataFrame,
    psm_mappings: pd.DataFrame,
    provenance: pd.DataFrame,
    q_cutoff: float,
) -> pd.DataFrame:
    """Report mapping, physical-locus, and spectrum-link multiplicities.

    Parameters
    ----------
    psm_results : pandas.DataFrame
        One-row-per-spectrum statistical results.
    psm_mappings : pandas.DataFrame
        Spectrum-to-target mapping links.
    provenance : pandas.DataFrame
        Complete target mapping provenance.
    q_cutoff : float
        Applied PSM Q-value threshold.

    Returns
    -------
    pandas.DataFrame
        Mapping summary rows before and after PSM acceptance. Like `mapping_summary`, these are
        collapsed counts over spectra accepted at the PSM-level cutoff, not counts controlled at
        the mapping or locus unit. They inherit the PSM error rate only while fan-out is
        independent of confidence, which measured true on the MPNST cohort (1.93 physical loci per
        accepted PSM, flat across every confidence decile, Spearman rho 0.02 against Q). Candidate
        generation that made low-confidence spectra fan out more would break that silently, so
        re-measure the ratio whenever the searcher changes.
    """
    accepted_spectra = set(psm_results.loc[psm_results["accepted"], "spec_idx"])
    accepted_links = psm_mappings.loc[psm_mappings["spec_idx"].isin(accepted_spectra)]
    counts = {
        "target_mappings_before_fdr": provenance["mapping_id"].nunique(),
        "physical_loci_before_fdr": provenance["physical_locus_id"].nunique(),
        "psm_mapping_links_before_fdr": len(psm_mappings),
        "target_mappings_after_fdr": accepted_links["mapping_id"].nunique(),
        "physical_loci_after_fdr": accepted_links["physical_locus_id"].nunique(),
        "psm_mapping_links_after_fdr": len(accepted_links),
    }
    return pd.DataFrame(
        [(metric, int(count), q_cutoff) for metric, count in counts.items()],
        columns=MAPPING_SUMMARY_COLUMNS,
    )


CATEGORY_SPLIT_COLUMNS = [
    "category",
    "evidence",
    "n_spectra",
    "n_peptides",
    "variant_dependent_spectra",
    "variant_dependent_peptides",
    "variant_compatible_spectra",
    "variant_compatible_peptides",
]


def _category_evidence_rows(accepted: pd.DataFrame) -> pd.DataFrame:
    """Expand accepted PSMs into one row per category they count under.

    ``preferred`` keeps the single collapsed origin. ``compatible`` repeats the PSM under every
    origin it has target evidence for, which is what ``compatible_origins`` already records.
    """
    preferred = accepted.assign(category=accepted["primary_origin"], evidence="preferred")
    origins = accepted["compatible_origins"].map(_decoded_origins)
    widths = origins.map(len).to_numpy()
    compatible = accepted.loc[accepted.index.repeat(widths)].assign(
        category=[category for row in origins for category in row],
        evidence="compatible",
    )
    return pd.concat([preferred, compatible], ignore_index=True)


def category_public_personal(psm_results: pd.DataFrame) -> pd.DataFrame:
    """Count accepted spectrum-level calls by origin and variant status, under two rules.

    ``evidence == "preferred"`` is the collapsed origin the rest of the pipeline reports:
    ``CATEGORY_PRIORITY`` is CDS-first, so a peptide with evidence at both a coding and a
    non-coding locus is published as coding and its non-canonical locus never appears. That is the
    right anchor for stratifying the FDR and the wrong one for discovery, because a peptide can be
    genuinely translated from a uORF and also occur inside an unrelated protein.

    ``evidence == "compatible"`` counts the same spectrum under every origin it has evidence for.
    Those rows deliberately do not sum to the accepted total: one spectrum can contribute to
    several categories, which is the fact the collapsed view hides. On the published MPNST cohort
    the two views differ by 127 accepted peptides, 299 versus 426 with a non-coding locus.

    Parameters
    ----------
    psm_results : pandas.DataFrame
        One-row-per-spectrum results carrying ``accepted``, ``primary_origin`` and
        ``compatible_origins``.

    Returns
    -------
    pandas.DataFrame
        One row per (category, evidence rule), with :data:`CATEGORY_SPLIT_COLUMNS`.
    """
    accepted = psm_results.loc[psm_results["accepted"]].copy()
    if accepted.empty:
        return pd.DataFrame(columns=CATEGORY_SPLIT_COLUMNS)
    expanded = _category_evidence_rows(accepted)
    keys = ["category", "evidence"]
    peptide_status = expanded.groupby([*keys, "Sequence"], sort=False).agg(
        variant_dependent=("variant_dependent", "all"),
        variant_compatible=("variant_compatible", "any"),
    )
    spectra = expanded.groupby(keys, sort=False).agg(
        n_spectra=("spec_idx", "size"),
        variant_dependent_spectra=("variant_dependent", "sum"),
        variant_compatible_spectra=("variant_compatible", "sum"),
    )
    peptides = peptide_status.groupby(keys, sort=False).agg(
        n_peptides=("variant_dependent", "size"),
        variant_dependent_peptides=("variant_dependent", "sum"),
        variant_compatible_peptides=("variant_compatible", "sum"),
    )
    result = spectra.join(peptides).reset_index()
    return result[CATEGORY_SPLIT_COLUMNS].astype(
        {column: int for column in CATEGORY_SPLIT_COLUMNS if column not in {"category", "evidence"}}
    )


def category_summary(
    psm_results: pd.DataFrame,
    psm_mappings: pd.DataFrame,
    provenance: pd.DataFrame,
) -> pd.DataFrame:
    """Count accepted spectrum-to-mapping links by category and variant support.

    Parameters
    ----------
    psm_results : pandas.DataFrame
        One-row-per-spectrum statistical results.
    psm_mappings : pandas.DataFrame
        Spectrum-to-target mapping links.
    provenance : pandas.DataFrame
        Target mapping provenance carrying ``category`` and ``variant_supported``.

    Returns
    -------
    pandas.DataFrame
        Columns ``category``, ``variant_supported`` and ``count``.
    """
    accepted_ids = set(psm_results.loc[psm_results["accepted"], "spec_idx"])
    accepted_links = psm_mappings.loc[psm_mappings["spec_idx"].isin(accepted_ids)]
    if accepted_links.empty:
        return pd.DataFrame(columns=["category", "variant_supported", "count"])
    # No `validate="many_to_one"`: it rescans all three million provenance mapping_ids for
    # uniqueness on every call (12.9 s of this stage's 14.5 s) to join a few thousand accepted
    # links. `add_mapping_ids` already raises on a duplicate mapping_id where the column is built,
    # the one place the invariant can actually be violated.
    rows = accepted_links.merge(
        provenance[["mapping_id", "category", "variant_supported"]],
        on="mapping_id",
        how="left",
    )
    return rows.groupby(["category", "variant_supported"]).size().reset_index(name="count")
