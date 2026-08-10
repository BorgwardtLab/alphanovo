import json

import pandas as pd

from kaleidoscope.reporting import (
    category_public_personal,
    category_summary,
    mapping_location_summary,
    mapping_summary,
    peptide_candidates,
)

_PSM_DEFAULTS: dict[str, object] = {
    "spec_idx": 0,
    "Sequence": "A",
    "Score": 0.5,
    "has_target": True,
    "competition_state": "target",
    "calibration_valid": True,
    "accepted": True,
    "Q": 0.01,
    "primary_origin": "CDS",
    "compatible_origins": '["CDS"]',
    "precursor_origins": '["CDS"]',
    "fragment_unresolved_origins": '["CDS"]',
    "variant_dependent": False,
    "variant_compatible": False,
}


def _psm_results(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Build a spectrum-level result frame, one dict per spectrum over the shipped column set."""
    return pd.DataFrame([{**_PSM_DEFAULTS, "spec_idx": index, **row} for index, row in enumerate(rows)])


def _base_psm_results() -> pd.DataFrame:
    """Four spectra over three peptides: one accepted, one collision, one uncalibrated, one unmapped."""
    unaccepted: dict[str, object] = {"calibration_valid": False, "accepted": False, "Q": float("nan")}
    return _psm_results(
        [
            {"Sequence": "A", "Score": 0.9},
            {
                "Sequence": "A",
                "Score": -0.8,
                "competition_state": "target_decoy_collision",
                "fragment_unresolved_origins": "[]",
                **unaccepted,
            },
            {
                "Sequence": "B",
                "Score": 0.5,
                "primary_origin": "IG",
                "compatible_origins": '["IG"]',
                "precursor_origins": '["IG"]',
                "fragment_unresolved_origins": '["IG"]',
                **unaccepted,
            },
            {
                "Sequence": "C",
                "Score": 0.2,
                "has_target": False,
                "competition_state": "unmapped",
                "primary_origin": pd.NA,
                "compatible_origins": "[]",
                "precursor_origins": "[]",
                "fragment_unresolved_origins": "[]",
                **unaccepted,
            },
        ]
    )


def test_mapping_summary_counts_spectrum_states_without_score_gate():
    summary = mapping_summary(_base_psm_results(), raw_n=6, rank0_n=5, q_cutoff=0.01)
    counts = dict(zip(summary["metric"], summary["count"], strict=True))

    assert counts["input_prediction_rows"] == 6
    assert counts["rank0_psms"] == 5
    assert counts["length_valid_psms"] == 4
    assert counts["mapped_psms_before_fdr"] == 3
    assert counts["target_decoy_collision_psms"] == 1
    assert counts["calibration_failed_psms"] == 1
    assert counts["accepted_psms_after_fdr"] == 1
    assert counts["accepted_peptides_after_fdr"] == 1


def test_cross_pool_no_call_counts_only_the_published_cross_pool_state():
    """The metric is structurally zero, so it has to count the one state that can ever fill it.

    ``cross_pool_decoy`` is the only cross-pool member of ``CompetitionState`` and no run can emit
    it while the AIRR track builds no decoy database. A count keyed on any other spelling would
    read zero for the wrong reason and stay zero the day AIRR decoys exist.
    """
    psm_results = _base_psm_results()
    psm_results.loc[1, "competition_state"] = "cross_pool_decoy"

    summary = mapping_summary(psm_results, raw_n=6, rank0_n=5, q_cutoff=0.01)
    counts = dict(zip(summary["metric"], summary["count"], strict=True))

    assert counts["cross_pool_no_call_psms"] == 1
    assert counts["target_decoy_collision_psms"] == 0


def test_mapping_location_summary_separates_mappings_loci_and_spectrum_links():
    psm_results = _base_psm_results()
    links = pd.DataFrame(
        {
            "spec_idx": [0, 0, 1],
            "mapping_id": ["m1", "m2", "m1"],
            "physical_locus_id": ["l1", "l1", "l1"],
        }
    )
    provenance = pd.DataFrame(
        {
            "mapping_id": ["m1", "m2", "m3"],
            "physical_locus_id": ["l1", "l1", "l2"],
        }
    )

    summary = mapping_location_summary(psm_results, links, provenance, q_cutoff=0.01)
    counts = dict(zip(summary["metric"], summary["count"], strict=True))

    assert counts == {
        "target_mappings_before_fdr": 3,
        "physical_loci_before_fdr": 2,
        "psm_mapping_links_before_fdr": 3,
        "target_mappings_after_fdr": 2,
        "physical_loci_after_fdr": 1,
        "psm_mapping_links_after_fdr": 2,
    }


def test_location_counts_come_only_from_accepted_spectra():
    """Published locus and mapping counts must not inherit anything from rejected spectra.

    Error control is per spectrum, so these collapsed counts inherit the PSM error rate only if
    every link they count belongs to an accepted spectrum. A rejected spectrum's mappings leaking
    in would break that inheritance silently: no exception, just a larger number.
    """
    psm_results = _base_psm_results()
    psm_mappings = pd.DataFrame(
        {
            "spec_idx": [0, 0, 1, 2, 3],
            "mapping_id": ["m0", "m1", "m2", "m3", "m4"],
            "physical_locus_id": ["l0", "l1", "l2", "l3", "l4"],
        }
    )
    provenance = pd.DataFrame(
        {
            "mapping_id": ["m0", "m1", "m2", "m3", "m4"],
            "physical_locus_id": ["l0", "l1", "l2", "l3", "l4"],
        }
    )

    summary = mapping_location_summary(psm_results, psm_mappings, provenance, q_cutoff=0.01).set_index("metric")[
        "count"
    ]

    # Only spec_idx 0 is accepted, and it carries exactly two mappings at two distinct loci.
    assert summary["target_mappings_after_fdr"] == 2
    assert summary["physical_loci_after_fdr"] == 2
    assert summary["psm_mapping_links_after_fdr"] == 2
    # The before-FDR counts see everything, so the pair together proves the filter is doing work.
    assert summary["target_mappings_before_fdr"] == 5
    assert summary["physical_loci_before_fdr"] == 5


def test_category_tables_use_accepted_psm_state():
    psm_results = _base_psm_results()
    psm_results.loc[0, ["variant_dependent", "variant_compatible"]] = True
    links = pd.DataFrame({"spec_idx": [0], "mapping_id": ["m1"], "physical_locus_id": ["l1"]})
    provenance = pd.DataFrame({"mapping_id": ["m1"], "category": ["CDS"], "variant_supported": [True]})

    split = category_public_personal(psm_results).set_index(["category", "evidence"])
    summary = category_summary(psm_results, links, provenance)

    assert split.loc[("CDS", "preferred"), "n_spectra"] == 1
    assert split.loc[("CDS", "preferred"), "variant_dependent_spectra"] == 1
    assert summary.to_dict("records") == [{"category": "CDS", "variant_supported": True, "count": 1}]


def test_accepted_psm_is_counted_under_every_compatible_origin():
    """A dark locus on a peptide the priority calls coding still reaches the published table.

    ``primary_origin`` is CDS-first, so a peptide with evidence at both a coding and a non-coding
    locus published as coding only, and its non-canonical locus was invisible. The compatible view
    counts it under both.
    """
    psm_results = _base_psm_results()
    psm_results.loc[0, "compatible_origins"] = '["CDS", "ncRNA"]'

    split = category_public_personal(psm_results).set_index(["category", "evidence"])

    assert split.loc[("CDS", "preferred"), "n_spectra"] == 1
    assert ("ncRNA", "preferred") not in split.index
    assert split.loc[("CDS", "compatible"), "n_spectra"] == 1
    assert split.loc[("ncRNA", "compatible"), "n_spectra"] == 1


def test_peptide_candidates_use_only_accepted_psms_for_reported_origin():
    psm_results = _base_psm_results()
    psm_results.loc[1, ["primary_origin", "compatible_origins"]] = ["IG", '["IG"]']
    candidates = peptide_candidates(psm_results).set_index("peptide")

    assert (candidates.loc["A", "n_spectra"], candidates.loc["A", "max_score"]) == (2, 0.9)
    assert bool(candidates.loc["A", "mapped"])
    assert bool(candidates.loc["A", "accepted"])
    assert candidates.loc["A", "origin"] == "CDS"
    assert json.loads(candidates.loc["A", "compatible_origins"]) == ["CDS", "IG"]
    assert not bool(candidates.loc["C", "mapped"])
    assert pd.isna(candidates.loc["C", "origin"])


def test_peptide_candidates_union_origins_over_every_spectrum_in_priority_order():
    """Each origin column is the union over the peptide's spectra, encoded once per peptide.

    The three routes are unioned independently, so a category reached only through fragments must
    not appear in ``precursor_origins``, and the encoding must stay in annotation-priority order
    however the spectra are ordered.
    """
    candidates = peptide_candidates(
        _psm_results(
            [
                {"precursor_origins": '["ncRNA"]', "fragment_unresolved_origins": "[]"},
                {
                    "compatible_origins": '["CDS", "ncRNA"]',
                    "precursor_origins": '["CDS"]',
                    "fragment_unresolved_origins": '["intergenic"]',
                },
            ]
        )
    ).set_index("peptide")

    assert json.loads(candidates.loc["A", "compatible_origins"]) == ["CDS", "ncRNA"]
    # ncRNA is seen first and still sorts second: the encoding is priority-ordered, not arrival-ordered.
    assert json.loads(candidates.loc["A", "precursor_origins"]) == ["CDS", "ncRNA"]
    assert json.loads(candidates.loc["A", "fragment_unresolved_origins"]) == ["intergenic"]


def test_origin_ambiguous_flags_route_disagreement_at_a_single_compatible_origin():
    """The flag fuses two conditions, and the route-disagreement one fires on its own.

    A peptide with exactly one compatible origin is still ambiguous when the precursor and
    fragment routes disagree, including when one route contributed nothing at all.
    """
    candidates = peptide_candidates(
        _psm_results(
            [
                {"Sequence": "ROUTES", "fragment_unresolved_origins": "[]"},
                {"Sequence": "AGREED"},
                {"Sequence": "MANY", "compatible_origins": '["CDS", "ncRNA"]'},
            ]
        )
    ).set_index("peptide")

    assert json.loads(candidates.loc["ROUTES", "compatible_origins"]) == ["CDS"]
    assert bool(candidates.loc["ROUTES", "origin_ambiguous"])
    assert not bool(candidates.loc["AGREED", "origin_ambiguous"])
    assert bool(candidates.loc["MANY", "origin_ambiguous"])


def test_dark_exclusivity_reads_accepted_spectra_only():
    """Dark exclusivity is a claim about accepted evidence, so a rejected spectrum cannot make it.

    A peptide is dark-exclusive on a route when every accepted category on that route is outside
    the annotated set. Unioning rejected spectra in would let refused evidence darken a peptide the
    accepted evidence calls coding, and would let it lighten a genuinely dark one.
    """
    candidates = peptide_candidates(
        _psm_results(
            [
                {
                    "Sequence": "DARK",
                    "primary_origin": "intergenic",
                    "compatible_origins": '["intergenic"]',
                    "precursor_origins": '["intergenic"]',
                    "fragment_unresolved_origins": '["intergenic"]',
                },
                {
                    "Sequence": "DARK",
                    "accepted": False,
                    "compatible_origins": '["CDS"]',
                },
                {"Sequence": "LIT", "accepted": False, "precursor_origins": '["intergenic"]'},
            ]
        )
    ).set_index("peptide")

    assert bool(candidates.loc["DARK", "dark_precursor_exclusive"])
    assert bool(candidates.loc["DARK", "dark_fragment_exclusive"])
    # Every accepted route of LIT is empty, so nothing supports calling it dark either way.
    assert not bool(candidates.loc["LIT", "dark_precursor_exclusive"])
    assert not bool(candidates.loc["LIT", "dark_fragment_exclusive"])


def test_peptide_max_score_ignores_missing_scores_but_keeps_infinities():
    """Only NaN is missing. An infinite score is a real measurement and must survive the maximum.

    A NaN test written as a self-comparison would also have to be read as "is this a number",
    which invites excluding infinities too and would silently cap a saturated score.
    """
    candidates = peptide_candidates(
        _psm_results(
            [
                {"Sequence": "SCORED", "Score": float("nan")},
                {"Sequence": "SCORED", "Score": -1.5},
                {"Sequence": "UNSCORED", "Score": float("nan")},
                {"Sequence": "SATURATED", "Score": float("-inf")},
                {"Sequence": "SATURATED", "Score": float("inf")},
            ]
        )
    ).set_index("peptide")

    assert candidates.loc["SCORED", "max_score"] == -1.5
    assert pd.isna(candidates.loc["UNSCORED", "max_score"])
    assert candidates.loc["SATURATED", "max_score"] == float("inf")
