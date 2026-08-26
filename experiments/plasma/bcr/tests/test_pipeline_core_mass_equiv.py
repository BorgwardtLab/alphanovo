"""The matching relation in the shared BCR matching core (:mod:`pipeline_core`).

``13_matching_null`` starts with a digit, so its decoy-pattern redraw is loaded via
``importlib`` rather than a normal ``import`` statement.
"""

import importlib

import numpy as np
import pandas as pd
import pipeline_core as pc
import pytest

null13 = importlib.import_module("13_matching_null")

CAM_SPELLING = "MY[Carbamidomethyl@C]ADEFHK"


def candidates(rows: list[dict]) -> pd.DataFrame:
    """A candidate table shaped like the one :func:`plasma_bcr_data.load_candidates` returns."""
    frame = pd.DataFrame(rows)
    frame["peptide_il"] = frame["peptide"].map(pc.il)
    return frame


def test_exact_matching_needs_the_literal_spelling() -> None:
    """Regression: the default (``mass_equiv=False``) path is unchanged exact substring matching."""
    automaton, variant_index = pc.build_search_index(["PEPTN"])
    hits = pc.membership(automaton, ["XXPEPTGGXX"], variant_index=variant_index)

    assert hits == {}


def test_exact_matching_still_finds_the_literal_spelling() -> None:
    automaton, variant_index = pc.build_search_index(["PEPTN"], mass_equiv=False)
    hits = pc.membership(automaton, ["XXPEPTNXX"], variant_index=variant_index)

    assert hits == {"PEPTN": {1}}


def test_build_automaton_and_membership_are_unaffected_by_mass_equiv_support() -> None:
    """The pre-existing two-call pattern (no ``build_search_index``, no ``variant_index``) is untouched."""
    automaton = pc.build_automaton(["PEPTN"])
    hits = pc.membership(automaton, ["XXPEPTNXX", "XXPEPTGGXX"])

    assert hits == {"PEPTN": {1}}


def test_mass_equiv_matches_a_same_mass_substitution_the_exact_relation_misses() -> None:
    """``N`` and ``GG`` are mass-equivalent (see :func:`alphanovo.utils.mass_equivalent.build_swap_table`)."""
    automaton, variant_index = pc.build_search_index(["PEPTN"], mass_equiv=True)
    hits = pc.membership(automaton, ["XXPEPTGGXX"], variant_index=variant_index)

    assert hits == {"PEPTN": {1}}


def test_mass_equiv_still_matches_the_literal_spelling_too() -> None:
    """Mass-equivalent expansion is additive: the exact spelling remains one of the search strings."""
    automaton, variant_index = pc.build_search_index(["PEPTN"], mass_equiv=True)
    hits = pc.membership(automaton, ["XXPEPTNXX"], variant_index=variant_index)

    assert hits == {"PEPTN": {1}}


def test_mass_equiv_hits_from_different_variants_are_unioned_per_original_peptide() -> None:
    """Individual 1's pool has the exact spelling, individual 2's only the mass-equivalent variant."""
    automaton, variant_index = pc.build_search_index(["PEPTN"], mass_equiv=True)
    hits = pc.membership(automaton, ["XXPEPTNXX", "XXPEPTGGXX"], variant_index=variant_index)

    assert hits == {"PEPTN": {1, 2}}


def test_specific_total_composes_with_mass_equiv_membership() -> None:
    """A peptide owned by individual 1 and only mass-equivalently present in individual 1's pool is specific."""
    owners = {"PEPTN": {1}}
    automaton, variant_index = pc.build_search_index(owners.keys(), mass_equiv=True)
    hits = pc.membership(automaton, ["XXPEPTGGXX", "UNRELATED"], variant_index=variant_index)

    assert pc.specific_total(owners, hits) == 1


def test_query_side_inputs_reads_the_pattern_and_the_carbamidomethyl_spelling() -> None:
    cand = candidates(
        [
            {
                "individual": 1,
                "peptide": "MASTERKDEF",
                "peptide_mod": "MASTERKDEF",
                "sequence_with_bags": "MASTER[KDE]F",
            },
            {"individual": 1, "peptide": "MYCADEFHK", "peptide_mod": CAM_SPELLING, "sequence_with_bags": None},
        ]
    )

    bags, modified = pc.query_side_inputs(cand)

    assert bags == {"MASTERKDEF": {"MASTER[KDE]F"}}
    assert modified == {"MYCADEFHK": {CAM_SPELLING}}


def test_query_side_inputs_fails_loudly_when_a_prediction_column_never_reached_the_table() -> None:
    """A missing column is an aggregation that predates the relation, not a peptide without a pattern."""
    cand = candidates([{"individual": 1, "peptide": "MASTERKDEF", "peptide_mod": "MASTERKDEF"}])

    with pytest.raises(KeyError, match="sequence_with_bags"):
        pc.query_side_inputs(cand)


def test_carbamidomethyl_spellings_reach_records_the_swap_layer_alone_misses() -> None:
    peptides = ["MYCADEFHK"]
    swap_only, index_swap = pc.build_search_index(peptides, mass_equiv=True)
    with_cam, index_cam = pc.build_search_index(peptides, mass_equiv=True, modified={"MYCADEFHK": {CAM_SPELLING}})

    assert pc.membership(swap_only, ["XXMYCGADEFHKXX"], variant_index=index_swap) == {}
    assert pc.membership(with_cam, ["XXMYCGADEFHKXX"], variant_index=index_cam) == {"MYCADEFHK": {1}}


def test_a_carbamidomethyl_map_without_mass_equivalence_is_a_misconfiguration() -> None:
    with pytest.raises(AssertionError):
        pc.build_search_index(["MYCADEFHK"], modified={"MYCADEFHK": {CAM_SPELLING}})


def test_bag_patterns_applies_the_fasta_extension_gate() -> None:
    """A resolved spelling has nothing to search for; a pattern with no long anchor cannot be seeded."""
    patterns, unsearchable = pc.bag_patterns(
        {
            "MASTERKDEF": {"MASTER[KDE]F"},
            "MYSTERYPEP": {"MYSTERYPEP"},
            "AGADEK": {"[AG][ADEK]"},
        }
    )

    assert patterns == {"MASTER[KDE]F": {"MASTERKDEF"}}
    assert unsearchable == {"AGADEK"}


def test_the_bag_layer_explains_a_reordering_no_swap_reaches_and_names_its_witness() -> None:
    patterns, _ = pc.bag_patterns({"MASTERKDEF": {"MASTER[KDE]F"}})
    automaton, variant_index = pc.build_search_index(["MASTERKDEF"], mass_equiv=True)
    pools = ["XXMASTEREDKFXX", "UNRELATED"]

    assert pc.membership(automaton, pools, variant_index=variant_index) == {}
    assert pc.relation_hits(automaton, pools, variant_index=variant_index, patterns=patterns) == {"MASTERKDEF": {1}}
    assert pc.bag_hits(patterns, {"entry": pools[0]}) == {"MASTERKDEF": {("MASTER[KDE]F", "entry")}}


def test_record_reference_maps_every_pool_record_to_its_own_entry() -> None:
    seq = "AAPEPTNAA*BBPEPTGGBB"
    pool = pc.Pool(
        ind=1,
        il_seq=seq,
        starts=np.array([0, seq.index("BBPEPTGGBB")]),
        lens=np.array([len("AAPEPTNAA"), len("BBPEPTGGBB")]),
    )

    assert pc.record_reference(pool) == {"0": "AAPEPTNAA", "1": "BBPEPTGGBB"}


def test_a_redrawn_decoy_pattern_keeps_the_structure_and_the_residues() -> None:
    """The decoy null has to ask the bag layer an equally hard question, not the real one."""
    redrawn = null13.shuffle_pattern("MASTER[KDE]F", np.random.default_rng(0))

    assert sorted(redrawn.replace("[", "").replace("]", "")) == sorted("MASTERKDEF")
    assert redrawn.index("[") == 6
    assert redrawn.index("]") == 10
    assert pc.bag_patterns({"decoy": {redrawn}})[0] != {}
