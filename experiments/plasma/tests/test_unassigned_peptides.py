"""Tests for the unassigned-pool distance and exact-run measurements."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.plasma.near_match import NearMatchIndeterminate, ProteinText, build_protein_text
from experiments.plasma.panels import unassigned_peptide_panels
from experiments.plasma.unassigned_peptides import (
    ANCHOR_RUN_MIN,
    CLAIM_UNRESOLVED,
    COMMON_MODIFICATIONS,
    EXACT_EQUIVALENT,
    EXACT_IDENTICAL,
    EXACT_NONE,
    REASSIGNMENT_CLASSES,
    SequenceMatchMetrics,
    build_automaton,
    categorise,
    curated_modifications,
    exact_presence,
    expand,
    match_modification,
    measure_sequence_matches,
    presence_text,
    pseudo_reverse,
    read_identifications,
    reassign,
    reassignment_counts,
    reduce_sources,
    remaining_unassigned_mask,
    sequence_match_frame,
    translate_three_frames,
)

# Immunoglobulin kappa constant, the source of the split-anchor example in the module docstring.
IGKC = "RTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSKDSTYSLSSTLTLSKADYEKHK"


@pytest.fixture
def modifications() -> pd.DataFrame:
    """The curated residue-specific modification table."""
    return curated_modifications()


@pytest.fixture
def text() -> ProteinText:
    """One indexed protein, long enough that a seven-residue seed is unique in it."""
    return build_protein_text({"igkc": IGKC})


def test_indeterminate_anchor_placement_is_an_operational_failure(
    text: ProteinText, monkeypatch: pytest.MonkeyPatch
) -> None:
    anchor = "A" * unassigned_peptide_panels.ANCHOR_LENGTH
    peptides = [f"{anchor}{residue}K" for residue in "CDEFGHIK"]
    indeterminate = NearMatchIndeterminate(comparisons=10_000, limit=1_000, reason="test work bound")

    def indeterminate_nearest(_text: ProteinText, _query: str, *, max_mismatch: int) -> NearMatchIndeterminate:
        assert max_mismatch == 0
        return indeterminate

    monkeypatch.setattr(unassigned_peptide_panels, "nearest", indeterminate_nearest)

    with pytest.raises(RuntimeError, match=r"exact-match placement is indeterminate"):
        unassigned_peptide_panels._terminal_anchors(peptides, text)


@pytest.fixture
def frame() -> pd.DataFrame:
    """Two sources' measurements for one peptide, to be perturbed one field at a time."""
    return pd.DataFrame(
        {
            "peptide": ["PEPTLDEK"],
            "reference_mismatches": [-1],
            "reference_longest_run": [0],
            "reference_exact": [EXACT_NONE],
            "repertoire_mismatches": [-1],
            "repertoire_longest_run": [0],
            "repertoire_exact": [EXACT_NONE],
        }
    )


def test_the_decoy_keeps_length_composition_and_the_cleavage_residue() -> None:
    decoy = pseudo_reverse("SAMPLERK")

    assert decoy == "RELPMASK"
    assert sorted(decoy) == sorted("SAMPLERK")
    assert decoy[-1] == "K"


def test_deamidation_is_only_called_on_a_residue_that_can_carry_it(modifications: pd.DataFrame) -> None:
    """Asparagine to aspartate is deamidation; alanine to glycine happens to weigh the same."""
    assert match_modification(0.98402, "N", modifications) == "Deamidated"
    assert match_modification(0.98402, "A", modifications) == ""


def test_a_shift_that_matches_nothing_curated_is_not_called(modifications: pd.DataFrame) -> None:
    assert match_modification(0.4, "N", modifications) == ""
    assert match_modification(57.02146, "G", modifications) == ""


def test_the_curated_list_is_the_only_source_of_modification_names(modifications: pd.DataFrame) -> None:
    """Specificity is the point: the full UniMod table reaches almost every substitution mass."""
    assert set(modifications["base"]) <= set(COMMON_MODIFICATIONS)
    assert (modifications["target"].str.len() == 1).all()


def test_three_frame_translation_splits_on_stops_and_keeps_long_stretches() -> None:
    """The germline sets declare no reading frame, so every frame is searched."""
    translated = translate_three_frames({"g": "ATGAAATGGGTGACCTTTTTGAGCTTGTTGTTTTTG"})

    assert translated
    assert all(len(stretch) >= 7 for stretch in translated.values())
    assert all(name.startswith("g|f") for name in translated)


def test_the_swap_table_reaches_a_length_changing_equivalence() -> None:
    """Asparagine weighs exactly two glycines, so the variant is one residue longer."""
    variants, index = expand(["PEPTN"])

    assert "PEPTGG" in variants[0]
    assert index["PEPTGG"] == {"PEPTN"}
    assert index["PEPTN"] == {"PEPTN"}


def test_a_variant_never_collides_with_its_own_peptide() -> None:
    """Ile/Leu is normalization, not a swap, so no variant can normalize back to the peptide."""
    variants, _ = expand(["PEPTIDEK"])

    assert "PEPTIDEK" not in variants[0]
    assert all(variant != "PEPTIDEK" for variant in variants[0])


def test_a_verbatim_hit_outranks_a_mass_equivalent_one() -> None:
    """Both relations can hold at once; the report has to name the stronger."""
    _, index = expand(["PEPTN"])
    automaton = build_automaton(sorted(index))

    equivalent = exact_presence(presence_text(["AAPEPTGGAA"]), automaton, index)
    identical = exact_presence(presence_text(["AAPEPTNAA", "AAPEPTGGAA"]), automaton, index)

    assert equivalent == {"PEPTN": EXACT_EQUIVALENT}
    assert identical == {"PEPTN": EXACT_IDENTICAL}


def test_a_hit_cannot_span_the_join_between_two_entries() -> None:
    """Without a separator the concatenation invents a peptide neither entry contains."""
    _, index = expand(["PEPTN"])
    automaton = build_automaton(sorted(index))

    assert exact_presence(presence_text(["AAAPEP", "TNAAA"]), automaton, index) == {}


def test_the_scan_takes_the_best_distance_over_the_variants(text: ProteinText) -> None:
    """A transposed pair is two substitutions to the letter and mass-equal to the instrument."""
    query = "SGTASVVCIINNFYRP"
    variants, _ = expand([query])

    plain = measure_sequence_matches(text, [query])
    expanded = measure_sequence_matches(text, [query], variants)

    assert plain.mismatches[0] == 2
    assert expanded.mismatches[0] == 0


def test_the_run_reads_through_a_mass_equivalent_double(text: ProteinText) -> None:
    """A run truncated at an equivalent rewrite understates how much one protein spells."""
    query = "SGTASVVCIINNFYRP"
    variants, _ = expand([query])

    assert measure_sequence_matches(text, [query]).longest_run[0] == 14
    assert measure_sequence_matches(text, [query], variants).longest_run[0] == 16


def test_the_run_names_the_entry_that_carries_it(text: ProteinText) -> None:
    metrics = measure_sequence_matches(text, ["SGTASVVCIINNFYPR"])

    assert metrics.entries[0] == "igkc"


def test_the_mass_shift_is_read_from_the_peptide_and_not_from_a_variant(text: ProteinText) -> None:
    """A variant has spent its mass difference, so a shift measured on one matches nothing."""
    query = "SGTASVVCIINNFYPD"
    variants, _ = expand([query])

    metrics = measure_sequence_matches(text, [query], variants)
    annotated = sequence_match_frame([query], metrics, "reference", {})

    assert metrics.mismatches[0] == 1
    assert annotated.loc[0, "reference_site_residue"] == "R"
    assert annotated.loc[0, "reference_observed_residue"] == "D"


def test_the_mass_shift_is_signed_from_the_reference_to_the_observed_residue() -> None:
    """A modification can only add mass, so the sign separates chemistry from a sequencing error."""
    metrics = SequenceMatchMetrics(
        mismatches=np.array([1], dtype=np.int8),
        longest_run=np.array([7], dtype=np.int16),
        entries=["alb"],
        sites=[2],
        reference_residues=["N"],
    )
    frame = sequence_match_frame(["PEDTLDEK"], metrics, "reference", {})

    assert frame.loc[0, "reference_mass_shift"] == pytest.approx(0.98402, abs=1e-4)
    assert frame.loc[0, "reference_modification"] == "Deamidated"


def test_presence_forces_the_distance_to_zero(frame: pd.DataFrame) -> None:
    frame.loc[0, "reference_exact"] = EXACT_EQUIVALENT

    reduced = reduce_sources(frame)

    assert reduced.loc[0, "distance"] == 0
    assert reduced.loc[0, "exact"] == EXACT_EQUIVALENT
    assert reduced.loc[0, "exact_source"] == "reference"


def test_verbatim_presence_wins_over_a_mass_equivalent_source(frame: pd.DataFrame) -> None:
    """Ranked, not maximised: the verbatim code is the lower of the two."""
    frame.loc[0, "reference_exact"] = EXACT_EQUIVALENT
    frame.loc[0, "repertoire_exact"] = EXACT_IDENTICAL

    reduced = reduce_sources(frame)

    assert reduced.loc[0, "exact"] == EXACT_IDENTICAL
    assert reduced.loc[0, "exact_source"] == "repertoire"


def test_a_distance_beyond_the_cap_reads_as_absent(frame: pd.DataFrame) -> None:
    reduced = reduce_sources(frame)

    assert reduced.loc[0, "distance"] == -1
    assert reduced.loc[0, "exact_source"] == ""


def test_the_nearest_source_sets_the_distance(frame: pd.DataFrame) -> None:
    frame.loc[0, "reference_mismatches"] = 3
    frame.loc[0, "repertoire_mismatches"] = 2

    assert reduce_sources(frame).loc[0, "distance"] == 2


def test_the_longest_run_includes_the_repertoires(frame: pd.DataFrame) -> None:
    """The repertoires are the largest space searched; excluding them understates every anchor."""
    frame.loc[0, "reference_longest_run"] = 6
    frame.loc[0, "repertoire_longest_run"] = 9

    assert reduce_sources(frame).loc[0, "longest_run"] == 9


def test_the_categories_are_exclusive_and_sum_to_the_pool() -> None:
    table = pd.DataFrame(
        {
            "exact": [EXACT_IDENTICAL, EXACT_EQUIVALENT, EXACT_NONE, EXACT_NONE, EXACT_NONE, EXACT_NONE],
            "distance": [0, 0, 1, 2, 3, -1],
        }
    )

    counts = categorise(table)

    assert counts.tolist() == [1, 1, 1, 1, 1, 1]
    assert int(counts.sum()) == len(table)


def test_the_residue_is_the_intersection_of_both_measurements() -> None:
    table = pd.DataFrame(
        {
            "distance": [-1, -1, 1],
            "longest_run": [ANCHOR_RUN_MIN - 1, ANCHOR_RUN_MIN, ANCHOR_RUN_MIN - 1],
        }
    )

    assert remaining_unassigned_mask(table).tolist() == [True, False, False]


@pytest.fixture
def reassignable() -> pd.DataFrame:
    """One peptide per reassignment class, plus every criterion the null comparison rejects.

    Rows in order: a one-substitution misread of the reference; a repertoire peptide claimed by its
    anchor alone; a peptide only a curated contaminant reaches; one only a non-canonical ORF
    reaches; one only a published plasma peptide reaches; and one nothing reaches at all. Only the
    first two may be claimed.
    """
    sources = (
        "reference",
        "isoform_chess",
        "repertoire",
        "ig_germline",
        "contaminant_curated",
        "contaminant_uniprot",
        "observed_plasma",
        "ncorf_nuorfdb",
    )
    frame = pd.DataFrame({"exact": [EXACT_NONE] * 6, "distance": [1, -1, 1, 1, 1, 3]})
    for source in sources:
        frame[f"{source}_mismatches"] = -1
        frame[f"{source}_longest_run"] = ANCHOR_RUN_MIN - 1
    frame.loc[0, "reference_mismatches"] = 1
    frame.loc[1, "repertoire_longest_run"] = ANCHOR_RUN_MIN
    frame.loc[2, "contaminant_curated_mismatches"] = 1
    frame.loc[3, "ncorf_nuorfdb_longest_run"] = ANCHOR_RUN_MIN
    frame.loc[4, "observed_plasma_mismatches"] = 0
    return frame


def test_only_the_admissible_classes_claim_a_peptide(reassignable: pd.DataFrame) -> None:
    """A database excluded from source assignment must leave its peptide unresolved."""
    assert reassign(reassignable).tolist() == [
        "Misread of the reference proteome",
        "Misread of a donor antibody repertoire",
        CLAIM_UNRESOLVED,
        CLAIM_UNRESOLVED,
        CLAIM_UNRESOLVED,
        CLAIM_UNRESOLVED,
    ]


def test_the_reference_outranks_a_repertoire_reaching_the_same_peptide(reassignable: pd.DataFrame) -> None:
    """Priority, not proximity: a tighter repertoire distance must not move the label."""
    reassignable.loc[0, "repertoire_mismatches"] = 0

    assert reassign(reassignable).iloc[0] == "Misread of the reference proteome"


def test_two_substitutions_without_an_anchor_are_refused(reassignable: pd.DataFrame) -> None:
    """Two substitutions occur as often in the null and therefore cannot assign a source."""
    reassignable.loc[5, "reference_mismatches"] = 2

    assert reassign(reassignable).iloc[5] == CLAIM_UNRESOLVED


def test_an_anchor_claims_without_any_window(reassignable: pd.DataFrame) -> None:
    """A sufficiently long exact run assigns a source independently of substitution distance."""
    assert reassignable.loc[1, "repertoire_mismatches"] == -1
    assert reassign(reassignable).iloc[1] == "Misread of a donor antibody repertoire"


def test_the_classes_are_exclusive_and_sum_to_the_pool(reassignable: pd.DataFrame) -> None:
    counts = reassignment_counts(reassignable)

    assert list(counts.index) == list(REASSIGNMENT_CLASSES)
    assert int(counts.sum()) == len(reassignable)


def test_measurement_table_missing_a_named_database_raises(reassignable: pd.DataFrame) -> None:
    """Assigning against missing source columns would silently under-count that source."""
    orphaned = reassignable.drop(columns=["reference_mismatches", "reference_longest_run"])

    with pytest.raises(ValueError, match="no measurements for"):
        reassign(orphaned)


def test_identification_read_pushes_q_value_filter_and_preserves_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = tmp_path / "report.parquet"
    pd.DataFrame(
        {
            "Run": ["DIA_Neat_Ind1_A", "DIA_SPEC_Ind2_B", "DIA_Neat_Ind3_C"],
            "Stripped.Sequence": ["PEPTLDEK", "REJECTEDK", "NULLVALUEK"],
            "Precursor.Charge": [2, 3, 2],
            "Q.Value": [0.01, 0.02, None],
            "PEP": [0.001, 0.002, 0.003],
        }
    ).to_parquet(report, index=False)
    original = pd.read_parquet
    calls: list[dict] = []

    def read_filtered(path: Path, **kwargs) -> pd.DataFrame:
        calls.append(kwargs)
        return original(path, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", read_filtered)

    accepted = read_identifications(tmp_path, q_max=0.01)

    assert accepted["peptide"].tolist() == ["PEPTIDEK"]
    assert accepted["donor"].tolist() == ["Ind1"]
    assert calls == [
        {
            "columns": ["Run", "Stripped.Sequence", "Precursor.Charge", "Q.Value", "PEP"],
            "filters": [("Q.Value", "<=", 0.01)],
        }
    ]
