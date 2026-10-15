"""Scientific consumer regressions for the unrestricted package rewrite screen."""

import itertools
import json
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from alphabase.constants.atom import MASS_PROTON
from alphabase.peptide.fragment import FRAGMENT_TYPES as PACKAGE_FRAGMENT_TYPES
from alphabase.peptide.fragment import UNANNOTATED_TYPE, create_fragment_mz_dataframe
from alphabase.spectral_library.annotate import _build_theoretical_flatlib, annotate_spectrum
from alphabase.spectral_library.flat import SpecLibFlat

from alphanovo.utils.composition_reachability import CompositionReachability
from alphanovo.utils.fasta_mapping import peptide_search
from alphanovo.utils.fragment_constraint_batch import compatible_fragment_rows
from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import reinjection_screen as screening
from experiments.metaproteomics_explorations.reinjection_screen import (
    FRAGMENT_TYPES,
    ReferenceForm,
    ScreenObservation,
    ScreenSettings,
    _chemistry,
    _constraints,
    _fragment_differences,
    _fragments,
    build_reference_index,
    enumerate_reference_forms,
    screen_index,
    screen_pairwise,
)


def observation(sequence, *, mods="", sites="", all_fragments=True, fold="A", run="run1"):
    names, positions, mass = _chemistry(sequence, mods, sites, ScreenSettings(), protein_nterm=True)
    fragments = _fragments(sequence, names, positions)
    peaks = np.unique(np.concatenate(tuple(fragments.values()))) if all_fragments else fragments["y_z1"][:1]
    return ScreenObservation(
        f"{fold}:{run}:42",
        fold,
        run,
        42,
        sequence,
        names,
        positions,
        mass / 2 + MASS_PROTON,
        2,
        peaks,
        np.ones(len(peaks)),
        protein_nterm=True,
    )


def exhaustive_strings(source, *, directional=False):
    table = {
        left: tuple(right for right in replacements if directional or (left, right) not in {("D", "N"), ("E", "Q")})
        for left, replacements in build_swap_table().items()
    }
    reached, frontier = {source}, {source}
    while frontier:
        following = set()
        for sequence in frontier:
            following.update(generate_variants(sequence, table))
        frontier = following - reached
        reached.update(frontier)
    return reached


@pytest.mark.parametrize("source", ["N", "Q", "AD", "NAN"])
def test_exhaustive_quotient_matches_ordered_package_domain(source):
    engine = CompositionReachability()
    expected = exhaustive_strings(source)
    for target in sorted(expected):
        result = engine.compare(source, target)
        assert result.status == "complete_hit", (source, target)
    # Test all ordered alternatives over a small alphabet, not only oracle hits.
    for length in range(1, 4):
        for residues in itertools.product("AGNQD", repeat=length):
            target = "".join(residues)
            assert (engine.compare(source, target).status == "complete_hit") == (target in expected)


def test_directionality_and_more_than_two_composed_replacements():
    directed = CompositionReachability(allow_deamidation=True)
    assert directed.compare("DDD", "GGGGGG").status == "complete_hit"
    assert directed.compare("GGGGGG", "DDD").status == "complete_no_hit"
    assert CompositionReachability().compare("D", "N").status == "complete_no_hit"
    result = CompositionReachability().compare("NNN", "GGGGGG")
    assert result.status == "complete_hit"
    assert len(result.rules) == 3


def test_interrupted_graph_is_not_a_negative():
    result = CompositionReachability().compare("NNN", "GGGGGG", deadline=time.monotonic() - 1)
    assert result.status == "incomplete"


def test_observation_fragments_distinguish_same_mass_permutations():
    alternative = ReferenceForm("p", "PETPIDEK")
    resolved = screen_pairwise(observation("PEPTIDEK"), [alternative])
    unresolved = screen_pairwise(observation("PEPTIDEK", all_fragments=False), [alternative])
    assert resolved["status"] == "complete_no_hit"
    assert unresolved["status"] == "complete_hit"
    assert unresolved["witnesses"][0]["literal_sequence"] == alternative.sequence


def test_modified_forms_and_il_witnesses_remain_distinct():
    source = observation("ACMPEPLK", mods="Oxidation@M", sites="3")
    alternatives = [ReferenceForm("oxidized", "ACMPEPIK", "Oxidation@M", "3"), ReferenceForm("unmodified", "ACMPEPIK")]
    result = screen_pairwise(source, alternatives)
    assert result["status"] == "complete_hit"
    assert [hit["reference_id"] for hit in result["witnesses"]] == ["oxidized"]
    assert result["witnesses"][0]["mods"] == "Carbamidomethyl@C;Oxidation@M"


def test_multi_step_length_changing_alternative_survives_full_fragment_evidence():
    result = screen_pairwise(observation("NNNAAAAK"), [ReferenceForm("p", "GGGGGGAAAAK")])
    assert result["status"] == "complete_hit"
    assert len(result["witnesses"][0]["rewrite_rules"]) == 3


def test_missing_fragments_and_unsupported_chemistry_never_become_absence():
    source = observation("PEPTIDEK")
    empty = replace(source, peak_intensity=np.zeros(len(source.peak_mz)))
    assert screen_pairwise(empty, [ReferenceForm("p", "PEPTIDEK")])["status"] == "incomplete"
    assert screen_pairwise(source, [ReferenceForm("p", "PEPTINEK", "Deamidated@N", "6")])["status"] == "invalid"


def test_mass_tolerance_boundary_is_inclusive_and_isotopes_are_directional():
    source = observation("PEPTIDEK")
    settings = ScreenSettings(precursor_ppm=0, isotope_max=0)
    target = ReferenceForm("p", "PEPTIDEK")
    assert screen_pairwise(source, [target], settings)["status"] == "complete_hit"
    shifted = replace(source, precursor_mz=np.nextafter(source.precursor_mz, np.inf))
    assert screen_pairwise(shifted, [target], settings)["status"] == "complete_no_hit"


def test_repeated_occurrences_index_and_sharded_owners(tmp_path, native_digest):
    reference = tmp_path / "reference.fasta"
    reference.write_text(">p\nPEPTIDEKPEPTIDEK\n")
    index = tmp_path / "reference.json"
    build_reference_index([reference], index, native_digest=native_digest())
    source = observation("PEPTIDEK")
    result = screen_index(source, index)
    assert result["status"] == "complete_hit"
    assert [(hit["reference_id"], hit["start0"], hit["end0"]) for hit in result["witnesses"]] == [
        ("0:p", 0, 8),
        ("0:p", 8, 16),
    ]
    other = replace(source, observation_id="B:run2:42", fold="B", run="run2")
    other_result = screen_index(other, index)
    assert other_result["witnesses"] == result["witnesses"]
    assert (other_result["observation_id"], other_result["fold"], other_result["run"]) == ("B:run2:42", "B", "run2")
    forms = [ReferenceForm("p", "PEPTIDEK", start0=8), ReferenceForm("p", "PEPTIDEK", start0=0)]
    assert screen_pairwise(source, forms)["witnesses"] == screen_pairwise(source, reversed(forms))["witnesses"]


def test_terminal_acetylation_and_variable_modification_budget():
    forms = list(enumerate_reference_forms("p", "MMMMPEPK", protein_nterm=True))
    assert any("Acetyl@Protein_N-term" in form.mods for form in forms)
    assert all(len(form.mods.split(";")) <= 3 for form in forms if form.mods)
    internal = list(enumerate_reference_forms("p", "MMMMPEPK", protein_nterm=False))
    assert all("Acetyl" not in form.mods for form in internal)
    source = observation("MMMMPEPK", mods="Acetyl@Protein_N-term;Oxidation@M;Oxidation@M", sites="0;1;2")
    result = screen_pairwise(source, forms)
    assert result["status"] == "complete_hit"
    assert any(hit["mod_sites"] == "0;1;2" for hit in result["witnesses"])


def test_incomplete_reference_index_cannot_emit_a_negative(tmp_path):
    source = observation("PEPTIDEK")
    assert screen_index(source, tmp_path / "missing.json")["status"] == "incomplete"


def test_direct_package_normalized_witnesses_and_reference_decision():
    source = observation("ANNAIIK", all_fragments=False)
    references = {"exact": "ANNALLK", "one": "AGGNAIIK", "two": "AGGGGAIIK"}
    variants = {"ANNAIIK"} | generate_variants("ANNAIIK", build_swap_table(), max_substitutions=2)
    _, package_hits, _ = peptide_search(sorted(variants), references, normalizer=normalize_peptide_sequence)
    expected = {(protein, peptide) for peptide, proteins in package_hits.items() for protein in proteins}
    result = screen_pairwise(source, [ReferenceForm(protein, peptide) for protein, peptide in references.items()])
    observed = {(hit["reference_id"], hit["normalized_sequence"]) for hit in result["witnesses"]}
    assert observed == expected
    assert (result["status"] == "complete_hit") == bool(expected)


def test_reference_proline_cleavage_and_nonstandard_interval_accounting(tmp_path, native_digest):
    reference = tmp_path / "reference.fasta"
    reference.write_text(">p\nXAAAAAKPEPTIDEK\n")
    index = tmp_path / "reference.json"
    metadata = build_reference_index([reference], index, native_digest=native_digest())
    assert metadata["nonstandard_proteins"] == 1
    assert metadata["excluded_nonstandard_intervals"] == 2
    result = screen_index(observation("PEPTIDEK"), index)
    assert result["status"] == "complete_hit"
    assert [(hit["start0"], hit["end0"]) for hit in result["witnesses"]] == [(7, 15)]


def test_terminal_scope_is_not_inferred_from_peptide_acetyl_token():
    source = observation("MMMMPEPK", mods="Acetyl@Any_N-term", sites="0")
    source = replace(source, mods="Acetyl@Any_N-term", protein_nterm=False)
    assert screen_pairwise(source, [ReferenceForm("p", "MMMMPEPK")])["status"] == "invalid"


def test_direct_partial_cam_composition_retains_reference_explanation():
    source = observation("CCVVAAAAK", all_fragments=False)
    alternative = "CVTTGAAAAK"
    # A package CAM seed with adjacent CV reaches the target composition in one
    # rewrite; unrestricted adjacent permutations restore its reference order.
    assert any(sorted(value) == sorted(alternative) for value in generate_variants("CGCVVAAAAK", build_swap_table()))
    result = screen_pairwise(source, [ReferenceForm("p", alternative)])
    assert result["status"] == "complete_hit"
    witness = result["witnesses"][0]
    assert witness["literal_sequence"] == alternative
    assert witness["mods"] == "Carbamidomethyl@C"
    assert witness["neutral_mass_difference_da"] == pytest.approx(0.01775806474)


@pytest.mark.parametrize("edge", ["tie", "lower", "upper", "outside"])
def test_direct_package_fragment_boundaries_ties_and_decision(edge):
    source = observation("AAPEPTIDEK", all_fragments=False)
    library = SpecLibFlat()
    library._precursor_df = pd.DataFrame(
        [
            {
                "sequence": source.sequence,
                "mods": source.mods,
                "mod_sites": source.mod_sites,
                "nAA": len(source.sequence),
                "charge": source.charge,
            }
        ]
    )
    flat = _build_theoretical_flatlib(library, ["b_z1", "b_z2", "y_z1", "y_z2"]).fragment_df
    tied = flat.loc[flat["mz"].duplicated(keep=False), "mz"].to_numpy()
    assert len(tied) > 0
    mz = float(tied[0])
    if edge == "lower":
        mz *= 1 - 20e-6
    elif edge == "upper":
        mz *= 1 + 20e-6
    elif edge == "outside":
        mz *= 1 + 21e-6
    source = replace(source, peak_mz=np.asarray([mz]), peak_intensity=np.ones(1))
    types, _, charges, _, _, _ = annotate_spectrum(
        source.peak_mz,
        flat["mz"].to_numpy(),
        flat["type"].to_numpy(),
        flat["loss_type"].to_numpy(),
        flat["charge"].to_numpy(),
        flat["number"].to_numpy(),
        flat["position"].to_numpy(),
        mass_error_ppm=20,
    )
    names = {PACKAGE_FRAGMENT_TYPES[name].series_id: name for name in ("b", "y")}
    expected = tuple(
        (f"{names[int(kind)]}_z{int(charge)}", mz)
        for kind, charge in zip(types, charges, strict=True)
        if kind != UNANNOTATED_TYPE
    )
    assert _constraints(source, source.mods, source.mod_sites, ScreenSettings()) == expected
    result = screen_pairwise(source, [ReferenceForm("p", source.sequence)])
    assert result["status"] == ("complete_hit" if expected else "incomplete")


@pytest.mark.parametrize("charge", [1, 2, 3])
def test_direct_native_fragment_batch_matches_package_candidates(charge):
    source = replace(observation("NNNAAAAK"), charge=charge)
    constraints = _constraints(source, source.mods, source.mod_sites, ScreenSettings())
    alternatives = sorted({"NNNAAAAK", "GGGGGGAAAAK"} | generate_variants("NNNAAAAK", build_swap_table()))
    rows = []
    for ordinal, sequence in enumerate(reversed(alternatives)):
        mods, sites, _ = _chemistry(sequence, "", "", ScreenSettings(), protein_nterm=False)
        rows.append(
            {
                "sequence": sequence,
                "mods": mods,
                "mod_sites": sites,
                "nAA": len(sequence),
                "charge": charge,
                "query_ordinal": ordinal,
            }
        )
    frame = pd.DataFrame(rows).sort_values("nAA", ignore_index=True)
    matrix = create_fragment_mz_dataframe(frame, list(FRAGMENT_TYPES))
    columns = np.asarray(sorted({FRAGMENT_TYPES.index(kind) for kind, _ in constraints}), dtype=np.int64)
    groups = [[mz for kind, mz in constraints if kind == FRAGMENT_TYPES[column]] for column in columns]
    observed = np.asarray([mz for group in groups for mz in group])
    offsets = np.asarray([0, *itertools.accumulate(len(group) for group in groups)], dtype=np.int64)
    actual = compatible_fragment_rows(
        matrix.to_numpy(),
        frame.frag_start_idx.to_numpy(dtype=np.int64),
        frame.frag_stop_idx.to_numpy(dtype=np.int64),
        observed,
        columns,
        offsets,
        20.0,
    )
    expected = [
        _fragment_differences(constraints, row.sequence, row.mods, row.mod_sites, charge, 20.0) is not None
        for row in frame.itertuples()
    ]
    assert actual.tolist() == expected
    assert any(expected)
    assert not all(expected)


@pytest.mark.parametrize("invalid_late", [False, True])
def test_unique_forms_and_occurrences_cross_fragment_batch_boundary(invalid_late):
    source = observation("PEPTIDEK")
    alternatives = sorted({"".join(value) for value in itertools.permutations(source.sequence)} - {source.sequence})[
        :1024
    ]
    forms = [ReferenceForm("repeated", source.sequence, start0=0, end0=8)]
    forms.extend(ReferenceForm(f"alternative_{i:04d}", sequence) for i, sequence in enumerate(alternatives))
    forms.append(
        ReferenceForm("late_invalid", source.sequence, "Unknown@P", "1")
        if invalid_late
        else ReferenceForm("repeated", source.sequence, start0=8000, end0=8008)
    )
    result = screen_pairwise(source, iter(forms))
    assert result["status"] == ("invalid" if invalid_late else "complete_hit")
    expected = [("repeated", 0, 8)] if invalid_late else [("repeated", 0, 8), ("repeated", 8000, 8008)]
    assert [(hit["reference_id"], hit["start0"], hit["end0"]) for hit in result["witnesses"]] == expected


def test_interrupted_index_cannot_publish_completed_occurrences(tmp_path, monkeypatch, native_digest):
    reference = tmp_path / "reference.fasta"
    reference.write_text(">p\nPEPTIDEK\n")
    destination = tmp_path / "reference.json"
    write_rows = screening.reference_files.relations.write_rows
    private_paths = []

    def interrupted(path, schema, rows, batch_size=65536):
        write_rows(path, schema, rows, batch_size=batch_size)
        private_paths.append(path)
        assert path.exists()
        raise OSError("interrupted after completed occurrence file")

    monkeypatch.setattr(screening.reference_files.relations, "write_rows", interrupted)
    with pytest.raises(OSError, match="interrupted after completed"):
        build_reference_index([reference], destination, native_digest=native_digest())
    assert not destination.exists()
    assert private_paths
    assert not any(path.exists() for path in private_paths)
    result = screen_index(observation("PEPTIDEK"), destination)
    assert result["status"] == "incomplete"
    assert result["witnesses"] == []


def test_native_digest_uses_bare_residues_before_fixed_and_terminal_mass(tmp_path, native_digest):
    settings = ScreenSettings()
    definition = json.loads(native_digest(settings).read_text())
    below = "GGGGGGC"
    above = "C" * 45
    assert _chemistry(below, "", "", settings, protein_nterm=True)[2] > settings.min_mass
    assert not screening.native_digest_eligible(below, settings, definition)
    assert _chemistry(above, "", "", settings, protein_nterm=True)[2] > settings.max_mass
    assert screening.native_digest_eligible(above, settings, definition)
    reference = tmp_path / "native_mass.fasta"
    reference.write_text(f">below_bare_limit\n{below}\n>above_modified_limit\n{above}\n")
    database = tmp_path / "native_mass.json"
    build_reference_index([reference], database, settings, native_digest=native_digest(settings))
    with screening.ReferenceIndex(database) as reader:
        supported = reader.screen(observation(above), settings, full_chemistry=True)
        excluded = reader.screen(observation(below), settings, full_chemistry=True)
    assert supported["status"] == "complete_hit"
    assert {hit["reference_id"] for hit in supported["witnesses"]} == {"0:above_modified_limit"}
    assert excluded["status"] == "complete_no_hit"
    assert excluded["coverage"]["domain_exhausted"] is True


def test_native_digest_lower_exclusive_upper_inclusive(native_digest):
    settings = ScreenSettings()
    definition = json.loads(native_digest(settings).read_text())
    sequence = "PEPTIDEK"
    mass = 0.0
    for residue in sequence:
        mass += definition["residue_masses"][residue]
    lower = replace(settings, min_mass=mass)
    upper = replace(settings, max_mass=mass)
    assert not screening.native_digest_eligible(sequence, lower, definition)
    assert screening.native_digest_eligible(sequence, upper, definition)


@pytest.mark.parametrize("inert", ["U", "O", "UO"])
def test_native_residues_preserve_ordered_package_rewrite_barriers(inert):
    source = f"GG{inert}AAAAK"
    expected = exhaustive_strings(source)
    targets = expected | {f"{inert}NAAAAK", f"NAAAAK{inert}"}
    for target in targets:
        result = screening._rewrite_compare(source, target, deadline=None)
        assert result.status == ("complete_hit" if target in expected else "complete_no_hit"), target


@pytest.mark.parametrize("residue", ["U", "O"])
def test_native_extended_residue_reference_remains_searchable(tmp_path, native_digest, residue):
    sequence = f"PEPT{residue}DEK"
    reference = tmp_path / "extended.fasta"
    reference.write_text(f">native\n{sequence}\n")
    database = tmp_path / "extended.json"
    build_reference_index([reference], database, native_digest=native_digest())
    with screening.ReferenceIndex(database) as reader:
        result = reader.screen(observation(sequence), ScreenSettings(), full_chemistry=True)
    assert result["status"] == result["package_status"] == "complete_hit"
    assert {hit["literal_sequence"] for hit in result["witnesses"]} == {sequence}
    assert result["chemical_domain_exhausted"] is True


def test_native_definition_cannot_omit_searchable_noncanonical_residues(native_digest):
    definition = json.loads(native_digest().read_text())
    del definition["residue_masses"]["U"]
    with pytest.raises(ValueError, match="native digestion definition"):
        screening.validate_native_digest(definition, ScreenSettings())


def test_cam_subsets_on_both_sides_of_native_residue_remain_distinct():
    source = observation("CUCVAAAAK", all_fragments=False)
    result = screen_pairwise(
        source,
        [
            ReferenceForm("before_U", "CGUTTAAAAK"),
            ReferenceForm("after_U", "CUTTGAAAAK"),
        ],
    )
    assert result["status"] == "complete_hit"
    assert {hit["reference_id"] for hit in result["witnesses"]} == {"before_U", "after_U"}
