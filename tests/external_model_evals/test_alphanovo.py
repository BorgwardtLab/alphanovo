import math

import pytest

from alphanovo.tokenizers import Alphabet
from external_model_evals.alphanovo import parse_alphanovo_prediction
from external_model_evals.peptide import (
    UNRESOLVED_MODIFICATION,
    evaluation_alphabet,
    parse_prediction,
    prediction_modification_masses,
)


@pytest.mark.parametrize(
    ("tokens", "competitor"),
    [
        ([*"FTDTSL", "[Oxidation@M]", "Y"], "FTDTSLM[Oxidation]Y"),
        ([*"FTDTSM", "[Oxidation@M]", "Y"], "FTDTSMM[Oxidation]Y"),
        (["[Acetyl@Any_N-term]", *"PEPTIDE"], "[Acetyl]-PEPTIDE"),
        ([*"PEPTIDE", "[Amidated@Any_C-term]"], "PEPTIDE-[Amidated]"),
        (["[Gln->pyro-Glu@Q^Any_N-term]", *"PEPTIDE"], "Q[Gln->pyro-Glu]PEPTIDE"),
        ([*"PEPTIDE", "[Met->Hse@M^Any_C-term]"], "PEPTIDEM[Met->Hse@M^Any_C-term]"),
        (["A", "[GlyGly@K]"], "AK[UNIMOD:121]"),
    ],
)
def test_native_residue_replacements_agree_with_competitor_annotations(tokens, competitor):
    alphabet = Alphabet()
    ids = [alphabet.cls_idx, *(alphabet.tok_to_idx[token] for token in tokens), alphabet.eos_idx]

    assert parse_alphanovo_prediction(ids, alphabet) == parse_prediction(competitor)


def test_smiles_equivalences_use_the_saved_canonical_token_identity():
    alphabet = Alphabet()
    ids = [alphabet.tok_to_idx["[Deamidated@N]"], alphabet.tok_to_idx["[Deamidated@Q]"]]

    assert parse_alphanovo_prediction(ids, alphabet) == parse_prediction("DE")


def test_native_rare_residue_identity_is_preserved_without_changing_hla_eligibility():
    alphabet = Alphabet(amino_acids=["U", "O"], modifications={}, smiles_equivalences={})

    assert parse_alphanovo_prediction([alphabet.tok_to_idx["U"], alphabet.tok_to_idx["O"]], alphabet) == (
        "UO",
        [],
        [],
    )


def test_known_modification_outside_default_vocabulary_preserves_ontology_identity():
    shift = prediction_modification_masses()["coenzymea@c"]
    alphabet = Alphabet(amino_acids=["C"], modifications={"[CoenzymeA@C]": shift}, smiles_equivalences={})

    assert parse_alphanovo_prediction([alphabet.tok_to_idx["[CoenzymeA@C]"]], alphabet) == parse_prediction(
        "C[CoenzymeA]"
    )


def test_known_modification_outside_default_vocabulary_cannot_redefine_ontology_mass():
    alphabet = Alphabet(amino_acids=["C"], modifications={"[CoenzymeA@C]": 12.345}, smiles_equivalences={})

    with pytest.raises(ValueError, match="mass differs from the evaluation ontology"):
        parse_alphanovo_prediction([alphabet.tok_to_idx["[CoenzymeA@C]"]], alphabet)


def test_unknown_modification_retains_backbone_site_and_full_saved_mass():
    shift = 12.345678901
    native = Alphabet(amino_acids=["M"], modifications={"[Custom@M]": shift}, smiles_equivalences={})
    sequence, annotations, sites = parse_alphanovo_prediction([native.tok_to_idx["[Custom@M]"]], native)
    evaluated = evaluation_alphabet([";".join(annotations)])
    encoded = evaluated.encode(sequence, ";".join(annotations), ";".join(map(str, sites)))

    assert sequence == "M"
    assert sites == [1]
    assert annotations[0].startswith("MassShift:")
    assert evaluated.idx_to_mass[encoded[0]] - evaluated.idx_to_mass[evaluated.tok_to_idx["M"]] == pytest.approx(
        shift, rel=0, abs=1e-12
    )


def test_unknown_and_mask_emissions_cannot_silently_shorten_backbone():
    alphabet = Alphabet()
    ids = [alphabet.tok_to_idx["M"], alphabet.unk_idx, alphabet.mask_idx, alphabet.tok_to_idx["Y"]]
    sequence, annotations, sites = parse_alphanovo_prediction(ids, alphabet)
    evaluated = evaluation_alphabet([";".join(annotations)])
    encoded = evaluated.encode(sequence, ";".join(annotations), ";".join(map(str, sites)))

    assert sequence == "M??Y"
    assert annotations == [UNRESOLVED_MODIFICATION, UNRESOLVED_MODIFICATION]
    assert sites == [2, 3]
    assert len(encoded) == len(ids)
    assert all(math.isnan(evaluated.idx_to_mass[encoded[site - 1]]) for site in sites)


def test_only_native_framing_is_nonemitting():
    alphabet = Alphabet()
    ids = [alphabet.tok_to_idx[token] for token in ("<cls>", "<sep>", "<eos>", "<pad>")]

    assert parse_alphanovo_prediction(ids, alphabet) == ("", [], [])
    assert parse_alphanovo_prediction([alphabet.unk_idx], alphabet) == ("?", [UNRESOLVED_MODIFICATION], [1])


def test_native_eos_ends_backbone_before_trailing_residues_or_unknowns():
    alphabet = Alphabet()
    ids = [
        alphabet.cls_idx,
        alphabet.tok_to_idx["M"],
        alphabet.eos_idx,
        alphabet.tok_to_idx["Y"],
        alphabet.unk_idx,
        alphabet.mask_idx,
    ]

    assert parse_alphanovo_prediction(ids, alphabet) == parse_prediction("M")


@pytest.mark.parametrize("trailing_token_id", [True, 1.5, -1, 999999])
def test_token_validation_stops_at_native_eos(alphabet, trailing_token_id):
    ids = [alphabet.tok_to_idx["M"], alphabet.eos_idx, trailing_token_id]

    assert parse_alphanovo_prediction(ids, alphabet) == ("M", [], [])


@pytest.mark.parametrize("mass", [math.nan, math.inf, -math.inf])
def test_nonfinite_saved_modification_masses_fail_clearly(mass):
    alphabet = Alphabet(amino_acids=["A"], modifications={"[Custom@A]": mass}, smiles_equivalences={})

    with pytest.raises(ValueError, match="Nonfinite AlphaNovo alphabet token mass"):
        parse_alphanovo_prediction([alphabet.tok_to_idx["[Custom@A]"]], alphabet)


@pytest.mark.parametrize(
    ("terminal", "site"),
    [("Any_N-term", 0), ("Protein_N-term", 0), ("Any_C-term", -1), ("Protein_C-term", -1)],
)
@pytest.mark.parametrize("misplaced", [False, True])
def test_custom_terminal_tokens_preserve_mass_and_emission_placement(terminal, site, misplaced):
    token = f"[Custom@{terminal}]"
    alphabet = Alphabet(amino_acids=["A"], modifications={token: 12.5}, smiles_equivalences={})
    tokens = [token, "A"] if site == 0 else ["A", token]
    if misplaced:
        tokens.reverse()
    ids = [alphabet.tok_to_idx[value] for value in tokens]

    expected_annotation = UNRESOLVED_MODIFICATION if misplaced else f"MassShift:+12.500000@{terminal}"
    assert parse_alphanovo_prediction(ids, alphabet) == ("A", [expected_annotation], [site])


def test_modifications_at_the_same_terminal_site_are_combined(alphabet):
    tokens = ["[Acetyl@Any_N-term]", "[Dimethyl@Any_N-term]", "A"]
    ids = [alphabet.tok_to_idx[token] for token in tokens]

    assert parse_alphanovo_prediction(ids, alphabet) == parse_prediction("[Acetyl][Dimethyl]-A")


@pytest.mark.parametrize(
    ("tokens", "sequence"),
    [
        (["A", "[Acetyl@Any_N-term]", "A"], "AA"),
        (["[Amidated@Any_C-term]", "A"], "A"),
        (["A", "[Gln->pyro-Glu@Q^Any_N-term]"], "AQ"),
        (["[Met->Hse@M^Any_C-term]", "A"], "MA"),
        (["[Acetyl@Any_N-term]"], ""),
    ],
)
def test_misplaced_terminal_tokens_remain_emitted_unresolved(tokens, sequence):
    alphabet = Alphabet()
    parsed_sequence, annotations, _sites = parse_alphanovo_prediction(
        [alphabet.tok_to_idx[token] for token in tokens], alphabet
    )

    assert parsed_sequence == sequence
    assert annotations == [UNRESOLVED_MODIFICATION]


def test_unknown_token_ids_fail_instead_of_disappearing():
    alphabet = Alphabet()

    with pytest.raises(ValueError, match="outside its saved alphabet"):
        parse_alphanovo_prediction([alphabet.tok_to_idx["A"], alphabet.vocab_size], alphabet)


@pytest.mark.parametrize("location", ["Anywhere", "A^", "A^Anywhere", "Custom_N-term", "A^Custom_C-term"])
def test_unsupported_saved_modification_location_fails_clearly(location):
    token = f"[Custom@{location}]"
    alphabet = Alphabet(amino_acids=["A"], modifications={token: 12.345}, smiles_equivalences={})

    with pytest.raises(ValueError, match="Unsupported AlphaNovo alphabet modification location"):
        parse_alphanovo_prediction([alphabet.tok_to_idx[token]], alphabet)


@pytest.mark.parametrize("token_id", [True, 1.0, 1.5, "1"])
def test_noninteger_native_token_ids_fail_clearly(token_id):
    with pytest.raises(TypeError, match="must be an integer"):
        parse_alphanovo_prediction([token_id], Alphabet())
