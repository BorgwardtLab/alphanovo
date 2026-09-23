import math

import pytest

from alphanovo.tokenizers import Alphabet
from external_model_evals.peptide import evaluation_alphabet, parse_prediction


def _masses(raw: str) -> list[float]:
    sequence, mods, sites = parse_prediction(raw)
    annotations = ";".join(mods)
    alphabet = evaluation_alphabet([annotations])
    tokens = alphabet.encode(sequence, annotations, ";".join(map(str, sites)))
    assert alphabet.unk_idx not in tokens
    return [float(alphabet.idx_to_mass[token]) for token in tokens]


@pytest.mark.parametrize(
    "prediction",
    [
        "-17.027QPEPTIDE",
        "[-17.027]-QPEPTIDE",
        "[-17.027]QPEPTIDE",
        "[Ammonia-loss]-QPEPTIDE",
        "[UNIMOD:385]-QPEPTIDE",
        "Q[Gln->pyro-Glu]PEPTIDE",
        "Q[UNIMOD:28]PEPTIDE",
    ],
)
def test_pyro_glu_spellings_have_the_same_residue_masses(prediction):
    assert _masses(prediction) == pytest.approx(_masses("Q-17.027PEPTIDE"))
    assert len(_masses(prediction)) == len("QPEPTIDE")


@pytest.mark.parametrize("tag", ["Ammonia-loss", "UNIMOD:385"])
def test_generic_native_ammonia_loss_retains_mass_without_inventing_pyroglu(tag):
    prediction = f"[{tag}]-APEPTIDE"
    sequence, annotations, sites = parse_prediction(prediction)
    assert sequence == "APEPTIDE"
    assert sites == [0]
    assert annotations[0].startswith("MassShift:")
    assert _masses(prediction) == pytest.approx(_masses("[-17.026549]-APEPTIDE"), abs=1e-6)
    assert sum(_masses(prediction)) - sum(_masses("APEPTIDE")) == pytest.approx(-17.026549, rel=0, abs=1e-6)


@pytest.mark.parametrize("prediction", ["AP[Ammonia-loss]EPTIDE", "[Phospho]-APEPTIDE"])
def test_terminal_loss_support_does_not_relax_other_named_modification_sites(prediction):
    with pytest.raises(ValueError):
        parse_prediction(prediction)


@pytest.mark.parametrize("prediction", ["M+15.995PEPTIDE", "M[UNIMOD:35]PEPTIDE", "M(+15.99)PEPTIDE"])
def test_known_modification_spellings_retain_canonical_mass(prediction):
    assert _masses(prediction) == pytest.approx(_masses("M[Oxidation]PEPTIDE"))


def test_arbitrary_mass_shift_preserves_the_rest_of_the_prediction():
    shifted = _masses("PEPT[+57.023]IDE")
    plain = _masses("PEPTIDE")
    assert shifted[:3] == plain[:3]
    assert shifted[4:] == plain[4:]
    assert shifted[3] - plain[3] == pytest.approx(57.023, abs=1e-4)


def test_competitor_only_modification_retains_its_mass():
    assert _masses("[+43.006]-PEPTIDE")[0] == pytest.approx(43.006, abs=1e-3)
    assert _masses("S[+203.079]PEPTIDE")[0] - _masses("SPEPTIDE")[0] == pytest.approx(203.079, abs=1e-3)


def test_stacked_residue_modifications_are_summed():
    combined = _masses("M[+15.995][+12.345]PEPTIDE")
    assert combined[0] - _masses("MPEPTIDE")[0] == pytest.approx(28.34, abs=1e-3)
    assert len(combined) == len("MPEPTIDE")


def test_composite_terminal_token_keeps_both_mass_shifts():
    assert sum(_masses("[+43.006-17.027]APEPTIDE")) - sum(_masses("APEPTIDE")) == pytest.approx(25.979, abs=1e-3)


def test_composite_terminal_spellings_have_identical_masses():
    assert _masses("[-17.027][+43.006]-QPEPTIDE") == _masses("[+25.979]-QPEPTIDE")


@pytest.mark.parametrize(
    ("prediction", "backbone", "expected_shift"),
    [
        ("[UNIMOD:5]-[UNIMOD:1]GDKIEISELNR", "GDKIEISELNR", 85.016378),
        ("[UNIMOD:5]-[UNIMOD:385]RKLIGDPNLEFV", "RKLIGDPNLEFV", 25.979265),
    ],
)
def test_native_separated_nterm_tags_preserve_their_combined_mass(prediction, backbone, expected_shift):
    assert parse_prediction(prediction)[0] == backbone
    assert sum(_masses(prediction)) - sum(_masses(backbone)) == pytest.approx(expected_shift, abs=1e-6)


@pytest.mark.parametrize("raw", ["[+0]-PEPTIDE", "PEPTIDE-[+0]", "[+15.5][-15.5]-PEPTIDE", "PEPTIDE/2"])
def test_zero_shifts_and_charge_suffixes_do_not_change_peptide_chemistry(raw):
    assert _masses(raw) == _masses("PEPTIDE")


@pytest.mark.parametrize(
    "raw",
    [
        "PEP[999",
        "PEP[DefinitelyNotAModification]TIDE",
        "PEP[+nan]TIDE",
        "PEP]TIDE",
        "[UNIMOD:5]--[UNIMOD:1]GDKIEISELNR",
        "PEPTIDE-[UNIMOD:1]TAIL",
    ],
)
def test_unresolvable_syntax_is_rejected(raw):
    with pytest.raises(ValueError):
        parse_prediction(raw)


def test_unresolved_prediction_sentinel_is_not_a_droppable_special_token():
    alphabet = evaluation_alphabet(["Unresolved@Any_N-term"])
    token = alphabet.encode("", "Unresolved@Any_N-term", "0")[0]
    assert token not in alphabet.special_indices
    assert math.isnan(alphabet.idx_to_mass[token])


def test_prediction_only_masses_preserve_every_reference_token_index():
    reference = Alphabet()
    extended = evaluation_alphabet(["MassShift:+57.023000@T;Unresolved@Any_N-term"])
    assert {token: extended.tok_to_idx[token] for token in reference.tokens} == reference.tok_to_idx
    assert all(extended.idx_to_mass[index] == mass for index, mass in reference.idx_to_mass.items())


def test_evaluation_alphabet_unions_all_annotation_collections():
    alphabet = evaluation_alphabet(["Carbamyl@Any_N-term"], ["MassShift:+12.345000@M"])

    assert alphabet.idx_to_mass[alphabet.tok_to_idx["[Carbamyl@Any_N-term]"]] == pytest.approx(43.0058)
    assert "[MassShift:+12.345000@M]" in alphabet.tok_to_idx


def test_evaluation_alphabet_resolves_local_modification_outside_model_vocabulary():
    alphabet = evaluation_alphabet(["CoenzymeA@C"])
    modified = alphabet.idx_to_mass[alphabet.tok_to_idx["[CoenzymeA@C]"]]
    unmodified = alphabet.idx_to_mass[alphabet.tok_to_idx["C"]]

    assert modified - unmodified == pytest.approx(765.0996, abs=1e-4)


@pytest.mark.parametrize("tag", ["GlyGly", "GlyGly@K", "GG", "UNIMOD:121", "U:121"])
def test_glycyl_remnant_aliases_share_chemical_identity(tag):
    assert parse_prediction(f"AK[{tag}]") == ("AK", ["GG@K"], [2])
    assert _masses(f"AK[{tag}]") == pytest.approx(_masses("AK[GG]"))


def test_near_isobaric_named_modifications_are_not_mass_snapped():
    sulfo = parse_prediction("AS[Sulfo]")
    phospho = parse_prediction("AS[Phospho]")
    assert sulfo == ("AS", ["Sulfo@S"], [2])
    assert phospho == ("AS", ["Phospho@S"], [2])
    assert _masses("AS[Phospho]")[1] - _masses("AS[Sulfo]")[1] == pytest.approx(0.009516, abs=1e-5)


@pytest.mark.parametrize(
    ("prediction", "canonical"),
    [
        ("[Gln->pyro-Glu]-QPEPTIDE", "Q[Gln->pyro-Glu]PEPTIDE"),
        ("Q[Ammonia-loss]PEPTIDE", "Q[Gln->pyro-Glu]PEPTIDE"),
        ("[Glu->pyro-Glu]-EPEPTIDE", "E[Glu->pyro-Glu]PEPTIDE"),
        ("[Acetyl]-PEPTIDE", "[UNIMOD:1]PEPTIDE"),
        ("PEPTIDE-[Amidated]", "PEPTIDE-[UNIMOD:2]"),
    ],
)
def test_named_terminal_spellings_preserve_identity(prediction, canonical):
    assert parse_prediction(prediction) == parse_prediction(canonical)
    assert _masses(prediction) == _masses(canonical)


def test_unknown_finite_delta_retains_full_mass_precision():
    assert sum(_masses("PEP[+12.345678901]TIDE")) - sum(_masses("PEPTIDE")) == pytest.approx(
        12.345678901, rel=0, abs=1e-9
    )


@pytest.mark.parametrize("raw", ["128.05857750584RAGKLRHL", "128.05857750584 R A G K L R H L"])
def test_unresolved_unsigned_mass_prefix_is_not_a_valid_shorter_peptide(raw):
    with pytest.raises(ValueError):
        parse_prediction(raw)


@pytest.mark.parametrize(("residue", "shift"), [("M", 15.999), ("S", 79.956815), ("M", 12.345678901)])
def test_unknown_numeric_delta_is_not_snapped_to_a_nearby_known_modification(residue, shift):
    plain = _masses(f"{residue}PEPTIDE")
    modified = _masses(f"{residue}[+{shift}]PEPTIDE")
    assert modified[0] - plain[0] == pytest.approx(shift, rel=0, abs=1e-9)
