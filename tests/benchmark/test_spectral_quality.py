"""Tests for the spectral-quality / digest analysis."""

import json

import numpy as np
import pytest
from alphabase.constants.atom import MASS_H2O, MASS_PROTON

from alphanovo.constants import MODIFICATIONS
from alphanovo.utils.converters.speclib_to_mgf import format_sequence_with_mods
from alphanovo.utils.mass_equivalent import AA_MASS
from experiments.benchmark.spectral_quality import (
    analyse_sequence_coverage,
    analyse_species,
    build_quality_metadata,
    is_phospho,
    is_tryptic,
    materialize_sequence_coverage,
    parse_residues,
    sequence_coverage_metadata_path,
    spectrum_quality,
    theoretical_by_ions,
    validate_quality_metadata,
    validate_sequence_coverage_artifact,
)


def test_parse_residues_handles_inline_mods():
    residues = parse_residues("HNSYTC+57.021EATHK")
    assert [r[0] for r in residues] == list("HNSYTCEATHK")
    assert residues[5] == ("C", pytest.approx(57.021))
    assert residues[-1][0] == "K"


def test_parse_residues_attaches_n_terminal_mass_delta_to_first_residue():
    residues = parse_residues("+42.011PEPTIDER")

    assert residues[0] == ("P", pytest.approx(42.011))
    assert [residue for residue, _ in residues] == list("PEPTIDER")


@pytest.mark.parametrize(
    ("sequence", "annotation", "site"),
    [
        ("ASPEPTIDER", "Phospho@S", 2),
        ("QPEPTIDE", "Gln->pyro-Glu@Q^Any_N-term", 1),
        ("EPEPTIDE", "Glu->pyro-Glu@E^Any_N-term", 1),
        ("AKPEPTIDE", "Crotonaldehyde@K", 2),
        ("PPEPTIDE", "Pro->(1R,3S,5R)-2-Azabicyclo[3.1.0]hexane-3-carboxylic_acid@P", 1),
        ("PEPTIDE", "Acetyl@Any_N-term", 0),
        ("PEPTIM", "Met->Hse@M^Any_C-term", -1),
    ],
)
def test_reference_export_preserves_digest_residues_and_exact_modification_deltas(sequence, annotation, site):
    label = format_sequence_with_mods(sequence, annotation, str(site))

    residues = parse_residues(label)

    assert residues is not None
    assert "".join(residue for residue, _ in residues) == sequence
    expected = [0.0] * len(sequence)
    expected[0 if site == 0 else (-1 if site == -1 else site - 1)] = MODIFICATIONS[f"[{annotation}]"]
    assert [delta for _, delta in residues] == expected


def test_reference_literal_shifts_fold_both_termini_without_extra_residues():
    label = format_sequence_with_mods(
        "AMM", "MassShift:+3.5@Any_N-term;MassShift:-29.992806@M;MassShift:-1.25@Any_C-term", "0;2;-1"
    )

    assert parse_residues(label) == [("A", 3.5), ("M", -29.992806), ("M", -1.25)]
    assert parse_residues("M+123.456PEPTIDE")[0] == ("M", 123.456)


def test_parse_residues_rejects_nonstandard_residue():
    assert parse_residues("PEPTIDX") is None


def test_parse_residues_rejects_partially_parseable_annotation():
    assert parse_residues("PEPTIDE?") is None


def test_is_tryptic_and_phospho():
    assert is_tryptic(parse_residues("SAMPLER"))
    assert is_tryptic(parse_residues("SAMPLEK"))
    assert not is_tryptic(parse_residues("SAMPLEY"))
    assert is_phospho(parse_residues("PLT+79.966PSIR"))
    assert not is_phospho(parse_residues("PLTPSIR"))


def test_spectrum_quality_full_coverage_on_synthetic_spectrum():
    """A spectrum containing every b/y ion must score coverage 1.0."""
    peptide = "PEPTIDER"
    residues = parse_residues(peptide)
    masses = [AA_MASS[b] + d for b, d in residues]
    ions = theoretical_by_ions(masses, max_charge=2)
    # All fragment ions present, plus one noise peak that no ion explains.
    mz = np.append(ions, 5000.0)
    intensity = np.ones(mz.size)
    coverage, annotated = spectrum_quality(masses, mz, intensity, charge=2, tol=0.01)
    assert coverage == pytest.approx(1.0)
    # Every peak but the lone noise peak is annotated.
    assert annotated == pytest.approx((mz.size - 1) / mz.size, abs=0.01)


def test_named_and_numeric_references_have_equal_spectral_quality_and_coverage(tmp_path):
    delta = MODIFICATIONS["[Phospho@S]"]
    sequence = "SPEPTIDER"
    masses = [AA_MASS[residue] for residue in sequence]
    masses[0] += delta
    ions = theoretical_by_ions(masses, max_charge=2)
    peaks = "\n".join(f"{mass:.9f} 10.0" for mass in ions)
    qualities, coverages = [], []
    for stem, label in [("named", "S[Phospho@S]PEPTIDER"), ("numeric", f"S+{delta}PEPTIDER")]:
        path = tmp_path / f"{stem}.mgf"
        path.write_text(f"BEGIN IONS\nCHARGE=2+\nSEQ={label}\n{peaks}\nEND IONS\n")
        qualities.append(analyse_species(path, sample=10, tol=0.01, seed=0, max_read=100))
        frame, counts = analyse_sequence_coverage(path, tol=0.01)
        assert counts == {"species": stem, "total": 1, "scorable": 1, "skipped": 0}
        coverages.append(frame.drop(columns="species"))

    for quality in qualities:
        assert quality.n_spectra == 1
        assert quality.frac_phospho == 1.0
        assert quality.frac_tryptic == 1.0
        assert quality.cleavage_coverage == pytest.approx(1.0)
        assert quality.annotated_intensity == pytest.approx(1.0)
    assert coverages[0].equals(coverages[1])


def test_quality_rejects_metadata_from_the_numeric_only_parser(tmp_path):
    mgf = tmp_path / "named.mgf"
    mgf.write_text("BEGIN IONS\nCHARGE=2+\nSEQ=S[Phospho@S]PEPR\n100.0 1.0\nEND IONS\n")
    metadata = build_quality_metadata(tmp_path, cell="five_deleaked", sample=10, tol=0.0, seed=0, max_read=100)
    assert metadata["schema_version"] == 2
    metadata["schema_version"] = 1
    path = tmp_path / "quality.metadata.json"
    path.write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="unsupported quality schema"):
        validate_quality_metadata(path, tmp_path, "five_deleaked", fragment_matching=False)


def test_spectrum_quality_zero_when_no_fragments_match():
    masses = [AA_MASS[b] for b in "PEPTIDER"]
    mz = np.array([10.0, 20.0, 30.0])
    coverage, annotated = spectrum_quality(masses, mz, np.ones(3), charge=2, tol=0.01)
    assert coverage == 0.0
    assert annotated == 0.0


def test_theoretical_by_ions_singly_charged_values():
    """b1/y1 of a dipeptide match the textbook singly-charged formulas."""
    masses = [AA_MASS["A"], AA_MASS["R"]]
    ions = theoretical_by_ions(masses, max_charge=2)
    b1 = AA_MASS["A"] + MASS_PROTON
    y1 = AA_MASS["R"] + MASS_H2O + MASS_PROTON
    assert np.isclose(ions, b1).any()
    assert np.isclose(ions, y1).any()


def test_analyse_species_on_tiny_mgf(tmp_path):
    """End-to-end: a two-spectrum MGF yields tryptic/phospho fractions."""
    peptide = "PEPTIDER"
    residues = parse_residues(peptide)
    masses = [AA_MASS[b] + d for b, d in residues]
    ions = theoretical_by_ions(masses, max_charge=2)
    peaks = "\n".join(f"{m:.4f} 1000.0" for m in ions)
    # One tryptic non-phospho peptide, one non-tryptic phospho peptide.
    mgf = tmp_path / "Test_species.mgf"
    mgf.write_text(
        f"BEGIN IONS\nCHARGE=2+\nSEQ=PEPTIDER\n{peaks}\nEND IONS\n"
        f"BEGIN IONS\nCHARGE=2+\nSEQ=PES+79.966PTIDEY\n{peaks}\nEND IONS\n"
    )
    stats = analyse_species(mgf, sample=10, tol=0.01, seed=0, max_read=100)
    assert stats.n_spectra == 2
    assert stats.frac_tryptic == pytest.approx(0.5)
    assert stats.frac_phospho == pytest.approx(0.5)
    assert 0.0 <= stats.cleavage_coverage <= 1.0


def test_sequence_coverage_scores_every_scorable_spectrum_and_excludes_invalid_annotations(tmp_path):
    peptide = "PEPTIDER"
    residues = parse_residues(peptide)
    masses = [AA_MASS[base] + delta for base, delta in residues]
    ions = theoretical_by_ions(masses, max_charge=2)
    peaks = "\n".join(f"{mass:.6f} 1000.0" for mass in ions)
    mgf = tmp_path / "Species_A.mgf"
    mgf.write_text(
        f"BEGIN IONS\nCHARGE=2+\nSEQ={peptide}\n{peaks}\nEND IONS\n"
        "BEGIN IONS\nCHARGE=2+\nSEQ=PEPTIDEY\n10.0 1.0\nEND IONS\n"
        "BEGIN IONS\nCHARGE=2+\nSEQ=PEPTIDE?\n10.0 1.0\nEND IONS\n"
        "BEGIN IONS\nCHARGE=2+\n10.0 1.0\nEND IONS\n",
        encoding="utf-8",
    )

    frame, counts = analyse_sequence_coverage(mgf, tol=0.01)

    assert frame.to_dict("records") == [
        {
            "species": "Species_A",
            "spectrum_index": 1,
            "sequence_coverage": pytest.approx(1.0),
            "is_tryptic": True,
            "is_phospho": False,
        },
        {
            "species": "Species_A",
            "spectrum_index": 2,
            "sequence_coverage": 0.0,
            "is_tryptic": False,
            "is_phospho": False,
        },
    ]
    assert counts == {"species": "Species_A", "total": 4, "scorable": 2, "skipped": 2}


def test_sequence_coverage_artifact_records_and_validates_scientific_counts(tmp_path):
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "Species_A.mgf").write_text(
        "BEGIN IONS\nCHARGE=2+\nSEQ=PEPTIDER\n10.0 1.0\nEND IONS\n",
        encoding="utf-8",
    )
    artifact = tmp_path / "sequence_coverage_five_deleaked.csv"

    metadata = materialize_sequence_coverage(
        mgf_dir,
        artifact,
        cell="five_deleaked",
        tol=0.05,
    )

    assert metadata["cell"] == "five_deleaked"
    assert metadata["mgf_dir"] == str(mgf_dir.resolve())
    assert metadata["tolerance_da"] == 0.05
    assert metadata["sequence_coverage_schema_version"] == 2
    assert metadata["counts"] == {"total": 1, "scorable": 1, "skipped": 0}
    assert metadata["files"][0]["counts"] == {"total": 1, "scorable": 1, "skipped": 0}
    assert sequence_coverage_metadata_path(artifact).exists()
    validated = validate_sequence_coverage_artifact(artifact, mgf_dir, cell="five_deleaked")
    assert validated == metadata
