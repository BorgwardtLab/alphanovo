from pathlib import Path

import pandas as pd
import pytest
from ig_cohort import (
    Donor,
    build_donor_specificity,
    build_entrapment,
    build_prevalence,
    build_private_concordance,
    read_manifest,
    repertoire_presence,
)

# Spelled in the collapsed alphabet the pipeline works in: `read_denovo_peptides` and the
# repertoire reader both fold the isobaric pair onto isoleucine before anything is compared.
FRAMEWORK = "SIQTGVPSRFSGSGSGTDFTI"
PRIVATE_A = "CARDYWGQGTIVTVSSGGGWD"
PRIVATE_B = "CQQYYSTPYTFGQGTKIEIKW"


def _fasta(path: Path, sequences: list[str]) -> Path:
    path.write_text("".join(f">IGH_{i}\n{s}\n" for i, s in enumerate(sequences)))
    return path


def _targets(sequences: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "peptide": sequences,
            "length": [len(s) for s in sequences],
            "score": [90] * len(sequences),
            "prism_q": [1.0] * len(sequences),
            "denovo_calls": sequences,
        }
    )


@pytest.fixture
def cohort(tmp_path: Path) -> tuple[dict[str, pd.DataFrame], dict[str, set[str]]]:
    """Two donors sharing a framework string, each with one private sequence."""
    detected = {
        "Ind1": _targets([FRAMEWORK, PRIVATE_A]),
        "Ind2": _targets([FRAMEWORK, PRIVATE_B]),
    }
    presence = {
        "Ind1": {FRAMEWORK, PRIVATE_A},
        "Ind2": {FRAMEWORK, PRIVATE_B},
    }
    return detected, presence


def test_a_shared_framework_string_is_not_private(cohort) -> None:  # noqa: ANN001
    detected, presence = cohort

    prevalence = build_prevalence(detected, presence).set_index("peptide")

    assert prevalence.loc[FRAMEWORK, "n_donors_repertoire"] == 2
    assert not prevalence.loc[FRAMEWORK, "repertoire_private"]


def test_a_sequence_in_one_repertoire_is_private(cohort) -> None:  # noqa: ANN001
    detected, presence = cohort

    prevalence = build_prevalence(detected, presence).set_index("peptide")

    assert prevalence.loc[PRIVATE_A, "n_donors_repertoire"] == 1
    assert prevalence.loc[PRIVATE_A, "repertoire_private"]
    assert prevalence.loc[PRIVATE_A, "donors_detected"] == "Ind1"


def test_detection_and_repertoire_spread_are_counted_separately(cohort) -> None:  # noqa: ANN001
    """A sequence can sit in many repertoires yet be detected by mass spec in one."""
    detected, presence = cohort
    detected["Ind2"] = _targets([PRIVATE_B])

    prevalence = build_prevalence(detected, presence).set_index("peptide")

    assert prevalence.loc[FRAMEWORK, "n_donors_detected"] == 1
    assert prevalence.loc[FRAMEWORK, "n_donors_repertoire"] == 2


def test_a_reported_sequence_absent_from_every_repertoire_is_rejected(cohort) -> None:  # noqa: ANN001
    detected, presence = cohort
    detected["Ind1"] = _targets(["GHOSTPEPTIDEX"])

    with pytest.raises(AssertionError, match="is in no repertoire"):
        build_prevalence(detected, presence)


def test_entrapment_separates_foreign_from_own_only(cohort) -> None:  # noqa: ANN001
    detected, presence = cohort

    entrapment = build_entrapment(detected, presence).set_index("donor")

    assert entrapment.loc["Ind1", "ig_sequences"] == 2
    assert entrapment.loc["Ind1", "in_foreign_repertoire"] == 1
    assert entrapment.loc["Ind1", "own_repertoire_only"] == 1
    assert entrapment.loc["Ind1", "foreign_rate"] == pytest.approx(0.5)


def test_entrapment_orders_donors_numerically(cohort) -> None:  # noqa: ANN001
    detected, presence = cohort
    detected["Ind10"] = _targets([FRAMEWORK])
    presence["Ind10"] = {FRAMEWORK}

    assert build_entrapment(detected, presence)["donor"].tolist() == ["Ind1", "Ind2", "Ind10"]


def test_presence_finds_a_sequence_only_in_the_repertoire_that_holds_it(tmp_path: Path) -> None:
    donors = [
        Donor(
            "Ind1",
            tmp_path / "a.peaks.csv",
            tmp_path / "a.pep.csv.gz",
            _fasta(tmp_path / "a.fasta", [FRAMEWORK, PRIVATE_A]),
        ),
        Donor(
            "Ind2",
            tmp_path / "b.peaks.csv",
            tmp_path / "b.pep.csv.gz",
            _fasta(tmp_path / "b.fasta", [FRAMEWORK, PRIVATE_B]),
        ),
    ]

    presence = repertoire_presence(donors, [FRAMEWORK, PRIVATE_A, PRIVATE_B])

    assert presence["Ind1"] == {FRAMEWORK, PRIVATE_A}
    assert presence["Ind2"] == {FRAMEWORK, PRIVATE_B}


def test_a_manifest_naming_a_missing_prism_output_fails_loudly(tmp_path: Path) -> None:
    peaks = tmp_path / "x_Ind1_A1.peaks.csv"
    peaks.write_text("Peptide\n")
    manifest = tmp_path / "manifest_ig.tsv"
    pd.DataFrame(
        {"donor": ["Ind1"], "peaks_csv": [str(peaks)], "ig_fasta": [str(_fasta(tmp_path / "a.fasta", [FRAMEWORK]))]}
    ).to_csv(manifest, sep="\t", index=False)

    with pytest.raises(FileNotFoundError, match="no PRISM output"):
        read_manifest(manifest, "_ig")


def test_no_donor_preference_gives_enrichment_near_one() -> None:
    """Two donors whose peptides match both repertoires equally show no specificity."""
    denovo = {"Ind1": {FRAMEWORK, PRIVATE_A}, "Ind2": {FRAMEWORK, PRIVATE_A}}
    presence = {"Ind1": {FRAMEWORK, PRIVATE_A}, "Ind2": {FRAMEWORK, PRIVATE_A}}

    spec = build_donor_specificity(denovo, presence).set_index("donor")

    assert spec.loc["Ind1", "enrichment"] == pytest.approx(1.0)
    assert not spec.loc["Ind1", "beats_every_foreign"]


def test_a_donor_matching_only_its_own_repertoire_is_enriched() -> None:
    denovo = {"Ind1": {PRIVATE_A}, "Ind2": {PRIVATE_B}}
    presence = {"Ind1": {PRIVATE_A}, "Ind2": {PRIVATE_B}}

    spec = build_donor_specificity(denovo, presence).set_index("donor")

    assert spec.loc["Ind1", "own_repertoire_matches"] == 1
    assert spec.loc["Ind1", "foreign_matches_max"] == 0
    assert spec.loc["Ind1", "beats_every_foreign"]


def test_a_private_sequence_called_only_by_its_owner_is_concordant(cohort) -> None:  # noqa: ANN001
    detected, presence = cohort
    prevalence = build_prevalence(detected, presence)
    denovo = {"Ind1": {PRIVATE_A}, "Ind2": {PRIVATE_B}}

    concordance = build_private_concordance(prevalence, denovo).set_index("peptide")

    assert concordance.loc[PRIVATE_A, "n_donors_called"] == 1
    assert concordance.loc[PRIVATE_A, "called_only_by_owner"]


def test_a_private_sequence_everyone_calls_is_not_concordant(cohort) -> None:  # noqa: ANN001
    """A contaminant sits in one repertoire yet is sequenced in many donors."""
    detected, presence = cohort
    prevalence = build_prevalence(detected, presence)
    denovo = {"Ind1": {PRIVATE_A}, "Ind2": {PRIVATE_A, PRIVATE_B}}

    concordance = build_private_concordance(prevalence, denovo).set_index("peptide")

    assert concordance.loc[PRIVATE_A, "n_donors_called"] == 2
    assert not concordance.loc[PRIVATE_A, "called_only_by_owner"]
