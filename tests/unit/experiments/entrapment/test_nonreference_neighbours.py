import numpy as np
import pytest

from experiments.entrapment.nonreference_neighbours import (
    ALPHABET,
    BlockIndex,
    common_modifications,
    edit_neighbours,
    read_difference,
    single_edits,
)


def _brute_force(peptide: str, proteins: list[str], max_mismatches: int) -> list[tuple[str, int]]:
    found = {}
    for protein in proteins:
        for start in range(len(protein) - len(peptide) + 1):
            window = protein[start : start + len(peptide)]
            count = sum(a != b for a, b in zip(peptide, window, strict=True))
            if count <= max_mismatches:
                found[window] = count
    return sorted(found.items())


def test_block_index_matches_brute_force_and_never_crosses_proteins():
    rng = np.random.default_rng(0)
    proteins = ["".join(rng.choice(list(ALPHABET), size=size)) for size in (40, 25, 60)]
    index = BlockIndex(proteins)
    for protein, start, length in ((0, 5, 9), (1, 3, 12), (2, 30, 15)):
        source = list(proteins[protein][start : start + length])
        for position in (0, length // 2):
            source[position] = "W" if source[position] != "W" else "Y"
        peptide = "".join(source)
        assert index.neighbours(peptide, 2) == _brute_force(peptide, proteins, 2)
    # The last residues of protein 0 joined to the first of protein 1 are not a window.
    spanning = proteins[0][-5:] + proteins[1][:4]
    assert (spanning, 0) not in index.neighbours(spanning, 2)


def test_single_edits_read_back_to_the_peptide():
    peptide = "PEPTIDEK"
    for neighbour, kind, position, peptide_residue, neighbour_residue in single_edits(peptide):
        if kind == "substitution":
            rebuilt = neighbour[:position] + peptide_residue + neighbour[position + 1 :]
        elif kind == "extra_residue":
            rebuilt = neighbour[:position] + peptide_residue + neighbour[position:]
        else:
            rebuilt = neighbour[:position] + neighbour[position + 1 :]
            assert neighbour[position] == neighbour_residue
        assert rebuilt == peptide


def test_edit_neighbours_names_source_and_edit():
    sources = {"target": ["MKAAPEPTIDEKGG"], "other": ["PEPTIDEK"]}
    table = edit_neighbours(["PEPTIDER", "PEPTIDEK"], sources)
    exact = table[table.kind.eq("exact")]
    assert set(zip(exact.peptide, exact.source, strict=True)) == {("PEPTIDEK", "target"), ("PEPTIDEK", "other")}
    substituted = table[(table.peptide == "PEPTIDER") & table.kind.eq("substitution")]
    assert set(zip(substituted.source, substituted.neighbour, strict=True)) == {
        ("target", "PEPTIDEK"),
        ("other", "PEPTIDEK"),
    }


@pytest.mark.parametrize(
    ("peptide", "neighbour", "positions", "kind", "reading", "modification"),
    [
        ("PEPTIDEDK", "PEPTIDENK", [7], "substitution", "modification_at_site", "Deamidated@N"),
        ("PEPTIQEK", "PEPTIKEK", [5], "substitution", "precursor_preserving", ""),
        ("GPEPTIDEK", "PEPTIDEK", [0], "extra_residue", "modification_at_site", "Carbamidomethyl@Any_N-term"),
        ("PEPWIDEK", "PEPTIDEK", [3], "substitution", "amino_acid_difference", ""),
    ],
)
def test_read_difference(peptide, neighbour, positions, kind, reading, modification):
    read = read_difference(peptide, neighbour, positions, kind, common_modifications())
    assert read["reading"] == reading
    assert modification in read["modification"].split(";") if modification else read["modification"] == ""
