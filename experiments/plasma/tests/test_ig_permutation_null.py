from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ig_permutation_null import (
    SEQUENCE_LENGTH_MAX,
    build_automaton,
    calibrate,
    extra_targets,
    null_replicate_hits,
    observed_hits,
    poisson_upper_bound,
    read_fasta_sequences,
    read_repertoire_fasta,
    replicate_q_values,
    search_null,
    shuffle_into,
)

HEAVY = "QVQLVQSGAEVKKPGASVKVSCKASGYTFTSYW"
LIGHT = "DLVMTQSPLSLPVTPGEPASLSCRSSQSLLHSN"
# The reader folds the isobaric pair onto isoleucine, so anything packed, queried or
# matched carries the collapsed spelling of the FASTA record, not the record itself.
HEAVY_IL = HEAVY.replace("L", "I")
LIGHT_IL = LIGHT.replace("L", "I")


@pytest.fixture
def ig_fasta(tmp_path: Path) -> Path:
    path = tmp_path / "ig.fasta"
    path.write_text(f">IGH_a locus=IGH copies=2\n{HEAVY}\n>IGK_b locus=IGK copies=1\n{LIGHT}\n")
    return path


_EXTRA_TARGET = {"Annotation": "Extra", "Decoy": "T"}
_SCORE = {"ALC (%)": 90, "Q": 0.001}


def _pep(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _extra(sequence: str, score: int, q: float) -> dict:
    """One Extra target PSM whose de novo call and matched sequence agree."""
    return {"Peptide": sequence, "Sequence": sequence, "Annotation": "Extra", "Decoy": "T", "ALC (%)": score, "Q": q}


def _unpack(buffer: np.ndarray) -> list[str]:
    return buffer.tobytes().decode().rstrip("*").split("*")


def test_fasta_is_packed_into_one_buffer(ig_fasta: Path) -> None:
    repertoire = read_repertoire_fasta(ig_fasta)

    assert repertoire.n_sequences == 2
    assert repertoire.n_residues == len(HEAVY) + len(LIGHT)
    assert sorted(_unpack(repertoire.packed)) == sorted([HEAVY_IL, LIGHT_IL])


def test_sequences_are_packed_longest_first(tmp_path: Path) -> None:
    """Descending length is what makes each shuffle step a contiguous prefix."""
    path = tmp_path / "mixed.fasta"
    path.write_text(">a\nQVQL\n>b\nQVQLVQSGAE\n>c\nQVQLVQS\n")

    repertoire = read_repertoire_fasta(path)

    assert [len(s) for s in _unpack(repertoire.packed)] == [10, 7, 4]
    assert repertoire.active_counts[0] == 3
    assert repertoire.active_counts[6] == 2
    assert repertoire.active_counts[9] == 1


def test_wrapped_fasta_records_are_joined(tmp_path: Path) -> None:
    path = tmp_path / "wrapped.fasta"
    path.write_text(f">IGH_a\n{HEAVY[:10]}\n{HEAVY[10:]}\n")

    assert read_fasta_sequences(path) == [HEAVY_IL.encode()]


def test_a_sequence_over_the_length_bound_is_named_not_truncated(tmp_path: Path) -> None:
    path = tmp_path / "huge.fasta"
    path.write_text(">a\n" + "G" * (SEQUENCE_LENGTH_MAX + 1) + "\n")

    with pytest.raises(ValueError, match="SEQUENCE_LENGTH_MAX"):
        read_fasta_sequences(path)


def test_the_isobaric_pair_is_collapsed_the_way_prism_collapses_it(tmp_path: Path) -> None:
    """PRISM searches an I/L-collapsed protein, so a record spelled with L must match an I."""
    path = tmp_path / "il.fasta"
    path.write_text(">IGH_a\nQVQLVQSGAEIKKPGASVKV\n")

    repertoire = read_repertoire_fasta(path)

    assert "L" not in repertoire.packed.tobytes().decode()
    assert observed_hits(repertoire, build_automaton(["SGAEIKKPGA"])) == {"SGAEIKKPGA"}


def test_peptides_present_in_the_repertoire_are_found(ig_fasta: Path) -> None:
    repertoire = read_repertoire_fasta(ig_fasta)
    automaton = build_automaton([HEAVY_IL[4:16], LIGHT_IL[3:14], "WWWWWWWWWW"])

    assert observed_hits(repertoire, automaton) == {HEAVY_IL[4:16], LIGHT_IL[3:14]}


def test_a_match_cannot_span_two_repertoire_sequences(ig_fasta: Path) -> None:
    junction = HEAVY_IL[-5:] + LIGHT_IL[:5]
    repertoire = read_repertoire_fasta(ig_fasta)

    assert observed_hits(repertoire, build_automaton([junction])) == set()


def test_shuffling_preserves_each_sequence_composition(ig_fasta: Path) -> None:
    repertoire = read_repertoire_fasta(ig_fasta)
    work = np.empty_like(repertoire.packed)

    shuffle_into(repertoire, work, np.random.default_rng(0))

    compositions = sorted("".join(sorted(sequence)) for sequence in _unpack(work))
    assert compositions == sorted("".join(sorted(sequence)) for sequence in (HEAVY_IL, LIGHT_IL))


def test_shuffling_actually_reorders_the_residues(ig_fasta: Path) -> None:
    repertoire = read_repertoire_fasta(ig_fasta)
    work = np.empty_like(repertoire.packed)

    shuffle_into(repertoire, work, np.random.default_rng(0))

    assert work.tobytes() != repertoire.packed.tobytes()


def test_every_arrangement_is_reachable(tmp_path: Path) -> None:
    """Composition alone is preserved by a shuffle that never moves anything."""
    path = tmp_path / "one.fasta"
    path.write_text(">a\nABCDEFGH\n")
    repertoire = read_repertoire_fasta(path)
    work = np.empty_like(repertoire.packed)

    seen = set()
    for replicate in range(200):
        shuffle_into(repertoire, work, np.random.default_rng([1, replicate]))
        seen.add(work.tobytes().decode().rstrip("*"))

    assert len(seen) > 100
    assert all(sorted(arrangement) == sorted("ABCDEFGH") for arrangement in seen)


def test_null_replicates_are_reproducible(ig_fasta: Path) -> None:
    repertoire = read_repertoire_fasta(ig_fasta)
    automaton = build_automaton([HEAVY[4:16], "SS", "GG"])

    first = null_replicate_hits(repertoire, automaton, replicate=3, seed=7)
    again = null_replicate_hits(repertoire, automaton, replicate=3, seed=7)

    assert first == again


def test_a_reused_scratch_buffer_gives_the_same_answer(ig_fasta: Path) -> None:
    """Workers reuse one buffer across replicates; a stale byte would change the null."""
    repertoire = read_repertoire_fasta(ig_fasta)
    automaton = build_automaton([HEAVY[4:16], "SS", "GG"])
    work = np.empty_like(repertoire.packed)

    null_replicate_hits(repertoire, automaton, replicate=1, seed=7, work=work)
    reused = null_replicate_hits(repertoire, automaton, replicate=3, seed=7, work=work)

    assert reused == null_replicate_hits(repertoire, automaton, replicate=3, seed=7)


def test_the_null_does_not_depend_on_the_worker_count(ig_fasta: Path) -> None:
    repertoire = read_repertoire_fasta(ig_fasta)
    automaton = build_automaton(["SS", "GG", "LS"])

    serial = search_null(repertoire, automaton, replicates=8, seed=5, workers=1)
    parallel = search_null(repertoire, automaton, replicates=8, seed=5, workers=3)

    assert serial == parallel


def test_different_replicates_draw_different_repertoires(ig_fasta: Path) -> None:
    repertoire = read_repertoire_fasta(ig_fasta)
    first, second = (np.empty_like(repertoire.packed) for _ in range(2))

    shuffle_into(repertoire, first, np.random.default_rng([7, 0]))
    shuffle_into(repertoire, second, np.random.default_rng([7, 1]))

    assert first.tobytes() != second.tobytes()


def test_a_long_real_peptide_rarely_survives_shuffling(ig_fasta: Path) -> None:
    """A framework 12-mer is in the repertoire but should almost never be in a permuted one."""
    repertoire = read_repertoire_fasta(ig_fasta)
    peptide = HEAVY[4:16]
    automaton = build_automaton([peptide])

    matched = sum(peptide in null_replicate_hits(repertoire, automaton, r, seed=1) for r in range(50))

    assert matched == 0


def test_zero_null_matches_still_bound_the_rate_above_zero() -> None:
    bound = poisson_upper_bound(np.array([0.0]), 1_000)

    assert bound[0] > 0.0
    assert float(np.round(bound[0] * 1_000, 3)) == 2.996


def test_the_bound_grows_with_observed_null_matches() -> None:
    bounds = poisson_upper_bound(np.array([0.0, 5.0, 50.0]), 1_000)

    assert bounds[0] < bounds[1] < bounds[2]


def test_q_values_are_monotone_in_score() -> None:
    scores = np.array([95.0, 90.0, 85.0, 80.0])
    null_scores = np.array([80.0] * 40)

    q = replicate_q_values(scores, null_scores, 1_000)

    assert np.all(np.diff(q) >= 0.0)


def test_a_peptide_the_null_reaches_is_not_accepted() -> None:
    scores = np.array([90.0, 50.0])
    # Every replicate matched the low scorer, none reached the high one. One expected
    # false discovery among the two accepted puts the rate near a half, not at one.
    null_scores = np.full(1_000, 50.0)

    q = replicate_q_values(scores, null_scores, 1_000)

    assert q[0] < 0.01
    assert q[1] > 0.5


def test_only_extra_targets_at_the_length_floor_are_calibrated() -> None:
    pep = _pep(
        [
            _extra("SLLHSNGYTY", 90, 0.001),
            _extra("SLLHSNGY", 88, 0.002),
            {"Peptide": "GYTFTSYWMH", "Sequence": "GYTFTSYWMH", "Annotation": "CDS", "Decoy": "T", **_SCORE},
            {"Peptide": "REVERSEDPE", "Sequence": "REVERSEDPE", "Annotation": "Extra", "Decoy": "D", **_SCORE},
        ]
    )

    targets = extra_targets(pep)

    assert targets["peptide"].tolist() == ["SIIHSNGYTY"]


def test_the_matched_repertoire_string_is_calibrated_not_the_de_novo_call() -> None:
    """PRISM matches under isobaric equivalence, so the call need not be in the FASTA.

    A real donor produced the call NTLYLQMDGLR against the repertoire string
    NTLYLQMNGLR: D for N. Asking the null about the call asks whether a string that is
    not in the repertoire could arise by chance, which is the wrong question.
    """
    pep = _pep([{"Peptide": "NTLYLQMDGLR", "Sequence": "NTLYLQMNGLR", **_EXTRA_TARGET, **_SCORE}])

    targets = extra_targets(pep)

    assert targets["peptide"].tolist() == ["NTIYIQMNGIR"]
    assert targets["denovo_calls"].tolist() == ["NTLYLQMDGLR"]


def test_one_call_matching_two_repertoire_strings_contributes_both() -> None:
    pep = _pep([{"Peptide": "NTLYLQMDGLR", "Sequence": "NTLYLQMNGLR;NTLYLQMDGLR", **_EXTRA_TARGET, **_SCORE}])

    assert extra_targets(pep)["peptide"].tolist() == ["NTIYIQMDGIR", "NTIYIQMNGIR"]


def test_leucine_is_folded_onto_isoleucine_before_matching() -> None:
    pep = _pep([{"Peptide": "LLLLLLLLLL", "Sequence": "LLLLLLLLLL", **_EXTRA_TARGET, **_SCORE}])

    assert extra_targets(pep)["peptide"].tolist() == ["IIIIIIIIII"]


def test_repeated_psms_collapse_to_the_best_scoring_sequence() -> None:
    pep = _pep([_extra("SLLHSNGYTY", 70, 0.02), _extra("SLLHSNGYTY", 92, 0.001)])

    targets = extra_targets(pep)

    assert len(targets) == 1
    assert targets.loc[0, "score"] == 92
    assert targets.loc[0, "prism_q"] == 0.001


def test_calibration_stratifies_by_peptide_length() -> None:
    targets = pd.DataFrame(
        {
            "peptide": ["AAAAAAAAA", "CCCCCCCCC", "DDDDDDDDDD", "EEEEEEEEEE"],
            "length": [9, 9, 10, 10],
            "score": [90.0, 60.0, 90.0, 60.0],
            "prism_q": [0.001, 0.001, 0.001, 0.001],
        }
    )
    # Only the length-9 stratum is reachable by the null; length 10 must stay unaffected.
    null_counts = {"CCCCCCCCC": 1_000}

    calibrated = calibrate(targets, null_counts, 1_000)

    by_peptide = calibrated.set_index("peptide")["permutation_q"]
    assert by_peptide["CCCCCCCCC"] > 0.5
    assert by_peptide["EEEEEEEEEE"] < 0.01
