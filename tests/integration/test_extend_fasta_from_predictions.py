import gzip
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from alphanovo.cli.extend_fasta import _perform_fixed_mass_search, app
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.anchor_bag_matcher import is_searchable_pattern
from alphanovo.utils.fasta_mapping import parse_fasta

runner = CliRunner()


def prediction_tokens(sequence: str, replacements: dict[int, str] | None = None) -> list[int]:
    """Encode an unmodified prediction with the framing used by inference."""
    alphabet = Alphabet()
    replacements = replacements or {}
    residue_tokens = [alphabet.tok_to_idx[replacements.get(index, residue)] for index, residue in enumerate(sequence)]
    return [alphabet.cls_idx, *residue_tokens, alphabet.eos_idx]


def bag_pair(pattern: str) -> tuple[str, str]:
    """Build an unparsed (pattern, serialized tokens) pair for a test pattern."""
    return pattern, str(prediction_tokens(pattern.replace("[", "").replace("]", "")))


def write_fasta(path: Path, entries: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for ident, sequence in entries.items():
            handle.write(f">{ident}\n{sequence}\n")


def read_fasta_entries(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    current_id = None
    seq_parts: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped:
                continue
            if stripped.startswith(">"):
                if current_id is not None:
                    entries[current_id] = "".join(seq_parts)
                current_id = stripped[1:]
                seq_parts = []
            else:
                seq_parts.append(stripped)
        if current_id is not None:
            entries[current_id] = "".join(seq_parts)
    return entries


@pytest.fixture
def extend_fasta_paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    return tmp_path / "reference.fasta", tmp_path / "predictions.csv", tmp_path / "extended.fasta"


def invoke_extend_fasta(
    predictions_path: Path,
    fasta_path: Path,
    output_path: Path,
    *,
    min_score: str | float,
    use_fixed_mass: bool,
    mass_equiv: bool | None = None,
):
    args = [
        "--predictions",
        str(predictions_path),
        "--fasta",
        str(fasta_path),
        "--output-fasta",
        str(output_path),
        "--min-score",
        str(min_score),
    ]
    args.append("--use-fixed-mass" if use_fixed_mass else "--no-use-fixed-mass")
    if mass_equiv is not None:
        args.append("--mass-equiv" if mass_equiv else "--no-mass-equiv")

    result = runner.invoke(app, args)
    assert result.exit_code == 0
    return result


@pytest.mark.parametrize("min_score", [0.8])
def test_extend_fasta_appends_only_novel_peptides(
    extend_fasta_paths: tuple[Path, Path, Path], min_score: float, test_peptide_with_k, test_peptide_acdil
) -> None:
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"prot1": test_peptide_with_k, "prot2": test_peptide_acdil})

    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["peptidek", "EPTID", "TIDEK", "NEWPEP"],
            "score": [0.92, 0.85, 0.82, 0.95],
        }
    ).to_csv(predictions_path, index=False)

    invoke_extend_fasta(
        predictions_path,
        fasta_path,
        output_path,
        min_score=str(min_score),
        use_fixed_mass=False,
        mass_equiv=False,
    )

    entries = read_fasta_entries(output_path)
    assert entries["prot1"] == test_peptide_with_k
    assert entries["prot2"] == test_peptide_acdil
    novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}
    assert len(novel_entries) == 1
    assert next(iter(novel_entries.values())) == "NEWPEP"
    assert len(entries) == 3


def test_extend_fasta_no_peptides_pass_filter(extend_fasta_paths: tuple[Path, Path, Path], test_peptide_with_k) -> None:
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"prot1": test_peptide_with_k})

    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": [test_peptide_with_k, "EPTID"],
            "score": [0.5, 0.4],
        }
    ).to_csv(predictions_path, index=False)

    result = invoke_extend_fasta(
        predictions_path,
        fasta_path,
        output_path,
        min_score="0.8",
        use_fixed_mass=False,
        mass_equiv=False,
    )

    entries = read_fasta_entries(output_path)
    assert entries == {"prot1": test_peptide_with_k}

    assert "unique_after_filters=0" in result.stdout
    assert "appended=0" in result.stdout


def test_extend_fasta_drops_invalid_special_token_predictions(extend_fasta_paths) -> None:
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"prot1": "PEPTIDE"})
    alphabet = Alphabet()

    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["<mask>FLSTLEHHL"],
            "score": [0.95],
            "sequence_with_bags": ["[<>akms]FLSTLEHHL"],
            "peptide_prediction": [
                [
                    alphabet.cls_idx,
                    alphabet.mask_idx,
                    *(alphabet.tok_to_idx[residue] for residue in "FLSTLEHHL"),
                    alphabet.eos_idx,
                ]
            ],
        }
    ).to_csv(predictions_path, index=False)

    result = invoke_extend_fasta(
        predictions_path,
        fasta_path,
        output_path,
        min_score="0.9",
        use_fixed_mass=True,
        mass_equiv=False,
    )

    assert read_fasta_entries(output_path) == {"prot1": "PEPTIDE"}
    assert "invalid_dropped=1" in result.stdout
    assert "appended=0" in result.stdout


class TestHasSearchableAnchor:
    """Tests for is_searchable_pattern function."""

    def test_anchor_longer_than_min_length(self):
        """Pattern with anchor >= 4 should be searchable."""
        assert is_searchable_pattern("[AG]CDEFGH[IK]") is True  # "CDEFGH" is 6
        assert is_searchable_pattern("ACDEFGHI") is True  # Single anchor of 8

    def test_anchor_exactly_min_length(self):
        """Pattern with anchor == 4 should be searchable."""
        assert is_searchable_pattern("[AG]CDEF[HK]") is True  # "CDEF" is 4
        assert is_searchable_pattern("ACDE") is True  # Single anchor of 4

    def test_no_anchor_long_enough(self):
        """Pattern with all anchors < 4 should not be searchable."""
        assert is_searchable_pattern("[ACD]EF[GHI]") is False  # "EF" is only 2
        assert is_searchable_pattern("[ACDEFGHI]") is False  # No anchors at all
        assert is_searchable_pattern("PE[IPT]DE") is False  # "PE" is 2, "DE" is 2

    def test_all_bag_pattern(self):
        """Pattern that is entirely a bag should not be searchable."""
        assert is_searchable_pattern("[PEPTIDE]") is False

    def test_short_anchors_only(self):
        """Multiple short anchors should not be searchable."""
        assert is_searchable_pattern("AC[DE]FG[HI]KL") is False  # All anchors are 2


class TestSearchBeforeCollapse:
    """Tests for the 'search first, collapse after' behavior.

    These tests verify that bag patterns from original peptides are searched
    BEFORE collapsing, so that a substring's bag match correctly covers its
    superstring representative.
    """

    def test_substring_fixed_mass_match_covers_superstring(self, extend_fasta_paths):
        """When a substring matches via bag, its superstring should NOT be added.

        This is the key bug fix: previously, if PEPTACDEFG collapsed into
        WWPEPTACDEFGWW, only the superstring's bag was searched. Now we search
        the original's bag first.
        """
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "YYYPEPTCADEFGYYY"})

        pd.DataFrame(
            {
                "peptide_prediction_detokenized_unmodified": ["PEPTACDEFG", "WWPEPTACDEFGWW"],
                "score": [0.95, 0.95],
                "sequence_with_bags": ["PEPT[AC]DEFG", "WWPEPTACDEFGWW"],
                "peptide_prediction": [prediction_tokens("PEPTACDEFG"), prediction_tokens("WWPEPTACDEFGWW")],
            }
        ).to_csv(predictions_path, index=False)

        invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            min_score="0.9",
            use_fixed_mass=True,
            mass_equiv=False,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}

        # Key assertion: superstring should NOT be added because its substring matched via bag
        assert len(novel_entries) == 0, (
            f"Superstring should not be added when substring matches via bag. Got: {novel_entries}"
        )

    def test_neither_found_collapses_to_superstring(self, extend_fasta_paths):
        """When neither peptide is found, collapse to superstring and add it."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "YYYWYRMKYYY"})

        pd.DataFrame(
            {
                "peptide_prediction_detokenized_unmodified": ["PEPTACDEFG", "WWPEPTACDEFGWW"],
                "score": [0.95, 0.95],
                "sequence_with_bags": ["PEPT[AC]DEFG", "WWPEPTACDEFGWW"],
                "peptide_prediction": [prediction_tokens("PEPTACDEFG"), prediction_tokens("WWPEPTACDEFGWW")],
            }
        ).to_csv(predictions_path, index=False)

        invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            min_score="0.9",
            use_fixed_mass=True,
            mass_equiv=False,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}

        # Should add the superstring (collapsed)
        assert len(novel_entries) == 1
        assert next(iter(novel_entries.values())) == "WWPEPTACDEFGWW"

    def test_resolved_phospho_mass_maps_through_valid_bag_query(self, extend_fasta_paths):
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "PEPSATCDE"})

        pd.DataFrame(
            {
                "peptide_prediction_detokenized_unmodified": ["PEPSTACDE"],
                "score": [0.95],
                "sequence_with_bags": ["PEPS[TA]CDE"],
                "peptide_prediction": [prediction_tokens("PEPSTACDE", {3: "[Phospho@S]"})],
            }
        ).to_csv(predictions_path, index=False)

        result = invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            min_score="0.9",
            use_fixed_mass=True,
            mass_equiv=False,
        )

        entries = read_fasta_entries(output_path)
        assert {key: value for key, value in entries.items() if key.startswith("a|alphanovo_")} == {}
        assert "fixed_mass_match=1 (of 1 searched)" in result.stdout

    def test_fully_resolved_deamidation_uses_fixed_token_mass(self, extend_fasta_paths):
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "PEPDTIDE"})

        pd.DataFrame(
            {
                "peptide_prediction_detokenized_unmodified": ["PEPNTIDE"],
                "score": [0.95],
                "sequence_with_bags": ["PEPNTIDE"],
                "peptide_prediction": [prediction_tokens("PEPNTIDE", {3: "[Deamidated@N]"})],
            }
        ).to_csv(predictions_path, index=False)

        result = invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            min_score="0.9",
            use_fixed_mass=True,
            mass_equiv=False,
        )

        entries = read_fasta_entries(output_path)
        assert {key: value for key, value in entries.items() if key.startswith("a|alphanovo_")} == {}
        assert "fixed_mass_match=1 (of 1 searched)" in result.stdout

    def test_fully_resolved_modified_token_does_not_use_visible_letter_swap(self, extend_fasta_paths):
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "PEPGGTIDE"})

        pd.DataFrame(
            {
                "peptide_prediction_detokenized_unmodified": ["PEPNTIDE"],
                "score": [0.95],
                "sequence_with_bags": ["PEPNTIDE"],
                "peptide_prediction": [prediction_tokens("PEPNTIDE", {3: "[Deamidated@N]"})],
            }
        ).to_csv(predictions_path, index=False)

        result = invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            min_score="0.9",
            use_fixed_mass=True,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {key: value for key, value in entries.items() if key.startswith("a|alphanovo_")}
        assert set(novel_entries.values()) == {"PEPNTIDE"}
        assert "fixed_mass_match=0 (of 1 searched)" in result.stdout
        assert "mass_equiv=0" in result.stdout

    def test_exact_match_of_substring_covers_superstring(self, extend_fasta_paths):
        """When a substring is found exactly, its superstring should NOT be added."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "XYZABCDEFGHIJXYZ"})

        pd.DataFrame(
            {
                "peptide_prediction_detokenized_unmodified": ["ABCDEFGHIJ", "XXABCDEFGHIJXX"],
                "score": [0.95, 0.95],
            }
        ).to_csv(predictions_path, index=False)

        invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            min_score="0.9",
            use_fixed_mass=False,
            mass_equiv=False,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}

        assert len(novel_entries) == 0

    def test_superstring_found_does_not_cover_unrelated_peptide(self, extend_fasta_paths):
        """Finding a superstring does NOT cover unrelated peptides."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "XXABCDEFGHIJXX"})

        pd.DataFrame(
            {
                "peptide_prediction_detokenized_unmodified": [
                    "ABCDEFGHIJ",
                    "XXABCDEFGHIJXX",
                    "TOTALLYNOVEL",
                ],
                "score": [0.95, 0.95, 0.95],
            }
        ).to_csv(predictions_path, index=False)

        invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            min_score="0.9",
            use_fixed_mass=False,
            mass_equiv=False,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}

        # Only the unrelated peptide should be added (I/L normalized)
        assert len(novel_entries) == 1
        assert next(iter(novel_entries.values())) == "TOTAIIYNOVEI"

    def test_mass_equivalent_substring_match_covers_superstring(self, extend_fasta_paths):
        """Mass-equivalent matches from originals should cover collapsed representatives."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "XYZPEGGTIDEXYZ"})

        pd.DataFrame(
            {
                "peptide_prediction_detokenized_unmodified": ["PENTIDE", "XXPENTIDEXX"],
                "score": [0.95, 0.95],
            }
        ).to_csv(predictions_path, index=False)

        result = invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            min_score="0.9",
            use_fixed_mass=False,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}
        assert novel_entries == {}

        assert "mass_equiv=1" in result.stdout

    @pytest.mark.parametrize(
        ("reference_peptide", "unmodified", "modified"),
        [
            ("PEPCGIDE", "PEPCIDE", "PEP[Carbamidomethyl@C]IDE"),
            ("ACGDGCE", "ACDCE", "A[Carbamidomethyl@C]D[Carbamidomethyl@C]E"),
            ("AGCDCGE", "ACDCE", "A[Carbamidomethyl@C]D[Carbamidomethyl@C]E"),
        ],
    )
    def test_cam_modification_counts_as_mass_equivalent(
        self, extend_fasta_paths, reference_peptide, unmodified, modified
    ):
        """CAM-modified cysteine variants should be handled by mass equivalence."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": f"XYZ{reference_peptide}XYZ"})

        pd.DataFrame(
            {
                "peptide_prediction_detokenized_unmodified": [unmodified],
                "peptide_prediction_detokenized": [modified],
                "score": [0.95],
            }
        ).to_csv(predictions_path, index=False)

        result = invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            min_score="0.9",
            use_fixed_mass=False,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}
        assert novel_entries == {}

        assert "mass_equiv=1" in result.stdout

    def test_modified_token_blocks_letter_swap_variants(self, extend_fasta_paths):
        """A deamidated N (mass of D) must not be explained by the visible-letter N->GG swap."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "XYZPEPGGTIDEXYZ"})

        pd.DataFrame(
            {
                "peptide_prediction_detokenized_unmodified": ["PEPNTIDE"],
                "peptide_prediction_detokenized": ["PEP[Deamidated@N]TIDE"],
                "score": [0.95],
            }
        ).to_csv(predictions_path, index=False)

        result = invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            min_score="0.9",
            use_fixed_mass=False,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}
        assert len(novel_entries) == 1
        assert next(iter(novel_entries.values())) == "PEPNTIDE"
        assert "mass_equiv=0" in result.stdout

    def test_unmodified_row_keeps_letter_swap_variants(self, extend_fasta_paths):
        """A truly unmodified N prediction is still explained by the N->GG swap."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "XYZPEPGGTIDEXYZ"})

        pd.DataFrame(
            {
                "peptide_prediction_detokenized_unmodified": ["PEPNTIDE"],
                "peptide_prediction_detokenized": ["PEPNTIDE"],
                "score": [0.95],
            }
        ).to_csv(predictions_path, index=False)

        result = invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            min_score="0.9",
            use_fixed_mass=False,
        )

        entries = read_fasta_entries(output_path)
        assert {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")} == {}
        assert "mass_equiv=1" in result.stdout

    @pytest.mark.parametrize(
        ("reference_peptide", "unmodified", "modified"),
        [
            ("PEPCGNTIDE", "PEPCNTIDE", "PEP[Carbamidomethyl@C][Deamidated@N]TIDE"),
            ("PEPCGMIDE", "PEPCMIDE", "PEP[Carbamidomethyl@C][Oxidation@M]IDE"),
        ],
    )
    def test_cam_with_other_modifications_blocks_cam_variants(
        self, extend_fasta_paths, reference_peptide, unmodified, modified
    ):
        """CAM variants restore other modified tokens to canonical residues, dropping
        their mass deltas, so mixed-modification predictions stay novel."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": f"XYZ{reference_peptide}XYZ"})

        pd.DataFrame(
            {
                "peptide_prediction_detokenized_unmodified": [unmodified],
                "peptide_prediction_detokenized": [modified],
                "score": [0.95],
            }
        ).to_csv(predictions_path, index=False)

        result = invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            min_score="0.9",
            use_fixed_mass=False,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}
        assert len(novel_entries) == 1
        assert "mass_equiv=0" in result.stdout

    def test_double_cam_without_mass_equivalent_reference_is_appended(self, extend_fasta_paths):
        """Double-CAM predictions should stay novel without a valid mass-equivalent reference."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "XYZACDGCEXYZ"})

        pd.DataFrame(
            {
                "peptide_prediction_detokenized_unmodified": ["ACDCE"],
                "peptide_prediction_detokenized": ["A[Carbamidomethyl@C]D[Carbamidomethyl@C]E"],
                "score": [0.95],
            }
        ).to_csv(predictions_path, index=False)

        result = invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            min_score="0.9",
            use_fixed_mass=False,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}
        assert len(novel_entries) == 1
        assert next(iter(novel_entries.values())) == "ACDCE"

        assert "mass_equiv=0" in result.stdout
        assert "appended=1" in result.stdout

    def test_tokens_without_detokenized_column_use_fixed_mass_equivalence(self, extend_fasta_paths):
        """Token masses explain reference-side equivalences without detokenized strings."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "XYZPEGGTIDEXYZ"})

        pd.DataFrame(
            {
                "peptide_prediction_detokenized_unmodified": ["PENTIDE"],
                "score": [0.95],
                "sequence_with_bags": ["PENTIDE"],
                "peptide_prediction": [prediction_tokens("PENTIDE")],
            }
        ).to_csv(predictions_path, index=False)

        result = invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            min_score="0.9",
            use_fixed_mass=True,
        )

        entries = read_fasta_entries(output_path)
        assert {key: value for key, value in entries.items() if key.startswith("a|alphanovo_")} == {}
        assert "fixed_mass_match=1 (of 1 searched)" in result.stdout
        assert "mass_equiv=0" in result.stdout

    def test_no_mass_equiv_disables_cam_modification(self, extend_fasta_paths):
        """Disabling mass equivalence should also disable CAM-derived variants."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "XYZPEPCGIDEXYZ"})

        pd.DataFrame(
            {
                "peptide_prediction_detokenized_unmodified": ["PEPCIDE"],
                "peptide_prediction_detokenized": ["PEP[Carbamidomethyl@C]IDE"],
                "score": [0.95],
            }
        ).to_csv(predictions_path, index=False)

        result = invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            min_score="0.9",
            use_fixed_mass=False,
            mass_equiv=False,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}
        assert len(novel_entries) == 1
        assert next(iter(novel_entries.values())) == "PEPCIDE"

        assert "mass_equiv=0" in result.stdout


def test_extend_fasta_copies_gzipped_input_fasta(tmp_path):
    """A gzipped input FASTA should be copied into a plain text augmented FASTA."""
    fasta_path = tmp_path / "reference.fasta.gz"
    with gzip.open(fasta_path, "wt", encoding="utf-8") as handle:
        handle.write(">prot1\nPEPTIDEK\n")

    predictions_path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": ["NEWPEP"],
            "score": [0.95],
        }
    ).to_csv(predictions_path, index=False)

    output_path = tmp_path / "extended.fasta"

    invoke_extend_fasta(
        predictions_path,
        fasta_path,
        output_path,
        min_score="0.9",
        use_fixed_mass=False,
        mass_equiv=False,
    )

    entries = read_fasta_entries(output_path)
    assert entries["prot1"] == "PEPTIDEK"
    novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}
    assert len(novel_entries) == 1
    assert next(iter(novel_entries.values())) == "NEWPEP"


class TestPerformFixedMassSearch:
    """Tests for _perform_fixed_mass_search with unsearchable tracking."""

    def test_returns_unsearchable_peptides(self, tmp_path):
        """Peptides with no anchor >= 4 should be marked as unsearchable."""
        fasta_path = tmp_path / "test.fasta"
        write_fasta(fasta_path, {"prot1": "XYZPEPTIDEXYZ"})
        fasta = parse_fasta(fasta_path)

        not_found_exact = {"PEPTIDE", "SHORT"}
        peptide_to_mass_queries = {
            "PEPTIDE": {bag_pair("PE[IPT]DE")},  # Has no anchor >= 4
            "SHORT": {bag_pair("[PEPTIDE]")},  # All bag, no anchors
        }

        _, unsearchable, searched = _perform_fixed_mass_search(
            not_found_exact, peptide_to_mass_queries, fasta, workers=1
        )

        assert "PEPTIDE" in unsearchable  # No anchor >= 4
        assert "SHORT" in unsearchable  # No anchors at all
        assert searched == 0  # Nothing was actually searched

    def test_searchable_pattern_not_in_unsearchable(self, tmp_path):
        """Peptides with anchor >= 4 should be searched, not marked unsearchable."""
        fasta_path = tmp_path / "test.fasta"
        write_fasta(fasta_path, {"prot1": "XYZLONGANCHORXYZ"})
        fasta = parse_fasta(fasta_path)

        not_found_exact = {"TESTPEPTIDE"}
        peptide_to_mass_queries = {
            "TESTPEPTIDE": {bag_pair("[AC]PEPTIDE[DG]")},
        }

        _, unsearchable, searched = _perform_fixed_mass_search(
            not_found_exact, peptide_to_mass_queries, fasta, workers=1
        )

        assert "TESTPEPTIDE" not in unsearchable
        assert searched == 1

    def test_mixed_searchable_and_unsearchable(self, tmp_path):
        """Mix of searchable and unsearchable patterns."""
        fasta_path = tmp_path / "test.fasta"
        write_fasta(fasta_path, {"prot1": "XYZLONGANCHORXYZ"})
        fasta = parse_fasta(fasta_path)

        not_found_exact = {"SEARCHABLE", "UNSEARCHABLE"}
        peptide_to_mass_queries = {
            "SEARCHABLE": {bag_pair("[AC]PEPTIDE[DG]")},
            "UNSEARCHABLE": {bag_pair("[ACD]EF[GHI]")},
        }

        _, unsearchable, searched = _perform_fixed_mass_search(
            not_found_exact, peptide_to_mass_queries, fasta, workers=1
        )

        assert "UNSEARCHABLE" in unsearchable
        assert "SEARCHABLE" not in unsearchable
        assert searched == 1

    def test_heavy_query_peptide_is_excluded_as_unsearchable(self, tmp_path, monkeypatch):
        """A query skipped for memory safety must not fall through to novelty."""
        fasta_path = tmp_path / "test.fasta"
        write_fasta(fasta_path, {"prot1": "ACPEPTIDEDG"})
        fasta = parse_fasta(fasta_path)
        monkeypatch.setattr("alphanovo.cli.extend_fasta.HEAVY_QUERY_VARIANT_LIMIT", 0)

        found, unsearchable, searched = _perform_fixed_mass_search(
            {"ACPEPTIDEDG"},
            {"ACPEPTIDEDG": {bag_pair("[AC]PEPTIDE[DG]")}},
            fasta,
            workers=1,
        )

        assert found == set()
        assert unsearchable == {"ACPEPTIDEDG"}
        assert searched == 0

    def test_zero_seed_query_peptide_is_excluded_as_unsearchable(self, tmp_path, monkeypatch):
        """A query with no usable seed must not fall through to novelty."""
        fasta_path = tmp_path / "test.fasta"
        write_fasta(fasta_path, {"prot1": "ACPEPTIDEDG"})
        fasta = parse_fasta(fasta_path)
        monkeypatch.setattr("alphanovo.cli.extend_fasta.query_seed_variant_bound", lambda query: 0)

        found, unsearchable, searched = _perform_fixed_mass_search(
            {"ACPEPTIDEDG"},
            {"ACPEPTIDEDG": {bag_pair("[AC]PEPTIDE[DG]")}},
            fasta,
            workers=1,
        )

        assert found == set()
        assert unsearchable == {"ACPEPTIDEDG"}
        assert searched == 0
