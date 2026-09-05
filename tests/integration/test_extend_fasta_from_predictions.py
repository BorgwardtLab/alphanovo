import gzip
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from alphanovo.cli.extend_fasta import app
from alphanovo.utils.anchor_bag_matcher import is_searchable_pattern

runner = CliRunner()


def write_fasta(path: Path, entries: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for ident, sequence in entries.items():
            handle.write(f">{ident}\n{sequence}\n")


def write_predictions(path: Path, **columns: list) -> None:
    """Write one candidate per spectrum, so every row is judged on its own."""
    frame = pd.DataFrame(columns)
    frame["spec_idx"] = range(len(frame))
    frame.to_csv(path, index=False)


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


def novel_entries(entries: dict[str, str]) -> dict[str, str]:
    return {key: value for key, value in entries.items() if key.startswith("a|alphanovo_")}


@pytest.fixture
def extend_fasta_paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    return tmp_path / "reference.fasta", tmp_path / "predictions.csv", tmp_path / "extended.fasta"


def invoke_extend_fasta(
    predictions_path: Path,
    fasta_path: Path,
    output_path: Path,
    *,
    min_score: str | float,
    use_anchor_bags: bool,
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
    args.append("--use-anchor-bags" if use_anchor_bags else "--no-use-anchor-bags")
    if mass_equiv is not None:
        args.append("--mass-equiv" if mass_equiv else "--no-mass-equiv")

    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    return result


def test_extend_fasta_appends_only_novel_peptides(
    extend_fasta_paths: tuple[Path, Path, Path], test_peptide_with_k, test_peptide_acdil
) -> None:
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"sp|prot1": test_peptide_with_k, "sp|prot2": test_peptide_acdil})
    write_predictions(
        predictions_path,
        peptide_prediction_detokenized_unmodified=["peptidek", "EPTID", "TIDEK", "NEWPEP"],
        score=[0.92, 0.85, 0.82, 0.95],
    )

    invoke_extend_fasta(
        predictions_path, fasta_path, output_path, min_score="0.8", use_anchor_bags=False, mass_equiv=False
    )

    entries = read_fasta_entries(output_path)
    assert entries["sp|prot1"] == test_peptide_with_k
    assert entries["sp|prot2"] == test_peptide_acdil
    assert list(novel_entries(entries).values()) == ["NEWPEP"]
    assert len(entries) == 3


def test_extend_fasta_no_peptides_pass_filter(extend_fasta_paths: tuple[Path, Path, Path], test_peptide_with_k) -> None:
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"sp|prot1": test_peptide_with_k})
    write_predictions(
        predictions_path,
        peptide_prediction_detokenized_unmodified=[test_peptide_with_k, "EPTID"],
        score=[0.5, 0.4],
    )

    result = invoke_extend_fasta(
        predictions_path, fasta_path, output_path, min_score="0.8", use_anchor_bags=False, mass_equiv=False
    )

    assert read_fasta_entries(output_path) == {"sp|prot1": test_peptide_with_k}
    assert "selected=0" in result.output
    assert "appended=0" in result.output


class TestHasSearchableAnchor:
    """Tests for is_searchable_pattern function."""

    def test_anchor_longer_than_min_length(self):
        assert is_searchable_pattern("[AB]CDEFGH[IJ]") is True
        assert is_searchable_pattern("ABCDEFGH") is True

    def test_anchor_exactly_min_length(self):
        assert is_searchable_pattern("[AB]CDEF[GH]") is True
        assert is_searchable_pattern("ABCD") is True

    def test_no_anchor_long_enough(self):
        assert is_searchable_pattern("[ABC]DE[FGH]") is False
        assert is_searchable_pattern("[ABCDEFGH]") is False
        assert is_searchable_pattern("PE[IPT]DE") is False

    def test_all_bag_pattern(self):
        assert is_searchable_pattern("[PEPTIDE]") is False

    def test_short_anchors_only(self):
        assert is_searchable_pattern("AB[C]DE[F]GH") is False


class TestReferenceMatchingLayers:
    """Each spectrum is judged by its own candidates; matched spectra vanish, unmatched ones append."""

    def test_bag_match_discards_its_own_spectrum_only(self, extend_fasta_paths):
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"sp|prot1": "XYZABCDHGFEIJXYZ"})
        write_predictions(
            predictions_path,
            peptide_prediction_detokenized_unmodified=["ABCDEFGHIJ", "XXABCDEFGHIJXX"],
            score=[0.95, 0.95],
            sequence_with_bags=["ABCD[EFGH]IJ", "XXABCDEFGHIJXX"],
        )

        result = invoke_extend_fasta(predictions_path, fasta_path, output_path, min_score="0.9", use_anchor_bags=True)

        assert list(novel_entries(read_fasta_entries(output_path)).values()) == ["XXABCDEFGHIJXX"]
        assert "discarded_canonical=1" in result.output

    def test_neither_found_keeps_substring_and_superstring(self, extend_fasta_paths):
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"sp|prot1": "XYZUNRELATEDXYZ"})
        write_predictions(
            predictions_path,
            peptide_prediction_detokenized_unmodified=["ABCDEFGHIJ", "XXABCDEFGHIJXX"],
            score=[0.95, 0.95],
            sequence_with_bags=["ABCD[EFGH]IJ", "XXABCDEFGHIJXX"],
        )

        invoke_extend_fasta(predictions_path, fasta_path, output_path, min_score="0.9", use_anchor_bags=True)

        assert sorted(novel_entries(read_fasta_entries(output_path)).values()) == ["ABCDEFGHIJ", "XXABCDEFGHIJXX"]

    def test_exact_match_does_not_cover_unrelated_peptide(self, extend_fasta_paths):
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"sp|prot1": "XXABCDEFGHIJXX"})
        write_predictions(
            predictions_path,
            peptide_prediction_detokenized_unmodified=["ABCDEFGHIJ", "XXABCDEFGHIJXX", "TOTALLYNOVEL"],
            score=[0.95, 0.95, 0.95],
        )

        invoke_extend_fasta(
            predictions_path, fasta_path, output_path, min_score="0.9", use_anchor_bags=False, mass_equiv=False
        )

        assert list(novel_entries(read_fasta_entries(output_path)).values()) == ["TOTAIIYNOVEI"]

    def test_mass_equivalent_match_discards_spectrum(self, extend_fasta_paths):
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"sp|prot1": "XYZPEGGTIDEXYZ"})
        write_predictions(
            predictions_path,
            peptide_prediction_detokenized_unmodified=["PENTIDE"],
            score=[0.95],
        )

        result = invoke_extend_fasta(predictions_path, fasta_path, output_path, min_score="0.9", use_anchor_bags=False)

        assert novel_entries(read_fasta_entries(output_path)) == {}
        assert "mass_equiv=1 " in result.output

    @pytest.mark.parametrize(
        ("reference_peptide", "unmodified", "modified"),
        [
            ("PEPCGIDE", "PEPCIDE", "PEP[Carbamidomethyl@C]IDE"),
            ("ACGDGCE", "ACDCE", "A[Carbamidomethyl@C]D[Carbamidomethyl@C]E"),
            ("AGCDCGE", "ACDCE", "A[Carbamidomethyl@C]D[Carbamidomethyl@C]E"),
            ("PEPCGMIDE", "PEPCMIDE", "PEP[Carbamidomethyl@C][Oxidation@M]IDE"),
        ],
    )
    def test_cam_modification_counts_as_mass_equivalent(
        self, extend_fasta_paths, reference_peptide, unmodified, modified
    ):
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"sp|prot1": f"XYZ{reference_peptide}XYZ"})
        write_predictions(
            predictions_path,
            peptide_prediction_detokenized_unmodified=[unmodified],
            peptide_prediction_detokenized=[modified],
            score=[0.95],
        )

        result = invoke_extend_fasta(predictions_path, fasta_path, output_path, min_score="0.9", use_anchor_bags=False)

        assert novel_entries(read_fasta_entries(output_path)) == {}
        assert "mass_equiv=1 " in result.output

    def test_double_cam_without_mass_equivalent_reference_is_appended(self, extend_fasta_paths):
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"sp|prot1": "XYZACDGCEXYZ"})
        write_predictions(
            predictions_path,
            peptide_prediction_detokenized_unmodified=["ACDCE"],
            peptide_prediction_detokenized=["A[Carbamidomethyl@C]D[Carbamidomethyl@C]E"],
            score=[0.95],
        )

        result = invoke_extend_fasta(predictions_path, fasta_path, output_path, min_score="0.9", use_anchor_bags=False)

        assert list(novel_entries(read_fasta_entries(output_path)).values()) == ["ACDCE"]
        assert "mass_equiv=0 " in result.output
        assert "appended=1" in result.output

    def test_no_mass_equiv_disables_cam_modification(self, extend_fasta_paths):
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"sp|prot1": "XYZPEPCGIDEXYZ"})
        write_predictions(
            predictions_path,
            peptide_prediction_detokenized_unmodified=["PEPCIDE"],
            peptide_prediction_detokenized=["PEP[Carbamidomethyl@C]IDE"],
            score=[0.95],
        )

        result = invoke_extend_fasta(
            predictions_path, fasta_path, output_path, min_score="0.9", use_anchor_bags=False, mass_equiv=False
        )

        assert list(novel_entries(read_fasta_entries(output_path)).values()) == ["PEPCIDE"]
        assert "mass_equiv=" not in result.output


def test_extend_fasta_copies_gzipped_input_fasta(tmp_path):
    fasta_path = tmp_path / "reference.fasta.gz"
    with gzip.open(fasta_path, "wt", encoding="utf-8") as handle:
        handle.write(">sp|prot1\nPEPTIDEK\n")
    predictions_path = tmp_path / "predictions.csv"
    write_predictions(predictions_path, peptide_prediction_detokenized_unmodified=["NEWPEP"], score=[0.95])
    output_path = tmp_path / "extended.fasta"

    invoke_extend_fasta(
        predictions_path, fasta_path, output_path, min_score="0.9", use_anchor_bags=False, mass_equiv=False
    )

    entries = read_fasta_entries(output_path)
    assert entries["sp|prot1"] == "PEPTIDEK"
    assert list(novel_entries(entries).values()) == ["NEWPEP"]
