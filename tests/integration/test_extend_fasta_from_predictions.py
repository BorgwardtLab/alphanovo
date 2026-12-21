import gzip
import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from alphanovo.cli import main
from alphanovo.cli.extend_fasta import app, extend_fasta
from alphanovo.utils.anchor_bag_matcher import is_searchable_pattern
from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.reference_matching import FilterOptions, perform_anchor_bag_search

runner = CliRunner()


def write_fasta(path: Path, entries: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for ident, sequence in entries.items():
            handle.write(f">{ident}\n{sequence}\n")


def write_predictions(path: Path, columns: dict[str, list]) -> None:
    """Write predictions, each unmodified prediction standing for its own detokenized prediction unless given."""
    frame = pd.DataFrame(columns)
    if "peptide_prediction_detokenized" not in frame:
        frame["peptide_prediction_detokenized"] = frame["peptide_prediction_detokenized_unmodified"].str.upper()
    if "uncalibrated_score" not in frame:
        frame["uncalibrated_score"] = frame["calibrated_score"]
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


@pytest.fixture
def extend_fasta_paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    return tmp_path / "reference.fasta", tmp_path / "predictions.csv", tmp_path / "extended.fasta"


def invoke_extend_fasta(
    predictions_path: Path,
    fasta_path: Path,
    output_path: Path,
    *,
    score_min: str | float,
    use_anchor_bags: bool,
    mass_equiv: bool | None = None,
    carbamidomethyl_amines: bool | None = None,
    log_file: Path | None = None,
):
    args = [
        "--predictions",
        str(predictions_path),
        "--fasta",
        str(fasta_path),
        "--output-fasta",
        str(output_path),
        "--score-min",
        str(score_min),
    ]
    args.append("--use-anchor-bags" if use_anchor_bags else "--no-use-anchor-bags")
    if mass_equiv is not None:
        args.append("--mass-equiv" if mass_equiv else "--no-mass-equiv")
    if carbamidomethyl_amines is not None:
        args.append("--carbamidomethyl-amines" if carbamidomethyl_amines else "--no-carbamidomethyl-amines")
    if log_file is not None:
        args.extend(["--log-file", str(log_file)])

    result = runner.invoke(app, args)
    assert result.exit_code == 0
    return result


@pytest.mark.parametrize("score_min", [0.8])
def test_extend_fasta_appends_only_novel_peptides(
    extend_fasta_paths: tuple[Path, Path, Path], score_min: float, test_peptide_with_k, test_peptide_acdil
) -> None:
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"prot1": test_peptide_with_k, "prot2": test_peptide_acdil})

    write_predictions(
        predictions_path,
        {
            "peptide_prediction_detokenized_unmodified": ["peptidek", "EPTID", "TIDEK", "NEWPEP"],
            "calibrated_score": [0.92, 0.85, 0.82, 0.95],
        },
    )

    invoke_extend_fasta(
        predictions_path,
        fasta_path,
        output_path,
        score_min=str(score_min),
        use_anchor_bags=False,
        mass_equiv=False,
    )

    entries = read_fasta_entries(output_path)
    assert entries["prot1"] == test_peptide_with_k
    assert entries["prot2"] == test_peptide_acdil
    novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}
    assert len(novel_entries) == 1
    assert next(iter(novel_entries.values())) == "NEWPEP"
    assert len(entries) == 3


def test_peptides_reaching_only_noncanonical_entries_are_appended_in_reference_spelling(extend_fasta_paths) -> None:
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"sp|P1|A_HUMAN": "MKPEPTLDEK", "orf_1": "GGKWAILNGKGG", "orf_2": "RRWAILNGKRR"})
    write_predictions(
        predictions_path,
        {
            "peptide_prediction_detokenized_unmodified": ["PEPTIDE", "WALLNGK", "NEWPEPK", "KKNEWK"],
            "calibrated_score": [0.9] * 4,
            "sequence_with_bags": ["PEPTIDE", "WA[LL]NGK", "NEW[EP]PK", "KKNEWK"],
        },
    )
    options = FilterOptions(
        score_min=0.5,
        use_anchor_bags=False,
        use_mass_equiv=False,
        require_full_coverage=True,
        canonical_prefixes=("sp|",),
    )
    extend_fasta([str(predictions_path)], [fasta_path], output_path, options)
    appended = {
        header.split()[0]: sequence
        for header, sequence in read_fasta_entries(output_path).items()
        if header[:2] == "a|"
    }
    assert appended == {"a|alphanovo_1|alphanovo_1": "KKNEWK", "a|alphanovo_nc_1|alphanovo_nc_1": "WAILNGK"}
    manifest = json.loads(output_path.with_suffix(".extend_manifest.json").read_text())
    assert manifest["alphanovo_nc_1"] | {"samples": []} == {
        "class": "noncanonical",
        "sequence": "WAILNGK",
        "predicted_sequences": ["WALLNGK"],
        "matched_protein": "orf_1",
        "noncanonical_proteins": ["orf_1", "orf_2"],
        "forms": [{"mods": "", "mod_sites": ""}],
        "samples": [],
    }
    assert manifest["alphanovo_1"]["class"] == "novel"


GLN_PYRO = "Gln->pyro-Glu@Q^Any_N-term"
GLU_PYRO = "Glu->pyro-Glu@E^Any_N-term"
PYRO_Q = f"[{GLN_PYRO}]"


@pytest.mark.parametrize(
    ("prediction", "bags", "noncanonical_window", "appended", "forms"),
    [
        (
            f"{PYRO_Q}GSGEGDFIAEGGGVR",
            "QGSGEGDFIAEGGGVR",
            "QGSGEGDFIAEGGGVR",
            ("alphanovo_nc_1", "QGSGEGDFIAEGGGVR"),
            [{"mods": GLN_PYRO, "mod_sites": "1"}],
        ),
        (
            f"{PYRO_Q}GSGEGDFIAEGGGVR",
            "QGSGEGDFIAEGGGVR",
            "EGSGEGDFIAEGGGVR",
            ("alphanovo_nc_1", "EGSGEGDFIAEGGGVR"),
            [{"mods": GLU_PYRO, "mod_sites": "1"}],
        ),
        (
            f"{PYRO_Q}GSGEGDFIAEGGGVR",
            "QGSGEGDFIAEGGGVR",
            "AGGSGEGDFIAEGGGVR",
            ("alphanovo_1", "QGSGEGDFIAEGGGVR"),
            None,
        ),
        (f"{PYRO_Q}GSGEGDFIAEGGGVR", "QGSGEGDFIAEGGGVR", "ADSGEGDFIAEGGGVR", ("alphanovo_1", "QGSGEGDFIAEGGGVR"), None),
        (
            f"{PYRO_Q}WHYPTIDEK",
            "Q[WHY]PTIDEK",
            "QYHWPTIDEK",
            ("alphanovo_nc_1", "QYHWPTIDEK"),
            [{"mods": GLN_PYRO, "mod_sites": "1"}],
        ),
        (f"{PYRO_Q}WHYPTIDEK", "[QW]HYPTIDEK", "WQHYPTIDEK", ("alphanovo_1", "QWHYPTIDEK"), None),
    ],
)
def test_noncanonical_match_needs_a_spelling_the_predicted_form_fits(
    extend_fasta_paths,
    prediction: str,
    bags: str,
    noncanonical_window: str,
    appended: tuple[str, str],
    forms: list[dict[str, str]] | None,
) -> None:
    """A pyroglutamate prediction matches a noncanonical window only when the window starts with Q or E.

    The manifest lists the predicted form placed on the window's spelling.
    """
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"sp|P1|A_HUMAN": "MKPEPTLDEK", "orf_1": f"GGK{noncanonical_window}KK"})
    write_predictions(
        predictions_path,
        {
            "peptide_prediction_detokenized_unmodified": [prediction.replace(PYRO_Q, "Q")],
            "peptide_prediction_detokenized": [prediction],
            "sequence_with_bags": [bags],
            "calibrated_score": [0.9],
        },
    )
    extend_fasta(
        [str(predictions_path)], [fasta_path], output_path, FilterOptions(score_min=0.5, canonical_prefixes=("sp|",))
    )
    name, sequence = appended
    assert {
        header.split()[0]: entry for header, entry in read_fasta_entries(output_path).items() if header[:2] == "a|"
    } == {f"a|{name}|{name}": sequence}
    manifest = json.loads(output_path.with_suffix(".extend_manifest.json").read_text())
    assert manifest[name].get("forms") == forms


def test_coverage_requirement_keeps_bag_spellings_as_reference_explanations(extend_fasta_paths) -> None:
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"prot1": "MKAAWQMFYHPTIDEKAAGG"})
    write_predictions(
        predictions_path,
        {
            "peptide_prediction_detokenized_unmodified": ["WQHYFMPTIDEK"] * 2,
            "calibrated_score": [0.9] * 2,
            "sequence_with_bags": ["WQHYFMPTIDEK", "WQ[HYFM]PTIDEK"],
        },
    )
    options = FilterOptions(score_min=0.5, use_mass_equiv=False, require_full_coverage=True)
    extend_fasta([str(predictions_path)], [fasta_path], output_path, options)
    assert read_fasta_entries(output_path) == {"prot1": "MKAAWQMFYHPTIDEKAAGG"}


@pytest.mark.parametrize(("carbamidomethyl_amines", "appended"), [(True, ["AAGPTIDER"]), (False, None)])
def test_carbamidomethyl_amine_rule_keeps_reference_peptides_with_an_added_glycine_out(
    extend_fasta_paths, carbamidomethyl_amines, appended
) -> None:
    """Only a glycine at the start or beside a lysine or histidine is read as carbamidomethyl."""
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"prot1": "MKAAPTIDERWWPEKTHDER"})
    predictions = ["GAAPTIDER", "WWPEGKTHDER", "WWPEKTHGDER", "AAGPTIDER"]
    write_predictions(
        predictions_path,
        {"peptide_prediction_detokenized_unmodified": predictions, "calibrated_score": [0.9] * len(predictions)},
    )
    options = FilterOptions(score_min=0.5, use_anchor_bags=False, carbamidomethyl_amines=carbamidomethyl_amines)
    extend_fasta([str(predictions_path)], [fasta_path], output_path, options)
    entries = read_fasta_entries(output_path)
    assert sorted(sequence for name, sequence in entries.items() if name != "prot1") == sorted(appended or predictions)


def test_reference_forms_list_library_forms_and_keep_left_out_peptides_as_reference(extend_fasta_paths) -> None:
    """A form whose modification neither the library writes nor a reading explains is not listed."""
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"prot1": "MKEFTPPVQAAYQKWWPEKTHDERSPEPTIDEKAA"})
    write_predictions(
        predictions_path,
        {
            "peptide_prediction_detokenized_unmodified": ["QFTPPVQAAYQK", "WWPEGKTHDER", "SPEPTIDEK", "NEWPEPK"],
            "peptide_prediction_detokenized": [
                f"{PYRO_Q}FTPPVQAAYQK",
                "WWPEGKTHDER",
                "[Phospho@S]PEPTIDEK",
                "NEWPEPK",
            ],
            "calibrated_score": [0.9] * 4,
        },
    )
    result = extend_fasta(
        [str(predictions_path)], [fasta_path], output_path, FilterOptions(score_min=0.5, use_anchor_bags=False)
    )
    forms = pd.read_csv(output_path.with_suffix(".reference_forms.tsv"), sep="\t", dtype=str, keep_default_na=False)
    assert forms.to_dict("records") == [
        {
            "sequence": "EFTPPVQAAYQK",
            "mods": GLU_PYRO,
            "mod_sites": "1",
            "peptide_prediction_detokenized": f"{PYRO_Q}FTPPVQAAYQK",
        },
        {
            "sequence": "WWPEKTHDER",
            "mods": "Carbamidomethyl@K",
            "mod_sites": "5",
            "peptide_prediction_detokenized": "WWPEGKTHDER",
        },
    ]
    assert result.stats.reference_forms_left_out == 1
    assert [sequence for name, sequence in read_fasta_entries(output_path).items() if name != "prot1"] == ["NEWPEPK"]


@pytest.mark.parametrize(("score_min", "appended"), [(0.9, ["PEPTIDEK"]), (None, ["PEPTIDEK", "NEWPEPK"])])
def test_score_cutoff_reads_the_calibrated_score(
    extend_fasta_paths: tuple[Path, Path, Path], score_min: float | None, appended: list[str]
) -> None:
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"prot1": "AAAAAKGGGGGR"})
    write_predictions(
        predictions_path,
        {
            "peptide_prediction_detokenized_unmodified": ["PEPTIDEK", "NEWPEPK"],
            "uncalibrated_score": [0.5, 0.99],
            "calibrated_score": [0.95, 0.4],
        },
    )

    options = FilterOptions(score_min=score_min, use_anchor_bags=False)
    extend_fasta([str(predictions_path)], [fasta_path], output_path, options)

    entries = read_fasta_entries(output_path)
    assert [sequence for name, sequence in entries.items() if name.startswith("a|alphanovo_")] == appended


def test_appended_peptide_keeps_the_spelling_with_the_highest_decoder_score(
    extend_fasta_paths: tuple[Path, Path, Path],
) -> None:
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"prot1": "AAAAAKGGGGGR"})
    write_predictions(
        predictions_path,
        {
            "peptide_prediction_detokenized_unmodified": ["TQHHEIYK", "TQHHELYK", "TQHHELYK"],
            "uncalibrated_score": [0.94, 0.88, 0.95],
            "calibrated_score": [0.99, 0.98, 0.98],
        },
    )

    result = extend_fasta(
        [str(predictions_path)], [fasta_path], output_path, FilterOptions(score_min=0.9, use_anchor_bags=False)
    )

    assert result.novel_peptides == ["TQHHEIYK"]
    entries = read_fasta_entries(output_path)
    assert [sequence for name, sequence in entries.items() if name.startswith("a|alphanovo_")] == ["TQHHELYK"]
    manifest = json.loads(output_path.with_suffix(".extend_manifest.json").read_text())
    assert manifest["alphanovo_1"]["predicted_sequences"] == ["TQHHELYK", "TQHHEIYK"]


def test_score_cutoff_rejects_predictions_without_a_calibrated_score(
    extend_fasta_paths: tuple[Path, Path, Path],
) -> None:
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"prot1": "AAAAAKGGGGGR"})
    write_predictions(
        predictions_path,
        {"peptide_prediction_detokenized_unmodified": ["PEPTIDEK"], "uncalibrated_score": [0.99]},
    )

    options = FilterOptions(score_min=0.9, use_anchor_bags=False)
    with pytest.raises(ValueError, match=r"predictions\.csv has no calibrated_score column"):
        extend_fasta([str(predictions_path)], [fasta_path], output_path, options)
    assert not output_path.exists()


def test_retained_predictions_need_a_decoder_score(extend_fasta_paths: tuple[Path, Path, Path]) -> None:
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"prot1": "AAAAAKGGGGGR"})
    columns = {
        "peptide_prediction_detokenized_unmodified": ["TQHHELYK", "TQHHEIYK"],
        "calibrated_score": [0.95, 0.95],
        "uncalibrated_score": [0.8, None],
    }
    write_predictions(predictions_path, columns)
    options = FilterOptions(score_min=0.9, use_anchor_bags=False)
    with pytest.raises(ValueError, match=r"1 predictions in .*predictions\.csv have no uncalibrated_score"):
        extend_fasta([str(predictions_path)], [fasta_path], output_path, options)
    assert not output_path.exists()

    write_predictions(predictions_path, columns | {"calibrated_score": [0.95, 0.1]})
    extend_fasta([str(predictions_path)], [fasta_path], output_path, options)
    assert "TQHHELYK" in read_fasta_entries(output_path).values()


def test_extend_fasta_no_peptides_pass_filter(extend_fasta_paths: tuple[Path, Path, Path], test_peptide_with_k) -> None:
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"prot1": test_peptide_with_k})

    write_predictions(
        predictions_path,
        {
            "peptide_prediction_detokenized_unmodified": [test_peptide_with_k, "EPTID"],
            "calibrated_score": [0.5, 0.4],
        },
    )

    result = invoke_extend_fasta(
        predictions_path,
        fasta_path,
        output_path,
        score_min="0.8",
        use_anchor_bags=False,
        mass_equiv=False,
    )

    entries = read_fasta_entries(output_path)
    assert entries == {"prot1": test_peptide_with_k}

    assert "peptide_count_unique=0" in result.stdout
    assert "appended=0" in result.stdout


def test_extend_fasta_writes_requested_log_file(extend_fasta_paths: tuple[Path, Path, Path], tmp_path: Path) -> None:
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"prot1": "PEPTIDE"})
    write_predictions(
        predictions_path,
        {
            "peptide_prediction_detokenized_unmodified": ["NOVELPEP"],
            "calibrated_score": [0.95],
        },
    )
    log_path = tmp_path / "logs" / "custom.log"
    log_path.parent.mkdir()

    invoke_extend_fasta(
        predictions_path,
        fasta_path,
        output_path,
        score_min="0.9",
        use_anchor_bags=False,
        mass_equiv=False,
        log_file=log_path,
    )

    assert "Wrote augmented FASTA" in log_path.read_text(encoding="utf-8")
    assert not output_path.with_suffix(".extend_fasta.log").exists()


class TestHasSearchableAnchor:
    """Tests for is_searchable_pattern function."""

    def test_anchor_longer_than_min_length(self):
        """Pattern with anchor >= 4 should be searchable."""
        assert is_searchable_pattern("[AB]CDEFGH[IJ]") is True  # "CDEFGH" is 6
        assert is_searchable_pattern("ABCDEFGH") is True  # Single anchor of 8

    def test_anchor_exactly_min_length(self):
        """Pattern with anchor == 4 should be searchable."""
        assert is_searchable_pattern("[AB]CDEF[GH]") is True  # "CDEF" is 4
        assert is_searchable_pattern("ABCD") is True  # Single anchor of 4

    def test_no_anchor_long_enough(self):
        """Pattern with all anchors < 4 should not be searchable."""
        assert is_searchable_pattern("[ABC]DE[FGH]") is False  # "DE" is only 2
        assert is_searchable_pattern("[ABCDEFGH]") is False  # No anchors at all
        assert is_searchable_pattern("PE[IPT]DE") is False  # "PE" is 2, "DE" is 2

    def test_all_bag_pattern(self):
        """Pattern that is entirely a bag should not be searchable."""
        assert is_searchable_pattern("[PEPTIDE]") is False

    def test_short_anchors_only(self):
        """Multiple short anchors should not be searchable."""
        assert is_searchable_pattern("AB[C]DE[F]GH") is False  # All anchors are 2


class TestIndependentPeptideFiltering:
    """Overlapping predictions are filtered independently against the reference."""

    @pytest.mark.parametrize("reverse", [False, True])
    def test_repeated_peptide_searches_every_observed_bag(self, extend_fasta_paths, reverse):
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "XXXACDEFHGIXXX"})
        bags = ["ACDEF[GH]I", "ACDEFGHI"]
        if reverse:
            bags.reverse()
        write_predictions(
            predictions_path,
            {
                "peptide_prediction_detokenized_unmodified": ["ACDEFGHI"] * 2,
                "sequence_with_bags": bags,
                "calibrated_score": [0.95] * 2,
            },
        )

        invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            score_min="0.9",
            use_anchor_bags=True,
            mass_equiv=False,
        )

        assert read_fasta_entries(output_path) == {"prot1": "XXXACDEFHGIXXX"}

    @pytest.mark.parametrize("pooled", [False, True])
    def test_overlapping_peptides_keep_independent_samples(self, extend_fasta_paths, pooled):
        """Samples come from each file's name, or from each row's acquisition in a pooled file."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "AAAAAKGGGGGR"})
        frames = {
            sample: pd.DataFrame(
                {
                    "peptide_prediction_detokenized_unmodified": peptides,
                    "peptide_prediction_detokenized": peptides,
                    "uncalibrated_score": [0.95] * len(peptides),
                    "calibrated_score": [0.95] * len(peptides),
                    "raw_name": f"20251126_OA3_Eno03_16p3min_MW_DDA_HumanP1_{sample}",
                }
            )
            for sample, peptides in (("A1", ["PEPTIDEK", "PEPTIDEK"]), ("B2", ["MPEPTIDEK"]), ("C3", ["PEPTLDEK"]))
        }
        if pooled:
            paths = [predictions_path.with_name("accepted_predictions.csv")]
            pd.concat(frames.values()).to_csv(paths[0], index=False)
        else:
            paths = [predictions_path.with_name(f"sample_{sample}_predictions.csv") for sample in frames]
            for path, frame in zip(paths, frames.values(), strict=True):
                frame.drop(columns="raw_name").to_csv(path, index=False)
        args = [argument for path in paths for argument in ("--predictions", str(path))]

        result = runner.invoke(
            app,
            [
                *args,
                "--fasta",
                str(fasta_path),
                "--output-fasta",
                str(output_path),
                "--score-min",
                "0.9",
                "--no-use-anchor-bags",
                "--no-mass-equiv",
            ],
        )
        assert result.exit_code == 0
        entries = read_fasta_entries(output_path)
        assert entries == {
            "prot1": "AAAAAKGGGGGR",
            "a|alphanovo_1|alphanovo_1 samples=A1,C3": "PEPTIDEK",
            "a|alphanovo_2|alphanovo_2 samples=B2": "MPEPTIDEK",
        }

    def test_unsearchable_substring_does_not_remove_superstring(self, extend_fasta_paths):
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "AAAAAKGGGGGR"})
        write_predictions(
            predictions_path,
            {
                "peptide_prediction_detokenized_unmodified": ["PEPTIDEK", "MPEPTIDEK"],
                "calibrated_score": [0.95, 0.95],
                "sequence_with_bags": ["[PEPTIDEK]", "MPEPTIDEK"],
            },
        )

        invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            score_min="0.9",
            use_anchor_bags=True,
            mass_equiv=False,
        )
        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}
        assert list(novel_entries.values()) == ["MPEPTIDEK"]

    def test_substring_bag_match_does_not_remove_superstring(self, extend_fasta_paths):
        """A bag match excludes only the peptide associated with that pattern."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "XYZAWCDHGFEIKXYZ"})

        write_predictions(
            predictions_path,
            {
                "peptide_prediction_detokenized_unmodified": ["AWCDEFGHIK", "PPAWCDEFGHIKPP"],
                "calibrated_score": [0.95, 0.95],
                "sequence_with_bags": ["AWCD[EFGH]IK", "PPAWCDEFGHIKPP"],
            },
        )

        invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            score_min="0.9",
            use_anchor_bags=True,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}

        assert list(novel_entries.values()) == ["PPAWCDEFGHIKPP"]

    def test_empty_peptide_keeps_anchor_bag_alignment(self, extend_fasta_paths):
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "XYZAWCDHGFEIKXYZ"})
        write_predictions(
            predictions_path,
            {
                "peptide_prediction_detokenized_unmodified": ["   ", "AWCDEFGHIK"],
                "calibrated_score": [0.95, 0.95],
                "sequence_with_bags": ["UNUSED", "AWCD[EFGH]IK"],
            },
        )

        result = invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            score_min="0.9",
            use_anchor_bags=True,
            mass_equiv=False,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {key: value for key, value in entries.items() if key.startswith("a|alphanovo_")}
        assert novel_entries == {}
        assert "match_bag=1" in result.stdout

    def test_neither_found_preserves_both_peptides(self, extend_fasta_paths):
        """Novel substring and superstring predictions are both appended."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "XYZUNRELATEDXYZ"})

        write_predictions(
            predictions_path,
            {
                "peptide_prediction_detokenized_unmodified": ["AWCDEFGHIK", "PPAWCDEFGHIKPP"],
                "calibrated_score": [0.95, 0.95],
                "sequence_with_bags": ["AWCD[EFGH]IK", "PPAWCDEFGHIKPP"],
            },
        )

        invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            score_min="0.9",
            use_anchor_bags=True,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}

        assert list(novel_entries.values()) == ["AWCDEFGHIK", "PPAWCDEFGHIKPP"]

    def test_exact_match_of_substring_does_not_remove_superstring(self, extend_fasta_paths):
        """An exact match excludes only the matching prediction."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "XYZAWCDEFGHIKXYZ"})

        write_predictions(
            predictions_path,
            {
                "peptide_prediction_detokenized_unmodified": ["AWCDEFGHIK", "PPAWCDEFGHIKPP"],
                "calibrated_score": [0.95, 0.95],
            },
        )

        invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            score_min="0.9",
            use_anchor_bags=False,
            mass_equiv=False,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}

        assert list(novel_entries.values()) == ["PPAWCDEFGHIKPP"]

    def test_superstring_found_does_not_cover_unrelated_peptide(self, extend_fasta_paths):
        """Finding a superstring does NOT cover unrelated peptides."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "PPAWCDEFGHIKPP"})

        write_predictions(
            predictions_path,
            {
                "peptide_prediction_detokenized_unmodified": [
                    "AWCDEFGHIK",
                    "PPAWCDEFGHIKPP",
                    "TOTALLYNOVEL",
                ],
                "calibrated_score": [0.95, 0.95, 0.95],
            },
        )

        invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            score_min="0.9",
            use_anchor_bags=False,
            mass_equiv=False,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}

        # Only the unrelated peptide should be added (I/L normalized)
        assert len(novel_entries) == 1
        assert next(iter(novel_entries.values())) == "TOTALLYNOVEL"

    def test_mass_equivalent_substring_match_does_not_remove_superstring(self, extend_fasta_paths):
        """Mass-equivalent matching excludes only the matching prediction."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "XYZPEGGTIDEXYZ"})

        write_predictions(
            predictions_path,
            {
                "peptide_prediction_detokenized_unmodified": ["PENTIDE", "XXPENTIDEXX"],
                "calibrated_score": [0.95, 0.95],
            },
        )

        result = invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            score_min="0.9",
            use_anchor_bags=False,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}
        assert list(novel_entries.values()) == ["XXPENTIDEXX"]

        assert "match_mass_equiv=1" in result.stdout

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
        """Without alkylation, a predicted CAM cysteine may be a free cysteine beside a glycine."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": f"XYZ{reference_peptide}XYZ"})

        write_predictions(
            predictions_path,
            {
                "peptide_prediction_detokenized_unmodified": [unmodified],
                "peptide_prediction_detokenized": [modified],
                "calibrated_score": [0.95],
            },
        )

        result = invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            score_min="0.9",
            use_anchor_bags=False,
            carbamidomethyl_amines=False,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}
        assert novel_entries == {}

        assert "match_mass_equiv=1" in result.stdout

    def test_double_cam_without_mass_equivalent_reference_is_appended(self, extend_fasta_paths):
        """Double-CAM predictions should stay novel without a valid mass-equivalent reference."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "XYZACDGCEXYZ"})

        write_predictions(
            predictions_path,
            {
                "peptide_prediction_detokenized_unmodified": ["ACDCE"],
                "peptide_prediction_detokenized": ["A[Carbamidomethyl@C]D[Carbamidomethyl@C]E"],
                "calibrated_score": [0.95],
            },
        )

        result = invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            score_min="0.9",
            use_anchor_bags=False,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}
        assert len(novel_entries) == 1
        assert next(iter(novel_entries.values())) == "ACDCE"

        assert "match_mass_equiv=0" in result.stdout
        assert "appended=1" in result.stdout

    def test_no_mass_equiv_disables_cam_modification(self, extend_fasta_paths):
        """Disabling mass equivalence should also disable CAM-derived variants."""
        fasta_path, predictions_path, output_path = extend_fasta_paths
        write_fasta(fasta_path, {"prot1": "XYZPEPCGIDEXYZ"})

        write_predictions(
            predictions_path,
            {
                "peptide_prediction_detokenized_unmodified": ["PEPCIDE"],
                "peptide_prediction_detokenized": ["PEP[Carbamidomethyl@C]IDE"],
                "calibrated_score": [0.95],
            },
        )

        result = invoke_extend_fasta(
            predictions_path,
            fasta_path,
            output_path,
            score_min="0.9",
            use_anchor_bags=False,
            mass_equiv=False,
            carbamidomethyl_amines=False,
        )

        entries = read_fasta_entries(output_path)
        novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}
        assert len(novel_entries) == 1
        assert next(iter(novel_entries.values())) == "PEPCIDE"

        assert "match_mass_equiv=0" in result.stdout


def test_extend_fasta_copies_gzipped_input_fasta(tmp_path):
    """A gzipped input FASTA should be copied into a plain text augmented FASTA."""
    fasta_path = tmp_path / "reference.fasta.gz"
    with gzip.open(fasta_path, "wt", encoding="utf-8") as handle:
        handle.write(">prot1\nPEPTIDEK\n")

    predictions_path = tmp_path / "predictions.csv"
    write_predictions(
        predictions_path,
        {
            "peptide_prediction_detokenized_unmodified": ["NEWPEP"],
            "calibrated_score": [0.95],
        },
    )

    output_path = tmp_path / "extended.fasta"

    invoke_extend_fasta(
        predictions_path,
        fasta_path,
        output_path,
        score_min="0.9",
        use_anchor_bags=False,
        mass_equiv=False,
    )

    entries = read_fasta_entries(output_path)
    assert entries["prot1"] == "PEPTIDEK"
    novel_entries = {k: v for k, v in entries.items() if k.startswith("a|alphanovo_")}
    assert len(novel_entries) == 1
    assert next(iter(novel_entries.values())) == "NEWPEP"


@pytest.fixture
def multiple_reference_inputs(tmp_path: Path):
    reference = tmp_path / "reference.fasta"
    reference.write_text(">sp|REF|REFERENCE description\nAAAAAKGGGGGR")
    crap = tmp_path / "crap.fasta.gz"
    with gzip.open(crap, "wt", encoding="utf-8") as handle:
        handle.write(">sp|CRAP|CONTAMINANT description\nCCCCCKDDDDDR")
    ccp = tmp_path / "ccp.fasta"
    ccp.write_text(">sp|CCP|CONTAMINANT description\nEEEEEKFFFFFR\n")
    predictions = tmp_path / "predictions.csv"
    peptides = ["AAAAAK", "CCCCCK", "EEEEEK", "PEPTIDEK", "MPEPTIDEK"]
    write_predictions(
        predictions,
        {"peptide_prediction_detokenized_unmodified": peptides, "calibrated_score": [0.95] * len(peptides)},
    )
    return predictions, [reference, crap, ccp], tmp_path / "extended.fasta"


def test_multiple_references_filter_and_preserve_all_sources(multiple_reference_inputs) -> None:
    predictions, references, output = multiple_reference_inputs
    result = runner.invoke(
        app,
        [
            "--predictions",
            str(predictions),
            *(arg for path in references for arg in ("--fasta", str(path))),
            "--output-fasta",
            str(output),
            "--score-min",
            "0.9",
            "--no-use-anchor-bags",
            "--no-mass-equiv",
        ],
    )
    assert result.exit_code == 0, result.output
    entries = read_fasta_entries(output)
    assert list(entries.items())[:3] == [
        ("sp|REF|REFERENCE description", "AAAAAKGGGGGR"),
        ("sp|CRAP|CONTAMINANT description", "CCCCCKDDDDDR"),
        ("sp|CCP|CONTAMINANT description", "EEEEEKFFFFFR"),
    ]
    assert [sequence for header, sequence in entries.items() if header.startswith("a|alphanovo_")] == [
        "PEPTIDEK",
        "MPEPTIDEK",
    ]


@pytest.mark.parametrize("bad_reference", ["missing", "invalid", "conflicting_id"])
def test_bad_additional_reference_does_not_overwrite_output(
    multiple_reference_inputs, tmp_path: Path, bad_reference: str
) -> None:
    predictions, references, output = multiple_reference_inputs
    extra = tmp_path / "extra.fasta"
    if bad_reference == "invalid":
        extra.write_text("not a FASTA\n")
    elif bad_reference == "conflicting_id":
        extra.write_text(">sp|REF|REFERENCE conflicting sequence\nMPEPTIDEK\n")
    output.write_text(">existing\nPEPTIDEK\n")
    result = runner.invoke(
        app,
        [
            "--predictions",
            str(predictions),
            "--fasta",
            str(references[0]),
            "--fasta",
            str(extra),
            "--output-fasta",
            str(output),
            "--score-min",
            "0.9",
        ],
    )
    assert result.exit_code == 1
    assert output.read_text() == ">existing\nPEPTIDEK\n"


class TestPerformAnchorBagSearch:
    """Tests for perform_anchor_bag_search with unsearchable tracking."""

    def test_returns_unsearchable_peptides(self, tmp_path):
        """Peptides with no anchor >= 4 should be marked as unsearchable."""
        fasta_path = tmp_path / "test.fasta"
        write_fasta(fasta_path, {"prot1": "XYZPEPTIDEXYZ"})
        fasta = parse_fasta(fasta_path)

        not_found_exact = {"PEPTIDE", "SHORT"}
        peptide_to_bag = {
            "PEPTIDE": {"PE[IPT]DE"},  # Has no anchor >= 4
            "SHORT": {"[SHORT]"},  # All bag, no anchors
        }

        _, unsearchable, searched = perform_anchor_bag_search(not_found_exact, peptide_to_bag, fasta, 1)

        assert "PEPTIDE" in unsearchable  # No anchor >= 4
        assert "SHORT" in unsearchable  # No anchors at all
        assert searched == 0  # Nothing was actually searched

    def test_fully_covered_observation_keeps_peptide_searchable(self, tmp_path):
        """A too-short pattern of one observation does not discard a fully covered observation."""
        fasta_path = tmp_path / "test.fasta"
        write_fasta(fasta_path, {"prot1": "XYZPEPTIDEXYZ"})
        peptide_to_bag = {"RMEPDFDVA": {"RMEPDFDVA", "R[EM][DP][DF]VA"}}

        _, unsearchable, searched = perform_anchor_bag_search({"RMEPDFDVA"}, peptide_to_bag, parse_fasta(fasta_path), 1)

        assert unsearchable == set()
        assert searched == 0

    def test_searchable_pattern_not_in_unsearchable(self, tmp_path):
        """Peptides with anchor >= 4 should be searched, not marked unsearchable."""
        fasta_path = tmp_path / "test.fasta"
        write_fasta(fasta_path, {"prot1": "XYZLONGANCHORXYZ"})
        fasta = parse_fasta(fasta_path)

        not_found_exact = {"TESTPEPTIDE"}
        peptide_to_bag = {
            "TESTPEPTIDE": {"[AB]LONGANCHOR[CD]"},  # "LONGANCHOR" is 10 chars
        }

        _, unsearchable, searched = perform_anchor_bag_search(not_found_exact, peptide_to_bag, fasta, 1)

        assert "TESTPEPTIDE" not in unsearchable
        assert searched == 1

    def test_mixed_searchable_and_unsearchable(self, tmp_path):
        """Mix of searchable and unsearchable patterns."""
        fasta_path = tmp_path / "test.fasta"
        write_fasta(fasta_path, {"prot1": "XYZLONGANCHORXYZ"})
        fasta = parse_fasta(fasta_path)

        not_found_exact = {"SEARCHABLE", "UNSEARCHABLE"}
        peptide_to_bag = {
            "SEARCHABLE": {"[AB]LONGANCHOR[CD]"},  # Anchor >= 4
            "UNSEARCHABLE": {"[ABC]DE[FGH]"},  # No anchor >= 4
        }

        _, unsearchable, searched = perform_anchor_bag_search(not_found_exact, peptide_to_bag, fasta, 1)

        assert "UNSEARCHABLE" in unsearchable
        assert "SEARCHABLE" not in unsearchable
        assert searched == 1

    @pytest.mark.parametrize(("protein", "found"), [("XYZACDEFGHIKXYZ", {"ACDEFGHIK"}), ("XYZMMMMMMMMXYZ", set())])
    def test_peptide_with_any_searchable_bag_is_searched(self, tmp_path, protein, found):
        """A peptide is unsearchable only when all its bags are; otherwise its searchable bags decide."""
        fasta_path = tmp_path / "test.fasta"
        write_fasta(fasta_path, {"prot1": protein})
        peptide_to_bag = {"ACDEFGHIK": {"ACDEF[GH]IK", "[ACD]EF[GHI]K"}}

        found_by_bags, unsearchable, searched = perform_anchor_bag_search(
            {"ACDEFGHIK"}, peptide_to_bag, parse_fasta(fasta_path), 1
        )

        assert set(found_by_bags) == found
        assert unsearchable == set()
        assert searched == 1


def test_alphanovo_command_extends_a_fasta(extend_fasta_paths: tuple[Path, Path, Path]) -> None:
    fasta_path, predictions_path, output_path = extend_fasta_paths
    write_fasta(fasta_path, {"sp|REF|REFERENCE": "MPEPTIDEK"})
    write_predictions(
        predictions_path,
        {"peptide_prediction_detokenized_unmodified": ["WALLNGK"], "calibrated_score": [0.95]},
    )

    arguments = ["--predictions", predictions_path, "--fasta", fasta_path, "--output-fasta", output_path]
    result = runner.invoke(
        main.app, ["extend-fasta", *map(str, arguments), "--score-min", "0.9", "--no-use-anchor-bags"]
    )

    assert result.exit_code == 0
    assert list(read_fasta_entries(output_path).values()) == ["MPEPTIDEK", "WALLNGK"]
