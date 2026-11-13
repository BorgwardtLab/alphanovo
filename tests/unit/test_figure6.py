"""Disjoint populations in the Figure 6 analysis."""

import json

import numpy as np
import pandas as pd
import pytest

from experiments.dark_immunopeptidome import data, mpnst_dia
from experiments.dark_immunopeptidome.tables import (
    MAPPED,
    annotate_genome,
    annotate_phase1,
    annotate_variants,
    category_counts,
    line_detections,
    mark_phase1_orfs,
    population_tables,
    response_screen,
    screen_overlap,
)


@pytest.fixture
def matrix(figure_settings):
    """Provide canonical and noncanonical peptides with distinct C-terminal responses."""
    frame = pd.DataFrame(
        {
            "peptide": ["CANA", "CANI", "DARKA", "DARKI"],
            "population": [mpnst_dia.CANONICAL, mpnst_dia.CANONICAL, mpnst_dia.NONCANONICAL, mpnst_dia.NONCANONICAL],
            "origin": ["canonical", "canonical", "alphanovo", "folded"],
            "category": ["", "", mpnst_dia.NOVEL, "5' uORF"],
        }
    )
    for line, (untreated, treated) in figure_settings["cell_line_wells"].items():
        frame[untreated] = [True, True, True, True] if line == "ST88-14" else False
        frame[treated] = True if line == "ST88-14" else [True, False, False, True]
    return frame


def test_counts_split_populations_per_well(matrix, figure_settings):
    counts, _ = population_tables(matrix, figure_settings["cell_line_wells"])
    treated = counts[counts.condition.eq("+")].set_index("line")
    assert treated.loc["ST88-14", "Canonical"] == 2
    assert treated.loc["ST88-14", "Noncanonical"] == 2
    assert treated.loc["ST88-3", "Canonical"] == 1
    assert treated.loc["ST88-3", "Noncanonical"] == 1
    untreated = counts[counts.condition.eq("-")].set_index("line")
    assert untreated.loc["S462", "Canonical"] == 0


def test_residue_fractions_are_per_population(matrix, figure_settings):
    _, response = population_tables(matrix, figure_settings["cell_line_wells"])
    response = response.set_index("residue")
    assert response.loc["A", "Canonical"] == pytest.approx(np.log2(0.8 / 0.5))
    assert response.loc["A", "Noncanonical"] == pytest.approx(np.log2(0.2 / 0.5))
    assert response.loc["I", "Canonical"] == pytest.approx(np.log2(0.2 / 0.5))
    assert response.loc["I", "Noncanonical"] == pytest.approx(np.log2(0.8 / 0.5))
    assert response.loc["A", "detections"] == 2
    assert response.loc["I", "detections"] == 5


def test_category_counts_follow_panel_order(matrix):
    classes = category_counts(matrix)
    assert classes.category.tolist() == ["5' uORF", mpnst_dia.NOVEL]
    assert classes["count"].tolist() == [1, 1]


def test_screen_overlap_reaches_il_and_two_substitutions(matrix):
    matrix = pd.concat([matrix, matrix.iloc[[2]].assign(peptide="AGGGG")], ignore_index=True)
    screen = pd.DataFrame({"peptide": ["DARKL", "CANA", "ANN", "OTHER"], "is_binder": [True, False, True, False]})
    overlap = screen_overlap(screen, matrix, set())
    assert overlap.in_noncanonical.tolist() == [True, False, True, False]
    assert overlap.in_canonical.tolist() == [False, True, False, False]


def test_mark_phase1_orfs_names_only_binding_peptideins():
    screen = pd.DataFrame({"peptide": ["SLHHGPVAPL", "AEIMGKLLA", "OTHER"], "is_binder": [True, False, False]})
    hits = pd.DataFrame(
        {
            "peptide": ["SIHHGPVAPI", "AEIMGKIIA"],
            "gene": ["PSMB8-AS1", "SEC31A"],
            "annotation_decision": ["peptidein", "peptidein"],
        }
    )
    marked = mark_phase1_orfs(screen, hits)
    assert marked["phase1_orf"].tolist() == [True, True, False]
    assert marked["peptidein"].tolist() == ["PSMB8-AS1", "", ""]


def test_annotate_phase1_moves_only_novel_peptides(matrix):
    novel = matrix.loc[
        matrix["population"].eq(mpnst_dia.NONCANONICAL) & matrix["category"].eq(mpnst_dia.NOVEL), "peptide"
    ]
    annotated = matrix.loc[matrix["category"].eq("5' uORF"), "peptide"]
    hits = pd.DataFrame({"peptide": [novel.iloc[0], annotated.iloc[0]], "biotype": ["uoORF", "dORF"]})
    result = annotate_phase1(matrix, hits)
    assert result.loc[result["peptide"].eq(novel.iloc[0]), "category"].item() == "5' Overlap uORF"
    assert result.loc[result["peptide"].eq(annotated.iloc[0]), "category"].item() == "5' uORF"
    assert result["category"].eq(mpnst_dia.NOVEL).sum() == matrix["category"].eq(mpnst_dia.NOVEL).sum() - 1


def test_annotate_variants_moves_explained_novel_peptides(matrix):
    novel = matrix.loc[matrix["category"].eq(mpnst_dia.NOVEL), "peptide"].iloc[0]
    annotated = matrix.loc[matrix["category"].eq("5' uORF"), "peptide"].iloc[0]
    detected = pd.DataFrame({"peptide": [novel, annotated], "line": ["ST88-14", "ST88-14"]})
    result = annotate_variants(matrix, detected)
    assert result.loc[result["peptide"].eq(novel), "category"].item() == mpnst_dia.VARIANT
    assert result.loc[result["peptide"].eq(annotated), "category"].item() == "5' uORF"


@pytest.fixture
def binding_screen():
    screen = pd.DataFrame(
        {
            "peptide": ["AILPEPTIDE", "ALLPEPTIDE", "VVVVVVVVV"],
            "rank": [2, 1, 3],
            "weighted_log2fc": [0.4, 2.0, -0.2],
            "is_binder": [True, True, False],
        }
    )
    predictions = pd.DataFrame(
        {"peptide": ["VVVVVVVVV", "ALLPEPTIDE", "AILPEPTIDE"], "rank_el_percent": [0.1, 0.5, 0.2]}
    ).assign(allele="HLA-A02:01")
    return screen, predictions


def test_response_screen_preserves_exact_spelling_response_and_rank(binding_screen):
    screen, predictions = binding_screen
    selected = response_screen(screen, predictions)
    pd.testing.assert_frame_equal(
        selected[screen.columns].reset_index(drop=True),
        screen.iloc[[0, 2]].assign(rank=[1, 2]).reset_index(drop=True),
    )
    assert selected.rank_el_percent.tolist() == [0.2, 0.1]


@pytest.mark.parametrize(
    ("column", "value"),
    [("peptide", "MISSING"), ("allele", "HLA-A02:05"), ("rank_el_percent", np.nan), ("rank_el_percent", 101)],
)
def test_response_screen_rejects_mismatched_or_invalid_predictions(binding_screen, column, value):
    screen, predictions = binding_screen
    predictions.loc[0, column] = value
    with pytest.raises(ValueError):
        response_screen(screen, predictions)


def test_response_screen_rejects_duplicate_predictions(binding_screen):
    screen, predictions = binding_screen
    with pytest.raises(ValueError):
        response_screen(screen, pd.concat([predictions, predictions.iloc[[0]]]))


@pytest.fixture
def search_outputs(tmp_path):
    """Write a DIA report, extension manifest, searched FASTA and accepted predictions."""
    report = pd.DataFrame(
        {
            "Run": ["HumanP1_1_C11", "HumanP1_1_C11", "HumanP1_1_C12", "HumanP1_1_C12", "HumanP1_1_C11"],
            "Protein.Ids": ["alphanovo_nc_1", "alphanovo_2", "P12345", "ORF_1", "ORF_2"],
            "Stripped.Sequence": ["KLAELPQGA", "ILWPVEITL", "VVVVVVVVV", "WWWWWWWWW", "YYYYYYYYY"],
            "PEP": [0.001] * 5,
        }
    )
    report.to_parquet(tmp_path / "report.parquet")
    manifest = {
        "alphanovo_nc_1": {"class": "noncanonical", "sequence": "KLAELPQGA", "matched_protein": "ORF_3"},
        "alphanovo_2": {"class": "novel", "sequence": "ILWPVEITL"},
    }
    (tmp_path / "extended.extend_manifest.json").write_text(json.dumps(manifest))
    headers = [
        "P12345",
        "ORF_1 GN=X 5' uORF|nuORFdb_human",
        "ORF_2 GN=Y 5' uORF|nuORFdb_human",
        "ORF_3 GN=Z 3' dORF|nuORFdb_human",
    ]
    (tmp_path / "extended.fasta").write_text("".join(f">{header}\nAAAA\n" for header in headers))
    predictions = pd.DataFrame({"peptide_prediction_detokenized_unmodified": ["WWWWWWWWW", "KLAELPQGA"]})
    predictions.to_csv(tmp_path / "accepted_predictions.csv", index=False)
    return tmp_path


def test_detections_split_canonical_appended_and_prediction_reached_reference_rows(search_outputs, figure_settings):
    matrix = mpnst_dia.detection_matrix(
        report_path=search_outputs / "report.parquet",
        manifest_path=search_outputs / "extended.extend_manifest.json",
        fasta_path=search_outputs / "extended.fasta",
        accepted_predictions=search_outputs / "accepted_predictions.csv",
        contaminant_fastas=[],
        settings=figure_settings,
    ).set_index("peptide")
    assert matrix.loc["VVVVVVVVV", ["population", "origin"]].tolist() == [mpnst_dia.CANONICAL, "canonical"]
    assert matrix.loc["KIAEIPQGA", ["origin", "category"]].tolist() == ["alphanovo", "3' dORF"]
    assert matrix.loc["IIWPVEITI", ["origin", "category"]].tolist() == ["alphanovo", mpnst_dia.NOVEL]
    assert matrix.loc["WWWWWWWWW", ["population", "origin", "category"]].tolist() == [
        mpnst_dia.NONCANONICAL,
        "folded",
        "5' uORF",
    ]
    assert "YYYYYYYYY" not in matrix.index
    assert matrix.loc["VVVVVVVVV", ["C11", "C12"]].tolist() == [False, True]


@pytest.mark.parametrize(
    ("max_substitutions", "expected"),
    [
        (0, [("KAAAAAA", "KAAAAAA", 0, ("A",))]),
        (2, [("KAAAAAA", "KAAAAAA", 0, ("A",)), ("PEPTGGE", "PEPTNE", 1, ("A", "B"))]),
    ],
)
def test_earliest_matches_stop_at_the_first_depth_that_reaches_a_protein(max_substitutions, expected):
    proteins = {"A": "MKAAAAAAPEPTNEK", "B": "PEPTNE", "C": "PEPTGNK"}
    matches = mpnst_dia.earliest_matches({"KAAAAAA", "PEPTGGE", "WWWWW"}, proteins, max_substitutions)
    assert [tuple(row) for row in matches.itertuples(index=False)] == expected


def test_screen_source_match_cannot_return_through_unexcluded_mass_equivalent():
    screen = pd.DataFrame({"peptide": ["KLAELPQGA", "ILWPVEITL"], "is_binder": [True, True]})
    matrix = pd.DataFrame({"peptide": ["KAIEIPQGA", "IIWPVEITI"], "population": mpnst_dia.NONCANONICAL})
    overlap = screen_overlap(screen, matrix, {"KIAEIPQGA"})
    assert overlap.source_match.tolist() == [True, False]
    assert overlap.in_noncanonical.tolist() == [False, True]
    assert overlap.is_binder.tolist() == [True, True]


def test_screen_overlap_excludes_recorded_members_even_with_old_matrix():
    screen = pd.DataFrame({"peptide": ["KAIELPQGA"], "is_binder": [True]})
    matrix = pd.DataFrame({"peptide": ["KAIEIPQGA"], "population": mpnst_dia.NONCANONICAL})
    overlap = screen_overlap(screen, matrix, {"KAIEIPQGA"})
    assert not overlap.in_noncanonical.item()


def test_response_screen_accepts_predictions_for_pre_exclusion_population(binding_screen):
    screen, predictions = binding_screen
    selected = response_screen(screen.iloc[[2]], predictions)
    assert selected.peptide.tolist() == ["VVVVVVVVV"]
    assert selected.rank_el_percent.tolist() == [0.1]


def test_genome_mapping_moves_only_unassigned_noncanonical_peptides():
    matrix = pd.DataFrame(
        {
            "peptide": ["AAA", "CCC", "DDD", "EEE"],
            "population": [
                mpnst_dia.NONCANONICAL,
                mpnst_dia.SOURCE_MATCH,
                mpnst_dia.NONCANONICAL,
                mpnst_dia.NONCANONICAL,
            ],
            "category": [mpnst_dia.NOVEL, mpnst_dia.NOVEL, "uORF", mpnst_dia.NOVEL],
        }
    )
    result = annotate_genome(matrix, {"AAA", "CCC", "DDD"})
    assert result.category.tolist() == [MAPPED, mpnst_dia.NOVEL, "uORF", mpnst_dia.NOVEL]


def test_line_detections_pool_both_wells_of_each_line(matrix, figure_settings):
    detections = line_detections(matrix, figure_settings["cell_line_wells"]).set_index("peptide")
    assert detections.index.tolist() == ["DARKA"]
    assert detections.loc["DARKA", "ST88-14"]
    assert not detections.loc["DARKA", ["ST88-3", "NF90-8", "S462"]].any()


@pytest.mark.parametrize(
    ("observed", "reference", "matched"),
    [
        ("DDPEPTIDE", "NNPEPTIDE", True),
        ("NNPEPTIDE", "DDPEPTIDE", False),
        ("EEPEPTIDE", "QQPEPTIDE", True),
        ("QQPEPTIDE", "EEPEPTIDE", False),
        ("PEPTIDE", "XPEPTIDEX", False),
    ],
)
def test_directional_whole_peptide_matching(observed, reference, matched):
    assert bool(mpnst_dia.reached_reference_peptides({observed}, {reference}, 2)) is matched


def test_epi_scan_matching_runs_from_ms_to_assay():
    screen = pd.DataFrame({"peptide": ["NNPEPTIDE", "DDPEPTIDE"], "is_binder": [True, True]})
    matrix = pd.DataFrame({"peptide": ["DDPEPTIDE"], "population": [mpnst_dia.NONCANONICAL]})
    assert screen_overlap(screen, matrix, set()).in_noncanonical.tolist() == [True, True]
    matrix["peptide"] = "NNPEPTIDE"
    assert screen_overlap(screen, matrix, set()).in_noncanonical.tolist() == [True, False]


@pytest.fixture
def assay_files(tmp_path):
    pytest.importorskip("openpyxl", reason="Install the figures extra to test assay workbooks")
    workbook = tmp_path / "screen.xlsx"
    measurements = pd.DataFrame(
        {
            "Peptide": ["ILWPVEITL", "YLDPAQQNL"],
            "Length": [9, 9],
            "Rank": [1, 2],
            "weighted log2FC, rep1": [0.2, 0.3],
            "weighted log2FC, rep2": [0.6, 0.3],
            "weighted log2FC, average": [0.4, 0.3],
        }
    )
    measurements.to_excel(workbook, sheet_name="Fig. HL2a-d", index=False)
    contaminants = tmp_path / "contaminants.tsv"
    pd.DataFrame({"Peptide": measurements.Peptide, "explained": False}).to_csv(contaminants, sep="\t", index=False)
    origins = tmp_path / "origins.tsv"
    pd.DataFrame({"Peptide": measurements.Peptide, "origin": "read off MPNST spectra"}).to_csv(
        origins, sep="\t", index=False
    )
    mapping = tmp_path / "mapping.tsv"
    pd.DataFrame({"Peptide": measurements.Peptide, "mapped": "unassigned", "uniprot_depth2": False}).to_csv(
        mapping, sep="\t", index=False
    )
    return workbook, contaminants, origins, mapping


def test_assay_measurements_and_strict_binder_threshold(assay_files):
    screen = data.library_screen(*assay_files, 0.3)
    assert screen.peptide.tolist() == ["ILWPVEITL", "YLDPAQQNL"]
    assert screen.replicate_1.tolist() == [0.2, 0.3]
    assert screen.weighted_log2fc.tolist() == [0.4, 0.3]
    assert screen.is_binder.tolist() == [True, False]


def test_missing_assay_source_mapping_is_explicit(assay_files):
    mapping = assay_files[-1]
    pd.read_csv(mapping, sep="\t").iloc[:1].to_csv(mapping, sep="\t", index=False)
    with pytest.raises(ValueError, match="YLDPAQQNL"):
        data.library_screen(*assay_files, 0.3)
