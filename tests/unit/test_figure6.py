"""Disjoint populations in the Figure 6 analysis."""

import json

import numpy as np
import pandas as pd
import pytest

from experiments.dark_immunopeptidome import data, mpnst_dia
from experiments.dark_immunopeptidome.tables import (
    annotate_genome,
    annotate_phase1,
    annotate_variants,
    category_counts,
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
def source_group(tmp_path):
    manifest = {
        "groups": {
            "group1": {
                "sequence": "KLAELPQGA",
                "per_track": {
                    "humanp1": {"members": [{"sequence": "KIAEIPQGA", "predicted_sequence": "KAIEIPQGA"}]},
                    "humanp2": {"members": [{"sequence": "KIEAIPQGA", "predicted_sequence": "KIEAIPQGA"}]},
                },
            }
        }
    }
    manifest_path = tmp_path / "merged_manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    sources_path = tmp_path / "source_matches.csv"
    pd.DataFrame({"accession": ["group1"], "sequence": ["KIAEIPQGA"]}).to_csv(sources_path, index=False)
    return sources_path, manifest_path


def test_source_exclusions_cover_all_plates_and_predicted_members(source_group):
    excluded = mpnst_dia.source_matched_sequences(*source_group)
    assert excluded == {"KIAEIPQGA", "KAIEIPQGA", "KIEAIPQGA"}


def test_source_exclusions_reject_wrong_group_representative(source_group):
    sources_path, manifest_path = source_group
    pd.DataFrame({"accession": ["group1"], "sequence": ["AAWERGDIDA"]}).to_csv(sources_path, index=False)
    with pytest.raises(ValueError, match="representative differs"):
        mpnst_dia.source_matched_sequences(sources_path, manifest_path)


def test_detections_apply_group_exclusions_before_population_counts(
    source_group, tmp_path, monkeypatch, figure_settings
):
    excluded = mpnst_dia.source_matched_sequences(*source_group) | {"VVVVVVVVV"}
    report = pd.DataFrame(
        {
            "Run": ["HumanP1_1_C11"] * 4,
            "Protein.Ids": ["alphanovo_1", "alphanovo_2", "alphanovo_3", "P12345"],
            "Stripped.Sequence": ["KLAELPQGA", "KAIELPQGA", "ILWPVEITL", "VVVVVVVVV"],
            "PEP": [0.001] * 4,
        }
    )
    report_path = tmp_path / "report.parquet"
    report.to_parquet(report_path)
    manifest = {
        f"alphanovo_{i}": {"class": "novel", "sequence": sequence}
        for i, sequence in enumerate(["KLAELPQGA", "KAIELPQGA", "ILWPVEITL"], start=1)
    }
    manifest_path = tmp_path / "extended.extend_manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    fasta_path = tmp_path / "extended.fasta"
    fasta_path.write_text(">P12345\nVVVVVVVVV\n")
    monkeypatch.setattr(mpnst_dia, "contaminant_accessions", lambda paths: set())
    monkeypatch.setattr(mpnst_dia, "confident_predictions", lambda *args: set())
    matrix = mpnst_dia.detection_matrix(
        source_exclusions=excluded,
        report_path=report_path,
        manifest_path=manifest_path,
        fasta_path=fasta_path,
        prediction_dir=tmp_path,
        contaminant_fastas=[],
        settings=figure_settings,
    )
    populations = matrix.set_index("peptide").population
    assert populations["KIAEIPQGA"] == mpnst_dia.SOURCE_MATCH
    assert populations["KAIEIPQGA"] == mpnst_dia.SOURCE_MATCH
    assert populations["IIWPVEITI"] == mpnst_dia.NONCANONICAL
    assert populations["VVVVVVVVV"] == mpnst_dia.CANONICAL
    counts, _ = population_tables(matrix, figure_settings["cell_line_wells"])
    assert counts.loc[counts.line.eq("ST88-14") & counts.condition.eq("-"), "Noncanonical"].item() == 1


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


def test_genome_targets_allow_only_documented_source_exclusions():
    matrix = pd.DataFrame(
        {
            "peptide": ["AAA", "CCC"],
            "population": [mpnst_dia.NONCANONICAL, mpnst_dia.SOURCE_MATCH],
            "category": [mpnst_dia.NOVEL, mpnst_dia.NOVEL],
        }
    )
    targets = pd.DataFrame({"peptide": ["AAA", "CCC"], "union_min_depth": [0, 0]})
    result = annotate_genome(matrix, targets)
    assert result.loc[1, "population"] == mpnst_dia.SOURCE_MATCH
    assert result.loc[1, "category"] == mpnst_dia.NOVEL
    with pytest.raises(ValueError, match="population differs"):
        annotate_genome(matrix, targets.assign(peptide=["AAA", "DDD"]))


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
