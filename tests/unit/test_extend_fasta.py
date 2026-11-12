import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from alphanovo.cli.extend_fasta import (
    CoverageScope,
    FilterOptions,
    app,
    extend_fasta,
    manifest_path,
    read_fasta_records,
)

CANONICAL_ID = "sp|P1|CANON_HUMAN"
NUORF_ID = "ENST0001.1|nuORF"
CANONICAL_PEPTIDE = "PEPTIDEK"
NUORF_PREDICTED = "NQWDIFHYTKV"
NUORF_REFERENCE = "NQWDLFHYTKV"
BAG_PREDICTED = "WKRAMDTQGFVHS"
BAG_PATTERN = "WKRA[MDTQ]GFVHS"
BAG_REFERENCE = "WKRATQDMGFVHS"
CONTAMINANT_PEPTIDE = "GVIFYESHGK"
TRYPSIN_PEPTIDE = "VATVSLPRSC"
NOVEL_A = "WHYRTIDVSAK"
NOVEL_B = "FGHRTWMDYSPK"
NOVEL_C = "SWRTHMYDVK"


def write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    path.write_text("".join(f">{header}\n{sequence}\n" for header, sequence in records), encoding="utf-8")


def row(spec_idx: int, beam_rank: int, peptide: str, score: float, bag: str | None = None) -> dict:
    return {
        "spec_idx": spec_idx,
        "beam_rank": beam_rank,
        "peptide_prediction_detokenized_unmodified": peptide,
        "score": score,
        "sequence_with_bags": bag or peptide,
        "peptide_prediction_detokenized": peptide,
    }


def write_predictions(path: Path, rows: list[dict], *, greedy: bool = False) -> None:
    frame = pd.DataFrame(rows)
    if greedy:
        frame = frame.drop(columns=["beam_rank"])
    frame.to_csv(path, index=False)


def appended(records: list[tuple[str, str]], prefix: str = "alphanovo") -> list[tuple[str, str]]:
    return [(header, sequence) for header, sequence in records if header.startswith(f"a|{prefix}_")]


def appended_sequences(records: list[tuple[str, str]]) -> list[str]:
    return [sequence for _, sequence in appended(records)]


def accessions(records: list[tuple[str, str]]) -> list[tuple[str, str]]:
    return [(header.split()[0], sequence) for header, sequence in appended(records)]


@pytest.fixture
def reference_fasta(tmp_path: Path) -> Path:
    path = tmp_path / "reference.fasta"
    write_fasta(
        path,
        [
            (f"{CANONICAL_ID} Canonical protein", "MSTEDGKAWVREFSKPEPTIDEKAAQRGNVTFSTKDHGFENVRDS"),
            (f"{NUORF_ID} Nuorf translation", f"GRR{NUORF_REFERENCE}MPSESAQ{BAG_REFERENCE}E"),
        ],
    )
    return path


@pytest.fixture
def contaminant_fasta(tmp_path: Path) -> Path:
    path = tmp_path / "contaminants.fasta"
    write_fasta(
        path,
        [
            ("sp|cRAP001|P00330|ADH1_YEAST Alcohol dehydrogenase 1", "MSIPETQKGVIFYESHGKLEYKDIPVPKPK"),
            ("Cont_TRYP_PIG Trypsin", "FPTDDDDKIVGGYTCAANSVATVSLPRSCAASGT"),
            (f"{CANONICAL_ID} Duplicate of a reference record", "MSTEDGKAWVREFSK"),
        ],
    )
    return path


@pytest.fixture
def run_extend(tmp_path: Path, reference_fasta: Path):
    def _run(
        rows_by_file: dict[str, list[dict]],
        *,
        min_score: float = 0.9,
        options: FilterOptions | None = None,
        contaminants: list[Path] = [],
        greedy: bool = False,
    ):
        prediction_dir = tmp_path / "predictions"
        prediction_dir.mkdir(exist_ok=True)
        paths = []
        for name, rows in rows_by_file.items():
            path = prediction_dir / f"{name}_predictions.csv"
            write_predictions(path, rows, greedy=greedy)
            paths.append(str(path))
        output = tmp_path / "extended.fasta"
        result = extend_fasta(
            paths, reference_fasta, output, min_score, options or FilterOptions(), contaminant_paths=contaminants
        )
        manifest = json.loads(manifest_path(output).read_text(encoding="utf-8"))
        return result, read_fasta_records(output), manifest

    return _run


def test_canonical_match_on_low_scoring_sibling_discards_spectrum(run_extend):
    rows = [row(1, 0, NOVEL_A, 0.97), row(1, 1, CANONICAL_PEPTIDE, 0.05)]

    result, records, manifest = run_extend({"HumanP1_A1": rows})

    assert appended(records) == []
    assert manifest == {}
    assert (result.stats.spectra, result.stats.discarded_canonical, result.stats.unexplained) == (1, 1, 0)


def test_exact_noncanonical_match_appends_reference_spelling_with_tag(run_extend):
    rows = [row(1, 0, NOVEL_A, 0.97), row(1, 1, NUORF_PREDICTED, 0.93), row(1, 2, NOVEL_B, 0.91)]

    result, records, manifest = run_extend({"HumanP1_A1": rows})

    assert appended(records) == [
        (f"a|alphanovo_nc_1|alphanovo_nc_1 samples=A1 noncanonical=exact:{NUORF_ID}", NUORF_REFERENCE),
    ]
    assert result.stats.explained_noncanonical == 1
    assert manifest["alphanovo_nc_1"]["class"] == "noncanonical"
    assert manifest["alphanovo_nc_1"]["predicted_sequence"] == NUORF_PREDICTED
    assert manifest["alphanovo_nc_1"]["matched_protein"] == NUORF_ID
    assert manifest["alphanovo_nc_1"]["noncanonical_layer"] == "exact"
    assert manifest["alphanovo_nc_1"]["noncanonical_proteins"] == [NUORF_ID]


def test_anchor_bag_noncanonical_match_appends_reference_ordering(run_extend):
    result, records, manifest = run_extend({"HumanP1_A1": [row(1, 0, BAG_PREDICTED, 0.95, bag=BAG_PATTERN)]})

    assert appended(records) == [
        (f"a|alphanovo_nc_1|alphanovo_nc_1 samples=A1 noncanonical=anchor_bag:{NUORF_ID}", BAG_REFERENCE),
    ]
    assert result.stats.bag_match == 1
    assert manifest["alphanovo_nc_1"]["predicted_sequence"] == BAG_PREDICTED
    assert manifest["alphanovo_nc_1"]["matched_protein"] == NUORF_ID


def test_mass_equivalent_noncanonical_match_appends_matched_variant_spelling(run_extend):
    result, records, manifest = run_extend({"HumanP1_A1": [row(1, 0, "GGQWDIFHYTKV", 0.95)]})

    assert appended(records) == [
        (f"a|alphanovo_nc_1|alphanovo_nc_1 samples=A1 noncanonical=mass_equiv:{NUORF_ID}", NUORF_REFERENCE),
    ]
    assert result.stats.mass_equiv_match == 1
    assert manifest["alphanovo_nc_1"]["predicted_sequence"] == "GGQWDIFHYTKV"
    assert manifest["alphanovo_nc_1"]["noncanonical_layer"] == "mass_equiv"


def test_cam_mass_equivalence_stays_with_its_modified_candidate(run_extend, reference_fasta: Path):
    write_fasta(reference_fasta, [(f"{NUORF_ID} Nuorf translation", "AAAPEPCGIDEAAA")])
    unmodified = row(1, 0, "PEPCIDE", 0.95)
    cam = row(2, 0, "PEPCIDE", 0.95)
    cam["peptide_prediction_detokenized"] = "PEP[Carbamidomethyl@C]IDE"

    result, records, manifest = run_extend({"HumanP1_A1": [unmodified, cam]})

    assert appended_sequences(records) == ["PEPCIDE", "PEPCGIDE"]
    assert [entry["class"] for entry in manifest.values()] == ["novel", "noncanonical"]
    assert result.stats.mass_equiv_match == 1
    assert (result.stats.explained_noncanonical, result.stats.unexplained) == (1, 1)


def test_deamidation_reversion_does_not_spend_the_substitution_depth(run_extend, reference_fasta: Path):
    write_fasta(reference_fasta, [(f"{NUORF_ID} Nuorf translation", "GRRNQWNLFHYTKVMPS")])

    result, records, manifest = run_extend(
        {"HumanP1_A1": [row(1, 0, "GGAGWDIFHYTKV", 0.95)]},
        options=FilterOptions(mass_equiv_max_substitutions=2),
    )

    assert appended_sequences(records) == ["NQWNLFHYTKV"]
    assert manifest["alphanovo_nc_1"]["noncanonical_layer"] == "mass_equiv"
    assert result.stats.mass_equiv_match == 1


@pytest.mark.parametrize(
    ("reference", "written", "expected"),
    [
        ("WNLNHQTQVKF", "WDIDHETQVKF", "WNLNHQTQVKF"),
        ("WNLNHQTQVKF", "WDIDHETEVKF", "WDIDHETEVKF"),
        ("WDLFHYTEVKA", "WNIFHYTEVKA", "WNIFHYTEVKA"),
        ("WDLFHYTEVKA", "WDIFHYTQVKA", "WDIFHYTQVKA"),
    ],
    ids=["three_reversions", "four_reversions", "written_n_at_reference_d", "written_q_at_reference_e"],
)
def test_deamidation_matches_written_acids_at_up_to_three_reference_amides(
    run_extend, reference_fasta: Path, reference: str, written: str, expected: str
):
    write_fasta(reference_fasta, [(f"{NUORF_ID} Nuorf translation", f"GRR{reference}MPS")])

    result, records, _ = run_extend({"HumanP1_A1": [row(1, 0, written, 0.95)]})

    assert appended_sequences(records) == [expected]
    assert result.stats.mass_equiv_match == int(expected == reference)


def test_exact_noncanonical_match_yields_to_a_canonical_entry_reached_by_deamidation(run_extend, reference_fasta: Path):
    write_fasta(
        reference_fasta,
        [
            (f"{NUORF_ID} Nuorf translation", f"GRR{NUORF_REFERENCE}MPS"),
            (f"{CANONICAL_ID} Canonical protein", "MSTNQWNLFHYTKVAAQ"),
        ],
    )

    result, records, _ = run_extend({"HumanP1_A1": [row(1, 0, NUORF_PREDICTED, 0.95)]})

    assert appended(records) == []
    assert result.stats.discarded_canonical == 1


def test_noncanonical_entries_get_their_own_accession_counter(run_extend):
    rows = [
        row(1, 0, NUORF_PREDICTED, 0.95),
        row(2, 0, NOVEL_A, 0.95),
        row(3, 0, BAG_PREDICTED, 0.95, bag=BAG_PATTERN),
        row(4, 0, NOVEL_B, 0.95),
    ]

    result, records, manifest = run_extend({"HumanP1_A1": rows})

    assert accessions(records) == [
        ("a|alphanovo_1|alphanovo_1", NOVEL_A),
        ("a|alphanovo_2|alphanovo_2", NOVEL_B),
        ("a|alphanovo_nc_1|alphanovo_nc_1", NUORF_REFERENCE),
        ("a|alphanovo_nc_2|alphanovo_nc_2", BAG_REFERENCE),
    ]
    assert (result.stats.appended, result.stats.appended_novel, result.stats.appended_noncanonical) == (4, 2, 2)
    assert manifest["alphanovo_1"]["class"] == "novel"
    assert manifest["alphanovo_1"]["predicted_sequence"] == NOVEL_A
    assert manifest["alphanovo_1"]["matched_protein"] is None
    assert manifest["alphanovo_nc_2"]["class"] == "noncanonical"


def test_unexplained_spectrum_appends_only_its_best_gated_candidate(run_extend):
    rows = [
        row(1, 0, NOVEL_A, 0.5),
        row(1, 1, NOVEL_B, 0.95),
        row(1, 2, NOVEL_C, 0.92),
        row(2, 0, NOVEL_C, 0.3),
        row(2, 1, NOVEL_A, 0.4),
    ]

    result, records, _ = run_extend({"HumanP1_A1": rows})

    assert appended_sequences(records) == [NOVEL_B]
    stats = result.stats
    assert (stats.unexplained, stats.skipped_no_candidate, stats.selected, stats.appended) == (1, 1, 1, 1)


def test_length_bounds_gate_appended_candidates_but_not_the_explanation(run_extend):
    rows = [
        row(1, 0, "WHYRTMK", 0.99),
        row(1, 1, NOVEL_A, 0.95),
        row(2, 0, NOVEL_B, 0.99),
        row(2, 1, "TIDEK", 0.1),
        row(3, 0, NOVEL_A + NOVEL_B, 0.99),
    ]

    result, records, _ = run_extend({"HumanP1_A1": rows}, options=FilterOptions(min_length=8, max_length=14))

    assert appended_sequences(records) == [NOVEL_A]
    stats = result.stats
    assert (stats.discarded_canonical, stats.unexplained, stats.skipped_no_candidate) == (1, 1, 1)


@pytest.mark.parametrize(("predicted", "expected"), [("GGQWDIFH", []), ("GGQWDIFHYTKV", [NUORF_REFERENCE])])
def test_length_bounds_apply_to_the_reference_spelling_of_noncanonical_matches(run_extend, predicted, expected):
    options = FilterOptions(min_length=8, max_length=14)

    result, records, _ = run_extend({"HumanP1_A1": [row(1, 0, predicted, 0.95)]}, options=options)

    assert appended_sequences(records) == expected
    assert (result.stats.explained_noncanonical, result.stats.mass_equiv_match) == (1, 1)
    assert result.stats.selected == len(expected)


def test_out_of_bounds_reference_spelling_yields_to_the_next_noncanonical_candidate(run_extend):
    rows = [row(1, 0, "GGQWDIFH", 0.95), row(1, 1, "GGQWDIFHYTKV", 0.91)]

    _, records, manifest = run_extend({"HumanP1_A1": rows}, options=FilterOptions(min_length=8, max_length=14))

    assert appended_sequences(records) == [NUORF_REFERENCE]
    assert manifest["alphanovo_nc_1"]["predicted_sequence"] == "GGQWDIFHYTKV"
    assert manifest["alphanovo_nc_1"]["best_score"] == 0.91


def test_spectra_without_passing_candidate_are_skipped_before_classification(run_extend):
    rows = [row(1, 0, CANONICAL_PEPTIDE, 0.3), row(1, 1, NOVEL_A, 0.2), row(2, 0, NOVEL_B, 0.95)]

    result, records, _ = run_extend({"HumanP1_A1": rows})

    assert appended_sequences(records) == [NOVEL_B]
    stats = result.stats
    assert (stats.spectra, stats.skipped_no_candidate, stats.discarded_canonical, stats.unexplained) == (2, 1, 0, 1)
    assert (stats.unique_peptides, stats.exact_match) == (1, 0)


def test_spectra_without_passing_candidate_do_not_change_the_output(run_extend):
    options = FilterOptions(min_length=8, max_length=14, require_full_coverage=CoverageScope.ALL)
    participating = [
        row(1, 0, NUORF_PREDICTED, 0.95),
        row(2, 0, NOVEL_A, 0.97),
        row(2, 1, NOVEL_C, 0.2),
        row(3, 0, NOVEL_B, 0.96),
        row(3, 1, CANONICAL_PEPTIDE, 0.05),
    ]
    without_candidate = [
        row(10, 0, CANONICAL_PEPTIDE, 0.3),
        row(10, 1, NOVEL_C, 0.1),
        row(11, 0, "WHYRTMK", 0.99),
        row(12, 0, NOVEL_B, 0.99, bag="FGHR[TWMD]YSPK"),
    ]

    result_a, records_a, manifest_a = run_extend({"HumanP1_A1": participating}, options=options)
    result_b, records_b, manifest_b = run_extend({"HumanP1_A1": [*participating, *without_candidate]}, options=options)

    assert appended(records_b) == appended(records_a)
    assert manifest_b == manifest_a
    assert (result_a.stats.skipped_no_candidate, result_b.stats.skipped_no_candidate) == (0, 3)
    assert result_b.stats.spectra == result_a.stats.spectra + 3
    for counter in (
        "discarded_canonical",
        "discarded_contaminant",
        "explained_noncanonical",
        "unexplained",
        "appended",
    ):
        assert getattr(result_b.stats, counter) == getattr(result_a.stats, counter)


def test_contaminant_match_discards_spectrum_and_contaminants_are_written(
    run_extend, contaminant_fasta: Path, reference_fasta: Path
):
    write_fasta(
        contaminant_fasta,
        [
            *read_fasta_records(contaminant_fasta),
            (f"{NUORF_ID} Duplicate of a reference record", NUORF_REFERENCE),
        ],
    )
    rows = [
        row(1, 0, NOVEL_A, 0.99),
        row(1, 1, CONTAMINANT_PEPTIDE, 0.2),
        row(2, 0, NOVEL_B, 0.99),
        row(2, 1, TRYPSIN_PEPTIDE, 0.1),
        row(3, 0, NOVEL_C, 0.95),
        row(4, 0, NUORF_REFERENCE, 0.95),
    ]

    result, records, _ = run_extend({"HumanP1_A1": rows}, contaminants=[contaminant_fasta])

    assert (result.stats.discarded_contaminant, result.stats.discarded_canonical) == (3, 0)
    reference_headers = [header for header, _ in read_fasta_records(reference_fasta)]
    assert [header for header, _ in records] == [
        *reference_headers,
        "sp|cRAP001|P00330|ADH1_YEAST Alcohol dehydrogenase 1",
        "Cont_TRYP_PIG Trypsin",
        "a|alphanovo_1|alphanovo_1 samples=A1",
    ]
    assert records[-1][1] == NOVEL_C


def test_manifest_describes_each_appended_entry(run_extend, tmp_path: Path):
    _, _, manifest = run_extend(
        {
            "HumanP1_A1": [row(1, 2, NOVEL_A, 0.93), row(1, 0, NOVEL_B, 0.2), row(2, 0, NUORF_PREDICTED, 0.96)],
            "HumanP1_B2": [row(7, 0, "WHYRTLDVSAK", 0.95)],
        }
    )

    assert manifest_path(tmp_path / "extended.fasta") == tmp_path / "extended.extend_manifest.json"
    assert manifest == {
        "alphanovo_1": {
            "class": "novel",
            "sequence": NOVEL_A,
            "predicted_sequence": NOVEL_A,
            "matched_protein": None,
            "best_score": 0.95,
            "best_beam_rank": 0,
            "n_spectra": 2,
            "samples": ["A1", "B2"],
            "noncanonical_layer": None,
            "noncanonical_proteins": [],
            "bag_pattern": None,
            "n_bagged_spectra": 0,
        },
        "alphanovo_nc_1": {
            "class": "noncanonical",
            "sequence": NUORF_REFERENCE,
            "predicted_sequence": NUORF_PREDICTED,
            "matched_protein": NUORF_ID,
            "best_score": 0.96,
            "best_beam_rank": 0,
            "n_spectra": 1,
            "samples": ["A1"],
            "noncanonical_layer": "exact",
            "noncanonical_proteins": [NUORF_ID],
            "bag_pattern": None,
            "n_bagged_spectra": 0,
        },
    }


def test_greedy_csv_without_beam_rank_treats_each_row_as_one_spectrum(run_extend):
    rows = [row(1, 0, NOVEL_A, 0.95), row(2, 0, CANONICAL_PEPTIDE, 0.99), row(3, 0, NOVEL_B, 0.5)]

    result, records, manifest = run_extend({"HumanP1_A1": rows}, greedy=True)

    assert appended_sequences(records) == [NOVEL_A]
    stats = result.stats
    assert (stats.spectra, stats.discarded_canonical, stats.unexplained, stats.skipped_no_candidate) == (3, 1, 1, 1)
    assert manifest["alphanovo_1"]["best_beam_rank"] == 0


@pytest.mark.parametrize(("remove_penalty", "expected"), [(False, []), (True, [NOVEL_A])])
def test_remove_precursor_penalty_gates_on_the_restored_score(run_extend, remove_penalty, expected):
    options = FilterOptions(remove_precursor_penalty=remove_penalty)

    _, records, manifest = run_extend({"HumanP1_A1": [row(1, 0, NOVEL_A, -0.08)]}, options=options)

    assert appended_sequences(records) == expected
    if remove_penalty:
        assert manifest["alphanovo_1"]["best_score"] == pytest.approx(0.92)


@pytest.mark.parametrize(
    ("requires_fit", "expected", "discarded", "unexplained", "ignored"),
    [(True, [NOVEL_A], 0, 1, 1), (False, [], 1, 0, 0)],
)
def test_penalised_canonical_sibling_discards_only_when_precursor_fit_is_not_required(
    run_extend, requires_fit, expected, discarded, unexplained, ignored
):
    rows = [row(1, 0, NOVEL_A, 0.97), row(1, 1, CANONICAL_PEPTIDE, -0.05)]
    options = FilterOptions(sibling_requires_precursor_fit=requires_fit)

    result, records, _ = run_extend({"HumanP1_A1": rows}, options=options)

    assert appended_sequences(records) == expected
    stats = result.stats
    assert (stats.discarded_canonical, stats.unexplained, stats.penalised_siblings_ignored) == (
        discarded,
        unexplained,
        ignored,
    )
    assert stats.exact_match == 1


def test_penalised_noncanonical_sibling_does_not_explain_spectrum(run_extend):
    rows = [row(1, 0, NOVEL_A, 0.97), row(1, 1, NUORF_PREDICTED, -0.07)]

    result, records, manifest = run_extend({"HumanP1_A1": rows})

    assert accessions(records) == [("a|alphanovo_1|alphanovo_1", NOVEL_A)]
    stats = result.stats
    assert (stats.explained_noncanonical, stats.unexplained, stats.penalised_siblings_ignored) == (0, 1, 1)
    assert manifest["alphanovo_1"]["class"] == "novel"


def test_penalised_canonical_candidate_is_not_appended_as_novel_when_its_penalty_is_removed(run_extend):
    options = FilterOptions(remove_precursor_penalty=True)

    result, records, _ = run_extend({"HumanP1_A1": [row(1, 0, CANONICAL_PEPTIDE, -0.05)]}, options=options)

    assert appended(records) == []
    stats = result.stats
    assert (stats.unexplained, stats.selected, stats.penalised_siblings_ignored) == (1, 0, 1)


def test_anchor_bag_match_to_canonical_entry_discards_spectrum(run_extend):
    rows = [row(1, 0, "STKDEFGHNVR", 0.99, bag="STKD[EFGH]NVR")]

    result, records, _ = run_extend({"HumanP1_A1": rows})
    assert appended(records) == []
    assert (result.stats.bag_match, result.stats.discarded_canonical) == (1, 1)

    _, records, _ = run_extend({"HumanP1_A1": rows}, options=FilterOptions(use_anchor_bags=False, mass_equiv=False))
    assert appended_sequences(records) == ["STKDEFGHNVR"]


@pytest.mark.parametrize(
    ("scope", "expected"),
    [(CoverageScope.NONE, NOVEL_A), (CoverageScope.NOVEL, NOVEL_B), (CoverageScope.ALL, NOVEL_B)],
)
def test_coverage_scope_makes_bagged_novel_candidates_ineligible(run_extend, scope, expected):
    rows = [row(1, 0, NOVEL_A, 0.99, bag="WHYR[TIDV]SAK"), row(1, 1, NOVEL_B, 0.95)]

    _, records, _ = run_extend({"HumanP1_A1": rows}, options=FilterOptions(require_full_coverage=scope))

    assert appended_sequences(records) == [expected]


@pytest.mark.parametrize(
    ("scope", "expected", "skipped", "unexplained"),
    [(CoverageScope.ALL, [], 2, 0), (CoverageScope.NOVEL, [BAG_REFERENCE], 0, 1)],
)
def test_novel_scope_appends_bagged_noncanonical_matches_from_otherwise_skipped_spectra(
    run_extend, scope, expected, skipped, unexplained
):
    rows = [row(1, 0, BAG_PREDICTED, 0.95, bag=BAG_PATTERN), row(2, 0, NOVEL_A, 0.99, bag="WHYR[TIDV]SAK")]

    result, records, manifest = run_extend({"HumanP1_A1": rows}, options=FilterOptions(require_full_coverage=scope))

    assert appended_sequences(records) == expected
    stats = result.stats
    assert (stats.skipped_no_candidate, stats.unexplained) == (skipped, unexplained)
    assert (stats.explained_noncanonical, stats.appended_noncanonical_bag_only) == (len(expected), len(expected))
    if expected:
        assert manifest["alphanovo_nc_1"]["bag_pattern"] == BAG_PATTERN
        assert (manifest["alphanovo_nc_1"]["n_bagged_spectra"], manifest["alphanovo_nc_1"]["n_spectra"]) == (1, 1)
        assert manifest["alphanovo_nc_1"]["noncanonical_layer"] == "anchor_bag"


def test_filter_options_reject_a_boolean_coverage_flag():
    assert FilterOptions(require_full_coverage="all").require_full_coverage is CoverageScope.ALL
    with pytest.raises(ValueError, match="not a valid CoverageScope"):
        FilterOptions(require_full_coverage=True)


def test_bagged_and_unbagged_spectra_of_one_reference_spelling_fold_into_one_entry(run_extend):
    rows = [row(1, 0, BAG_PREDICTED, 0.95, bag=BAG_PATTERN), row(2, 0, BAG_REFERENCE, 0.93)]

    result, records, manifest = run_extend(
        {"HumanP1_A1": rows}, options=FilterOptions(require_full_coverage=CoverageScope.NOVEL)
    )

    assert appended_sequences(records) == [BAG_REFERENCE]
    entry = manifest["alphanovo_nc_1"]
    assert (entry["predicted_sequence"], entry["bag_pattern"]) == (BAG_PREDICTED, BAG_PATTERN)
    assert (entry["n_spectra"], entry["n_bagged_spectra"]) == (2, 1)
    assert result.stats.appended_noncanonical_bag_only == 0


def test_identical_sequences_merge_and_substrings_stay_separate(run_extend):
    rows = [row(1, 0, NOVEL_A, 0.95), row(2, 0, NOVEL_A, 0.91), row(3, 0, f"SS{NOVEL_A}GG", 0.93)]

    result, records, manifest = run_extend({"HumanP1_A1": rows})

    assert sorted(appended_sequences(records)) == sorted([NOVEL_A, f"SS{NOVEL_A}GG"])
    assert (result.stats.selected, result.stats.appended) == (3, 2)
    by_sequence = {entry["sequence"]: entry for entry in manifest.values()}
    assert by_sequence[NOVEL_A]["n_spectra"] == 2
    assert by_sequence[NOVEL_A]["best_score"] == 0.95
    assert by_sequence[f"SS{NOVEL_A}GG"]["n_spectra"] == 1


def test_noncanonical_substring_and_superstring_are_both_appended(run_extend):
    rows = [row(1, 0, NUORF_PREDICTED, 0.95), row(2, 0, f"GRR{NUORF_PREDICTED}MPS", 0.92)]

    result, records, manifest = run_extend({"HumanP1_A1": rows})

    assert sorted(sequence for _, sequence in accessions(records)) == sorted(
        [NUORF_REFERENCE, f"GRR{NUORF_REFERENCE}MPS"]
    )
    assert result.stats.appended_noncanonical == 2
    by_sequence = {entry["sequence"]: entry for entry in manifest.values()}
    assert by_sequence[f"GRR{NUORF_REFERENCE}MPS"]["predicted_sequence"] == f"GRR{NUORF_PREDICTED}MPS"
    assert all(entry["n_spectra"] == 1 for entry in by_sequence.values())


@pytest.mark.parametrize(("mass_equiv", "expected_appended", "expected_canonical"), [(True, 0, 1), (False, 1, 0)])
def test_noncanonical_match_yields_to_a_canonical_mass_equivalent_alternative(
    tmp_path: Path, *, mass_equiv: bool, expected_appended: int, expected_canonical: int
):
    reference = tmp_path / "reference.fasta"
    write_fasta(
        reference, [("ENST0001.1|nuORF", NUORF_REFERENCE), ("sp|P2|GGVAR_HUMAN", NUORF_REFERENCE.replace("N", "GG", 1))]
    )
    predictions = tmp_path / "HumanP1_A1_predictions.csv"
    write_predictions(predictions, [row(1, 0, NUORF_PREDICTED, 0.95)])
    output = tmp_path / "extended.fasta"

    result = extend_fasta([str(predictions)], reference, output, 0.9, FilterOptions(mass_equiv=mass_equiv))

    assert result.stats.appended_noncanonical == expected_appended
    assert result.stats.discarded_canonical == expected_canonical
    assert len(appended(read_fasta_records(output))) == expected_appended


def test_header_tag_lists_at_most_five_noncanonical_ids(tmp_path: Path):
    reference = tmp_path / "nuorfs.fasta"
    write_fasta(reference, [(f"ENST{index:04d}.1|nuORF", f"GRR{NUORF_REFERENCE}MPS") for index in range(7)])
    predictions = tmp_path / "HumanP1_A1_predictions.csv"
    write_predictions(predictions, [row(1, 0, NUORF_PREDICTED, 0.95)])
    output = tmp_path / "extended.fasta"

    extend_fasta([str(predictions)], reference, output, 0.9, FilterOptions())

    header, sequence = appended(read_fasta_records(output))[0]
    assert sequence == NUORF_REFERENCE
    assert header.startswith("a|alphanovo_nc_1|alphanovo_nc_1 ")
    assert header.endswith(
        " noncanonical=exact:ENST0000.1|nuORF;ENST0001.1|nuORF;ENST0002.1|nuORF;ENST0003.1|nuORF;ENST0004.1|nuORF+2"
    )
    manifest = json.loads(manifest_path(output).read_text(encoding="utf-8"))
    assert len(manifest["alphanovo_nc_1"]["noncanonical_proteins"]) == 7
    assert manifest["alphanovo_nc_1"]["matched_protein"] == "ENST0000.1|nuORF"


def test_rows_with_unknown_token_are_not_candidates(run_extend):
    rows = [row(1, 0, "WHYR<TIDVSAK", 0.99), row(1, 1, NOVEL_B, 0.95)]

    result, records, _ = run_extend({"HumanP1_A1": rows})

    assert appended_sequences(records) == [NOVEL_B]
    assert result.stats.candidate_rows == 1


def test_missing_spec_idx_column_is_rejected(tmp_path: Path, reference_fasta: Path):
    predictions = tmp_path / "predictions.csv"
    pd.DataFrame({"peptide_prediction_detokenized_unmodified": [NOVEL_A], "score": [0.95]}).to_csv(
        predictions, index=False
    )

    with pytest.raises(ValueError, match="spec_idx"):
        extend_fasta([str(predictions)], reference_fasta, tmp_path / "extended.fasta", 0.9, FilterOptions())


def test_cli_wires_contaminants_and_canonical_prefixes(tmp_path: Path, reference_fasta: Path, contaminant_fasta: Path):
    prediction_dir = tmp_path / "predictions"
    prediction_dir.mkdir()
    predictions = prediction_dir / "HumanP1_C3_predictions.csv"
    write_predictions(
        predictions,
        [row(1, 0, NUORF_PREDICTED, 0.95), row(2, 0, CONTAMINANT_PEPTIDE, 0.95), row(3, 0, NOVEL_A, 0.95)],
    )
    output = tmp_path / "cli_extended.fasta"

    result = CliRunner().invoke(
        app,
        [
            *("--predictions", str(predictions)),
            *("--fasta", str(reference_fasta)),
            *("--output-fasta", str(output)),
            *("--min-score", "0.9"),
            *("--contaminants", str(contaminant_fasta)),
            *("--canonical-prefixes", "sp|", "--canonical-prefixes", "ENST"),
            *("--min-length", "8", "--max-length", "14"),
            *("--prefix", "novel"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "discarded_canonical=1 | discarded_contaminant=1 | explained_noncanonical=0 | unexplained=1" in result.output
    assert "appended_novel=1 | appended_noncanonical=0" in result.output
    assert appended(read_fasta_records(output), prefix="novel") == [("a|novel_1|novel_1 samples=C3", NOVEL_A)]
    assert json.loads(manifest_path(output).read_text(encoding="utf-8")).keys() == {"novel_1"}


@pytest.mark.parametrize(("depth", "expected_canonical"), [(1, 0), (2, 1)])
def test_cam_canonical_exclusion_obeys_configured_depth(run_extend, reference_fasta: Path, depth, expected_canonical):
    write_fasta(reference_fasta, [(CANONICAL_ID, "WWACGDCGEWW")])
    candidate = row(1, 0, "ACDCE", 0.95)
    candidate["peptide_prediction_detokenized"] = "A[Carbamidomethyl@C]D[Carbamidomethyl@C]E"

    result, records, _ = run_extend(
        {"HumanP1_A1": [candidate]},
        options=FilterOptions(mass_equiv_max_substitutions=depth),
    )

    assert result.stats.discarded_canonical == expected_canonical
    assert appended_sequences(records) == ([] if expected_canonical else ["ACDCE"])


def test_candidate_table_lists_all_beams_of_participating_spectra_and_top_beams_of_skipped_ones(
    tmp_path: Path, reference_fasta: Path, contaminant_fasta: Path
):
    rows = [
        row(1, 0, NOVEL_A, 0.95),
        row(1, 1, CANONICAL_PEPTIDE, 0.3),
        row(2, 0, NUORF_PREDICTED, 0.96),
        row(2, 1, NOVEL_B, 0.5),
        row(3, 0, NOVEL_C, 0.97),
        row(4, 1, CONTAMINANT_PEPTIDE, 0.2),
        row(4, 0, NOVEL_B, 0.4),
        row(5, 0, CANONICAL_PEPTIDE, 0.99),
        row(6, 0, CONTAMINANT_PEPTIDE, 0.95),
    ]
    for entry in rows:
        entry.update(prec_charge=2, prec_mz=500.25)
    prediction_dir = tmp_path / "predictions"
    prediction_dir.mkdir()
    write_predictions(prediction_dir / "HumanP1_A1_predictions.csv", rows)
    table_path = tmp_path / "candidates.parquet"

    result = extend_fasta(
        [str(prediction_dir / "HumanP1_A1_predictions.csv")],
        reference_fasta,
        tmp_path / "extended.fasta",
        0.9,
        FilterOptions(),
        contaminant_paths=[contaminant_fasta],
        candidate_table=table_path,
    )
    table = pd.read_parquet(table_path).sort_values(["spec_idx", "beam_rank"]).reset_index(drop=True)

    assert [entry.sequence for entry in result.appended] == [NOVEL_C, NUORF_REFERENCE]
    assert table[["spec_idx", "beam_rank"]].to_numpy().tolist() == [
        [1, 0],
        [1, 1],
        [2, 0],
        [2, 1],
        [3, 0],
        [4, 0],
        [5, 0],
        [6, 0],
    ]
    assert table["participates"].tolist() == [True, True, True, True, True, False, True, True]
    # The contaminant fixture repeats CANONICAL_ID, so hits on it count as contaminant hits.
    assert table["spectrum_verdict"].tolist() == [
        "discarded_contaminant",
        "discarded_contaminant",
        "explained_noncanonical",
        "explained_noncanonical",
        "unexplained",
        "skipped_no_candidate",
        "discarded_contaminant",
        "discarded_contaminant",
    ]
    assert table["match_kind"].tolist() == [
        "unmatched",
        "contaminant",
        "noncanonical",
        "unmatched",
        "unmatched",
        "unmatched",
        "contaminant",
        "contaminant",
    ]
    assert table["match_layer"].tolist() == ["", "exact", "exact", "", "", "", "exact", "exact"]
    assert table["matched_proteins"].tolist() == [
        "",
        CANONICAL_ID,
        NUORF_ID,
        "",
        "",
        "",
        CANONICAL_ID,
        "sp|cRAP001|P00330|ADH1_YEAST",
    ]
    assert table["appended_sequence"].tolist() == ["", "", NUORF_REFERENCE, "", NOVEL_C, "", "", ""]
    assert table["sample"].unique().tolist() == ["A1"]
    assert table["prediction"].tolist() == [
        NOVEL_A,
        CANONICAL_PEPTIDE,
        NUORF_PREDICTED,
        NOVEL_B,
        NOVEL_C,
        NOVEL_B,
        CANONICAL_PEPTIDE,
        CONTAMINANT_PEPTIDE,
    ]
    assert table["prec_charge"].eq(2).all()
    assert table["prec_mz"].eq(500.25).all()


def test_candidate_table_reports_missing_precursor_columns_as_nan(run_extend, tmp_path: Path, reference_fasta: Path):
    prediction_dir = tmp_path / "predictions"
    prediction_dir.mkdir()
    write_predictions(prediction_dir / "HumanP1_B2_predictions.csv", [row(1, 0, NOVEL_A, 0.95)])
    table_path = tmp_path / "candidates.parquet"

    extend_fasta(
        [str(prediction_dir / "HumanP1_B2_predictions.csv")],
        reference_fasta,
        tmp_path / "extended.fasta",
        0.9,
        FilterOptions(),
        candidate_table=table_path,
    )
    table = pd.read_parquet(table_path)

    assert table["prec_charge"].isna().all()
    assert table["prec_mz"].isna().all()
    assert table["appended_sequence"].tolist() == [NOVEL_A]
