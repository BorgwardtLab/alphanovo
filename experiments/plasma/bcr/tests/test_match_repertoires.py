"""Donor repertoire matching and exact contaminant exclusion."""

import importlib
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.fasta_match import MatchResult, QuerySet
from experiments.plasma.plasma_config import DONORS

match_repertoires = importlib.import_module("04_match_repertoires")
app = match_repertoires.app
exclude_exact_contaminants = match_repertoires.exclude_exact_contaminants
load_population = match_repertoires.load_population
matched_records = match_repertoires.matched_records
relation_hits = match_repertoires.relation_hits
repertoire = match_repertoires.repertoire
sequence_field = match_repertoires.sequence_field
specificity = match_repertoires.specificity

# GG is mass-equivalent to N, so a repertoire spelling PEPTGGK explains a prediction of PEPTNK.
OWN_ONLY = "AVYYCARDIWGQGK"
SHARED = "QVQIVQSGAEVKKPGK"
MASS_EQUIVALENT = "AVYYCARDGGWGQK"
MASS_EQUIVALENT_SPELLING = "AVYYCARDNWGQK"


def _candidates(path: Path, rows: list[dict]) -> Path:
    """Write the stage 03 candidate columns consumed by the matcher."""
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def _row(individual: int, peptide: str, **overrides: object) -> dict:
    return {
        "individual": individual,
        "peptide": peptide,
        "peptide_il": normalize_peptide_sequence(peptide),
        "peptide_mod": overrides.get("peptide_mod", peptide),
        "sequence_with_bags": overrides.get("sequence_with_bags", "nan"),
    }


@pytest.fixture
def candidates(tmp_path: Path) -> Path:
    return _candidates(
        tmp_path / "dia_confirmed_candidates.parquet",
        [_row(1, OWN_ONLY), _row(1, SHARED), _row(2, SHARED)],
    )


def _write_records(path: Path, rows: list[tuple[str, ...]]) -> Path:
    """Write a record table shaped like the one ``airr_to_fasta`` builds beside a FASTA."""
    frame = pd.DataFrame(rows, columns=["name", "sequence", "sequence_id", "locus", "v_call", "j_call", "cdr3_aa"])
    for region in ("fwr1_aa", "cdr1_aa", "fwr2_aa", "cdr2_aa", "fwr3_aa", "fwr4_aa"):
        frame[region] = ""
    frame["sequence_alignment_aa"] = frame["sequence"]
    frame.to_parquet(path, index=False)
    return path


@pytest.fixture
def ig_fasta_dir(tmp_path: Path) -> Path:
    """Two donor repertoires: Ind1 holds both of its peptides, Ind2 holds only the shared one.

    Each FASTA gets the record table that names its entries, because a hit lands on a sequence and
    is reported as the reads carrying it. Ind1's own-only entry carries two reads, so a peptide
    matching it must be reported twice.
    """
    out = tmp_path / "ig_fasta"
    out.mkdir()
    (out / "Ind1.ig.fasta").write_text(f">IGH_a locus=IGH copies=2\nPREFIX{OWN_ONLY}SUFFIX\n>IGH_b\nQQ{SHARED}QQ\n")
    (out / "Ind2.ig.fasta").write_text(f">IGK_c locus=IGK copies=1\nZZ{SHARED}ZZ\n")
    for donor in DONORS[2:]:
        (out / f"{donor}.ig.fasta").write_text(f">{donor}_record\nAAAAAAAAAAAAAAAA\n")
    _write_records(
        out / "Ind1.ig.records.parquet",
        [
            ("IGH_a", f"PREFIX{OWN_ONLY}SUFFIX", "r1", "IGH", "IGHV3-23", "IGHJ4", "CARDIW"),
            ("IGH_a", f"PREFIX{OWN_ONLY}SUFFIX", "r2", "IGH", "IGHV3-23", "IGHJ4", "CARDIW"),
            ("IGH_b", f"QQ{SHARED}QQ", "r3", "IGH", "IGHV1-2", "IGHJ6", "CQQYW"),
        ],
    )
    _write_records(
        out / "Ind2.ig.records.parquet", [("IGK_c", f"ZZ{SHARED}ZZ", "r9", "IGK", "IGKV1-5", "IGKJ1", "CQSYW")]
    )
    pd.DataFrame([{"donor": donor, "sequence_field": "sequence_alignment_aa"} for donor in DONORS]).to_csv(
        out / "ig_fasta_manifest.tsv", sep="\t", index=False
    )
    return out


def test_population_contains_exactly_the_stage_03_candidates(candidates: Path) -> None:
    queries = load_population(candidates).queries

    assert set(queries) == {"Ind1", "Ind2"}
    assert queries["Ind1"].peptides == {OWN_ONLY, SHARED}
    assert queries["Ind2"].peptides == {SHARED}


def test_population_uses_the_stage_03_il_normalization(tmp_path: Path) -> None:
    path = _candidates(tmp_path / "c.parquet", [_row(3, "PEPTLDEKLLL")])

    queries = load_population(path).queries

    assert queries["Ind3"].peptides == {"PEPTIDEKIII"}


def test_a_carbamidomethyl_prediction_supplies_mass_equivalent_spellings(tmp_path: Path) -> None:
    """The modified spelling supplies the carbamidomethyl-to-CG/GC expansion."""
    path = _candidates(
        tmp_path / "c.parquet",
        [_row(1, "MYCADEFHKAA", peptide_mod="MY[Carbamidomethyl@C]ADEFHKAA")],
    )

    queries = load_population(path).queries

    assert queries["Ind1"].modified == {"MYCADEFHKAA": {"MY[Carbamidomethyl@C]ADEFHKAA"}}


def test_a_bag_pattern_is_carried_and_an_absent_one_is_not(tmp_path: Path) -> None:
    path = _candidates(
        tmp_path / "c.parquet",
        [
            _row(1, "MASTERKDEFGH", sequence_with_bags="MASTER[KDE]FGH"),
            _row(1, "QVQIVQSGAEVK", sequence_with_bags="nan"),
        ],
    )

    queries = load_population(path).queries

    assert queries["Ind1"].bags == {"MASTERKDEFGH": "MASTER[KDE]FGH"}


def test_empty_candidate_table_fails_loudly(tmp_path: Path) -> None:
    path = _candidates(tmp_path / "c.parquet", [_row(1, OWN_ONLY)])
    pd.read_parquet(path).iloc[0:0].to_parquet(path, index=False)

    with pytest.raises(ValueError, match="contains no candidate"):
        load_population(path)


def test_a_repertoire_is_searched_as_one_entry_per_donor(ig_fasta_dir: Path) -> None:
    """Records are joined so one scan covers a donor, and no peptide contains the join character."""
    reference = repertoire(ig_fasta_dir, "Ind1")

    assert list(reference) == ["Ind1"]
    assert "\n" in reference["Ind1"]
    assert OWN_ONLY in reference["Ind1"]


def test_a_donor_without_a_repertoire_fails_loudly(ig_fasta_dir: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing repertoire FASTA"):
        repertoire(ig_fasta_dir, "Ind19")


def test_the_sequence_field_comes_from_the_manifest(ig_fasta_dir: Path) -> None:
    assert sequence_field(ig_fasta_dir) == "sequence_alignment_aa"


def test_fasta_directories_that_mix_two_generations_are_rejected(ig_fasta_dir: Path) -> None:
    """A grid assembled from two FASTA generations would mix two questions in one number."""
    pd.DataFrame(
        [
            {"donor": "Ind1", "sequence_field": "sequence_alignment_aa"},
            {"donor": "Ind2", "sequence_field": "sequence_aa"},
        ]
    ).to_csv(ig_fasta_dir / "ig_fasta_manifest.tsv", sep="\t", index=False)

    with pytest.raises(ValueError, match="mixes sequence fields"):
        sequence_field(ig_fasta_dir)


def test_a_match_is_reported_once_per_read_carrying_the_sequence(
    candidates: Path, ig_fasta_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The FASTA deduplicates sequences, so the record table is what turns one hit into its reads."""
    population = load_population(candidates)
    original_read_parquet = pd.read_parquet
    read_arguments: list[dict] = []

    def read_projected(path: Path, **kwargs) -> pd.DataFrame:
        read_arguments.append(kwargs)
        return original_read_parquet(path, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", read_projected)

    rows = matched_records("Ind1", {OWN_ONLY}, population, ig_fasta_dir)

    assert [row["sequence_id"] for row in rows] == ["r1", "r2"]
    assert {row["v_call"] for row in rows} == {"IGHV3-23"}
    assert {row["match_layer"] for row in rows} == {"exact"}
    assert {row["spelled_positions"] for row in rows} == {len(OWN_ONLY)}
    assert read_arguments == [
        {
            "columns": ["name", "sequence_id", "locus", "v_call", "j_call", "cdr3_aa"],
            "filters": [("name", "in", ["IGH_a"])],
        }
    ]


def test_an_equal_mass_match_states_fewer_positions_than_the_peptide_has(tmp_path: Path) -> None:
    """A rewrite leaves part of the peptide carrying mass and nothing else, and the row says so."""
    path = _candidates(tmp_path / "c.parquet", [_row(1, MASS_EQUIVALENT)])
    out = tmp_path / "ig_fasta"
    out.mkdir()
    (out / "Ind1.ig.fasta").write_text(f">IGH_z\nPREFIX{MASS_EQUIVALENT_SPELLING}SUFFIX\n")
    _write_records(
        out / "Ind1.ig.records.parquet",
        [("IGH_z", f"PREFIX{MASS_EQUIVALENT_SPELLING}SUFFIX", "r7", "IGH", "IGHV4-34", "IGHJ5", "CARDGGW")],
    )
    population = load_population(path)

    rows = matched_records("Ind1", {MASS_EQUIVALENT}, population, out)

    assert [row["match_layer"] for row in rows] == ["mass_equivalent"]
    assert rows[0]["matched_spelling"] == MASS_EQUIVALENT_SPELLING
    assert rows[0]["spelled_positions"] < len(MASS_EQUIVALENT)


def test_the_rollup_separates_own_hits_from_cross_donor_hits(candidates: Path, ig_fasta_dir: Path) -> None:
    population = load_population(candidates)
    hits = relation_hits(population.queries, ig_fasta_dir, workers=1)

    rollup, cross_rows, specific = specificity(hits, population)

    ind1 = rollup[rollup["individual"] == 1].iloc[0]
    assert ind1["n_candidate_peptides"] == 2
    assert ind1["n_with_self_BCR_hit"] == 2
    assert ind1["n_also_in_other_individuals"] == 1
    assert ind1["n_individual_specific_BCR_hit"] == 1
    assert specific["Ind1"] == {OWN_ONLY}
    assert [row["peptide"] for row in cross_rows if row["peptide_owner"] == 1] == [SHARED]


def test_each_fixed_roster_repertoire_is_scanned_once_for_all_owners(
    candidates: Path,
    ig_fasta_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ind18 has no candidates but its repertoire remains an off-owner control."""
    population = load_population(candidates)
    calls: list[str] = []

    original_match = match_repertoires.match

    def counted_match(queries: QuerySet, reference: dict[str, str]) -> MatchResult:
        calls.extend(reference)
        return original_match(queries, reference)

    monkeypatch.setattr(match_repertoires, "match", counted_match)
    hits = relation_hits(population.queries, ig_fasta_dir, workers=1)

    assert calls == list(DONORS)
    assert set(hits["Ind1"]) == set(DONORS)
    assert hits["Ind1"]["Ind18"] == set()
    assert hits["Ind2"]["Ind1"] == {SHARED}


def test_scanning_repertoires_in_parallel_finds_what_scanning_them_in_turn_finds(
    candidates: Path, ig_fasta_dir: Path
) -> None:
    """Ownership is per repertoire, so splitting the scan across processes cannot move a witness."""
    population = load_population(candidates)

    serial = relation_hits(population.queries, ig_fasta_dir, workers=1)
    parallel = relation_hits(population.queries, ig_fasta_dir, workers=2)

    assert serial == parallel


def test_exact_contaminant_is_excluded_before_the_donor_specific_table(tmp_path: Path) -> None:
    contaminant_fasta = tmp_path / "contaminants.fasta"
    contaminant_fasta.write_text(">trypsin\nAAAVYYCARDIWGQGKZZ\n")
    candidates = pd.DataFrame(
        [
            {"individual": 1, "peptide": OWN_ONLY, "peptide_il": OWN_ONLY},
            {"individual": 2, "peptide": SHARED, "peptide_il": SHARED},
        ]
    )

    retained, excluded = exclude_exact_contaminants(candidates, contaminant_fasta)

    assert retained["peptide"].tolist() == [SHARED]
    assert excluded[["peptide", "contaminant_entries"]].to_dict("records") == [
        {"peptide": OWN_ONLY, "contaminant_entries": "trypsin"}
    ]


def test_pipeline_publishes_no_donor_specific_row_for_an_exact_contaminant(
    candidates: Path,
    ig_fasta_dir: Path,
    tmp_path: Path,
) -> None:
    contaminant_fasta = tmp_path / "contaminants.fasta"
    contaminant_fasta.write_text(f">trypsin\nAA{OWN_ONLY}ZZ\n")
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    match_repertoires.main(
        candidates=candidates,
        ig_fasta_dir=ig_fasta_dir,
        contaminant_fasta=contaminant_fasta,
        results_dir=results_dir,
        out_dir=None,
        workers=1,
    )

    final = pd.read_csv(results_dir / "donor_specific_peptides.tsv", sep="\t")
    exclusions = pd.read_csv(results_dir / "04_match_repertoires" / "contaminant_exclusions.tsv", sep="\t")
    assert final.empty
    assert exclusions["peptide"].tolist() == [OWN_ONLY]


def test_cli_exposes_the_candidate_matching_command() -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "--candidates" in result.stdout
    assert "--dia-confirmed-root" not in result.stdout
    assert "column" not in result.stdout
    assert "combine" not in result.stdout
