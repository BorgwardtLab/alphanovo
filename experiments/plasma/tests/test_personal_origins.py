from pathlib import Path

import pandas as pd
import pytest

from experiments.plasma.fasta_match import QuerySet, queries_for
from experiments.plasma.fasta_match import match as relation_match
from experiments.plasma.personal_origins import (
    Variant,
    assign_origins,
    build_search_index,
    concordance,
    donor_sample,
    load_personal_proteomes,
    read_identifications,
    read_personal_proteome,
    read_protein_fasta,
    replication,
    variant_carriers,
)
from experiments.plasma.plasma_config import DONORS

CANON = "SLLHSNGYTYLDLLR"
VARIANT_PEP = "NLELGLSQGSFAFLHK"
IG_PEP = "CARDYWGQGTLVTVSSGGGWDK"


@pytest.fixture
def ig_presence() -> dict[str, set[str]]:
    return {"Ind1": {IG_PEP}, "Ind2": set(), "Ind3": set()}


def test_reference_sequences_are_il_collapsed(tmp_path: Path) -> None:
    path = tmp_path / "ref.fasta"
    path.write_text(">sp|P1|A\nMKVIIPSLL\nQVQLI\n>sp|P2|B\nDLVMTQ\n")

    assert read_protein_fasta(path) == ["MKVIIPSIIQVQII", "DIVMTQ"]


def test_a_canonical_peptide_outranks_every_personal_origin(ig_presence: dict[str, set[str]]) -> None:
    """A peptide in the reference is shared by construction, even if a repertoire has it too."""
    origins = assign_origins([IG_PEP], {IG_PEP}, {}, ig_presence).set_index("peptide")

    assert origins.loc[IG_PEP, "origin"] == "CDS"
    assert origins.loc[IG_PEP, "sharing"] == "shared_reference"


def test_a_variant_peptide_outranks_a_repertoire_match(ig_presence: dict[str, set[str]]) -> None:
    origins = assign_origins([IG_PEP], set(), {IG_PEP: {"Ind2"}}, ig_presence).set_index("peptide")

    assert origins.loc[IG_PEP, "origin"] == "CDS_variant"


def test_one_owner_is_private_and_several_are_public(ig_presence: dict[str, set[str]]) -> None:
    origins = assign_origins([IG_PEP, VARIANT_PEP], set(), {VARIANT_PEP: {"Ind1", "Ind3"}}, ig_presence)
    by_peptide = origins.set_index("peptide")

    assert by_peptide.loc[IG_PEP, "sharing"] == "private"
    assert by_peptide.loc[VARIANT_PEP, "sharing"] == "public"
    assert by_peptide.loc[VARIANT_PEP, "n_donors_origin"] == 2


def test_a_peptide_no_database_explains_is_unassigned(ig_presence: dict[str, set[str]]) -> None:
    origins = assign_origins([CANON], set(), {}, ig_presence).set_index("peptide")

    assert origins.loc[CANON, "origin"] == "unassigned"


def test_a_variant_is_only_recovered_when_the_peptide_spans_it() -> None:
    """Matching elsewhere in a mutated protein is reference sequence, not evidence.

    Both sides are I/L-collapsed, as ``read_personal_proteome`` and the query expansion leave them.
    """
    protein = "AAAAAKNIEIGISQGSFAFIHKDDDDDR"
    spanning = "NIEIGISQGSFAFIHK"
    downstream = "DDDDDR"
    position = protein.index("S", protein.index("QGS")) + 1
    proteomes = {"Ind1": [Variant("Q9UK55", "SERPINA10", "T161S", position, protein)]}

    automaton, hit_index = build_search_index([spanning, downstream], modified={})
    queries = QuerySet(peptides={spanning, downstream}, bags={}, modified={})
    carriers = variant_carriers(proteomes, automaton, hit_index, queries)

    assert carriers[spanning] == {"Ind1"}
    assert downstream not in carriers


def test_the_relation_reports_a_mass_equivalent_match() -> None:
    peptide = "AAANAAA"
    result = relation_match(QuerySet(peptides={peptide}, bags={}, modified={}), {"record": "KAAAGGAAAR"})

    assert result.mass_equiv == {peptide}
    assert result.found == {peptide}


def test_the_relation_reports_an_exact_match() -> None:
    peptide = "PEPTIDEKR"
    result = relation_match(QuerySet(peptides={peptide}, bags={}, modified={}), {"record": f"AA{peptide}ZZ"})

    assert result.exact == {peptide}
    assert result.found == {peptide}


def test_the_relation_reports_an_unresolved_region_match() -> None:
    peptide = "MASTERKDEF"
    queries = QuerySet(peptides={peptide}, bags={peptide: "MASTER[KDE]F"}, modified={})

    result = relation_match(queries, {"record": "AAMASTEREDKFZZ"})

    assert result.bags == {peptide}
    assert result.found == {peptide}


def test_the_relation_reports_an_unsearchable_unresolved_region() -> None:
    peptide = "AGADEKLMN"
    queries = QuerySet(peptides={peptide}, bags={peptide: "[AG][ADEK][LMN]"}, modified={})

    result = relation_match(queries, {"record": "ZZZZZZZZZZ"})

    assert result.unsearchable == {peptide}
    assert result.found == set()


def test_a_mass_equivalent_span_is_measured_on_the_matched_string() -> None:
    """The GG spelling is one residue longer, so a peptide-length span would drop the variant."""
    peptide = "AAANAAA"
    protein = "KAAAGGAAAR"
    proteomes = {"Ind1": [Variant("Q9UK55", "SERPINA10", "A2G", 2, protein)]}

    automaton, hit_index = build_search_index([peptide], modified={})
    queries = QuerySet(peptides={peptide}, bags={}, modified={})
    carriers = variant_carriers(proteomes, automaton, hit_index, queries)

    assert carriers[peptide] == {"Ind1"}


def test_dia_only_peptides_do_not_enter_the_origin_queries(tmp_path: Path) -> None:
    predicted = "PREDICTEDK"
    dia_only = "DIAFNYKRR"
    predictions_dir = tmp_path / "predictions"
    predictions_dir.mkdir()
    pd.DataFrame(
        [
            {
                "peptide_prediction_detokenized_unmodified": predicted,
                "sequence_with_bags": predicted,
                "score": 0.95,
            }
        ]
    ).to_csv(predictions_dir / "sample_Ind1_predictions.csv", index=False)

    queries = queries_for({predicted, dia_only}, predictions_dir, min_score=0.9)

    assert queries.peptides == {predicted}


def test_personal_proteome_headers_yield_the_variant_position(tmp_path: Path) -> None:
    path = tmp_path / "s14_mutated_peptide_sequences.fasta"
    path.write_text(
        ">sp|Q9UK55_T161S|ZPI_HUMAN Protein Z-dependent protease inhibitor p.Thr161Ser "
        "OS=Homo sapiens OX=9606 GN=SERPINA10 PE=1 SV=1\nMKVVPSLLLSV\n"
    )

    variants = read_personal_proteome(path)

    assert len(variants) == 1
    assert variants[0].gene == "SERPINA10"
    assert variants[0].change == "T161S"
    assert variants[0].position == 161


def test_personal_proteomes_require_the_complete_expected_wgs_roster(tmp_path: Path) -> None:
    fasta = ">sp|P00001_A1V|PROTEIN_HUMAN Protein p.Ala1Val OS=Homo sapiens GN=GENE PE=1 SV=1\nVPEPTIDEK\n"
    for donor in DONORS[:-1]:
        (tmp_path / f"{donor_sample(donor)}_mutated_peptide_sequences.fasta").write_text(fasta)

    with pytest.raises(FileNotFoundError, match=r"missing 1 personalized proteomes.*s18_"):
        load_personal_proteomes(tmp_path)

    (tmp_path / "s18_mutated_peptide_sequences.fasta").write_text(fasta)
    assert tuple(load_personal_proteomes(tmp_path)) == DONORS


def test_concordance_flags_a_private_peptide_seen_only_in_its_owner() -> None:
    origins = pd.DataFrame(
        [{"peptide": IG_PEP, "origin": "IG", "n_donors_origin": 1, "origin_donors": "Ind1", "sharing": "private"}]
    )
    ids = pd.DataFrame({"donor": ["Ind1"], "prep": ["Neat"], "peptide": [IG_PEP]})

    result = concordance(origins, ids).set_index("peptide")

    assert result.loc[IG_PEP, "n_donors_detected"] == 1
    assert result.loc[IG_PEP, "only_owner"]


def test_concordance_rejects_a_private_peptide_seen_in_a_stranger() -> None:
    origins = pd.DataFrame(
        [{"peptide": IG_PEP, "origin": "IG", "n_donors_origin": 1, "origin_donors": "Ind1", "sharing": "private"}]
    )
    ids = pd.DataFrame({"donor": ["Ind2"], "prep": ["Neat"], "peptide": [IG_PEP]})

    result = concordance(origins, ids).set_index("peptide")

    assert not result.loc[IG_PEP, "only_owner"]
    assert not result.loc[IG_PEP, "owner_detected"]


def test_replication_measures_neat_against_spec() -> None:
    ids = pd.DataFrame(
        {
            "donor": ["Ind1"] * 3 + ["Ind2"],
            "prep": ["Neat", "SPEC", "Neat", "SPEC"],
            "peptide": [CANON, CANON, IG_PEP, IG_PEP],
        }
    )

    paired = replication(ids).set_index("donor")

    assert paired.loc["Ind1", "both"] == 1
    assert paired.loc["Ind1", "jaccard"] == pytest.approx(0.5)
    assert paired.loc["Ind2", "neat"] == 0


@pytest.mark.parametrize(("donor", "sample"), [("Ind1", "s01"), ("Ind17", "s17")])
def test_donors_map_to_zero_padded_wgs_samples(donor: str, sample: str) -> None:
    assert donor_sample(donor) == sample


def test_identification_read_pushes_q_value_filter_and_excludes_nulls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = tmp_path / "report.parquet"
    pd.DataFrame(
        {
            "Run": ["DIA_Neat_Ind1_A", "DIA_SPEC_Ind2_B", "DIA_Neat_Ind3_C"],
            "Stripped.Sequence": ["PEPTIDEK", "REJECTEDK", "NULLVALUEK"],
            "Q.Value": [0.01, 0.02, None],
        }
    ).to_parquet(report, index=False)
    original = pd.read_parquet
    filters: list[object] = []

    def read_filtered(path: Path, **kwargs) -> pd.DataFrame:
        filters.append(kwargs.get("filters"))
        return original(path, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", read_filtered)

    accepted = read_identifications(tmp_path, q_max=0.01)

    assert accepted.to_dict("records") == [{"donor": "Ind1", "prep": "Neat", "peptide": "PEPTIDEK"}]
    assert filters == [[("Q.Value", "<=", 0.01)]]
