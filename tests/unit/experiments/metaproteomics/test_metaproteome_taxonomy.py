import numpy as np
import pandas as pd
import pytest
from alphabase.peptide.fragment import create_fragment_mz_dataframe

from experiments.metaproteomics_explorations import mapping_evidence as evidence
from experiments.metaproteomics_explorations import metaproteome_taxonomy as taxonomy
from experiments.metaproteomics_explorations.ncbi_taxonomy import load_taxonomy


@pytest.fixture
def ncbi(tmp_path):
    taxa = [
        (1, 1, "no rank"),
        (2, 1, "superkingdom"),
        (10, 2, "phylum"),
        (11, 10, "species"),
        (12, 10, "species"),
        (9606, 1, "species"),
    ]
    paths = {name: tmp_path / f"{name}.dmp" for name in ("nodes", "names", "merged", "delnodes")}
    paths["nodes"].write_text("".join(f"{taxid}\t|\t{parent}\t|\t{rank}\t|\n" for taxid, parent, rank in taxa))
    paths["names"].write_text(
        "".join(f"{taxid}\t|\tTaxon {taxid}\t|\t\t|\tscientific name\t|\n" for taxid, _, _ in taxa)
    )
    paths["merged"].write_text("111\t|\t11\t|\n")
    paths["delnodes"].write_text("222\t|\n")
    return load_taxonomy(*paths.values())


def test_retired_taxids_resolve_through_merges_and_deletions_stay_unplaced(ncbi):
    assert ncbi.resolved_lineage(111) == (1, 2, 10, 11)
    assert ncbi.resolved_lineage(222) is None
    assert ncbi.resolved_lineage(999) is None
    assert ncbi.source_group(11) == "microbial"


def test_annotation_keeps_each_peptidoform_of_one_scan_and_orders_modifications_by_site():
    sequences = ["PEPTIDEK", "MACKRKR"]
    psms = [
        {
            "sample": "run",
            "source": "appended",
            "native_scan": 7,
            "spectrum": "run.7.7.2",
            "sequence": sequence,
            "norm": sequence,
            "charge": 2,
            "_tmp_mods": assigned,
            "observed_neutral_mass": 1000.0,
            "calculated_neutral_mass": 1000.0,
            "precursor_mz": 501.007276,
            "rt": 1.0,
        }
        for sequence, assigned in zip(sequences, ["", "3C(57.0214), 1M(15.9949)"], strict=True)
    ]
    translator = evidence.MSFraggerModificationTranslator(list(evidence.MODIFICATIONS), 0.0001, {})
    translated = list(evidence.translate_batch(psms, translator))
    frame = pd.DataFrame(translated).assign(nAA=lambda value: value.sequence.str.len())
    fragments = ["b_z1", "y_z1"]
    measured = create_fragment_mz_dataframe(frame, fragments).to_numpy().ravel()
    measured = np.unique(measured[measured > 0])

    class Reader:
        def __init__(self):
            self.default_index = {"scan=7": 1}

        def get_by_id(self, native_id):
            return {
                "id": native_id,
                "ms level": 2,
                "m/z array": measured,
                "intensity array": np.ones_like(measured),
                "precursorList": {"precursor": [{"selectedIonList": {"selectedIon": [{"charge state": 2}]}}]},
            }

    records, reads, _ = evidence.annotate_batch(translated, Reader(), {7: "scan=7"}, fragments)
    by_sequence = {row["sequence"]: row for row in records}
    assert reads == 1
    assert {row["pattern"] for row in records} == set(sequences)
    assert (by_sequence["MACKRKR"]["mods"], by_sequence["MACKRKR"]["mod_sites"]) == (
        "Oxidation@M;Carbamidomethyl@C",
        "1;3",
    )


def test_queries_keep_shared_variants_per_peptide_and_cam_variants_per_modified_form():
    psms = pd.DataFrame(
        {
            "norm": ["NGPEPTIDEK", "GGGPEPTIDEK", "ACDEFGHK"],
            "sequence": ["NGPEPTIDEK", "GGGPEPTIDEK", "ACDEFGHK"],
            "mods": ["", "", "Carbamidomethyl@C"],
            "mod_sites": ["", "", "2"],
            "bag": [None, "GGG[EP]PTIDEK", None],
        }
    )
    queries = taxonomy.peptide_queries(psms)
    sequences = queries.loc[queries["kind"].eq("sequence")].groupby("value")["norm"].agg(set)
    assert sequences["GGGPEPTIDEK"] == {"NGPEPTIDEK", "GGGPEPTIDEK"}
    cam_only = set(sequences.index) - set(taxonomy.peptide_queries(psms.assign(mods="", mod_sites=""))["value"])
    assert cam_only
    assert all(sequences[value] == {"ACDEFGHK"} for value in cam_only)
    assert queries.loc[queries["kind"].eq("bag"), ["norm", "value"]].to_numpy().tolist() == [
        ["GGGPEPTIDEK", "GGG[EP]PTIDEK"]
    ]


@pytest.fixture
def scanned(tmp_path):
    psms = pd.DataFrame(
        {
            "norm": ["SPLIT", "SPLIT", "MERGED", "UNSEARCHED", "HOST", "NONE"],
            "source": ["catalogue", "appended", "appended", "appended", "catalogue", "appended"],
            "bag_searchable": [True, True, True, False, True, True],
        }
    )
    psms.to_parquet(tmp_path / "psms.parquet")
    links = pd.DataFrame(
        {"norm": ["SPLIT", "SPLIT", "MERGED", "UNSEARCHED", "HOST", "NONE"], "query_id": [1, 2, 3, 4, 5, 6]}
    )
    links.to_parquet(tmp_path / "peptide_queries.parquet")
    tables = {
        "uniref100": pd.DataFrame(
            {
                "query_id": [1, 2, 3, 3, 4, 5],
                "taxid": [11, 12, 111, 222, 11, 9606],
                "human_representative": [False, False, False, False, False, False],
            }
        ),
        "uhgp90": pd.DataFrame({"query_id": [1]}),
        "human": pd.DataFrame({"query_id": pd.Series([], dtype="int64")}),
        "crap": pd.DataFrame({"query_id": [5]}),
    }
    hits = {}
    for name, table in tables.items():
        table.to_parquet(tmp_path / f"{name}.parquet")
        hits[name] = [str(tmp_path / f"{name}.parquet")]
    return tmp_path, hits


def test_peptide_taxonomy_takes_lca_and_separates_search_and_taxonomy_completeness(scanned, ncbi):
    peptides = taxonomy.peptide_taxonomy(*scanned, ncbi)
    assert peptides.loc["SPLIT", ["known_hit_lca", "all_hit_lca", "status"]].tolist() == [10, 10, "complete_hit"]
    assert peptides.loc["SPLIT", ["catalogue", "appended", "owner_count", "uhgp90_hit"]].tolist() == [
        True,
        True,
        2,
        True,
    ]
    assert peptides.loc["MERGED", ["known_hit_lca", "invalid_taxid_count", "status"]].tolist() == [
        11,
        1,
        "incomplete_taxonomy",
    ]
    assert pd.isna(peptides.loc["MERGED", "all_hit_lca"])
    assert peptides.loc["UNSEARCHED", "status"] == "incomplete_search_known_hits"
    assert peptides.loc["HOST", ["human_hit", "host_crap_present"]].tolist() == [True, True]
    assert peptides.loc["NONE", ["uniref_hit", "status"]].tolist() == [False, "complete_no_hit"]


def test_figure_table_names_only_complete_lcas_and_counts_species_once(scanned, ncbi):
    table = taxonomy.figure_table(taxonomy.peptide_taxonomy(*scanned, ncbi), ncbi).set_index("norm")
    assert table.loc["SPLIT", "phylum"] == "Taxon 10"
    assert pd.isna(table.loc["SPLIT", "species"])
    assert pd.isna(table.loc["MERGED", "species"])
    assert table.loc["UNSEARCHED", "source_group"] == "unresolved"
    assert table.loc["HOST", ["species", "source_group"]].tolist() == ["Taxon 9606", "human"]
    assert table.loc["SPLIT", "outside_catalogue_status"] == "catalogue_present"
    species = taxonomy.species_contributions(table.reset_index())
    assert species[["species", "catalogue_peptides", "total_peptides"]].to_numpy().tolist() == [["Taxon 9606", 1, 1]]
