import pandas as pd

from experiments.metaproteomics_explorations import reference_scan


def test_scan_finds_sequence_and_bag_queries_in_every_reference(tmp_path):
    queries = pd.DataFrame(
        {
            "query_id": [1, 2, 3, 4],
            "kind": ["sequence", "sequence", "bag", "bag"],
            "value": ["PEPTIDEK", "IEAGK", "ACD[FE]GHK", "[AC]K"],
            "searchable": [True, True, True, False],
        }
    )
    queries.to_parquet(tmp_path / "queries.parquet")
    fastas = {
        "uniref100": ">UniRef100_A one TaxID=11 RepID=A_HUMAN\nMPEPTIDEKR\n>UniRef100_B two TaxID=12 RepID=B_ECOLI\nACDEFGHKLEAGK\n",
        "uhgp90": ">GUT_1\nMMPEPTLDEK\n",
        "human": ">sp|P1|H\nWWW\n",
        "crap": ">sp|C1|C\nCAK\n",
    }
    references = {}
    for name, text in fastas.items():
        references[name] = tmp_path / f"{name}.fasta"
        references[name].write_text(text)
    hits = reference_scan.scan(tmp_path / "queries.parquet", references, tmp_path / "scan", workers=2)
    uniref = pd.concat(map(pd.read_parquet, hits["uniref100"])).sort_values("query_id", ignore_index=True)
    assert uniref.to_numpy().tolist() == [[1, 11, True], [2, 12, False], [3, 12, False]]
    assert pd.concat(map(pd.read_parquet, hits["uhgp90"]))["query_id"].tolist() == [1]
    assert pd.concat(map(pd.read_parquet, hits["crap"])).empty
