"""Exact peptide scans of UHGP100 keep every coordinate, and baseline presence comes from the taxonomy scan."""

from pathlib import Path

import pandas as pd
import pytest

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import uhgp_clustering_mapping as mapping

CATALOGUE_PROTEINS = [
    ("member description", "PEPTLDEKVVVVVVVK"),
    ("repeat", "AAAA"),
    ("same first record", "LIL"),
    ("same second record", "LLL"),
    ("unmatched", "GGGG"),
]
TAXONOMY_HITS = {"uhgp90": ["AAA"], "human": ["PEPTLDEK", "AAAK"], "crap": [], "uniref100": ["VVVVVVVK"]}


@pytest.fixture
def frozen_run(tmp_path: Path, request: pytest.FixtureRequest) -> dict:
    population = tmp_path / "population"
    population.mkdir()
    catalogue = tmp_path / "uhgp100.faa"
    catalogue.write_text(
        "".join(f">{header}\n{sequence[:3]}\n{sequence[3:]}\n" for header, sequence in CATALOGUE_PROTEINS)
    )
    norms = (
        []
        if getattr(request, "param", False)
        else [normalize_peptide_sequence(value) for value in ("PEPTLDEK", "VVVVVVVK", "AAA", "AAAK", "LIL", "NOHIT")]
    )
    pd.DataFrame(
        {
            "norm": pd.Series(norms, dtype=str),
            "accepted_an_plus": pd.Series([True] * len(norms), dtype=bool),
            "appended_assignment": pd.Series([True] * len(norms), dtype=bool),
        }
    ).to_parquet(population / "peptides.parquet", index=False)
    taxonomy = tmp_path / "taxonomy"
    taxonomy.mkdir()
    query_ids = {norm: query_id for query_id, norm in enumerate(norms)}
    pd.DataFrame(
        {
            "query_id": pd.Series([*query_ids.values(), len(norms)], dtype="int64"),
            "kind": ["sequence"] * len(norms) + ["bag"],
            "value": [*query_ids, "NOHIT"],
        }
    ).to_parquet(taxonomy / "queries.parquet", index=False)
    for reference, found in TAXONOMY_HITS.items():
        (taxonomy / "scan" / reference).mkdir(parents=True)
        ids = [query_ids[norm] for norm in found if norm in query_ids]
        pd.DataFrame({"query_id": pd.Series(ids, dtype="int64")}).to_parquet(
            taxonomy / "scan" / reference / "000000.parquet", index=False
        )
    baseline = {
        norm for reference in mapping.BASELINE_REFERENCES for norm in TAXONOMY_HITS[reference] if norm in query_ids
    }
    return {"root": tmp_path, "taxonomy": taxonomy, "catalogue": catalogue, "norms": norms, "baseline": baseline}


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("frozen_run", [False, True], indirect=True, ids=["queries", "empty"])
def test_complete_reference_coordinates_and_eligibility(frozen_run: dict, workers: int) -> None:
    mapping.run(
        root=frozen_run["root"],
        taxonomy=frozen_run["taxonomy"],
        uhgp100=frozen_run["catalogue"],
        workers=workers,
        partition_bytes=64,
    )
    output = frozen_run["root"] / "mapping"
    expected = {
        (norm, header.split()[0], record, start, start + len(norm), sequence[start : start + len(norm)], "uhgp100")
        for record, (header, sequence) in enumerate(CATALOGUE_PROTEINS)
        for norm in frozen_run["norms"]
        for start in range(len(sequence) - len(norm) + 1)
        if normalize_peptide_sequence(sequence[start : start + len(norm)]) == norm
    }
    witnesses = pd.read_parquet(output / "uhgp100_hits.parquet")
    assert set(witnesses.itertuples(index=False, name=None)) == expected
    assert len(witnesses) == len(expected)
    supported = {row[0] for row in expected}
    result = pd.read_parquet(output / "peptides.parquet").set_index("norm")
    assert set(result.index[result.exact_baseline_present]) == frozen_run["baseline"]
    assert set(result.index[result.exact_uhgp100_supported]) == supported
    assert set(result.index[result.eligible]) == supported - frozen_run["baseline"]
    assert set(pd.read_parquet(output / "eligible.parquet").norm) == supported - frozen_run["baseline"]
    expected_members = "".join(
        f">{header}\n{sequence}\n"
        for header, sequence in CATALOGUE_PROTEINS
        if any(norm in normalize_peptide_sequence(sequence) for norm in frozen_run["norms"])
    )
    assert (output / "members.fasta").read_text() == expected_members
    assert not (output / "baseline_hits.parquet").exists()


def test_peptide_without_exact_taxonomy_query_is_rejected(frozen_run: dict) -> None:
    with pytest.raises(ValueError, match="1 peptides have no exact taxonomy query, for example MISSING"):
        mapping.baseline_peptides(frozen_run["taxonomy"], [*frozen_run["norms"], "MISSING"])
