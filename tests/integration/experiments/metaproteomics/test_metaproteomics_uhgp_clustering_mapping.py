"""Exact peptide scans of the baseline and UHGP100 FASTAs keep every coordinate."""

from pathlib import Path

import pandas as pd
import pytest

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import uhgp_clustering_mapping as mapping


@pytest.fixture
def frozen_run(tmp_path: Path, request: pytest.FixtureRequest) -> dict:
    population = tmp_path / "population"
    population.mkdir()
    baseline = tmp_path / "searched.faa"
    baseline_proteins = [("microbial", "AAAAAAAK"), ("unmatched", "GGGG"), ("human", "PEPTIDEK")]
    baseline.write_text("".join(f">{header}\n{sequence}\n" for header, sequence in baseline_proteins))
    catalogue = tmp_path / "uhgp100.faa"
    catalogue_proteins = [
        ("member description", "PEPTLDEKVVVVVVVK"),
        ("repeat", "AAAA"),
        ("same first record", "LIL"),
        ("same second record", "LLL"),
        ("unmatched", "GGGG"),
    ]
    catalogue.write_text(
        "".join(f">{header}\n{sequence[:3]}\n{sequence[3:]}\n" for header, sequence in catalogue_proteins)
    )
    norms = (
        []
        if getattr(request, "param", False)
        else [normalize_peptide_sequence(value) for value in ("PEPTLDEK", "VVVVVVVK", "AAA", "AAAK", "LIL", "NOHIT")]
    )
    peptides = population / "peptides.parquet"
    pd.DataFrame(
        {
            "norm": pd.Series(norms, dtype=str),
            "accepted_an_plus": pd.Series([True] * len(norms), dtype=bool),
            "appended_assignment": pd.Series([True] * len(norms), dtype=bool),
        }
    ).to_parquet(peptides, index=False)
    return {
        "root": tmp_path,
        "baseline": baseline,
        "catalogue": catalogue,
        "proteins": {"baseline": baseline_proteins, "uhgp100": catalogue_proteins},
        "norms": norms,
    }


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("frozen_run", [False, True], indirect=True, ids=["queries", "empty"])
def test_complete_reference_coordinates_and_eligibility(frozen_run: dict, workers: int) -> None:
    mapping.run(
        root=frozen_run["root"],
        baseline=frozen_run["baseline"],
        uhgp100=frozen_run["catalogue"],
        workers=workers,
        partition_bytes=64,
    )
    output = frozen_run["root"] / "mapping"
    found = {}
    for source, proteins in frozen_run["proteins"].items():
        expected = {
            (norm, header.split()[0], record, start, start + len(norm), sequence[start : start + len(norm)], source)
            for record, (header, sequence) in enumerate(proteins)
            for norm in frozen_run["norms"]
            for start in range(len(sequence) - len(norm) + 1)
            if normalize_peptide_sequence(sequence[start : start + len(norm)]) == norm
        }
        witnesses = pd.read_parquet(output / f"{source}_hits.parquet")
        assert set(witnesses.itertuples(index=False, name=None)) == expected
        assert len(witnesses) == len(expected)
        found[source] = {row[0] for row in expected}
    result = pd.read_parquet(output / "peptides.parquet").set_index("norm")
    assert set(result.index[result.exact_baseline_present]) == found["baseline"]
    assert set(result.index[result.exact_uhgp100_supported]) == found["uhgp100"]
    assert set(result.index[result.eligible]) == found["uhgp100"] - found["baseline"]
    assert set(pd.read_parquet(output / "eligible.parquet").norm) == found["uhgp100"] - found["baseline"]
    expected_members = "".join(
        f">{header}\n{sequence}\n"
        for header, sequence in frozen_run["proteins"]["uhgp100"]
        if any(norm in normalize_peptide_sequence(sequence) for norm in frozen_run["norms"])
    )
    assert (output / "members.fasta").read_text() == expected_members
