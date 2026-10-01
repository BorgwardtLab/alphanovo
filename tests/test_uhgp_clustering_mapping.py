"""Exact absence must refer to the entire frozen searched target baseline."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import uhgp_clustering_mapping as mapping


def _identity(path: Path) -> dict:
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.fixture
def frozen_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    monkeypatch.setenv("SLURM_JOB_ID", "test")
    population = tmp_path / "population"
    population.mkdir()
    proof = tmp_path / "mapping_validation"
    proof.mkdir()
    (proof / "COMPLETE.json").write_text(json.dumps({"complete": True}))
    baseline = tmp_path / "searched.faa"
    baseline.write_text(">microbial\nAAAAAAAK\n>human\nPEPTIDEK\n")
    reduced = tmp_path / "microbial_only.faa"
    reduced.write_text(">microbial\nAAAAAAAK\n")
    catalogue = tmp_path / "uhgp100.faa"
    catalogue.write_text(">member\nPEPTLDEKVVVVVVVK\n")
    peptides = population / "peptides.parquet"
    pd.DataFrame(
        {
            "norm": [normalize_peptide_sequence("PEPTLDEK"), "VVVVVVVK"],
            "accepted_an_plus": [True, True],
            "appended_assignment": [True, True],
        }
    ).to_parquet(peptides, index=False)
    inputs = population / "INPUTS.json"
    inputs.write_text(json.dumps({"references": {"baseline": _identity(baseline)}}))
    (population / "COMPLETE.json").write_text(
        json.dumps(
            {
                "complete": True,
                "inputs": _identity(inputs),
                "outputs": {"peptides.parquet": _identity(peptides)},
            }
        )
    )
    return {"root": tmp_path, "baseline": baseline, "reduced": reduced, "catalogue": catalogue}


def test_reduced_baseline_cannot_certify_exact_absence(frozen_run: dict[str, Path]) -> None:
    with pytest.raises(ValueError):
        mapping.run(
            root=frozen_run["root"],
            baseline=frozen_run["reduced"],
            uhgp100=frozen_run["catalogue"],
            workers=1,
        )
    assert not (frozen_run["root"] / "mapping/COMPLETE.json").exists()


def test_searched_host_occurrence_excludes_peptide_from_eligible_population(frozen_run: dict[str, Path]) -> None:
    mapping.run(
        root=frozen_run["root"],
        baseline=frozen_run["baseline"],
        uhgp100=frozen_run["catalogue"],
        workers=1,
    )
    result = pd.read_parquet(frozen_run["root"] / "mapping/eligible.parquet")
    assert result.norm.tolist() == ["VVVVVVVK"]
    witnesses = pd.read_parquet(frozen_run["root"] / "mapping/baseline_hits.parquet")
    assert witnesses[["norm", "protein_id", "start0", "end0"]].to_dict("records") == [
        {"norm": normalize_peptide_sequence("PEPTLDEK"), "protein_id": "human", "start0": 0, "end0": 8}
    ]
