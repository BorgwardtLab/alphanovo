import importlib
import sys
from pathlib import Path

import pandas as pd

BCR_DIR = Path(__file__).resolve().parents[1]
if str(BCR_DIR) not in sys.path:
    sys.path.insert(0, str(BCR_DIR))
place_regions = importlib.import_module("05_place_regions")


def test_place_regions_reads_stage_04_matches(tmp_path: Path, monkeypatch) -> None:
    match_dir = tmp_path / "04_match_repertoires"
    match_dir.mkdir()
    pd.DataFrame([{"individual": 1, "peptide": "PEPTIDEKR", "locus": "IGH", "v_call": "IGHV1"}]).to_csv(
        tmp_path / "donor_specific_peptides.tsv", sep="\t", index=False
    )
    pd.DataFrame(
        [{"individual": 1, "peptide": "PEPTIDEKR", "sequence_id": None, "matched_spelling": "PEPTIDEKR"}]
    ).to_csv(match_dir / "peptide_matches.tsv", sep="\t", index=False)
    monkeypatch.setattr(place_regions, "airr_lookup", lambda _individual, _needed: {})

    place_regions.main(results_dir=tmp_path, max_records=10, seed=0)

    output = pd.read_csv(tmp_path / "05_place_regions" / "peptide_regions.tsv", sep="\t")
    assert output.loc[0, "consensus_region"] == "uncertain"
