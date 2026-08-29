import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pytest

from experiments.plasma import cohort_dia_search
from experiments.plasma.plasma_config import DONORS


def _cohort_manifest(root: Path) -> None:
    prepared = root / "prepared_predictions"
    prepared.mkdir()
    rows = []
    for donor in DONORS:
        prediction = prepared / f"sample_{donor}_predictions.csv"
        prediction.write_text("sequence_with_bags\nPEPTIDEKR\n", encoding="utf-8")
        rows.append(
            {
                "donor": donor,
                "prediction_csv": str(prediction),
                "neat_raw": str(root / f"{donor}_neat.raw"),
                "spec_raw": str(root / f"{donor}_spec.raw"),
                "output_dir": str(root / donor),
                "min_score": 0.9,
                "bag_representation": "mass",
            }
        )
    (prepared / cohort_dia_search.PREPARATION_MANIFEST).write_text(
        json.dumps({"minimum_resolved_residues": 9}),
        encoding="utf-8",
    )
    pd.DataFrame(rows).to_csv(root / "cohort_manifest.tsv", sep="\t", index=False)


def test_prepare_publishes_only_predictions_with_nine_resolved_residues(tmp_path: Path) -> None:
    predictions = tmp_path / "raw_predictions"
    prepared = tmp_path / "prepared_predictions"
    predictions.mkdir()
    for donor in DONORS:
        pd.DataFrame(
            {
                "peptide_prediction_detokenized_unmodified": ["PEPTIDEKR", "PEPTIDEKR"],
                "sequence_with_bags": ["PEPTIDEKR", "PEPT[IDE]KR"],
                "score": [0.9, 0.95],
            }
        ).to_csv(predictions / f"sample_{donor}_predictions.csv", index=False)

    cohort_dia_search.prepare(predictions, prepared)
    cohort_dia_search.prepare(predictions, prepared)

    for path in prepared.glob("*_predictions.csv"):
        frame = pd.read_csv(path)
        assert frame["sequence_with_bags"].tolist() == ["PEPTIDEKR"]
    record = json.loads((prepared / cohort_dia_search.PREPARATION_MANIFEST).read_text())
    assert record["minimum_resolved_residues"] == 9
    assert all(counts == {"input": 2, "prepared": 1} for counts in record["rows"].values())


def test_manifest_persists_resolved_paths(tmp_path: Path) -> None:
    canonical = tmp_path / "canonical"
    predictions = tmp_path / "predictions"
    cohort = tmp_path / "rerun"
    canonical.mkdir()
    predictions.mkdir()
    rows = []
    for donor in DONORS:
        prediction = predictions / f"sample_{donor}_predictions.csv"
        neat = canonical / f"{donor}_neat.raw"
        spec = canonical / f"{donor}_spec.raw"
        prediction.write_text("peptide\nPEPTIDEK\n")
        neat.write_bytes(b"raw")
        spec.write_bytes(b"raw")
        rows.append(
            {
                "donor": donor,
                "prediction_csv": "unused.csv",
                "neat_raw": neat.name,
                "spec_raw": spec.name,
                "output_dir": "unused",
                "min_score": 0.9,
                "bag_representation": "mass",
            }
        )
    pd.DataFrame(rows).to_csv(canonical / "cohort_manifest.tsv", sep="\t", index=False)

    cohort_dia_search.manifest(predictions, cohort, canonical)

    published = pd.read_csv(cohort / "cohort_manifest.tsv", sep="\t")
    for field in ("prediction_csv", "neat_raw", "spec_raw", "output_dir"):
        assert published[field].map(lambda value: Path(value).is_absolute()).all()


def test_submit_checkpoints_each_donor_and_reuses_it_after_interruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _cohort_manifest(tmp_path)

    @contextmanager
    def initialized(**_kwargs: object) -> Iterator[None]:
        yield

    monkeypatch.setattr(cohort_dia_search, "initialize_config_dir", initialized)
    monkeypatch.setattr(
        cohort_dia_search,
        "compose",
        lambda **kwargs: kwargs["overrides"],
    )
    attempted: list[str] = []
    submitted_overrides: list[list[str]] = []

    def interrupted_submit(overrides: list[str], _root: Path) -> dict[str, str]:
        donor = next(value for value in overrides if value.startswith("paths.output_dir=")).split("/")[-1]
        attempted.append(donor)
        submitted_overrides.append(overrides)
        if donor == "Ind3":
            raise RuntimeError("submission interrupted")
        return {"analysis": f"job-{donor}"}

    monkeypatch.setattr(cohort_dia_search, "submit_dia_search_pipeline", interrupted_submit)
    with pytest.raises(RuntimeError, match="submission interrupted"):
        cohort_dia_search.submit(tmp_path, dataset="lab_cohort_tryptic", from_stage="extend_fasta")

    checkpoint = json.loads((tmp_path / "batch_submission.json").read_text())
    assert list(checkpoint["job_ids_by_donor"]) == ["Ind1", "Ind2"]
    assert attempted == ["Ind1", "Ind2", "Ind3"]
    expected_directory = tmp_path / "prepared_predictions"
    assert all(
        any(value.startswith(f"paths.predictions=[{expected_directory}/") for value in overrides)
        for overrides in submitted_overrides
    )
    assert all(
        not any(value.startswith("filter.min_resolved_residues=") for value in overrides)
        for overrides in submitted_overrides
    )

    resumed: list[str] = []

    def resumed_submit(overrides: list[str], _root: Path) -> dict[str, str]:
        donor = next(value for value in overrides if value.startswith("paths.output_dir=")).split("/")[-1]
        resumed.append(donor)
        return {"analysis": f"job-{donor}"}

    monkeypatch.setattr(cohort_dia_search, "submit_dia_search_pipeline", resumed_submit)
    cohort_dia_search.submit(tmp_path, dataset="lab_cohort_tryptic", from_stage="extend_fasta")

    final = json.loads((tmp_path / "batch_submission.json").read_text())
    assert resumed == list(DONORS[2:])
    assert list(final["job_ids_by_donor"]) == list(DONORS)
