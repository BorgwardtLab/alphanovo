import json
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
import pytest

from experiments.benchmark import gallery_data


def _bundle(
    tmp_path: Path,
    species: str,
    values: np.ndarray,
    *,
    model: str = "AlphaNovo",
    arrays: dict[str, np.ndarray] | None = None,
    metadata_updates: dict[str, Any] | None = None,
) -> Path:
    prefix = tmp_path / species / "bootstrap"
    prefix.parent.mkdir()
    replicate_key = f"{model}__pep_recall"
    stored_arrays = {replicate_key: values} if arrays is None else arrays
    np.savez_compressed(prefix.with_suffix(".npz"), **stored_arrays)
    metadata = {
        "dataset": "cell",
        "species": species,
        "num_replicates": len(values),
        "seed": 42,
        "n_psms": 20,
        "model_order": [model],
        "metric_order": ["pep_recall"],
        "replicate_keys": list(stored_arrays),
        "bootstrap_module_sha256": "abc",
        "caches": {},
    }
    metadata.update(metadata_updates or {})
    prefix.with_suffix(".json").write_text(json.dumps(metadata))
    prefix.with_suffix(".csv").touch()
    return prefix


def _summary(
    species: str,
    num_replicates: int,
    *,
    model: str = "AlphaNovo",
    **overrides: Any,
) -> pd.DataFrame:
    row = {
        "model": model,
        "dataset": "cell",
        "species": species,
        "metric": "pep_recall",
        "point": 0.3,
        "bootstrap_mean": 0.3,
        "bootstrap_std": 0.01,
        "ci_low": 0.28,
        "ci_high": 0.32,
        "num_replicates": num_replicates,
        "n_psms": 20,
        "seed": 42,
    }
    row.update(overrides)
    return pd.DataFrame([row])


class _PoisoningArchive:
    def __init__(self, archive: np.lib.npyio.NpzFile) -> None:
        self._archive = archive
        self._loaded: list[np.ndarray] = []

    @property
    def files(self) -> list[str]:
        return self._archive.files

    def __getitem__(self, key: str) -> np.ndarray:
        array = self._archive[key]
        self._loaded.append(array)
        return array

    def __enter__(self) -> Self:
        self._archive.__enter__()
        return self

    def __exit__(self, *args: object) -> None:
        for array in self._loaded:
            array.fill(-1)
        self._archive.__exit__(*args)


def test_load_bootstrap_evidence_maps_and_copies_replicates(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    values = np.array([0.2, 0.3, 0.4])
    prefix = _bundle(tmp_path, "species_a", values)
    monkeypatch.setattr(gallery_data, "validate_outputs", lambda _prefix: _summary("species_a", 3))
    load_npz = np.load
    monkeypatch.setattr(
        gallery_data.np,
        "load",
        lambda *args, **kwargs: _PoisoningArchive(load_npz(*args, **kwargs)),
    )

    evidence = gallery_data.load_bootstrap_evidence([prefix])

    np.testing.assert_array_equal(
        evidence.replicates[("cell", "species_a", "AlphaNovo", "pep_recall")],
        values,
    )
    pd.testing.assert_frame_equal(evidence.direct, _summary("species_a", 3))
    assert list(evidence.provenance.columns) == [
        "dataset",
        "species",
        "num_replicates",
        "seed",
        "n_psms",
        "source_prefix",
    ]
    assert evidence.provenance.iloc[0].to_dict() == {
        "dataset": "cell",
        "species": "species_a",
        "num_replicates": 3,
        "seed": 42,
        "n_psms": 20,
        "source_prefix": str(prefix),
    }


def test_load_bootstrap_evidence_derives_keys_without_parsing_model_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    model = "Alpha__Novo"
    prefix = _bundle(tmp_path, "species_a", np.array([0.2, 0.3, 0.4]), model=model)
    monkeypatch.setattr(
        gallery_data,
        "validate_outputs",
        lambda _prefix: _summary("species_a", 3, model=model),
    )

    evidence = gallery_data.load_bootstrap_evidence([prefix])

    assert ("cell", "species_a", model, "pep_recall") in evidence.replicates


def test_load_bootstrap_evidence_rejects_duplicate_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    first = _bundle(tmp_path, "species_a", np.array([0.2, 0.3, 0.4]))
    second = tmp_path / "duplicate" / "bootstrap"
    second.parent.mkdir()
    for suffix in (".npz", ".json", ".csv"):
        second.with_suffix(suffix).write_bytes(first.with_suffix(suffix).read_bytes())
    monkeypatch.setattr(gallery_data, "validate_outputs", lambda _prefix: _summary("species_a", 3))

    with pytest.raises(ValueError, match="duplicate bootstrap key"):
        gallery_data.load_bootstrap_evidence([first, second])


@pytest.mark.parametrize(
    ("arrays", "message"),
    [
        ({}, "missing bootstrap arrays"),
        (
            {
                "AlphaNovo__pep_recall": np.array([0.2, 0.3, 0.4]),
                "unexpected": np.array([0.2, 0.3, 0.4]),
            },
            "unexpected bootstrap arrays",
        ),
    ],
)
def test_load_bootstrap_evidence_rejects_missing_or_unexpected_arrays(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    arrays: dict[str, np.ndarray],
    message: str,
):
    prefix = _bundle(tmp_path, "species_a", np.array([0.2, 0.3, 0.4]), arrays=arrays)
    monkeypatch.setattr(gallery_data, "validate_outputs", lambda _prefix: _summary("species_a", 3))

    with pytest.raises(ValueError, match=message):
        gallery_data.load_bootstrap_evidence([prefix])


def test_load_bootstrap_evidence_rejects_replicate_length_mismatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    prefix = _bundle(
        tmp_path,
        "species_a",
        np.array([0.2, 0.3]),
        metadata_updates={"num_replicates": 3},
    )
    monkeypatch.setattr(gallery_data, "validate_outputs", lambda _prefix: _summary("species_a", 3))

    with pytest.raises(ValueError, match="replicate count does not match provenance"):
        gallery_data.load_bootstrap_evidence([prefix])


@pytest.mark.parametrize(
    ("field", "summary_value"),
    [
        ("dataset", "other_cell"),
        ("species", "other_species"),
        ("num_replicates", 4),
        ("seed", 7),
        ("n_psms", 21),
    ],
)
def test_load_bootstrap_evidence_rejects_group_metadata_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    field: str,
    summary_value: object,
):
    prefix = _bundle(tmp_path, "species_a", np.array([0.2, 0.3, 0.4]))
    summary = _summary("species_a", 3)
    summary.loc[0, field] = summary_value
    monkeypatch.setattr(gallery_data, "validate_outputs", lambda _prefix: summary)

    with pytest.raises(ValueError, match=f"inconsistent bootstrap group metadata: {field}"):
        gallery_data.load_bootstrap_evidence([prefix])


def test_load_bootstrap_evidence_rejects_replicate_key_provenance_mismatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    prefix = _bundle(
        tmp_path,
        "species_a",
        np.array([0.2, 0.3, 0.4]),
        metadata_updates={"replicate_keys": ["wrong"]},
    )
    monkeypatch.setattr(gallery_data, "validate_outputs", lambda _prefix: _summary("species_a", 3))

    with pytest.raises(ValueError, match="bootstrap replicate keys do not match provenance"):
        gallery_data.load_bootstrap_evidence([prefix])
