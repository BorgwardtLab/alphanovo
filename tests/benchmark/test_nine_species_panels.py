import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from matplotlib.figure import Figure

from experiments.benchmark import nine_species_panels

_MODEL = "FrozenModel"
_CELL = nine_species_panels.DELEAKED_CELL


def _identity(path: Path, name: str) -> dict[str, object]:
    return {
        "path": name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size": path.stat().st_size,
    }


def _frozen_fixture(root: Path) -> tuple[dict[str, str], dict[str, Path]]:
    prediction_root = root / "predictions" / _MODEL / _CELL
    curated_root = root / "curated" / _CELL
    mgf_root = curated_root / "mgf"
    hdf_root = curated_root / "hdf"
    psm_root = root / "psm"
    for directory in (prediction_root, mgf_root, hdf_root, psm_root):
        directory.mkdir(parents=True, exist_ok=True)

    prediction = prediction_root / "species.csv"
    mgf = mgf_root / "species.mgf"
    psm = psm_root / f"{_MODEL}_{_CELL}.csv"
    prediction.write_bytes(b"prediction bytes")
    mgf.write_bytes(b"BEGIN IONS\nEND IONS\n")
    psm.write_bytes(b"species,is_correct,score\nspecies,True,0.9\n")

    payload = {
        "schema_version": nine_species_panels.PSM_PROVENANCE_SCHEMA_VERSION,
        "status": "observed",
        "model": _MODEL,
        "cell": _CELL,
        "artifact": _identity(psm, str(psm.resolve())),
        "inputs": {
            "alphabet": None,
            "scoring_inputs": {
                "scoring_schema_version": nine_species_panels.SCORING_SCHEMA_VERSION,
                "cell": {
                    **nine_species_panels._FROZEN_DELEAKED_CELL,
                    "hdf_dir": str(hdf_root.resolve()),
                    "mgf_dir": str(mgf_root.resolve()),
                },
                "prediction_root": str(prediction_root.resolve()),
                "prediction_files": [_identity(prediction, prediction.name)],
                "target_mgf_root": str(mgf_root.resolve()),
                "target_mgfs": [_identity(mgf, mgf.name)],
            },
        },
    }
    sidecar = psm_root / f"{_MODEL}_{_CELL}.status.json"
    sidecar.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    expected = {_MODEL: hashlib.sha256(sidecar.read_bytes()).hexdigest()}
    return expected, {"prediction": prediction, "psm": psm, "sidecar": sidecar}


@pytest.mark.parametrize("artifact_name", ["prediction", "psm"])
def test_retired_psm_provenance_rejects_changed_source_or_export(tmp_path: Path, artifact_name: str):
    expected, artifacts = _frozen_fixture(tmp_path)
    nine_species_panels._validate_retired_psm_provenance(tmp_path, [_MODEL], expected)

    artifacts[artifact_name].write_bytes(b"changed")

    with pytest.raises(ValueError, match="stale source artifact"):
        nine_species_panels._validate_retired_psm_provenance(tmp_path, [_MODEL], expected)


def test_retired_psm_provenance_rejects_changed_sidecar(tmp_path: Path):
    expected, artifacts = _frozen_fixture(tmp_path)
    artifacts["sidecar"].write_text(artifacts["sidecar"].read_text() + " ")

    with pytest.raises(ValueError, match="frozen provenance sidecar digest changed"):
        nine_species_panels._validate_retired_psm_provenance(tmp_path, [_MODEL], expected)


def test_retired_psm_provenance_rejects_stale_scoring_schema(tmp_path: Path):
    expected, artifacts = _frozen_fixture(tmp_path)
    payload = json.loads(artifacts["sidecar"].read_text())
    payload["inputs"]["scoring_inputs"]["scoring_schema_version"] = "benchmark-metrics-v2"
    artifacts["sidecar"].write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    expected[_MODEL] = hashlib.sha256(artifacts["sidecar"].read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="frozen scoring schema"):
        nine_species_panels._validate_retired_psm_provenance(tmp_path, [_MODEL], expected)


def test_bar_exports_use_the_curve_model_set_for_each_cell(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    models = nine_species_panels.load_models(nine_species_panels.CFG / "models.yaml")
    expected = {
        nine_species_panels.SOURCE_CELL: (
            "AlphaNovo",
            "Casanovo",
            "InstaNovo+",
            "PiPrimeNovo",
            "PiHelixNovo2",
            "RefineNovo",
            "ModaNovo",
            "RNoVA",
        ),
        nine_species_panels.DELEAKED_CELL: (
            "AlphaNovo",
            "Casanovo",
            "InstaNovo+",
            "PiPrimeNovo",
            "AdaNovo",
            "PiHelixNovo2",
            "RefineNovo",
            "ContraNovo",
            "ModaNovo",
        ),
    }
    curve_models = nine_species_panels._curve_models(models)
    assert {cell: tuple(cell_models) for cell, cell_models in curve_models.items()} == expected
    assert set(nine_species_panels._FROZEN_DELEAKED_STATUS_SHA256) == set(expected[nine_species_panels.DELEAKED_CELL])
    direct = pd.DataFrame(
        [
            {
                "dataset": cell,
                "species": "species",
                "model": model,
                "metric": metric,
            }
            for cell in nine_species_panels.COMPARISON_CELLS
            for model in models
            for metric in nine_species_panels.BAR_METRICS
            if (cell, model, metric) != (nine_species_panels.DELEAKED_CELL, "ModaNovo", "pep_recall")
        ]
    )
    table = nine_species_panels._bar_status_table(direct, models, ["species"])
    calls: list[tuple[str, str, set[str], set[str]]] = []
    legend_models: list[str] = []
    legend_statuses: list[str] = []

    def fake_atlas(direct_frame, table_frame, dataset, species_order, metric):
        calls.append((dataset, metric, set(direct_frame["model"]), set(table_frame["model"])))
        return Figure()

    def fake_legend(model_names, statuses):
        legend_models.extend(model_names)
        legend_statuses.extend(statuses)
        return Figure()

    def discard_export(figure, stem, output_dir):
        return None

    monkeypatch.setattr(nine_species_panels, "plot_model_bar_atlas", fake_atlas)
    monkeypatch.setattr(nine_species_panels, "plot_bar_legend", fake_legend)
    monkeypatch.setattr(nine_species_panels, "_export", discard_export)

    exported = nine_species_panels._export_bars(
        SimpleNamespace(direct=direct),
        table,
        ["species"],
        tmp_path,
    )
    missing_row = table[
        table["dataset"].eq(nine_species_panels.DELEAKED_CELL) & table["model"].eq("ModaNovo")
    ].squeeze()
    assert missing_row["status_pep_recall"] == "missing"
    assert missing_row["status_pep_precision"] == "observed"

    assert exported == 5
    assert len(calls) == 4
    for dataset, _, direct_models, table_models in calls:
        assert direct_models == table_models == set(expected[dataset])
    assert set(legend_models) == set().union(*map(set, expected.values()))
    assert set(legend_statuses) == {"missing"}
    assert {"InstaNovo", "PiHelixNovo"}.isdisjoint(legend_models)
    assert {"InstaNovo+", "PiHelixNovo2", "RNoVA"} <= set(legend_models)
