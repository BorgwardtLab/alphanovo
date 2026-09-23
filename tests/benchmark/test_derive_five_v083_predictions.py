from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from experiments.benchmark import derive_five_v083_predictions as derive
from experiments.benchmark.registry import ModelSpec, load_datasets, load_models

CONFIG_ROOT = Path("experiments/benchmark/config")
SMALL_COUNTS = {
    "Chromera_Velia": (2, 1),
    "Monodelphis_domestica": (1, 1),
    "N_crassa": (1, 1),
    "Oryzias_latipes": (1, 1),
    "Phaeodactylum_tricornutum": (1, 1),
}


def _model(
    name: str,
    *,
    kind: str = "competitor",
    applicable_cells: tuple[str, ...] | None = None,
) -> ModelSpec:
    return ModelSpec(
        name=name,
        kind=kind,
        tier=1,
        output_format="csv",
        score_sub="instanovo" if kind == "competitor" else None,
        env="test" if kind == "competitor" else None,
        checkpoint=None,
        applicable_cells=applicable_cells,
    )


def _manifest(counts: dict[str, tuple[int, int]]) -> pd.DataFrame:
    rows = [
        {
            "species": species,
            "retained": True,
            "source_mgf_row": target_row if target_row < matched_rows else pd.NA,
            "target_mgf_row": target_row,
            "hdf_row": target_row,
            "hdf_spec_idx": target_row,
            "title": f"Index={target_row},SourceFile={species}",
            "scan": target_row,
        }
        for species, (full_rows, matched_rows) in counts.items()
        for target_row in range(full_rows)
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def small_contract(monkeypatch: pytest.MonkeyPatch) -> pd.DataFrame:
    full_rows = sum(full for full, _matched in SMALL_COUNTS.values())
    matched_rows = sum(matched for _full, matched in SMALL_COUNTS.values())
    monkeypatch.setattr(derive, "EXPECTED_SPECIES_COUNTS", SMALL_COUNTS)
    monkeypatch.setattr(derive, "EXPECTED_SPECIES", frozenset(SMALL_COUNTS))
    monkeypatch.setattr(derive, "EXPECTED_FULL_ROWS", full_rows)
    monkeypatch.setattr(derive, "EXPECTED_MATCHED_ROWS", matched_rows)
    monkeypatch.setattr(derive, "EXPECTED_AUGMENTATION_ROWS", full_rows - matched_rows)
    return _manifest(SMALL_COUNTS)


def _complete_audit(model_name: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model": model_name,
                "species": species,
                "source_rows": matched_rows,
                "retained_rows": matched_rows,
                "written_rows": matched_rows,
                "missing_rows": 0,
                "status": "complete",
                "source_path": "source.csv",
                "output_path": "output.csv",
            }
            for species, (_full_rows, matched_rows) in SMALL_COUNTS.items()
        ]
    )


def test_registry_promotes_v083_source_and_selected_checkpoint():
    cells = load_datasets(CONFIG_ROOT / "datasets.yaml")
    models = load_models(CONFIG_ROOT / "models.yaml")

    cell = cells[derive.TARGET_CELL]
    assert cell.species_set == "five"
    assert cell.is_deleaked
    assert cell.allows_direct_inference
    # AlphaNovo reads the isowin mirror so it can bound the precursor by the per-spectrum isolation
    # window; competitors read the unchanged MGF beside the published cell, so both see the same
    # spectra in the same order.
    assert cell.precursor_match_mode == "window"
    assert cell.hdf_dir == derive.DEFAULT_CURATED_ROOT.with_name("five_v083_deleaked_isowin") / "hdf"
    assert cell.mgf_dir == derive.DEFAULT_CURATED_ROOT / "mgf"

    base = models["AlphaNovo"]
    selected = "/fs/pool/pool-mann-projects/Lebedev/dark/checkpoints/joint_bidirectional_epoch08.ckpt"
    # The joint bidirectional decoder is the standard model on every cell, so the per-cell override
    # does not differ from the base checkpoint.
    assert base.checkpoint == selected
    for cell in ("five_deleaked", "five_leaked", "nine_species"):
        assert base.checkpoint_for(cell) == selected, cell
    assert not {"AlphaNovo_mleb_05332", "AlphaNovo_mleb_05376", "AlphaNovo_mleb_05396"} & set(models)
    assert derive.EXPECTED_DERIVED_MODELS == (
        "Casanovo",
        "InstaNovo",
        "InstaNovo+",
        "AdaNovo",
        "PiHelixNovo",
        "PiHelixNovo2",
        "ContraNovo",
        "ModaNovo",
    )
    assert tuple(model.name for model in derive.applicable_competitors(models)) == derive.EXPECTED_DERIVED_MODELS


def test_expected_denominator_contract_is_exact():
    assert derive.EXPECTED_SPECIES_COUNTS == {
        "Chromera_Velia": (11_920, 11_684),
        "Monodelphis_domestica": (9_109, 8_934),
        "N_crassa": (15_507, 15_507),
        "Oryzias_latipes": (26_786, 26_574),
        "Phaeodactylum_tricornutum": (19_671, 19_671),
    }
    assert (derive.EXPECTED_MATCHED_ROWS, derive.EXPECTED_AUGMENTATION_ROWS, derive.EXPECTED_FULL_ROWS) == (
        82_370,
        623,
        82_993,
    )


def test_applicable_competitors_excludes_native_and_one_cell_models():
    models = {
        "AlphaNovo": _model("AlphaNovo", kind="alphanovo"),
        "misclassified-alpha": _model("AlphaNovo_legacy"),
        "RNoVA": _model("RNoVA"),
        "PiPrimeNovo": _model("PiPrimeNovo"),
        "RefineNovo": _model("RefineNovo"),
        "unrestricted": _model("unrestricted"),
        "both": _model("both", applicable_cells=(derive.SOURCE_CELL, derive.TARGET_CELL)),
        "source-only": _model("source-only", applicable_cells=(derive.SOURCE_CELL,)),
        "target-only": _model("target-only", applicable_cells=(derive.TARGET_CELL,)),
        "not-a-competitor": _model("not-a-competitor", kind="other"),
    }

    selected = derive.applicable_competitors(models)

    assert [model.name for model in selected] == ["unrestricted", "both"]


def test_cli_stages_matched_models_and_audits_expected_augmentation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    small_contract: pd.DataFrame,
):
    curated_root = tmp_path / "curated"
    curated_root.mkdir()
    small_contract.to_csv(curated_root / "manifest.csv", index=False)
    model_names = derive.EXPECTED_DERIVED_MODELS
    models = {name: _model(name) for name in model_names}
    calls = []

    def fake_subset(model, source_dir, destination_dir, manifest):
        destination_dir.mkdir(parents=True)
        (destination_dir / "prediction.csv").write_text(model.name)
        calls.append((model.name, source_dir, int(manifest["retained"].sum())))
        return _complete_audit(model.name)

    monkeypatch.setattr(derive, "load_models", lambda _path: models)
    monkeypatch.setattr(derive, "subset_prediction_cell", fake_subset)
    predictions_root = tmp_path / "predictions"

    result = CliRunner().invoke(
        derive.app,
        [
            "--curated-root",
            str(curated_root),
            "--predictions-root",
            str(predictions_root),
            "--models",
            str(tmp_path / "models.yaml"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls == [
        (name, predictions_root / name / derive.SOURCE_CELL, derive.EXPECTED_MATCHED_ROWS) for name in models
    ]
    matched_root = predictions_root / derive.MATCHED_ROOT_NAME
    assert {path.relative_to(matched_root) for path in matched_root.glob("*/prediction.csv")} == {
        Path(name) / "prediction.csv" for name in models
    }
    audit = pd.read_csv(curated_root / derive.AUDIT_FILENAME)
    assert set(audit["status"]) == {"complete"}
    assert audit.groupby("model")["written_rows"].sum().to_dict() == dict.fromkeys(models, derive.EXPECTED_MATCHED_ROWS)
    assert audit.groupby("model")["expected_augmentation_rows"].sum().to_dict() == dict.fromkeys(
        models, derive.EXPECTED_AUGMENTATION_ROWS
    )
    assert audit.groupby("model")["full_target_rows"].sum().to_dict() == dict.fromkeys(
        models, derive.EXPECTED_FULL_ROWS
    )


def test_expected_augmentation_does_not_mark_matched_output_partial(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    small_contract: pd.DataFrame,
):
    curated_root = tmp_path / "curated"
    curated_root.mkdir()
    small_contract.to_csv(curated_root / "manifest.csv", index=False)
    model = _model("Casanovo")

    def fake_subset(_model, _source_dir, destination_dir, _source_manifest):
        destination_dir.mkdir(parents=True)
        (destination_dir / "prediction.csv").write_text("matched")
        return _complete_audit(model.name)

    monkeypatch.setattr(derive, "load_models", lambda _path: {model.name: model})
    monkeypatch.setattr(derive, "subset_prediction_cell", fake_subset)

    audit = derive.derive_predictions(curated_root, tmp_path / "predictions", tmp_path / "models.yaml")

    chromera = audit.loc[audit["species"].eq("Chromera_Velia")].iloc[0]
    assert (chromera["status"], chromera["missing_rows"], chromera["expected_augmentation_rows"]) == (
        "complete",
        0,
        1,
    )
    assert (tmp_path / "predictions" / derive.MATCHED_ROOT_NAME / model.name).is_dir()


@pytest.mark.parametrize("model_name", ["AdaNovo", "Casanovo", "ModaNovo"])
def test_derivation_accepts_addressable_sparse_predictions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    small_contract: pd.DataFrame,
    model_name: str,
):
    curated_root = tmp_path / "curated"
    curated_root.mkdir()
    small_contract.to_csv(curated_root / "manifest.csv", index=False)
    model = _model(model_name)

    def fake_subset(_model, _source_dir, destination_dir, _source_manifest):
        destination_dir.mkdir(parents=True)
        (destination_dir / "prediction.mztab").write_text("sparse")
        audit = _complete_audit(model.name)
        audit.loc[audit.index[0], ["written_rows", "missing_rows", "status"]] = [0, 1, "partial"]
        return audit

    monkeypatch.setattr(derive, "load_models", lambda _path: {model.name: model})
    monkeypatch.setattr(derive, "subset_prediction_cell", fake_subset)

    audit = derive.derive_predictions(curated_root, tmp_path / "predictions", tmp_path / "models.yaml")

    assert audit.iloc[0][["written_rows", "missing_rows", "status"]].tolist() == [0, 1, "partial"]
    assert (tmp_path / "predictions" / derive.MATCHED_ROOT_NAME / model.name).is_dir()


@pytest.mark.parametrize("status", ["partial", "unavailable"])
def test_derivation_rejects_incomplete_model_without_publishing_any_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    small_contract: pd.DataFrame,
    status: str,
):
    curated_root = tmp_path / "curated"
    curated_root.mkdir()
    small_contract.to_csv(curated_root / "manifest.csv", index=False)
    models = {"Casanovo": _model("Casanovo"), "InstaNovo": _model("InstaNovo")}

    def fake_subset(model, _source_dir, destination_dir, _manifest):
        destination_dir.mkdir(parents=True)
        (destination_dir / "partial.csv").write_text("partial")
        audit = _complete_audit(model.name)
        if model.name == "InstaNovo":
            audit.loc[audit.index[0], ["written_rows", "missing_rows", "status"]] = [0, 1, status]
        return audit

    monkeypatch.setattr(derive, "load_models", lambda _path: models)
    monkeypatch.setattr(derive, "subset_prediction_cell", fake_subset)

    with pytest.raises(ValueError, match=f"status={status}"):
        derive.derive_predictions(curated_root, tmp_path / "predictions", tmp_path / "models.yaml")

    matched_root = tmp_path / "predictions" / derive.MATCHED_ROOT_NAME
    assert not any((matched_root / name).exists() for name in models)
    recorded = pd.read_csv(curated_root / derive.AUDIT_FILENAME)
    assert set(recorded.loc[recorded["model"].eq("Casanovo"), "status"]) == {"complete"}


def test_derivation_rejects_manifest_with_wrong_matched_count(
    tmp_path: Path,
    small_contract: pd.DataFrame,
):
    curated_root = tmp_path / "curated"
    curated_root.mkdir()
    chromera_missing = small_contract["species"].eq("Chromera_Velia") & small_contract["source_mgf_row"].isna()
    small_contract.loc[chromera_missing, "source_mgf_row"] = 1
    small_contract.to_csv(curated_root / "manifest.csv", index=False)

    with pytest.raises(ValueError, match="Chromera_Velia has 2 matched source rows; expected 1"):
        derive.derive_predictions(curated_root, tmp_path / "predictions", tmp_path / "models.yaml")


def test_derivation_rejects_wrong_model_matched_count(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    small_contract: pd.DataFrame,
):
    curated_root = tmp_path / "curated"
    curated_root.mkdir()
    small_contract.to_csv(curated_root / "manifest.csv", index=False)
    model = _model("Casanovo")
    audit = _complete_audit(model.name)
    audit.loc[audit.index[0], ["retained_rows", "written_rows"]] = [0, 0]
    monkeypatch.setattr(derive, "load_models", lambda _path: {model.name: model})
    monkeypatch.setattr(derive, "subset_prediction_cell", lambda *_args: audit)

    with pytest.raises(ValueError, match="Casanovo/Chromera_Velia: coverage="):
        derive.derive_predictions(curated_root, tmp_path / "predictions", tmp_path / "models.yaml")
