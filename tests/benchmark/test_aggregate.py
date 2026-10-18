import json
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import Results
from experiments.benchmark import aggregate_suite, score, staging
from experiments.benchmark.aggregate import build_master_table
from experiments.benchmark.aggregate_suite import (
    _has_aggregatable_predictions,
    assert_coverage_complete,
    build_coverage_records,
    write_coverage,
)
from experiments.benchmark.registry import DatasetCell, ModelSpec, load_models
from experiments.benchmark.score import (
    HEADLINE_METRICS,
    metrics_artifact_status,
    metrics_inputs,
    write_metrics_artifact,
)
from experiments.benchmark.staging import prediction_dir


def test_assert_coverage_complete_raises_on_incomplete():
    """A partial/missing pair must hard-fail the strict gate, naming the offenders (H7)."""
    records = [
        {"model": "AlphaNovo", "cell": "nine_species", "status": "complete", "missing_species": []},
        {"model": "Casanovo", "cell": "five_leaked", "status": "partial", "missing_species": ["chromera_velia"]},
        {"model": "InstaNovo", "cell": "five_deleaked", "status": "missing", "missing_species": ["a", "b"]},
    ]
    with pytest.raises(ValueError, match="Casanovo/five_leaked") as exc:
        assert_coverage_complete(records)
    assert "InstaNovo/five_deleaked" in str(exc.value)


def test_assert_coverage_complete_passes_when_all_complete():
    records = [
        {"model": "AlphaNovo", "cell": "nine_species", "status": "complete", "missing_species": []},
    ]
    assert assert_coverage_complete(records) is None


def test_assert_coverage_complete_ignores_not_applicable_pairs():
    records = [
        {"model": "AlphaNovo", "cell": "nine_species", "status": "complete", "missing_species": []},
        {"model": "AdaNovo", "cell": "nine_species", "status": "not_applicable", "missing_species": []},
    ]
    assert assert_coverage_complete(records) is None


@pytest.mark.parametrize("status", ["complete", "partial"])
def test_available_coverage_remains_eligible_for_aggregation(status: str):
    record = {"status": status}
    assert _has_aggregatable_predictions(record)


@pytest.mark.parametrize("status", ["missing", "not_applicable"])
def test_unavailable_coverage_is_not_eligible_for_aggregation(status: str):
    assert not _has_aggregatable_predictions({"status": status})


def _long(model, cell, metric, value):
    return pd.DataFrame(
        [
            {
                "model": model,
                "dataset": cell,
                "species": "H",
                "metric": metric,
                "value": value,
            }
        ]
    )


def test_master_concats_and_orders():
    t = build_master_table(
        [
            _long("AlphaNovo", "nine_species", "recall", 0.6),
            _long("Casanovo", "nine_species", "recall", 0.5),
        ]
    )
    assert len(t) == 2
    assert set(t["model"]) == {"AlphaNovo", "Casanovo"}
    assert list(t.columns) == ["model", "dataset", "species", "metric", "value"]


@pytest.fixture
def fake_bench_root(tmp_path: Path):
    """Bench root with two MGF species and two cells: one complete, one partial."""
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "Homo.mgf").touch()
    (mgf_dir / "Mus.mgf").touch()
    return tmp_path, mgf_dir


def _alphanovo_model(name: str = "AlphaNovo") -> ModelSpec:
    return ModelSpec(
        name=name,
        kind="alphanovo",
        tier=1,
        output_format="alphanovo",
        score_sub=None,
        env=None,
        checkpoint="ck",
    )


def _write_alphabet_contract(path: Path) -> Path:
    alphabet = Alphabet(amino_acids=["A"], modifications={}, smiles_equivalences={})
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "amino_acids": ["A"],
                "modifications": {},
                "smiles_equivalences": {},
                "tokens": alphabet.tokens,
            }
        )
    )
    return path


def _cell(key: str, mgf_dir: Path) -> DatasetCell:
    return DatasetCell(key=key, species_set="five", hdf_dir=None, mgf_dir=mgf_dir)


def test_metrics_provenance_uses_cell_checkpoint_without_serializing_overrides(tmp_path):
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()
    contract = tmp_path / "alphabet.json"
    contract.write_text('{"schema_version": 1}')
    model = ModelSpec(
        name="AlphaNovo",
        kind="alphanovo",
        tier=1,
        output_format="alphanovo",
        score_sub=None,
        env=None,
        checkpoint="/legacy.ckpt",
        checkpoint_overrides=(("five_deleaked", "/selected.ckpt"),),
        source_root_overrides=(("five_deleaked", "/source"),),
        source_revision_overrides=(("five_deleaked", "a" * 40),),
        alphabet_contract_overrides=(("five_deleaked", str(contract)),),
        multi_objective_cells=("five_deleaked",),
    )
    cell = _cell("five_deleaked", mgf_dir)

    payload = metrics_inputs(model, cell, pred_dir)

    assert model.checkpoint_for("five_deleaked") == "/selected.ckpt"
    assert model.checkpoint_for("nine_species") == "/legacy.ckpt"
    assert payload["model"]["checkpoint"] == "/selected.ckpt"
    assert "checkpoint_overrides" not in payload["model"]
    assert payload["model"]["source_root"] == "/source"
    assert payload["model"]["source_revision"] == "a" * 40
    assert payload["model"]["alphabet_contract"] == str(contract)
    assert payload["model"]["multi_objective"] is True
    assert "source_root_overrides" not in payload["model"]
    assert "source_revision_overrides" not in payload["model"]
    assert "alphabet_contract_overrides" not in payload["model"]
    assert "multi_objective_cells" not in payload["model"]


def _write_alphanovo_source(hdf_dir: Path, species: str, n_spectra: int = 1) -> None:
    hdf_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(hdf_dir / f"{species}.hdf", "w") as handle:
        handle.create_dataset(
            "library/precursor_df/sequence",
            data=np.asarray([f"PEP{i}".encode() for i in range(n_spectra)]),
        )
        handle.create_dataset("library/precursor_df/charge", data=np.full(n_spectra, 2))


def _write_complete_alphanovo_result(
    pred_dir: Path,
    species: str,
    n_spectra: int = 1,
) -> None:
    Results(
        metrics={"pep_recall": 0.5},
        predictions=pd.DataFrame({"spec_idx": range(n_spectra)}),
        name=species,
    ).save(pred_dir / species)


@pytest.mark.parametrize("missing_filename", ["Homo_predictions.csv", "Homo_metrics.csv"])
def test_alphanovo_coverage_requires_predictions_and_metrics(tmp_path, monkeypatch, missing_filename):
    monkeypatch.setattr(staging, "_configured_prediction_dirs", lambda _config: {})
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "Homo.mgf").touch()
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    (hdf_dir / "Homo.hdf").touch()
    model = _alphanovo_model()
    cell = DatasetCell("cell", "five", hdf_dir, mgf_dir)
    predictions = prediction_dir(tmp_path, model.name, cell.key)
    _write_complete_alphanovo_result(predictions, "Homo")

    records = build_coverage_records({model.name: model}, {cell.key: cell}, tmp_path)

    assert records[0]["status"] == "complete"
    assert records[0]["done"] == 1
    (predictions / "Homo" / missing_filename).unlink()
    records = build_coverage_records({model.name: model}, {cell.key: cell}, tmp_path)
    assert records[0]["status"] == "partial"
    assert records[0]["done"] == 0
    assert records[0]["missing_species"] == ["homo"]


def test_build_coverage_records_marks_inapplicable_checkpoint_cell(fake_bench_root, monkeypatch):
    root, mgf_dir = fake_bench_root
    config = root / "models.yaml"
    config.write_text(
        json.dumps(
            {
                "models": {
                    "FoldModel": {
                        "kind": "competitor",
                        "tier": 1,
                        "output_format": "csv",
                        "score_sub": "instanovo",
                        "env": "instanovo",
                        "checkpoint": "ck",
                        "applicable_cells": ["five_deleaked"],
                        "prediction_dirs": {"five_deleaked": str(root / "selected")},
                    }
                }
            }
        )
    )
    monkeypatch.setattr(staging, "CFG", root)
    model = load_models(config)["FoldModel"]
    cell = _cell("nine_species", mgf_dir)

    record = build_coverage_records({model.name: model}, {cell.key: cell}, root)[0]

    assert record == {
        "model": "FoldModel",
        "cell": "nine_species",
        "done": 0,
        "expected": 2,
        "status": "not_applicable",
        "missing_species": [],
    }

    required_model = replace(model, applicable_cells=(cell.key,))
    with pytest.raises(KeyError, match=cell.key):
        build_coverage_records({required_model.name: required_model}, {cell.key: cell}, root)


def test_build_coverage_records_complete_and_partial(fake_bench_root):
    root, mgf_dir = fake_bench_root
    model = _alphanovo_model()
    complete_hdf = root / "complete_hdf"
    partial_hdf = root / "partial_hdf"
    complete_cell = DatasetCell("complete_cell", "five", complete_hdf, mgf_dir)
    partial_cell = DatasetCell("partial_cell", "five", partial_hdf, mgf_dir)

    models = {model.name: model}
    cells = {complete_cell.key: complete_cell, partial_cell.key: partial_cell}

    complete_pred = prediction_dir(root, model.name, complete_cell.key)
    partial_pred = prediction_dir(root, model.name, partial_cell.key)
    for species in ("Homo", "Mus"):
        _write_alphanovo_source(complete_hdf, species)
        _write_complete_alphanovo_result(complete_pred, species)
        _write_alphanovo_source(partial_hdf, species)
    _write_complete_alphanovo_result(partial_pred, "Homo")

    records = build_coverage_records(models, cells, root)

    by_cell = {r["cell"]: r for r in records}
    assert set(by_cell) == {"complete_cell", "partial_cell"}

    comp = by_cell["complete_cell"]
    assert comp["status"] == "complete"
    assert comp["done"] == 2
    assert comp["expected"] == 2
    assert comp["missing_species"] == []

    part = by_cell["partial_cell"]
    assert part["status"] == "partial"
    assert part["done"] == 1
    assert part["expected"] == 2
    assert part["missing_species"] == ["mus"]


def test_build_coverage_records_missing_pred_dir(fake_bench_root):
    root, mgf_dir = fake_bench_root
    model = _alphanovo_model()
    missing_cell = _cell("no_preds", mgf_dir)

    models = {model.name: model}
    cells = {missing_cell.key: missing_cell}

    records = build_coverage_records(models, cells, root)

    assert len(records) == 1
    r = records[0]
    assert r["status"] == "missing"
    assert r["done"] == 0
    assert r["expected"] == 2
    assert sorted(r["missing_species"]) == ["homo", "mus"]


def test_write_coverage_csv(fake_bench_root):
    root, mgf_dir = fake_bench_root
    model = _alphanovo_model()
    complete_hdf = root / "complete_hdf"
    partial_hdf = root / "partial_hdf"
    complete_cell = DatasetCell("c", "five", complete_hdf, mgf_dir)
    partial_cell = DatasetCell("p", "five", partial_hdf, mgf_dir)

    models = {model.name: model}
    cells = {complete_cell.key: complete_cell, partial_cell.key: partial_cell}

    complete_pred = prediction_dir(root, model.name, complete_cell.key)
    partial_pred = prediction_dir(root, model.name, partial_cell.key)
    for species in ("Homo", "Mus"):
        _write_alphanovo_source(complete_hdf, species)
        _write_complete_alphanovo_result(complete_pred, species)
        _write_alphanovo_source(partial_hdf, species)
    _write_complete_alphanovo_result(partial_pred, "Homo")

    records = build_coverage_records(models, cells, root)
    coverage_path = root / "coverage.csv"
    write_coverage(records, coverage_path)

    assert coverage_path.exists()
    df = pd.read_csv(coverage_path)
    assert set(df.columns) == {"model", "cell", "done", "expected", "status", "missing_species"}

    by_cell = df.set_index("cell")
    assert by_cell.loc["c", "status"] == "complete"
    assert by_cell.loc["p", "status"] == "partial"
    assert by_cell.loc["p", "missing_species"] == "mus"

    aggregatable = [r for r in records if _has_aggregatable_predictions(r)]
    assert {r["cell"] for r in aggregatable} == {"c", "p"}


def test_build_coverage_records_count_match_but_wrong_species(tmp_path: Path):
    """Status is 'partial' when found count equals expected count but membership differs.

    A competitor prediction directory contains 2 files (human, mouse) while the
    MGF directory expects 2 species (human, yeast). The count matches (2 == 2) but
    yeast is missing and mouse is extra. The old count-based check would wrongly
    return "complete"; the membership-based check must return "partial".
    """
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "human.mgf").touch()
    (mgf_dir / "yeast.mgf").touch()

    model = ModelSpec(
        name="Casanovo",
        kind="casanovo",
        tier=2,
        output_format="csv",
        score_sub=None,
        env=None,
        checkpoint=None,
    )
    cell = _cell("wrong_species_cell", mgf_dir)

    models = {model.name: model}
    cells = {cell.key: cell}

    pred = prediction_dir(tmp_path, model.name, cell.key)
    pred.mkdir(parents=True)
    (pred / "human.csv").touch()
    (pred / "mouse.csv").touch()

    records = build_coverage_records(models, cells, tmp_path)

    assert len(records) == 1
    r = records[0]
    assert r["status"] == "partial", f"expected partial, got {r['status']}; missing={r['missing_species']}"
    assert "yeast" in r["missing_species"], f"yeast should be missing, got missing={r['missing_species']}"
    assert r["done"] == 2
    assert r["expected"] == 2


def test_build_coverage_records_normalizes_mixed_case_hyphenated(tmp_path: Path):
    """Missing-species comparison is correct when MGF stem and pred dir use mixed case / hyphens.

    ``Mus-musculus.mgf`` and an AlphaNovo prediction subdir named ``Mus-musculus`` both
    normalize to ``mus_musculus``, so the species must be reported as PRESENT (not missing).
    """
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "Mus-musculus.mgf").touch()

    model = _alphanovo_model()
    hdf_dir = tmp_path / "hdf"
    cell = DatasetCell("hyphen_cell", "five", hdf_dir, mgf_dir)

    models = {model.name: model}
    cells = {cell.key: cell}

    pred = prediction_dir(tmp_path, model.name, cell.key)
    _write_alphanovo_source(hdf_dir, "Mus-musculus")
    _write_complete_alphanovo_result(pred, "Mus-musculus")

    records = build_coverage_records(models, cells, tmp_path)

    assert len(records) == 1
    r = records[0]
    assert r["status"] == "complete", f"expected complete, got {r['status']}; missing={r['missing_species']}"
    assert r["missing_species"] == [], f"species incorrectly listed as missing: {r['missing_species']}"


def test_build_coverage_records_ignores_quarantined_dotfiles(tmp_path: Path):
    """Dot-prefixed prediction artifacts never count toward coverage.

    A truncated export is quarantined in place next to its rerun (as
    ``.Oryzias_latipes.corrupt52128.csv`` was), and ``pathlib`` glob patterns
    match dotfiles. Counting them inflates ``done`` past ``expected`` and, when
    the quarantined stem normalizes to an expected species, hides a real gap.
    """
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "Oryzias_latipes.mgf").touch()
    (mgf_dir / "N_crassa.mgf").touch()

    model = ModelSpec(
        name="RNoVA",
        kind="competitor",
        tier=3,
        output_format="csv",
        score_sub="instanovo",
        env=None,
        checkpoint=None,
    )
    cell = _cell("quarantine_cell", mgf_dir)

    pred = prediction_dir(tmp_path, model.name, cell.key)
    pred.mkdir(parents=True)
    (pred / "Oryzias_latipes.csv").touch()
    (pred / ".Oryzias_latipes.corrupt52128.csv").touch()
    (pred / ".N_crassa.csv").touch()

    records = build_coverage_records({model.name: model}, {cell.key: cell}, tmp_path)

    assert len(records) == 1
    record = records[0]
    assert record["done"] == 1
    assert record["expected"] == 2
    assert record["status"] == "partial"
    assert record["missing_species"] == ["n_crassa"]


def test_coverage_excludes_dangling_prediction_aliases(fake_bench_root):
    root, mgf_dir = fake_bench_root
    model = ModelSpec("RNoVA", "competitor", 3, "csv", "rnova", None, None)
    cell = _cell("cell", mgf_dir)
    predictions = prediction_dir(root, model.name, cell.key)
    predictions.mkdir(parents=True)
    native = root / "native.csv"
    native.write_text("sequence\nPEPTIDE\n")
    (predictions / "Homo.csv").symlink_to(native)
    (predictions / "Mus.csv").symlink_to(root / "unavailable.csv")

    assert build_coverage_records({model.name: model}, {cell.key: cell}, root) == [
        {
            "model": "RNoVA",
            "cell": "cell",
            "done": 1,
            "expected": 2,
            "status": "partial",
            "missing_species": ["mus"],
        }
    ]


def test_build_coverage_records_ignores_quarantined_dotfiles_on_the_expected_side(tmp_path: Path):
    """A quarantined ``.<species>.mgf`` never becomes an expected species.

    The found side skips dot-prefixed artifacts, so a dot-prefixed MGF left in
    the cell directory could never be matched and would pin every model for that
    cell to ``partial`` forever.
    """
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "Homo.mgf").touch()
    (mgf_dir / ".Mus.quarantined.mgf").touch()

    model = _alphanovo_model()
    hdf_dir = tmp_path / "hdf"
    cell = DatasetCell("quarantine_cell", "five", hdf_dir, mgf_dir)
    pred = prediction_dir(tmp_path, model.name, cell.key)
    _write_alphanovo_source(hdf_dir, "Homo")
    _write_complete_alphanovo_result(pred, "Homo")

    records = build_coverage_records({model.name: model}, {cell.key: cell}, tmp_path)

    assert len(records) == 1
    record = records[0]
    assert record["expected"] == 1
    assert record["done"] == 1
    assert record["missing_species"] == []
    assert record["status"] == "complete"


def test_strict_aggregation_rejects_torn_alphanovo_species(tmp_path, monkeypatch):
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "Homo.mgf").touch()
    hdf_dir = tmp_path / "hdf"
    cell = DatasetCell("torn_cell", "five", hdf_dir, mgf_dir)
    model = _alphanovo_model()
    pred_dir = prediction_dir(tmp_path, model.name, cell.key)
    _write_alphanovo_source(hdf_dir, "Homo", n_spectra=2)
    _write_complete_alphanovo_result(pred_dir, "Homo", n_spectra=2)
    pd.DataFrame({"spec_idx": [1, 0]}).to_csv(
        pred_dir / "Homo" / "Homo_predictions.csv",
        index=False,
    )
    monkeypatch.setattr(aggregate_suite, "load_models", lambda _path: {model.name: model})
    monkeypatch.setattr(aggregate_suite, "load_datasets", lambda _path: {cell.key: cell})
    monkeypatch.setattr(aggregate_suite, "bench_root", lambda _runtag: tmp_path)

    with pytest.raises(ValueError, match="AlphaNovo/torn_cell"):
        aggregate_suite.main("test", aggregate_only=True, require_complete=True)


def test_alphanovo_cell_csv_rejects_unattested_species_metrics(tmp_path):
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "Homo.mgf").touch()
    hdf_dir = tmp_path / "hdf"
    cell = DatasetCell("cell", "five", hdf_dir, mgf_dir)
    contract = _write_alphabet_contract(tmp_path / "alphabet.json")
    model = replace(_alphanovo_model(), alphabet_contract_overrides=(("cell", str(contract)),))
    pred_dir = prediction_dir(tmp_path, model.name, cell.key)
    _write_alphanovo_source(hdf_dir, "Homo")
    _write_complete_alphanovo_result(pred_dir, "Homo")

    assert aggregate_suite._alphanovo_cell_csv(pred_dir, cell, model) is None


def test_alphanovo_cell_csv_requires_saved_alphabet_contract(tmp_path):
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    hdf_dir = tmp_path / "hdf"
    cell = DatasetCell("cell", "five", hdf_dir, mgf_dir)
    model = _alphanovo_model()
    pred_dir = prediction_dir(tmp_path, model.name, cell.key)
    pred_dir.mkdir(parents=True)

    with pytest.raises(ValueError, match="saved alphabet contract"):
        aggregate_suite._alphanovo_cell_csv(pred_dir, cell, model)


def _strict_aggregation_case(tmp_path: Path) -> tuple[ModelSpec, DatasetCell]:
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    (mgf_dir / "Homo.mgf").touch()
    (mgf_dir / "Mus.mgf").touch()
    model = ModelSpec(
        name="Casanovo",
        kind="competitor",
        tier=1,
        output_format="csv",
        score_sub="casanovo",
        env="casanovo",
        checkpoint="model.ckpt",
    )
    cell = _cell("five_leaked", mgf_dir)
    pred_dir = prediction_dir(tmp_path, model.name, cell.key)
    pred_dir.mkdir(parents=True)
    (pred_dir / "Homo.csv").touch()
    (pred_dir / "Mus.csv").touch()
    return model, cell


def _patch_strict_aggregation_inputs(monkeypatch, tmp_path: Path, model: ModelSpec, cell: DatasetCell) -> None:
    monkeypatch.setattr(aggregate_suite, "load_models", lambda _path: {model.name: model})
    monkeypatch.setattr(aggregate_suite, "load_datasets", lambda _path: {cell.key: cell})
    monkeypatch.setattr(aggregate_suite, "bench_root", lambda _runtag: tmp_path)


def _write_attested_metrics(
    tmp_path: Path,
    model: ModelSpec,
    cell: DatasetCell,
    rows: list[dict[str, object]],
) -> Path:
    metric_csv = aggregate_suite.metrics_path(tmp_path, f"{model.name}_{cell.key}")
    metric_csv.parent.mkdir(exist_ok=True)
    temporary_csv = metric_csv.with_name(f".{metric_csv.name}.test.tmp")
    pd.DataFrame(rows).to_csv(temporary_csv, index=False)
    pred_dir = prediction_dir(tmp_path, model.name, cell.key)
    write_metrics_artifact(
        temporary_csv,
        metric_csv,
        metrics_inputs(
            model,
            cell,
            pred_dir,
        ),
    )
    return metric_csv


def test_metrics_staging_rejects_destination_alias_without_touching_existing_artifact(tmp_path):
    metrics_csv = tmp_path / "metrics.csv"
    original = b"species,precision\nHomo,0.5\n"
    metrics_csv.write_bytes(original)

    with pytest.raises(AssertionError, match="staging must not alias"):
        write_metrics_artifact(metrics_csv, metrics_csv, {})

    assert metrics_csv.read_bytes() == original
    assert not score.metrics_provenance_path(metrics_csv).exists()


def test_strict_aggregation_rejects_missing_metric_artifact(tmp_path, monkeypatch):
    model, cell = _strict_aggregation_case(tmp_path)
    _patch_strict_aggregation_inputs(monkeypatch, tmp_path, model, cell)

    with pytest.raises(ValueError, match="Casanovo/five_leaked.*missing metrics"):
        aggregate_suite.main("test", aggregate_only=True, require_complete=True)


def test_strict_aggregation_rejects_incomplete_metric_species(tmp_path, monkeypatch):
    model, cell = _strict_aggregation_case(tmp_path)
    _patch_strict_aggregation_inputs(monkeypatch, tmp_path, model, cell)
    _write_attested_metrics(tmp_path, model, cell, [{"name": "Homo", "precision": 0.5}])

    with pytest.raises(ValueError, match="Casanovo/five_leaked.*missing species.*mus"):
        aggregate_suite.main("test", aggregate_only=True, require_complete=True)


def _complete_metric_rows() -> list[dict[str, object]]:
    return [{"name": species, **dict.fromkeys(HEADLINE_METRICS.values(), 0.5)} for species in ("Homo", "Mus")]


def test_strict_aggregation_rejects_nonfinite_headline_metric(tmp_path, monkeypatch):
    model, cell = _strict_aggregation_case(tmp_path)
    _patch_strict_aggregation_inputs(monkeypatch, tmp_path, model, cell)
    rows = _complete_metric_rows()
    rows[1][HEADLINE_METRICS["pep_recall"]] = float("nan")
    _write_attested_metrics(tmp_path, model, cell, rows)

    with pytest.raises(ValueError, match=r"Casanovo/five_leaked.*missing finite metrics: mus/pep_recall"):
        aggregate_suite.main("test", aggregate_only=True, require_complete=True)


def test_strict_aggregation_rejects_duplicate_normalized_metric_keys(tmp_path, monkeypatch):
    model, cell = _strict_aggregation_case(tmp_path)
    _patch_strict_aggregation_inputs(monkeypatch, tmp_path, model, cell)
    rows = _complete_metric_rows()
    rows.append({"name": "homo", **dict.fromkeys(HEADLINE_METRICS.values(), 0.9)})
    _write_attested_metrics(tmp_path, model, cell, rows)

    with pytest.raises(ValueError, match=r"Casanovo/five_leaked.*duplicate metrics: homo/"):
        aggregate_suite.main("test", aggregate_only=True, require_complete=True)


def test_aggregate_only_rejects_filename_only_metrics_without_scoring(tmp_path, monkeypatch):
    model, cell = _strict_aggregation_case(tmp_path)
    _patch_strict_aggregation_inputs(monkeypatch, tmp_path, model, cell)
    metric_csv = aggregate_suite.metrics_path(tmp_path, f"{model.name}_{cell.key}")
    metric_csv.parent.mkdir()
    pd.DataFrame(_complete_metric_rows()).to_csv(metric_csv, index=False)
    monkeypatch.setattr(
        aggregate_suite,
        "score_competitor",
        lambda *_args, **_kwargs: pytest.fail("aggregate-only invoked heavy scoring"),
    )

    with pytest.raises(ValueError, match="unusable metrics provenance.*missing provenance sidecar"):
        aggregate_suite.main("test", aggregate_only=True)


def test_normal_aggregation_refreshes_stale_metrics_and_reuses_attested_metrics(tmp_path, monkeypatch):
    model, cell = _strict_aggregation_case(tmp_path)
    calls = []

    def fake_score(_model, _cell, _pred_dir, _out_csv, *, force=False):
        calls.append(force)
        _write_attested_metrics(tmp_path, model, cell, _complete_metric_rows())

    monkeypatch.setattr(aggregate_suite, "score_competitor", fake_score)
    metrics, issues = aggregate_suite._load_metric_artifact(
        model,
        cell,
        tmp_path,
        aggregate_only=False,
        require_complete=False,
    )
    assert metrics is not None
    assert issues == []
    assert calls == [True]

    monkeypatch.setattr(
        aggregate_suite,
        "score_competitor",
        lambda *_args, **_kwargs: pytest.fail("matching artifact was rescored"),
    )
    reused, issues = aggregate_suite._load_metric_artifact(
        replace(model, tier=2, env="renamed-runtime"),
        cell,
        tmp_path,
        aggregate_only=False,
        require_complete=False,
    )
    assert reused is not None
    assert issues == []
    pd.testing.assert_frame_equal(reused, metrics)


def test_aggregate_only_rejects_changed_prediction_interpretation(tmp_path):
    model, cell = _strict_aggregation_case(tmp_path)
    model = replace(model, score_sub="instanovo", prediction_column="prediction")
    _write_attested_metrics(tmp_path, model, cell, _complete_metric_rows())

    for changed in (
        replace(model, score_sub="rnova"),
        replace(model, prediction_column="diffusion_prediction"),
    ):
        metrics, issues = aggregate_suite._load_metric_artifact(
            changed, cell, tmp_path, aggregate_only=True, require_complete=False
        )
        assert metrics is None
        assert any("scoring configuration mismatch" in issue for issue in issues)


@pytest.mark.parametrize("metric_names", [None, ["removed_metric"]])
def test_aggregate_only_rejects_outdated_metric_selection(tmp_path, metric_names):
    model, cell = _strict_aggregation_case(tmp_path)
    metrics_csv = _write_attested_metrics(tmp_path, model, cell, _complete_metric_rows())
    sidecar = score.metrics_provenance_path(metrics_csv)
    recorded = json.loads(sidecar.read_text())
    recorded["scoring_metric_names"] = metric_names
    sidecar.write_text(json.dumps(recorded))

    metrics, issues = aggregate_suite._load_metric_artifact(
        model, cell, tmp_path, aggregate_only=True, require_complete=False
    )

    assert metrics is None
    assert any("scoring configuration mismatch" in issue for issue in issues)


def test_score_competitor_keeps_existing_pair_when_child_fails(tmp_path, monkeypatch):
    model, cell = _strict_aggregation_case(tmp_path)
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    (hdf_dir / "Homo.hdf").write_bytes(b"homo")
    (hdf_dir / "Mus.hdf").write_bytes(b"mus")
    cell = replace(cell, hdf_dir=hdf_dir)
    pred_dir = prediction_dir(tmp_path, model.name, cell.key)
    out_csv = aggregate_suite.metrics_path(tmp_path, f"{model.name}_{cell.key}")

    def write_scored_csv(command, check):
        assert check
        assert command[command.index("--hdf-dir") + 1] == str(hdf_dir)
        output = Path(command[command.index("--output") + 1])
        pd.DataFrame(_complete_metric_rows()).to_csv(output, index=False)

    monkeypatch.setattr(score.subprocess, "run", write_scored_csv)
    score.score_competitor(model, cell, pred_dir, out_csv)
    assert metrics_artifact_status(out_csv, model, cell, pred_dir)[0]
    provenance = json.loads(score.metrics_provenance_path(out_csv).read_text())
    assert provenance["schema_version"] == score.METRICS_PROVENANCE_SCHEMA_VERSION
    assert provenance["scoring_schema_version"]
    assert provenance["model"]["checkpoint"] == model.checkpoint
    assert provenance["cell"]["key"] == cell.key
    assert {entry["path"] for entry in provenance["prediction_files"]} == {"Homo.csv", "Mus.csv"}
    assert {entry["path"] for entry in provenance["target_mgfs"]} == {"Homo.mgf", "Mus.mgf"}
    assert {entry["path"] for entry in provenance["target_hdfs"]} == {"Homo.hdf", "Mus.hdf"}
    old_csv = out_csv.read_bytes()
    old_sidecar = score.metrics_provenance_path(out_csv).read_bytes()

    def fail_after_partial_output(command, check):
        write_scored_csv(command, check)
        raise RuntimeError("native scorer failed")

    monkeypatch.setattr(score.subprocess, "run", fail_after_partial_output)
    with pytest.raises(RuntimeError, match="native scorer failed"):
        score.score_competitor(model, cell, pred_dir, out_csv, force=True)
    assert out_csv.read_bytes() == old_csv
    assert score.metrics_provenance_path(out_csv).read_bytes() == old_sidecar
