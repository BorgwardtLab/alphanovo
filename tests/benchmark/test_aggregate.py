import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import Results
from experiments.benchmark import aggregate_suite, score
from experiments.benchmark.aggregate import build_master_table
from experiments.benchmark.aggregate_suite import (
    _has_aggregatable_predictions,
    assert_coverage_complete,
    build_coverage_records,
    write_coverage,
)
from experiments.benchmark.registry import DatasetCell, ModelSpec
from experiments.benchmark.score import (
    HEADLINE_METRICS,
    metrics_artifact_status,
    metrics_inputs,
    publish_metrics_artifact,
)
from experiments.benchmark.staging import prediction_dir


def test_sha256_cache_reuses_unchanged_file_and_invalidates_atomic_replacement(tmp_path: Path):
    artifact = tmp_path / "artifact.bin"
    artifact.write_bytes(b"alpha")
    score._sha256_snapshot.cache_clear()

    first = score._sha256(artifact)
    hits_before = score._sha256_snapshot.cache_info().hits
    assert score._sha256(artifact) == first
    assert score._sha256_snapshot.cache_info().hits == hits_before + 1

    original_stat = artifact.stat()
    replacement = tmp_path / "replacement.bin"
    replacement.write_bytes(b"omega")
    os.utime(replacement, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    replacement.replace(artifact)

    assert artifact.stat().st_size == original_stat.st_size
    assert artifact.stat().st_mtime_ns == original_stat.st_mtime_ns
    assert score._sha256(artifact) == hashlib.sha256(b"omega").hexdigest()


def test_sha256_persists_across_processes_and_invalidates_on_change(tmp_path: Path, monkeypatch):
    monkeypatch.setenv(score.HASH_CACHE_ENV, str(tmp_path / "digests.sqlite"))
    score._hash_cache_connection.cache_clear()
    score._sha256_snapshot.cache_clear()
    artifact = tmp_path / "artifact.bin"
    artifact.write_bytes(b"alpha")

    first = score._sha256(artifact)
    assert first == hashlib.sha256(b"alpha").hexdigest()

    # A fresh process keeps no in-memory digests, which is what the disk cache
    # is for: aggregate re-hashes 19.6 GB of immutable inputs otherwise.
    score._sha256_snapshot.cache_clear()
    hits_before = score._sha256_snapshot.cache_info().misses
    assert score._sha256(artifact) == first
    assert score._sha256_snapshot.cache_info().misses == hits_before

    artifact.write_bytes(b"omega")
    score._sha256_snapshot.cache_clear()
    assert score._sha256(artifact) == hashlib.sha256(b"omega").hexdigest()

    score._hash_cache_connection.cache_clear()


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
    assert payload["model"]["alphabet_contract_sha256"] == hashlib.sha256(contract.read_bytes()).hexdigest()
    assert payload["model"]["multi_objective"] is True
    assert payload["scoring_implementation_sha256"] == score.scoring_implementation_identity()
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


def test_build_coverage_records_marks_inapplicable_checkpoint_cell(fake_bench_root):
    root, mgf_dir = fake_bench_root
    model = ModelSpec(
        name="FoldModel",
        kind="competitor",
        tier=1,
        output_format="csv",
        score_sub="instanovo",
        env="instanovo",
        checkpoint="ck",
        applicable_cells=("five_deleaked",),
    )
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
    accept_malformed_pyroglu = score.hdf_keeps_all_spectra(cell)
    publish_metrics_artifact(
        temporary_csv,
        metric_csv,
        metrics_inputs(
            model,
            cell,
            pred_dir,
            accept_malformed_pyroglu=accept_malformed_pyroglu,
        ),
    )
    return metric_csv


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


def test_rnova_does_not_require_fdr_metric_for_complete_aggregation(tmp_path):
    model, cell = _strict_aggregation_case(tmp_path)
    model = ModelSpec(
        name="RNoVA",
        kind=model.kind,
        tier=model.tier,
        output_format=model.output_format,
        score_sub=model.score_sub,
        env=model.env,
        checkpoint=model.checkpoint,
    )
    rows = _complete_metric_rows()
    for row in rows:
        row.pop(HEADLINE_METRICS["fdr_recall"])
    metrics_csv = tmp_path / "metrics.csv"
    pd.DataFrame(rows).to_csv(metrics_csv, index=False)

    metrics = aggregate_suite.to_long(metrics_csv, model, cell)

    issues = aggregate_suite._metric_artifact_issues(metrics, model, cell)
    assert issues == []


def test_prediction_and_target_changes_invalidate_attested_metrics(tmp_path):
    model, cell = _strict_aggregation_case(tmp_path)
    metric_csv = _write_attested_metrics(tmp_path, model, cell, _complete_metric_rows())
    pred_dir = prediction_dir(tmp_path, model.name, cell.key)
    assert metrics_artifact_status(metric_csv, model, cell, pred_dir)[0]

    (pred_dir / "Homo.csv").write_text("replacement\n")
    assert not metrics_artifact_status(metric_csv, model, cell, pred_dir)[0]

    _write_attested_metrics(tmp_path, model, cell, _complete_metric_rows())
    (pred_dir / "new_species.csv").write_text("new prediction\n")
    assert not metrics_artifact_status(metric_csv, model, cell, pred_dir)[0]

    _write_attested_metrics(tmp_path, model, cell, _complete_metric_rows())
    (Path(cell.mgf_dir) / "Homo.mgf").write_text("replaced target\n")
    assert not metrics_artifact_status(metric_csv, model, cell, pred_dir)[0]

    _write_attested_metrics(tmp_path, model, cell, _complete_metric_rows())
    metric_csv.write_text("mixed old/new output\n")
    assert not metrics_artifact_status(metric_csv, model, cell, pred_dir)[0]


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
        model,
        cell,
        tmp_path,
        aggregate_only=False,
        require_complete=False,
    )
    assert reused is not None
    assert issues == []


def test_score_competitor_publishes_atomic_pair_and_keeps_old_pair_on_input_race(tmp_path, monkeypatch):
    model, cell = _strict_aggregation_case(tmp_path)
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    (hdf_dir / "Homo.hdf").write_bytes(b"homo")
    (hdf_dir / "Mus.hdf").write_bytes(b"mus")
    cell = replace(cell, hdf_dir=hdf_dir)
    pred_dir = prediction_dir(tmp_path, model.name, cell.key)
    out_csv = aggregate_suite.metrics_path(tmp_path, f"{model.name}_{cell.key}")
    monkeypatch.setattr(score, "hdf_keeps_all_spectra", lambda _cell: False)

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
    assert provenance["scoring_alphabet_sha256"] == score.scoring_alphabet_identity()
    assert provenance["scoring_schema_version"]
    assert provenance["model"]["checkpoint"] == model.checkpoint
    assert provenance["cell"]["key"] == cell.key
    assert {entry["path"] for entry in provenance["prediction_files"]} == {"Homo.csv", "Mus.csv"}
    assert {entry["path"] for entry in provenance["target_mgfs"]} == {"Homo.mgf", "Mus.mgf"}
    assert {entry["path"] for entry in provenance["target_hdfs"]} == {"Homo.hdf", "Mus.hdf"}
    old_csv = out_csv.read_bytes()
    old_sidecar = score.metrics_provenance_path(out_csv).read_bytes()

    def race_with_prediction(command, check):
        write_scored_csv(command, check)
        (pred_dir / "Mus.csv").write_text("arrived during scoring\n")

    monkeypatch.setattr(score.subprocess, "run", race_with_prediction)
    with pytest.raises(RuntimeError, match="inputs changed while producing"):
        score.score_competitor(model, cell, pred_dir, out_csv, force=True)
    assert out_csv.read_bytes() == old_csv
    assert score.metrics_provenance_path(out_csv).read_bytes() == old_sidecar
