import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from omegaconf import OmegaConf

from alphanovo.utils.data import Results
from alphanovo.utils.prediction_provenance import (
    canonical_json_digest,
    inference_implementation_manifest,
    prediction_provenance_path,
    publish_prediction_csv,
)
from scripts import inference as inference_module
from scripts.inference import (
    _score_generation_config,
    _score_population_complete,
    run_inference,
)


@pytest.mark.parametrize(
    ("debug_enabled", "limit_predict_batches", "expected"),
    [
        (False, 1, True),
        (True, None, True),
        (True, 1.0, True),
        (True, 1, False),
        (True, 0.25, False),
    ],
)
def test_score_population_complete_tracks_prediction_batch_limits(
    debug_enabled,
    limit_predict_batches,
    expected,
) -> None:
    assert (
        _score_population_complete(
            debug_enabled=debug_enabled,
            limit_predict_batches=limit_predict_batches,
        )
        is expected
    )


def _inference_config(tmp_path: Path, checkpoint: Path, source: Path):
    return OmegaConf.create(
        {
            "model": {
                "name": "alphanovo",
                "prediction_method": "greedy",
                "context_conditioning": {"enabled": False},
            },
            "preprocessing": {"n_peaks": 800},
            "inference": {
                "model": {"checkpoint": str(checkpoint)},
                "peak_path": str(source),
                "output_path": str(tmp_path),
                "compute_metrics": False,
                "save_speclib": False,
                "precursor_mass_tol": 20.0,
                "precursor_match_mode": "ppm",
                "isotope_error_range": [0, 0],
            },
            "data": {"dataset_type": "in_memory", "context_path": None},
            "loaders": {"is_preprocessed": False},
            "debug": {"enable": False, "limit_predict_batches": None},
            "compute": {"precision": "bf16-mixed", "devices": 1},
            "training": {"multi_objective": {"enabled": False}},
        }
    )


def _implementation_manifest(source_digest: str = "1" * 64) -> dict[str, object]:
    files = [{"path": "scripts/inference.py", "sha256": source_digest, "size": 1}]
    return {"sha256": canonical_json_digest(files), "files": files}


def _fake_controller(
    results: Results,
    alphabet,
    expected_spectra: int = 1,
    loaded_checkpoints: list[Path] | None = None,
    after_evaluate: Callable[[], None] | None = None,
):
    class FakeController:
        def __init__(self, _config):
            self.model = SimpleNamespace(alphabet=alphabet)
            self.datamodule = SimpleNamespace(test_dataset=[object()] * expected_spectra)

        def evaluate(self, _peak_paths, *, name, checkpoint_path):
            assert Path(checkpoint_path).is_file()
            if loaded_checkpoints is not None:
                loaded_checkpoints.append(Path(checkpoint_path))
            if after_evaluate is not None:
                after_evaluate()
            results.name = name
            return results

    return FakeController


def test_successful_inference_publishes_csv_matching_its_provenance(tmp_path, monkeypatch, alphabet):
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    source = tmp_path / "sample.hdf"
    source.write_bytes(b"spectra")
    tokens = [alphabet.cls_idx, *alphabet.encode("PEPTIDE", "", ""), alphabet.eos_idx]
    results = Results(
        metrics=None,
        predictions=pd.DataFrame(
            {
                "spec_idx": [0],
                "beam_rank": [0],
                "peptide_prediction": [tokens],
                "score": [0.9],
            }
        ),
    )
    manifest = _implementation_manifest()
    monkeypatch.setattr(inference_module, "inference_implementation_manifest", lambda: manifest)
    monkeypatch.setattr(inference_module, "teardown_distributed", lambda: None)

    provenance_path = run_inference(
        _inference_config(tmp_path, checkpoint, source),
        controller_factory=_fake_controller(results, alphabet),
    )
    assert provenance_path is not None
    prediction_path = tmp_path / "sample_predictions.csv"
    payload = json.loads(provenance_path.read_text())

    assert provenance_path == prediction_provenance_path(prediction_path)
    assert payload["prediction_csv"]["sha256"] == hashlib.sha256(prediction_path.read_bytes()).hexdigest()
    assert payload["checkpoint"]["sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert payload["source_inputs"][0]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert payload["score_generation_config_sha256"] == canonical_json_digest(payload["score_generation_config"])
    assert payload["generation_implementation_manifest"] == manifest


def test_inference_hashes_and_loads_the_same_resolved_checkpoint(tmp_path, monkeypatch, alphabet):
    configured = tmp_path / "last.ckpt"
    configured.write_bytes(b"superseded")
    selected = tmp_path / "last-v2.ckpt"
    selected.write_bytes(b"loaded weights")
    source = tmp_path / "sample.hdf"
    source.write_bytes(b"spectra")
    tokens = [alphabet.cls_idx, *alphabet.encode("PEPTIDE", "", ""), alphabet.eos_idx]
    results = Results(
        metrics=None,
        predictions=pd.DataFrame({"spec_idx": [0], "peptide_prediction": [tokens], "score": [0.9]}),
    )
    loaded_checkpoints: list[Path] = []
    manifest = _implementation_manifest()
    monkeypatch.setattr(inference_module, "inference_implementation_manifest", lambda: manifest)
    monkeypatch.setattr(inference_module, "teardown_distributed", lambda: None)

    provenance_path = run_inference(
        _inference_config(tmp_path, configured, source),
        controller_factory=_fake_controller(results, alphabet, loaded_checkpoints=loaded_checkpoints),
    )

    assert provenance_path is not None
    payload = json.loads(provenance_path.read_text())
    assert loaded_checkpoints == [selected.resolve()]
    assert payload["checkpoint"]["path"] == str(selected.resolve())
    assert payload["checkpoint"]["sha256"] == hashlib.sha256(selected.read_bytes()).hexdigest()


def test_enabled_context_content_is_part_of_score_generation_identity(tmp_path, monkeypatch, alphabet):
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    source = tmp_path / "sample.hdf"
    source.write_bytes(b"spectra")
    context = tmp_path / "contexts.json"
    context.write_text('{"sample": [1.0, 0.0]}')
    tokens = [alphabet.cls_idx, *alphabet.encode("PEPTIDE", "", ""), alphabet.eos_idx]
    results = Results(
        metrics=None,
        predictions=pd.DataFrame({"spec_idx": [0], "peptide_prediction": [tokens], "score": [0.9]}),
    )
    config = _inference_config(tmp_path, checkpoint, source)
    config.model.context_conditioning.enabled = True
    config.data.context_path = str(context)
    manifest = _implementation_manifest()
    monkeypatch.setattr(inference_module, "inference_implementation_manifest", lambda: manifest)
    monkeypatch.setattr(inference_module, "teardown_distributed", lambda: None)

    provenance_path = run_inference(config, controller_factory=_fake_controller(results, alphabet))

    assert provenance_path is not None
    payload = json.loads(provenance_path.read_text())
    score_data = payload["score_generation_config"]["data"]
    assert score_data == {
        "dataset_type": "in_memory",
        "context_sha256": hashlib.sha256(context.read_bytes()).hexdigest(),
    }
    assert payload["resolved_config"]["data"]["context_path"] == str(context)


def test_context_mutation_after_evaluate_fails_before_publication(tmp_path, monkeypatch, alphabet):
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    source = tmp_path / "sample.hdf"
    source.write_bytes(b"spectra")
    context = tmp_path / "contexts.json"
    context.write_text('{"sample": [1.0, 0.0]}')
    tokens = [alphabet.cls_idx, *alphabet.encode("PEPTIDE", "", ""), alphabet.eos_idx]
    results = Results(
        metrics=None,
        predictions=pd.DataFrame({"spec_idx": [0], "peptide_prediction": [tokens], "score": [0.9]}),
    )
    config = _inference_config(tmp_path, checkpoint, source)
    config.model.context_conditioning.enabled = True
    config.data.context_path = str(context)
    manifest = _implementation_manifest()
    monkeypatch.setattr(inference_module, "inference_implementation_manifest", lambda: manifest)
    monkeypatch.setattr(inference_module, "teardown_distributed", lambda: None)

    with pytest.raises(RuntimeError, match="context file changed"):
        run_inference(
            config,
            controller_factory=_fake_controller(
                results,
                alphabet,
                after_evaluate=lambda: context.write_text('{"sample": [0.0, 1.0]}'),
            ),
        )

    assert not (tmp_path / "sample_predictions.csv").exists()
    assert not prediction_provenance_path(tmp_path / "sample_predictions.csv").exists()


def test_arrow_metadata_mutation_after_evaluate_fails_before_publication(tmp_path, monkeypatch, alphabet):
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    dataset_root = tmp_path / "dataset"
    split = dataset_root / "validation"
    split.mkdir(parents=True)
    (split / "data-00000-of-00001.arrow").write_bytes(b"arrow")
    metadata = dataset_root / "dataset_info.json"
    metadata.write_text('{"splits": {"validation": {"num_examples": 1}}}')
    tokens = [alphabet.cls_idx, *alphabet.encode("PEPTIDE", "", ""), alphabet.eos_idx]
    results = Results(
        metrics=None,
        predictions=pd.DataFrame({"spec_idx": [0], "peptide_prediction": [tokens], "score": [0.9]}),
    )
    config = _inference_config(tmp_path, checkpoint, split)
    manifest = _implementation_manifest()
    monkeypatch.setattr(inference_module, "inference_implementation_manifest", lambda: manifest)
    monkeypatch.setattr(inference_module, "teardown_distributed", lambda: None)

    with pytest.raises(RuntimeError, match="source files changed"):
        run_inference(
            config,
            controller_factory=_fake_controller(
                results,
                alphabet,
                after_evaluate=lambda: metadata.write_text('{"splits": {"validation": {"num_examples": 2}}}'),
            ),
        )

    assert not (tmp_path / "validation_predictions.csv").exists()
    assert not prediction_provenance_path(tmp_path / "validation_predictions.csv").exists()


def test_source_mutation_after_evaluate_fails_before_publication(tmp_path, monkeypatch, alphabet):
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    source = tmp_path / "sample.hdf"
    source.write_bytes(b"spectra")
    tokens = [alphabet.cls_idx, *alphabet.encode("PEPTIDE", "", ""), alphabet.eos_idx]
    results = Results(
        metrics=None,
        predictions=pd.DataFrame({"spec_idx": [0], "peptide_prediction": [tokens], "score": [0.9]}),
    )
    implementation_root = tmp_path / "implementation"
    (implementation_root / "alphanovo").mkdir(parents=True)
    (implementation_root / "scripts").mkdir()
    implementation_source = implementation_root / "alphanovo" / "model.py"
    implementation_source.write_text("VALUE = 1\n")
    (implementation_root / "scripts" / "inference.py").write_text("def main():\n    return 1\n")
    monkeypatch.setattr(
        inference_module,
        "inference_implementation_manifest",
        lambda: inference_implementation_manifest(implementation_root),
    )
    monkeypatch.setattr(
        inference_module,
        "teardown_distributed",
        lambda: implementation_source.write_text("VALUE = 2\n"),
    )

    with pytest.raises(RuntimeError, match="implementation changed"):
        run_inference(
            _inference_config(tmp_path, checkpoint, source),
            controller_factory=_fake_controller(results, alphabet),
        )

    assert not (tmp_path / "sample_predictions.csv").exists()
    assert not prediction_provenance_path(tmp_path / "sample_predictions.csv").exists()


def test_score_generation_identity_excludes_paths_and_includes_compute_and_training(tmp_path):
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    source = tmp_path / "sample.hdf"
    source.write_bytes(b"spectra")
    resolved = OmegaConf.to_container(_inference_config(tmp_path, checkpoint, source), resolve=True)
    resolved["training"]["checkpoint"] = {"model_save_folder_path": "/first-checkpoint-output"}
    resolved["training"]["resume_from_checkpoint"] = "/first-resume.ckpt"
    moved = json.loads(json.dumps(resolved))
    moved["inference"].update(
        {
            "model": {"checkpoint": "/second.ckpt"},
            "peak_path": "/second.hdf",
            "output_path": "/second",
        }
    )
    moved["data"]["context_path"] = "/second-context.json"
    moved["training"]["checkpoint"]["model_save_folder_path"] = "/second-checkpoint-output"
    moved["training"]["resume_from_checkpoint"] = "/second-resume.ckpt"

    assert _score_generation_config(resolved) == _score_generation_config(moved)
    changed_compute = json.loads(json.dumps(moved))
    changed_compute["compute"]["precision"] = "32-true"
    assert _score_generation_config(resolved) != _score_generation_config(changed_compute)
    changed_training = json.loads(json.dumps(moved))
    changed_training["training"]["multi_objective"]["enabled"] = True
    assert _score_generation_config(resolved) != _score_generation_config(changed_training)


def test_implementation_manifest_changes_with_any_inference_source(tmp_path):
    package = tmp_path / "alphanovo"
    scripts = tmp_path / "scripts"
    package.mkdir()
    scripts.mkdir()
    source = package / "model.py"
    source.write_text("VALUE = 1\n")
    (scripts / "inference.py").write_text("def main():\n    return 1\n")
    before = inference_implementation_manifest(tmp_path)

    source.write_text("VALUE = 2\n")
    after = inference_implementation_manifest(tmp_path)

    assert before["sha256"] != after["sha256"]
    assert [identity["path"] for identity in after["files"]] == ["alphanovo/model.py", "scripts/inference.py"]


def _beam_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions = pd.DataFrame({"spec_idx": [1, 1, 2], "beam_rank": [1, 0, 0]})
    enrichment = pd.DataFrame(
        {
            "spec_idx": [2, 1, 1],
            "beam_rank": [0, 0, 1],
            "sequence_with_bags": ["TWO", "ZERO", "ONE"],
            "fragment_resolved_sequence": ["two", "zero", "one"],
        }
    )
    return predictions, enrichment


def _run_beam_orchestration(tmp_path, monkeypatch, alphabet, enrichment: pd.DataFrame) -> pd.DataFrame:
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    source = tmp_path / "sample.hdf"
    source.write_bytes(b"spectra")
    predictions, _ = _beam_tables()
    candidates = ("PEPTIDK", "PEPTIDE", "SEQUENCE")
    predictions["peptide_prediction"] = [
        [alphabet.cls_idx, *alphabet.encode(candidate, "", ""), alphabet.eos_idx] for candidate in candidates
    ]
    predictions["score"] = [0.8, 0.9, 0.7]
    results = Results(metrics=None, predictions=predictions)
    config = _inference_config(tmp_path, checkpoint, source)
    config.inference.save_speclib = True
    manifest = _implementation_manifest()
    monkeypatch.setattr(inference_module, "inference_implementation_manifest", lambda: manifest)
    monkeypatch.setattr(inference_module, "teardown_distributed", lambda: None)
    monkeypatch.setattr(
        inference_module,
        "export_predictions_as_speclib",
        lambda **kwargs: (kwargs["output_path"], SimpleNamespace(precursor_df=enrichment)),
    )
    provenance_path = run_inference(
        config,
        controller_factory=_fake_controller(results, alphabet, expected_spectra=2),
    )
    assert provenance_path is not None
    return pd.read_csv(tmp_path / "sample_predictions.csv")


def test_permuted_beam_enrichment_returns_to_exact_prediction_keys(tmp_path, monkeypatch, alphabet):
    _, enrichment = _beam_tables()

    published = _run_beam_orchestration(tmp_path, monkeypatch, alphabet, enrichment)

    assert published["sequence_with_bags"].tolist() == ["ONE", "ZERO", "TWO"]
    assert published["fragment_resolved_sequence"].tolist() == ["one", "zero", "two"]


@pytest.mark.parametrize("defect", ["duplicate", "missing", "extra"])
def test_invalid_beam_enrichment_keys_fail_loudly(tmp_path, monkeypatch, alphabet, defect):
    _, enrichment = _beam_tables()
    if defect == "duplicate":
        enrichment = pd.concat([enrichment, enrichment.iloc[[0]]], ignore_index=True)
    elif defect == "missing":
        enrichment = enrichment.iloc[1:].copy()
    else:
        extra = enrichment.iloc[[0]].assign(spec_idx=99)
        enrichment = pd.concat([enrichment, extra], ignore_index=True)

    with pytest.raises(ValueError, match="keys"):
        _run_beam_orchestration(tmp_path, monkeypatch, alphabet, enrichment)
    assert not (tmp_path / "sample_predictions.csv").exists()


def test_missing_beam_annotation_value_fails_loudly(tmp_path, monkeypatch, alphabet):
    _, enrichment = _beam_tables()
    enrichment.loc[0, "sequence_with_bags"] = None

    with pytest.raises(ValueError, match="missing annotations"):
        _run_beam_orchestration(tmp_path, monkeypatch, alphabet, enrichment)


def test_fragment_attachment_omits_only_sequences_alphabase_cannot_export():
    predictions = pd.DataFrame(
        {
            "spec_idx": [1, 2, 3],
            "peptide_prediction_detokenized_unmodified": ["A" * 51, "", "PEPTIDE"],
        }
    )
    enrichment = pd.DataFrame(
        {
            "spec_idx": [3],
            "sequence_with_bags": ["PEP[TID]E"],
            "fragment_resolved_sequence": ["PEPTIDE"],
        }
    )

    inference_module._attach_fragment_annotations(predictions, enrichment)

    assert predictions["sequence_with_bags"].isna().tolist() == [True, True, False]
    assert predictions["fragment_resolved_sequence"].isna().tolist() == [True, True, False]
    assert predictions.loc[2, "sequence_with_bags"] == "PEP[TID]E"


def test_fragment_attachment_accepts_no_library_when_every_sequence_is_unexportable():
    predictions = pd.DataFrame(
        {
            "spec_idx": [1, 2],
            "peptide_prediction_detokenized_unmodified": ["A" * 51, ""],
        }
    )

    inference_module._attach_fragment_annotations(predictions, None)

    assert predictions["sequence_with_bags"].isna().all()
    assert predictions["fragment_resolved_sequence"].isna().all()


def test_failed_pair_staging_leaves_no_partial_artifacts(tmp_path, monkeypatch):
    prediction_path = tmp_path / "sample_predictions.csv"

    def fail_after_partial_write(_self, path, **_kwargs):
        Path(path).write_text("partial")
        raise RuntimeError("simulated interrupted CSV write")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_after_partial_write)
    with pytest.raises(RuntimeError, match="simulated interrupted CSV write"):
        publish_prediction_csv(pd.DataFrame({"spec_idx": [1]}), prediction_path, {"schema": "test"})

    assert not prediction_path.exists()
    assert not prediction_provenance_path(prediction_path).exists()
    assert not list(tmp_path.glob(".*.tmp"))


def test_prediction_pair_is_immutable(tmp_path):
    prediction_path = tmp_path / "sample_predictions.csv"
    provenance = {"schema": "test"}
    publish_prediction_csv(pd.DataFrame({"spec_idx": [0]}), prediction_path, provenance)
    prior_csv = prediction_path.read_bytes()
    prior_provenance = prediction_provenance_path(prediction_path).read_bytes()

    with pytest.raises(FileExistsError, match="immutable prediction artifact already exists"):
        publish_prediction_csv(pd.DataFrame({"spec_idx": [1]}), prediction_path, provenance)

    assert prediction_path.read_bytes() == prior_csv
    assert prediction_provenance_path(prediction_path).read_bytes() == prior_provenance
    assert not list(tmp_path.glob(".*.tmp"))
