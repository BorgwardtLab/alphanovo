"""Cache selection enforces completion and compatible native decoder profiles."""

import json
from types import SimpleNamespace

import pytest

from experiments.benchmark import instanovo_knapsack as cache
from experiments.benchmark.repair_campaign import _knapsack_checkpoint


@pytest.fixture
def native_cache(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    checkpoint = tmp_path / "transformer.ckpt"
    checkpoint.write_text("transformer weights")
    config = {"use_knapsack": True, "num_beams": 5, "max_isotope_error": 1}
    monkeypatch.setattr(cache, "ROOT", tmp_path)
    monkeypatch.setattr(cache, "_read_config", lambda runtime, profile: dict(config))
    destination = tmp_path / "generation"
    directory = destination / "knapsack"
    directory.mkdir(parents=True)
    for name in cache.FILES:
        (directory / name).write_bytes(name.encode())
    generation = destination / "generation.json"
    generation.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "instanovo_native_knapsack_generation",
                "profile": "default",
                "device": "cpu",
                "routine": "instanovo.transformer.predict._setup_knapsack",
                "config": dict(config),
                "max_isotope_error": 1,
                "inputs": cache._snapshot(checkpoint, runtime),
                "outputs": [str(directory / name) for name in cache.FILES],
            }
        )
    )
    manifest = destination / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "instanovo_native_knapsack",
                "state": "complete",
                "completed_at": "2026-09-17T00:00:00+00:00",
                "generation": cache.file_identity(generation),
                "knapsack_path": str(directory),
                "files": [cache.file_identity(directory / name) for name in cache.FILES],
            }
        )
    )
    return SimpleNamespace(
        manifest=manifest,
        checkpoint=checkpoint,
        runtime=runtime,
        config=config,
        directory=directory,
        generation=generation,
    )


def _select(native, **overrides):
    return cache.load_cache(
        native.manifest,
        **{
            "checkpoint": native.checkpoint,
            "profile": "default",
            "runtime": native.runtime,
            **overrides,
        },
    )


def test_cache_rejects_wrong_transformer_checkpoint(native_cache):
    other = native_cache.checkpoint.with_name("diffusion.ckpt")
    other.write_text("diffusion weights")
    with pytest.raises(ValueError, match="checkpoint"):
        _select(native_cache, checkpoint=other)


def test_generic_cache_cannot_supply_phospho_decoder(native_cache):
    with pytest.raises(ValueError, match="profile"):
        _select(native_cache, profile="instanovo-p")


def test_cache_rejects_incomplete_generation(native_cache):
    completed = json.loads(native_cache.manifest.read_text())
    completed["state"] = "started"
    native_cache.manifest.write_text(json.dumps(completed))
    with pytest.raises(ValueError, match="incomplete"):
        _select(native_cache)


def test_cache_rejects_changed_native_isotope_configuration(native_cache):
    native_cache.config["max_isotope_error"] = 2
    with pytest.raises(ValueError, match="configuration"):
        _select(native_cache)


def test_cache_rejects_incomplete_native_file_set(native_cache):
    (native_cache.directory / "parameters.pkl").unlink()
    with pytest.raises(ValueError, match="file set"):
        _select(native_cache)


def test_plus_cache_selection_uses_auxiliary_transformer_not_diffusion(native_cache):
    diffusion = native_cache.checkpoint.with_name("diffusion.ckpt")
    diffusion.write_text("diffusion weights")
    model = SimpleNamespace(
        name="InstaNovo+",
        env="instanovo",
        checkpoint=str(diffusion),
        run_cmd="bash experiments/benchmark/model_runners/instanovo-plus/run.sh {mgf} {out} {ckpt} {base_ckpt}",
        auxiliary_checkpoints=(("base_ckpt", str(native_cache.checkpoint)),),
    )
    _select(native_cache, checkpoint=_knapsack_checkpoint(model))
    model.auxiliary_checkpoints = (("base_ckpt", str(diffusion)),)
    with pytest.raises(ValueError, match="checkpoint"):
        _select(native_cache, checkpoint=_knapsack_checkpoint(model))
