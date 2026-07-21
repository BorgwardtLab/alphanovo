"""Tests for direct full-model pseudo-label fine-tuning."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.tto import full_finetune, full_finetune_batch
from alphanovo.tto.batch import BatchInjection, BatchManifest
from alphanovo.tto.full_finetune import (
    FullFineTuneConfig,
    FullFineTuneResult,
    build_full_finetune_optimizer,
    fine_tune_full_model,
    load_full_finetune_state,
)
from alphanovo.tto.full_finetune_batch import (
    finalize_full_finetune_epoch_inference,
    fit_cached_full_finetune_epochs,
    full_finetune_epoch_updates,
    full_finetune_pilot_configs,
    run_cached_full_finetune_config,
    run_full_finetune_smoke,
)
from alphanovo.tto.optimization import pseudo_label_loss
from alphanovo.tto.workflow import InferencePass


class ToyModel(nn.Module):
    """Small parameter hierarchy used to test optimizer-loop invariants."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(1, 1)
        self.decoder = nn.Linear(1, 1)
        self.auxiliary_head = nn.Linear(1, 1)


def _toy_batches() -> list[tuple[dict, torch.Tensor]]:
    return [
        (
            {"spectra": torch.full((2, 1, 1), scale)},
            torch.ones(2),
        )
        for scale in (1.0, 2.0, 3.0)
    ]


def _toy_loss(
    model: ToyModel,
    batch: dict,
    _confidence: torch.Tensor,
    _loss_variant: str,
) -> torch.Tensor:
    scale = batch["spectra"].mean()
    return scale * sum(parameter.square().sum() for parameter in model.parameters())


def _sgd_optimizer(model: nn.Module, _config: FullFineTuneConfig) -> torch.optim.Optimizer:
    return torch.optim.SGD(model.parameters(), lr=0.05)


def _full_result() -> FullFineTuneResult:
    return FullFineTuneResult(
        losses=(1.0,),
        gradient_norms=({"global": 1.0, "encoder": 1.0, "decoder": 0.0, "heads": 0.0},),
        parameter_delta_norms={"global": 1.0, "encoder": 1.0, "decoder": 0.0, "heads": 0.0},
        gradient_parameter_tensors=1,
        gradient_parameter_elements=1,
        gradient_parameter_tensors_by_group={"encoder": 1, "decoder": 0, "heads": 0},
        gradient_parameter_elements_by_group={"encoder": 1, "decoder": 0, "heads": 0},
        optimizer_updates=1,
        spectra_consumed=64,
    )


def _add_fragment_annotations(batch: dict, alphabet) -> None:
    batch_size, n_peaks = batch["spectra"].shape[:2]
    batch["fragment_types"] = torch.full((batch_size, n_peaks), 255, dtype=torch.long)
    batch["fragment_charges"] = torch.full((batch_size, n_peaks), 255, dtype=torch.long)
    batch["fragment_numbers"] = torch.full((batch_size, n_peaks), 255, dtype=torch.long)
    batch["fragment_types"][:, :3] = 98
    batch["fragment_charges"][:, :3] = 1
    batch["fragment_types"][:, 3:6] = 121
    batch["fragment_charges"][:, 3:6] = 2
    for index, token_row in enumerate(batch["gt_tokens"]):
        residue_count = int(
            ((token_row != alphabet.cls_idx) & (token_row != alphabet.eos_idx) & (token_row != alphabet.padding_idx))
            .sum()
            .item()
        )
        batch["fragment_numbers"][index, :3] = 1
        batch["fragment_numbers"][index, 3:6] = max(residue_count - 1, 1)


def _winning_multi_objective_model(hydra_config, tiny_model_kwargs) -> AlphaNovo:
    config = OmegaConf.to_container(
        hydra_config().training.multi_objective,
        resolve=True,
    )
    config["contrastive"]["peptide_encoder_layers"] = 1
    return AlphaNovo(
        **{
            **tiny_model_kwargs,
            "dropout": 0.1,
            "token_dropout": 0.2,
            "multi_objective_config": config,
        }
    )


def test_full_finetune_grid_has_exact_requested_cross_product() -> None:
    configs = full_finetune_pilot_configs()

    assert len(configs) == 18
    assert {(config.muon_learning_rate, config.adamw_learning_rate) for config in configs} == {
        (1e-6, 3e-7),
        (1e-5, 3e-6),
        (1e-4, 3e-5),
    }
    assert {config.updates for config in configs} == {10, 30, 100}
    assert {config.loss_variant for config in configs} == {"ce_composition", "full"}
    assert {config.batch_size for config in configs} == {64}
    assert {config.seed for config in configs} == {0}
    assert {config.gradient_clip_norm for config in configs} == {1.0}


def test_full_finetune_optimizer_is_fresh_paired_and_zero_decay(tiny_model_kwargs) -> None:
    model = AlphaNovo(**tiny_model_kwargs)
    config = FullFineTuneConfig(1e-5, 3e-6, 1, "ce_composition", batch_size=2)

    first = build_full_finetune_optimizer(model, config)
    second = build_full_finetune_optimizer(model, config)

    assert first is not second
    assert [group["name"] for group in first.param_groups] == ["muon", "adamw"]
    assert [group["lr"] for group in first.param_groups] == pytest.approx([1e-5, 3e-6])
    assert [group["weight_decay"] for group in first.param_groups] == [0.0, 0.0]
    assert first.param_groups[0]["momentum"] == pytest.approx(0.95)
    assert first.param_groups[0]["nesterov"] is True
    assert first.param_groups[0]["ns_steps"] == 5
    assert first.param_groups[0]["adjust_lr_fn"] == "match_rms_adamw"
    assert not first.state
    assert not second.state


def test_full_finetune_exact_updates_diagnostics_and_train_eval(monkeypatch) -> None:
    model = ToyModel()
    initial = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    observed_training_modes: list[bool] = []

    def tracked_loss(*args, **kwargs):
        observed_training_modes.append(args[0].training)
        return _toy_loss(*args, **kwargs)

    monkeypatch.setattr(full_finetune, "pseudo_label_loss", tracked_loss)
    monkeypatch.setattr(full_finetune, "build_full_finetune_optimizer", _sgd_optimizer)
    result = fine_tune_full_model(
        model,
        _toy_batches(),
        FullFineTuneConfig(1e-5, 3e-6, 4, "ce_composition", batch_size=2, seed=7),
    )

    assert result.optimizer_updates == 4
    assert result.spectra_consumed == 8
    assert len(result.losses) == 4
    assert len(result.gradient_norms) == 4
    assert result.gradient_parameter_tensors == len(list(model.parameters()))
    assert result.gradient_parameter_elements == sum(parameter.numel() for parameter in model.parameters())
    assert result.parameter_delta_norms["global"] > 0
    assert result.parameter_delta_norms["encoder"] > 0
    assert result.parameter_delta_norms["decoder"] > 0
    assert result.parameter_delta_norms["heads"] > 0
    assert all(observed_training_modes)
    assert all(parameter.requires_grad for parameter in model.parameters())
    assert not model.training
    assert any(not torch.equal(parameter, initial[name]) for name, parameter in model.named_parameters())


def test_full_finetune_checkpoint_callbacks_preserve_continuous_rng(monkeypatch) -> None:
    reference = ToyModel()
    checkpointed = ToyModel()
    checkpointed.load_state_dict(reference.state_dict())
    config = FullFineTuneConfig(1e-5, 3e-6, 5, "ce_composition", batch_size=2, seed=13)
    callback_updates: list[int] = []
    callback_training_modes: list[bool] = []
    callback_prefix_lengths: list[int] = []

    def stochastic_loss(*args, **kwargs):
        return torch.rand(()) * _toy_loss(*args, **kwargs)

    def checkpoint_writer(update: int, result: FullFineTuneResult) -> None:
        callback_updates.append(update)
        callback_training_modes.append(checkpointed.training)
        callback_prefix_lengths.append(result.optimizer_updates)
        torch.rand(100)

    monkeypatch.setattr(full_finetune, "pseudo_label_loss", stochastic_loss)
    monkeypatch.setattr(full_finetune, "build_full_finetune_optimizer", _sgd_optimizer)
    reference_result = fine_tune_full_model(reference, _toy_batches(), config)
    checkpointed_result = fine_tune_full_model(
        checkpointed,
        _toy_batches(),
        config,
        checkpoint_updates=(2, 5),
        checkpoint_writer=checkpoint_writer,
    )

    assert callback_updates == [2, 5]
    assert callback_prefix_lengths == [2, 5]
    assert callback_training_modes == [False, False]
    assert checkpointed_result.losses == pytest.approx(reference_result.losses)
    for reference_parameter, checkpointed_parameter in zip(
        reference.parameters(),
        checkpointed.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(checkpointed_parameter, reference_parameter)


def test_full_finetune_epoch_updates_use_balanced_support_traversals() -> None:
    assert full_finetune_epoch_updates(1148) == {
        0.5: 574,
        1.0: 1148,
        2.0: 2296,
        5.0: 5740,
    }
    assert full_finetune_epoch_updates(973) == {
        0.5: 487,
        1.0: 973,
        2.0: 1946,
        5.0: 4865,
    }


def test_full_finetune_seed_is_deterministic(monkeypatch) -> None:
    first = ToyModel()
    second = ToyModel()
    second.load_state_dict(first.state_dict())
    config = FullFineTuneConfig(1e-5, 3e-6, 5, "ce_composition", batch_size=2, seed=11)
    monkeypatch.setattr(full_finetune, "pseudo_label_loss", _toy_loss)
    monkeypatch.setattr(full_finetune, "build_full_finetune_optimizer", _sgd_optimizer)

    first_result = fine_tune_full_model(first, _toy_batches(), config)
    second_result = fine_tune_full_model(second, _toy_batches(), config)

    assert first_result.losses == pytest.approx(second_result.losses)
    for first_parameter, second_parameter in zip(
        first.parameters(),
        second.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(first_parameter, second_parameter)


def test_zero_update_preserves_checkpoint_parity(monkeypatch) -> None:
    model = ToyModel()
    initial = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    monkeypatch.setattr(full_finetune, "build_full_finetune_optimizer", _sgd_optimizer)

    result = fine_tune_full_model(
        model,
        [],
        FullFineTuneConfig(1e-5, 3e-6, 0, "full", batch_size=2),
    )

    assert result.optimizer_updates == 0
    assert result.spectra_consumed == 0
    assert result.parameter_delta_norms == {
        "global": 0.0,
        "encoder": 0.0,
        "decoder": 0.0,
        "heads": 0.0,
    }
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, initial[name])
    assert not model.training


def test_ce_composition_and_full_route_fragment_gradients(
    hydra_config,
    tiny_model_kwargs,
    create_test_batch,
    alphabet,
) -> None:
    batch = create_test_batch(batch_size=2, n_peaks=12)
    _add_fragment_annotations(batch, alphabet)
    confidence = torch.tensor([0.95, 0.96])

    ce_model = _winning_multi_objective_model(hydra_config, tiny_model_kwargs).train()
    ce_loss = pseudo_label_loss(ce_model, batch, confidence, "ce_composition")
    ce_loss.backward()
    fragment_gradients = [
        parameter.grad
        for name, parameter in ce_model.named_parameters()
        if name.startswith("fragment_annotation_head.")
    ]
    composition_gradients = [
        parameter.grad for name, parameter in ce_model.named_parameters() if "composition_head" in name
    ]
    assert fragment_gradients
    assert all(gradient is None for gradient in fragment_gradients)
    assert any(gradient is not None for gradient in composition_gradients)

    full_model = _winning_multi_objective_model(hydra_config, tiny_model_kwargs).train()
    full_loss = pseudo_label_loss(full_model, batch, confidence, "full")
    full_loss.backward()
    assert any(
        parameter.grad is not None
        for name, parameter in full_model.named_parameters()
        if name.startswith("fragment_annotation_head.")
    )


def test_non_finite_loss_fails_before_update(monkeypatch) -> None:
    model = ToyModel()
    monkeypatch.setattr(full_finetune, "build_full_finetune_optimizer", _sgd_optimizer)
    monkeypatch.setattr(
        full_finetune,
        "pseudo_label_loss",
        lambda model, *_args: next(model.parameters()).sum() * torch.tensor(float("nan")),
    )

    with pytest.raises(FloatingPointError, match="Non-finite full-fine-tuning loss"):
        fine_tune_full_model(
            model,
            _toy_batches(),
            FullFineTuneConfig(1e-5, 3e-6, 1, "full", batch_size=2),
        )
    assert not model.training


def test_non_finite_gradient_fails_before_update(monkeypatch) -> None:
    class InfiniteGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, parameter):
            return parameter.sum()

        @staticmethod
        def backward(ctx, gradient):
            return torch.full((1, 1), float("inf"))

    model = ToyModel()
    monkeypatch.setattr(full_finetune, "build_full_finetune_optimizer", _sgd_optimizer)
    monkeypatch.setattr(
        full_finetune,
        "pseudo_label_loss",
        lambda model, *_args: InfiniteGradient.apply(model.encoder.weight),
    )

    with pytest.raises(FloatingPointError, match="Non-finite gradients"):
        fine_tune_full_model(
            model,
            _toy_batches(),
            FullFineTuneConfig(1e-5, 3e-6, 1, "full", batch_size=2),
        )
    assert not model.training


def test_strict_state_reload_preserves_identical_inference(
    tmp_path: Path,
    tiny_model_kwargs,
) -> None:
    source = AlphaNovo(**tiny_model_kwargs).eval()
    target = AlphaNovo(**tiny_model_kwargs).eval()
    spectra = torch.rand(2, 8, 2)
    precursors = torch.tensor([[500.0, 2.0, 250.0], [600.0, 3.0, 200.0]])
    expected = source.encoder(spectra, precursors=precursors).last_hidden_state
    state_path = tmp_path / "model_state.pt"
    torch.save(source.state_dict(), state_path)

    load_full_finetune_state(target, state_path, torch.device("cpu"))
    actual = target.encoder(spectra, precursors=precursors).last_hidden_state

    torch.testing.assert_close(actual, expected)
    assert not target.training


def test_smoke_stops_after_adaptation_and_writes_diagnostics(
    tmp_path: Path,
    monkeypatch,
) -> None:
    checkpoint = tmp_path / "checkpoint.ckpt"
    checkpoint.touch()
    injections = tuple(
        BatchInjection(
            name=name,
            sample=name,
            source_hdf=tmp_path / f"{name}.hdf",
            self_label_speclib=tmp_path / "labels" / name / "adapted_speclib.hdf",
            dia_raws=(),
        )
        for name in ("train", "held")
    )
    manifest = BatchManifest(
        checkpoint=checkpoint,
        fasta=tmp_path / "reference.fasta",
        output_dir=tmp_path / "unused",
        overrides=(),
        injections=injections,
    )
    model = ToyModel()
    datamodule = SimpleNamespace(collate_fn=lambda value: value)
    monkeypatch.setattr(
        full_finetune_batch,
        "_load_model_and_data",
        lambda *_args: (
            OmegaConf.create({"compute": {"accelerator": "cpu"}}),
            SimpleNamespace(datamodule=datamodule),
            model,
            torch.device("cpu"),
        ),
    )
    monkeypatch.setattr(
        full_finetune_batch,
        "_full_finetune_batches",
        lambda *_args, **_kwargs: ({"train": _toy_batches()}, _toy_batches()),
    )
    monkeypatch.setattr(full_finetune_batch, "fine_tune_full_model", lambda *_args: _full_result())
    monkeypatch.setattr(
        full_finetune_batch,
        "_decode_top_predictions",
        lambda *_args, **_kwargs: pytest.fail("smoke must not decode held-out spectra"),
    )

    metrics = run_full_finetune_smoke(
        manifest,
        "held",
        tmp_path / "output",
        tmp_path / "cache",
        FullFineTuneConfig(1e-4, 3e-5, 1, "full"),
    )

    smoke_dir = tmp_path / "output" / "smoke"
    assert metrics["mode"] == "full_finetune_smoke"
    assert metrics["optimization"]["optimizer_updates"] == 1
    assert metrics["optimization"]["spectra_consumed"] == 64
    assert (smoke_dir / "metrics.json").is_file()
    assert (smoke_dir / "pilot_config.json").is_file()
    assert (smoke_dir / "resolved_config.yaml").is_file()
    assert not (smoke_dir / "adapted_predictions.csv").exists()
    assert not list(smoke_dir.glob("*.pt"))


def test_screen_tasks_load_fresh_checkpoint_and_omit_states(
    tmp_path: Path,
    monkeypatch,
) -> None:
    checkpoint = tmp_path / "checkpoint.ckpt"
    fasta = tmp_path / "reference.fasta"
    checkpoint.touch()
    fasta.write_text(">p\nPEPTIDE\n", encoding="utf-8")
    injections = tuple(
        BatchInjection(
            name=name,
            sample=name,
            source_hdf=tmp_path / f"{name}.hdf",
            self_label_speclib=tmp_path / "labels" / name / "adapted_speclib.hdf",
            dia_raws=(),
        )
        for name in ("train", "held")
    )
    manifest = BatchManifest(
        checkpoint=checkpoint,
        fasta=fasta,
        output_dir=tmp_path / "unused",
        overrides=(),
        injections=injections,
    )
    cache_dir = tmp_path / "cache"
    (cache_dir / "held").mkdir(parents=True)
    (cache_dir / "held" / "summary.json").write_text(
        '{"support_count": 10, "support_peptide_count": 8}',
        encoding="utf-8",
    )
    baseline = InferencePass(
        rows=[{"spec_idx": 1, "sequence": "PEPTIDE", "mods": "", "mod_sites": "", "score": 0.95}],
        predictions={1: torch.tensor([1])},
        targets={},
        spectrum_batches={},
    )
    loaded_models: list[ToyModel] = []
    initial_values: list[float] = []

    def load_model(*_args):
        model = ToyModel()
        for parameter in model.parameters():
            parameter.data.zero_()
        model.alphabet = SimpleNamespace()
        loaded_models.append(model)
        datamodule = SimpleNamespace(
            test_dataset=object(),
            predict_dataloader=list,
            collate_fn=lambda value: value,
        )
        return (
            OmegaConf.create({"compute": {"accelerator": "cpu"}}),
            SimpleNamespace(datamodule=datamodule),
            model,
            torch.device("cpu"),
        )

    def controlled_fine_tune(model, _batches, _config):
        initial_values.append(float(next(model.parameters()).detach().flatten()[0]))
        next(model.parameters()).data.add_(1.0)
        return _full_result()

    monkeypatch.setattr(full_finetune_batch, "_load_model_and_data", load_model)
    monkeypatch.setattr(
        full_finetune_batch,
        "_load_prediction_speclib_baseline",
        lambda *_args, **_kwargs: (baseline, {}),
    )
    monkeypatch.setattr(
        full_finetune_batch,
        "_full_finetune_batches",
        lambda *_args, **_kwargs: ({"train": []}, []),
    )
    monkeypatch.setattr(full_finetune_batch, "fine_tune_full_model", controlled_fine_tune)
    monkeypatch.setattr(
        full_finetune_batch,
        "_decode_top_predictions",
        lambda *_args, **_kwargs: baseline,
    )
    monkeypatch.setattr(
        full_finetune_batch,
        "_export_adapted_speclib",
        lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(full_finetune_batch, "_fasta_map_stats", lambda *_args: {})
    monkeypatch.setattr(
        full_finetune_batch,
        "FastaIndex",
        SimpleNamespace(from_path=lambda _path: object()),
    )

    for output_name in ("first", "second"):
        run_cached_full_finetune_config(
            manifest,
            "held",
            tmp_path / output_name,
            cache_dir,
            0,
        )

    assert len({id(model) for model in loaded_models}) == 2
    assert initial_values == [0.0, 0.0]
    assert not list(tmp_path.glob("first/**/*.pt"))
    assert not list(tmp_path.glob("second/**/*.pt"))


def test_epoch_fit_writes_four_states_without_decoding(
    tmp_path: Path,
    monkeypatch,
) -> None:
    checkpoint = tmp_path / "checkpoint.ckpt"
    fasta = tmp_path / "reference.fasta"
    checkpoint.touch()
    fasta.write_text(">p\nPEPTIDE\n", encoding="utf-8")
    injections = tuple(
        BatchInjection(
            name=name,
            sample=name,
            source_hdf=tmp_path / f"{name}.hdf",
            self_label_speclib=tmp_path / "labels" / name / "adapted_speclib.hdf",
            dia_raws=(),
        )
        for name in ("train", "held")
    )
    manifest = BatchManifest(
        checkpoint=checkpoint,
        fasta=fasta,
        output_dir=tmp_path / "unused",
        overrides=(),
        injections=injections,
    )
    cache_dir = tmp_path / "cache"
    (cache_dir / "held").mkdir(parents=True)
    (cache_dir / "held" / "summary.json").write_text(
        '{"support_count": 10, "support_peptide_count": 8}',
        encoding="utf-8",
    )
    baseline = InferencePass(
        rows=[{"spec_idx": 1, "sequence": "PEPTIDE", "mods": "", "mod_sites": "", "score": 0.95}],
        predictions={1: torch.tensor([1])},
        targets={},
        spectrum_batches={},
    )
    model = ToyModel()
    model.alphabet = SimpleNamespace()
    datamodule = SimpleNamespace(
        test_dataset=object(),
        predict_dataloader=list,
        collate_fn=lambda value: value,
    )
    observed_checkpoint_updates: list[tuple[int, ...]] = []
    observed_max_updates: list[int] = []

    def controlled_fine_tune(
        _model,
        _batches,
        config,
        *,
        checkpoint_updates,
        checkpoint_writer,
    ):
        observed_checkpoint_updates.append(checkpoint_updates)
        observed_max_updates.append(config.updates)
        result = _full_result()
        for update in checkpoint_updates:
            result = replace(
                result,
                losses=(1.0,) * update,
                gradient_norms=result.gradient_norms * update,
                optimizer_updates=update,
                spectra_consumed=update * 64,
            )
            checkpoint_writer(update, result)
        return result

    monkeypatch.setattr(
        full_finetune_batch,
        "_load_model_and_data",
        lambda *_args: (
            OmegaConf.create({"compute": {"accelerator": "cpu"}}),
            SimpleNamespace(datamodule=datamodule),
            model,
            torch.device("cpu"),
        ),
    )
    monkeypatch.setattr(
        full_finetune_batch,
        "_load_prediction_speclib_baseline",
        lambda *_args, **_kwargs: (baseline, {}),
    )
    monkeypatch.setattr(
        full_finetune_batch,
        "_full_finetune_batches",
        lambda *_args, **_kwargs: ({"train": _toy_batches()[:2]}, _toy_batches()[:2]),
    )
    monkeypatch.setattr(full_finetune_batch, "fine_tune_full_model", controlled_fine_tune)
    monkeypatch.setattr(
        full_finetune_batch,
        "_decode_top_predictions",
        lambda *_args, **_kwargs: pytest.fail("Epoch fitting must not run inference."),
    )
    monkeypatch.setattr(
        full_finetune_batch,
        "_export_adapted_speclib",
        lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(full_finetune_batch, "_fasta_map_stats", lambda *_args: {})
    monkeypatch.setattr(
        full_finetune_batch,
        "FastaIndex",
        SimpleNamespace(from_path=lambda _path: object()),
    )

    output_root = tmp_path / "epochs"
    summary = fit_cached_full_finetune_epochs(
        manifest,
        "held",
        output_root,
        cache_dir,
    )

    assert observed_checkpoint_updates == [(1, 2, 4, 10)]
    assert observed_max_updates == [10]
    assert summary["epochs"] == [0.5, 1.0, 2.0, 5.0]
    assert summary["mode"] == "held_out_full_finetune_epoch_fit"
    for name in (
        "config_10_epoch_0p5",
        "config_10_epoch_1",
        "config_10_epoch_2",
        "config_10_epoch_5",
    ):
        checkpoint_dir = output_root / "folds" / "held_out_held" / name
        state_path = checkpoint_dir / "model_state.ckpt"
        assert state_path.is_file()
        checkpoint = torch.load(state_path, map_location="cpu", weights_only=False)
        assert set(checkpoint) == {"state_dict"}
        assert set(checkpoint["state_dict"]) == set(model.state_dict())
        assert (checkpoint_dir / "fit_metrics.json").is_file()
        assert not (checkpoint_dir / "adapted_predictions.csv").exists()
        assert not (checkpoint_dir / "adapted_speclib.hdf").exists()


def test_finalize_epoch_inference_exposes_tto_contract(tmp_path: Path) -> None:
    result_name = "held_out"
    predictions = pd.DataFrame(
        {
            "spec_idx": [1],
            "score": [0.95],
            "peptide_prediction_detokenized_unmodified": ["PEPTIDE"],
        }
    )
    predictions.to_csv(tmp_path / f"{result_name}_predictions.csv", index=False)
    (tmp_path / f"{result_name}.hdf").write_bytes(b"speclib")

    finalize_full_finetune_epoch_inference(tmp_path, result_name)

    adapted = pd.read_csv(tmp_path / "adapted_predictions.csv")
    assert adapted["sequence"].tolist() == ["PEPTIDE"]
    adapted_speclib = tmp_path / "adapted_speclib.hdf"
    assert adapted_speclib.is_symlink()
    assert adapted_speclib.readlink() == Path(f"{result_name}.hdf")
