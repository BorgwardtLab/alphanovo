"""Tests for alphanovo.model.optimizers."""

from collections import defaultdict
from copy import deepcopy

import pytest
import torch
from torch import nn

from alphanovo.model.acceleration import fast_cuda
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.optimizers import (
    AdamWConfig,
    CombinedMuonAdamW,
    MuonConfig,
    _GraphMuon,
    build_optimizer,
    classify_parameters_for_muon,
)


@pytest.fixture
def tiny_model(tiny_model_kwargs: dict) -> AlphaNovo:
    """Create a tiny AlphaNovo model for optimizer tests."""
    return AlphaNovo(**tiny_model_kwargs)


@pytest.fixture
def tiny_model_concat(tiny_model_kwargs: dict) -> AlphaNovo:
    """Create a tiny model with concat precursor encoding (has precursor_projection)."""
    return AlphaNovo(**{**tiny_model_kwargs, "precursor_encoding_mode": "concat"})


@pytest.fixture
def tiny_model_tied(tiny_model_kwargs: dict) -> AlphaNovo:
    """Create a tiny model with tied embeddings."""
    return AlphaNovo(**{**tiny_model_kwargs, "tie_embeddings": True})


class TestClassifyParametersForMuon:
    """Tests for classify_parameters_for_muon."""

    def test_disjoint_and_complete(self, tiny_model: AlphaNovo) -> None:
        """Muon + AdamW groups should cover all trainable params with no overlap."""
        muon_params, adamw_params = classify_parameters_for_muon(tiny_model)

        muon_ids = {id(p) for p in muon_params}
        adamw_ids = {id(p) for p in adamw_params}
        trainable_ids = {id(p) for p in tiny_model.parameters() if p.requires_grad}

        assert muon_ids | adamw_ids == trainable_ids
        assert muon_ids.isdisjoint(adamw_ids)

    def test_muon_group_only_linear_weights(self, tiny_model: AlphaNovo) -> None:
        """Every tensor in the Muon group should be a >= 2D linear weight."""
        muon_params, _ = classify_parameters_for_muon(tiny_model)

        for p in muon_params:
            assert p.dim() >= 2, f"Muon param has dim {p.dim()}, expected >= 2"

    def test_biases_in_adamw_group(self, tiny_model: AlphaNovo) -> None:
        """Biases should never be in the Muon group."""
        muon_params, _ = classify_parameters_for_muon(tiny_model)
        muon_ids = {id(p) for p in muon_params}

        for name, param in tiny_model.named_parameters():
            if "bias" in name:
                assert id(param) not in muon_ids, f"{name} (bias) found in Muon group"

    def test_layernorm_in_adamw_group(self, tiny_model: AlphaNovo) -> None:
        """LayerNorm parameters should be in the AdamW group."""
        muon_params, _ = classify_parameters_for_muon(tiny_model)
        muon_ids = {id(p) for p in muon_params}

        for name, module in tiny_model.named_modules():
            if isinstance(module, nn.LayerNorm):
                for pname, param in module.named_parameters():
                    assert id(param) not in muon_ids, f"{name}.{pname} (LayerNorm) found in Muon group"

    def test_embeddings_in_adamw_group(self, tiny_model: AlphaNovo) -> None:
        """Embedding parameters should be in the AdamW group."""
        muon_params, _ = classify_parameters_for_muon(tiny_model)
        muon_ids = {id(p) for p in muon_params}

        for name, module in tiny_model.named_modules():
            if isinstance(module, nn.Embedding):
                for pname, param in module.named_parameters():
                    assert id(param) not in muon_ids, f"{name}.{pname} (Embedding) found in Muon group"

    def test_output_head_in_adamw_group(self, tiny_model: AlphaNovo) -> None:
        """decoder.final.weight should be in the AdamW group."""
        muon_params, _ = classify_parameters_for_muon(tiny_model)
        muon_ids = {id(p) for p in muon_params}

        assert id(tiny_model.decoder.final.weight) not in muon_ids

    def test_encoder_layer_weights_in_muon(self, tiny_model: AlphaNovo) -> None:
        """Linear weights inside encoder.layers should be in the Muon group."""
        muon_params, _ = classify_parameters_for_muon(tiny_model)
        muon_ids = {id(p) for p in muon_params}

        for layer in tiny_model.encoder.layers:
            for attr in ("w_q", "w_k", "w_v", "w_o"):
                linear = getattr(layer, attr)
                assert id(linear.weight) in muon_ids, f"encoder layer {attr}.weight not in Muon group"

    def test_decoder_layer_weights_in_muon(self, tiny_model: AlphaNovo) -> None:
        """Linear weights inside decoder.layers should be in the Muon group."""
        muon_params, _ = classify_parameters_for_muon(tiny_model)
        muon_ids = {id(p) for p in muon_params}

        for layer in tiny_model.decoder.layers:
            for attr in (
                "self_q",
                "self_k",
                "self_v",
                "self_o",
                "cross_q",
                "cross_k",
                "cross_v",
                "cross_o",
            ):
                linear = getattr(layer, attr)
                assert id(linear.weight) in muon_ids, f"decoder layer {attr}.weight not in Muon group"

    def test_ffn_weights_in_muon(self, tiny_model: AlphaNovo) -> None:
        """FFN linear weights (indices 0 and 3) in layers should be in Muon group."""
        muon_params, _ = classify_parameters_for_muon(tiny_model)
        muon_ids = {id(p) for p in muon_params}

        for layer in tiny_model.encoder.layers:
            assert id(layer.ffn[0].weight) in muon_ids
            assert id(layer.ffn[3].weight) in muon_ids

        for layer in tiny_model.decoder.layers:
            assert id(layer.ffn[0].weight) in muon_ids
            assert id(layer.ffn[3].weight) in muon_ids

    def test_concat_mode_precursor_projection_in_muon(self, tiny_model_concat: AlphaNovo) -> None:
        """precursor_projection.weight should be in the Muon group when present."""
        assert tiny_model_concat.decoder.precursor_projection is not None

        muon_params, _ = classify_parameters_for_muon(tiny_model_concat)
        muon_ids = {id(p) for p in muon_params}

        assert id(tiny_model_concat.decoder.precursor_projection.weight) in muon_ids

    def test_tied_embeddings_deduplication(self, tiny_model_tied: AlphaNovo) -> None:
        """Tied embedding weight should appear once and in the AdamW group."""
        assert tiny_model_tied.decoder.final.weight is tiny_model_tied.decoder.aa_encoder.weight

        muon_params, adamw_params = classify_parameters_for_muon(tiny_model_tied)
        muon_ids = {id(p) for p in muon_params}
        adamw_ids = {id(p) for p in adamw_params}

        tied_id = id(tiny_model_tied.decoder.final.weight)
        assert tied_id in adamw_ids, "Tied weight should be in AdamW group"
        assert tied_id not in muon_ids, "Tied weight should NOT be in Muon group"

        # Count appearances — the tied tensor should appear exactly once
        count_muon = sum(1 for p in muon_params if id(p) == tied_id)
        count_adamw = sum(1 for p in adamw_params if id(p) == tied_id)
        assert count_muon + count_adamw == 1


class TestBuildOptimizer:
    """Tests for build_optimizer."""

    def test_adamw_config(self, tiny_model: AlphaNovo) -> None:
        """AdamWConfig should produce a torch.optim.AdamW."""
        config = AdamWConfig(lr=1e-3, weight_decay=0.01)
        optimizer = build_optimizer(tiny_model, config)

        assert isinstance(optimizer, torch.optim.AdamW)
        assert len(optimizer.param_groups) == 1
        assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)
        assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.01)

    def test_adamw_lr_scaling(self, tiny_model: AlphaNovo) -> None:
        """lr_scale should multiply the learning rate."""
        config = AdamWConfig(lr=1e-3)
        optimizer = build_optimizer(tiny_model, config, lr_scale=2.0)

        assert optimizer.param_groups[0]["lr"] == pytest.approx(2e-3)

    def test_adamw_covers_all_params(self, tiny_model: AlphaNovo) -> None:
        """AdamW should cover all trainable parameters."""
        config = AdamWConfig()
        optimizer = build_optimizer(tiny_model, config)

        optimizer_params = sum(len(g["params"]) for g in optimizer.param_groups)
        model_params = sum(1 for _ in tiny_model.parameters())
        assert optimizer_params == model_params

    def test_muon_config_creates_two_groups(self, tiny_model: AlphaNovo) -> None:
        """MuonConfig should produce an optimizer with 2 param groups."""
        config = MuonConfig(lr=0.02, adamw_lr=3e-4)
        optimizer = build_optimizer(tiny_model, config)

        assert len(optimizer.param_groups) == 2
        assert optimizer.param_groups[0]["name"] == "muon"
        assert optimizer.param_groups[1]["name"] == "adamw"

    def test_muon_lr_scaling_both_groups(self, tiny_model: AlphaNovo) -> None:
        """lr_scale should apply to both Muon and AdamW groups."""
        config = MuonConfig(lr=0.02, adamw_lr=3e-4)
        optimizer = build_optimizer(tiny_model, config, lr_scale=2.0)

        assert optimizer.param_groups[0]["lr"] == pytest.approx(0.04)
        assert optimizer.param_groups[1]["lr"] == pytest.approx(6e-4)

    def test_muon_adjust_lr_fn_match_rms_adamw(self, tiny_model: AlphaNovo) -> None:
        """adjust_lr_fn='match_rms_adamw' should produce a valid optimizer."""
        config = MuonConfig(lr=1e-3, adjust_lr_fn="match_rms_adamw", weight_decay=0.1)
        optimizer = build_optimizer(tiny_model, config)

        assert len(optimizer.param_groups) == 2

    def test_muon_adjust_lr_fn_original(self, tiny_model: AlphaNovo) -> None:
        """adjust_lr_fn='original' should produce a valid optimizer."""
        config = MuonConfig(lr=0.02, adjust_lr_fn="original")
        optimizer = build_optimizer(tiny_model, config)

        assert len(optimizer.param_groups) == 2

    def test_muon_adjust_lr_fn_none(self, tiny_model: AlphaNovo) -> None:
        """adjust_lr_fn=None should not pass adjust_lr_fn to Muon."""
        config = MuonConfig(lr=0.02, adjust_lr_fn=None)
        optimizer = build_optimizer(tiny_model, config)

        assert len(optimizer.param_groups) == 2

    def test_unknown_config_type_raises(self, tiny_model: AlphaNovo) -> None:
        """An unrecognised config type should raise TypeError."""
        with pytest.raises(TypeError, match="Unknown optimizer config type"):
            build_optimizer(tiny_model, "not_a_config")  # type: ignore[arg-type]

    def test_default_optimizer_config_is_adamw(self, tiny_model_kwargs: dict) -> None:
        """Default AlphaNovo should use AdamWConfig."""
        model = AlphaNovo(**tiny_model_kwargs)
        assert isinstance(model.optimizer_config, AdamWConfig)


class TestCombinedStateNoSpuriousEntries:
    """Regression tests for _CombinedState not leaking entries between sub-optimizers.

    Before the fix in 227bd59, ``_CombinedState.__getitem__`` used
    ``try: return self._muon.state[key]`` which silently created an empty
    entry in muon's ``defaultdict(dict)`` for every AdamW parameter that
    was looked up. This broke ``state_dict()`` and corrupted checkpoint
    resumption.
    """

    @pytest.fixture
    def combined_optimizer(self, tiny_model: AlphaNovo) -> CombinedMuonAdamW:
        """Build a CombinedMuonAdamW from a tiny model."""
        muon_params, adamw_params = classify_parameters_for_muon(tiny_model)
        muon_opt = torch.optim.Muon(muon_params, lr=0.02)
        adamw_opt = torch.optim.AdamW(adamw_params, lr=3e-4)
        return CombinedMuonAdamW(muon_opt, adamw_opt)

    def test_getitem_adamw_param_does_not_pollute_muon_state(self, combined_optimizer: CombinedMuonAdamW) -> None:
        """Looking up an AdamW parameter must not create an entry in muon's state."""
        opt = combined_optimizer
        adamw_param = opt._adamw.param_groups[0]["params"][0]

        opt._muon.state = defaultdict(dict)
        opt._adamw.state = defaultdict(dict, {adamw_param: {"step": torch.tensor(1)}})

        before = len(opt._muon.state)
        _ = opt.state[adamw_param]
        after = len(opt._muon.state)

        assert before == after == 0

    def test_iterating_state_does_not_pollute_muon_state(self, combined_optimizer: CombinedMuonAdamW) -> None:
        """Iterating over .state.items() must not create spurious muon entries."""
        opt = combined_optimizer
        adamw_param = opt._adamw.param_groups[0]["params"][0]

        opt._muon.state = defaultdict(dict)
        opt._adamw.state = defaultdict(dict, {adamw_param: {"step": torch.tensor(1)}})

        before = len(opt._muon.state)
        _ = list(opt.state.items())
        assert len(opt._muon.state) == before

    def test_state_dict_does_not_raise(self, combined_optimizer: CombinedMuonAdamW) -> None:
        """state_dict() must succeed without errors from cross-contaminated state."""
        opt = combined_optimizer
        adamw_param = opt._adamw.param_groups[0]["params"][0]

        opt._muon.state = defaultdict(dict)
        opt._adamw.state = defaultdict(dict, {adamw_param: {"step": torch.tensor(1)}})

        _ = opt.state_dict()


@pytest.mark.skipif(torch.version.cuda is None or not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("nesterov", [True, False])
def test_muon_graph_matches_scheduled_steps_and_reload(tiny_model, nesterov):
    pytest.importorskip("triton")
    baseline = tiny_model.cuda()
    candidate = deepcopy(baseline)
    config = MuonConfig(nesterov=nesterov, adjust_lr_fn="match_rms_adamw")
    eager = build_optimizer(baseline, config)
    with fast_cuda():
        replay = build_optimizer(candidate, config)
        assert isinstance(replay._muon, _GraphMuon)
        hooks = []
        replay._muon.register_step_post_hook(lambda *_: hooks.append(True))
        for step in range(6):
            if step == 3:
                replay.load_state_dict(deepcopy(eager.state_dict()))
            for p, q in zip(baseline.parameters(), candidate.parameters(), strict=True):
                p.grad = q.grad = torch.randn_like(p)
            if step == 4:
                for opt in (eager, replay):
                    opt.param_groups[0]["params"][0].grad = None
            for opt in (replay, eager):
                opt.param_groups[0]["lr"] = (step + 1) * 0.001
                assert opt.step(lambda: 0.5) == 0.5
            assert len(hooks) == step + 1
            if step == 0:
                graph = replay._muon._graph
            elif step < 3:
                assert replay._muon._graph is graph
            torch.testing.assert_close(candidate.state_dict(), baseline.state_dict(), rtol=0, atol=0)
            expected, actual = eager.state_dict(), replay.state_dict()
            for group in ("muon", "adamw"):
                assert actual[group]["param_groups"] == expected[group]["param_groups"]
                torch.testing.assert_close(actual[group]["state"], expected[group]["state"], rtol=0, atol=0)
