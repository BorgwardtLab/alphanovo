"""Tests for distributed multi-positive SigLIP-style contrastive loss."""

import math
import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F  # noqa: N812

from alphanovo.model.losses.contrastive import (
    ContrastiveCorruptionBatch,
    ContrastiveLoss,
    build_contrastive_pair_masks,
    build_positive_mask,
)
from tests.unit.distributed_utils import run_spawn_workers


class TestBuildPositiveMask:
    def test_no_duplicates(self):
        tokens = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        charge = torch.tensor([2, 2, 3])
        mask = build_positive_mask(tokens, charge, tokens, charge)
        assert mask.equal(torch.eye(3, dtype=torch.bool))

    def test_same_sequence_different_charge(self):
        tokens = torch.tensor([[1, 2, 3], [1, 2, 3], [4, 5, 6]])
        charge = torch.tensor([2, 3, 2])
        mask = build_positive_mask(tokens, charge, tokens, charge)
        expected = torch.eye(3, dtype=torch.bool)
        assert mask.equal(expected)

    def test_same_sequence_same_charge(self):
        tokens = torch.tensor([[1, 2, 3], [1, 2, 3], [4, 5, 6]])
        charge = torch.tensor([2, 2, 3])
        mask = build_positive_mask(tokens, charge, tokens, charge)
        expected = torch.tensor(
            [
                [True, True, False],
                [True, True, False],
                [False, False, True],
            ]
        )
        assert mask.equal(expected)

    def test_local_vs_global(self):
        local_tokens = torch.tensor([[1, 2, 3]])
        local_charge = torch.tensor([2])
        global_tokens = torch.tensor([[1, 2, 3], [4, 5, 6], [1, 2, 3]])
        global_charge = torch.tensor([2, 2, 3])
        mask = build_positive_mask(local_tokens, local_charge, global_tokens, global_charge)
        expected = torch.tensor([[True, False, False]])
        assert mask.equal(expected)


class TestBuildContrastivePairMasks:
    def test_corrupted_columns_are_filtered_not_positive_when_they_match_truth(self):
        local_tokens = torch.tensor([[1, 2, 0], [3, 4, 0]])
        local_charge = torch.tensor([2, 3])
        all_tokens = torch.tensor(
            [
                [1, 2, 0],
                [3, 4, 0],
                [1, 2, 0],
                [5, 6, 0],
            ]
        )
        all_charge = torch.tensor([2, 3, 2, 2])
        all_is_true = torch.tensor([True, True, False, False])

        pos, filtered = build_contrastive_pair_masks(
            local_tokens,
            local_charge,
            all_tokens,
            all_charge,
            all_is_true,
        )

        expected_pos = torch.tensor(
            [
                [True, False, False, False],
                [False, True, False, False],
            ]
        )
        expected_filtered = torch.tensor(
            [
                [False, False, True, False],
                [False, False, False, False],
            ]
        )
        assert pos.equal(expected_pos)
        assert filtered.equal(expected_filtered)


class TestContrastiveLoss:
    def test_gradients_flow(self):
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8)
        s = torch.randn(4, 16)
        p = torch.randn(4, 16)
        tokens = torch.randint(1, 20, (4, 10))
        charge = torch.randint(1, 5, (4,))
        loss, _ = loss_fn(s, p, tokens, charge)
        loss.backward()
        assert loss_fn.spectrum_proj.weight.grad is not None
        assert loss_fn.peptide_proj.weight.grad is not None
        assert loss_fn.logit_scale.grad is not None
        assert loss_fn.logit_bias.grad is not None

    def test_logit_bias_init(self):
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8, logit_bias_init=-2.71)
        assert torch.allclose(loss_fn.logit_bias.detach(), torch.tensor([-2.71]))

    def test_identical_pairs_low_loss(self):
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8)
        loss_fn.eval()
        with torch.no_grad():
            loss_fn.spectrum_proj.weight.copy_(loss_fn.peptide_proj.weight)
            loss_fn.spectrum_proj.bias.copy_(loss_fn.peptide_proj.bias)
        embeds = torch.randn(8, 16)
        tokens = torch.randint(1, 20, (8, 10))
        charge = torch.randint(1, 5, (8,))
        loss_aligned, _ = loss_fn(embeds, embeds, tokens, charge)

        perm = torch.tensor([3, 0, 5, 2, 7, 4, 1, 6])
        loss_shuffled, _ = loss_fn(embeds, embeds[perm], tokens, charge)

        assert loss_aligned < loss_shuffled

    def test_duplicates_change_gradient(self):
        """Duplicate positives with different spectra produce different
        gradients than treating them as negatives."""
        torch.manual_seed(0)
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8)

        spec = torch.randn(4, 16, requires_grad=True)
        pep = torch.randn(4, 16)
        pep[1] = pep[0] + 0.01 * torch.randn(16)

        tokens_no_dup = torch.randint(1, 20, (4, 10))
        tokens_with_dup = tokens_no_dup.clone()
        tokens_with_dup[1] = tokens_with_dup[0]
        charge = torch.tensor([2, 2, 3, 3])

        loss_naive, _ = loss_fn(spec, pep, tokens_no_dup, charge)
        loss_naive.backward()
        grad_naive = spec.grad.clone()

        spec.grad = None
        loss_aware, _ = loss_fn(spec, pep, tokens_with_dup, charge)
        loss_aware.backward()
        grad_aware = spec.grad.clone()

        assert not torch.allclose(grad_naive[0], grad_aware[0], atol=1e-6)
        assert not torch.allclose(grad_naive[1], grad_aware[1], atol=1e-6)

    def test_multi_positive_loss_averages_positive_terms_per_row(self):
        loss_fn = ContrastiveLoss(dim_model=4, use_projection=False)
        with torch.no_grad():
            loss_fn.logit_scale.fill_(0.0)
            loss_fn.logit_bias.fill_(0.0)

        spectrum_embed = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        )
        peptide_embed = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.5, 0.5, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        )
        tokens = torch.tensor(
            [
                [1, 2, 0],
                [1, 2, 0],
                [3, 4, 0],
            ]
        )
        charge = torch.ones(3, dtype=torch.long)

        loss, _ = loss_fn(spectrum_embed, peptide_embed, tokens, charge)

        spectrum_proj = F.normalize(spectrum_embed, dim=-1)
        peptide_proj = F.normalize(peptide_embed, dim=-1)
        logits = spectrum_proj @ peptide_proj.T
        positive_mask = build_positive_mask(tokens, charge, tokens, charge)
        expected = (
            (F.softplus(-logits) * positive_mask.float()).sum(dim=1)
            / positive_mask.sum(dim=1).clamp_min(1).to(logits.dtype)
            + (F.softplus(logits) * (~positive_mask).float()).sum(dim=1)
        ).mean()

        assert torch.allclose(loss, expected)

    def test_reduces_to_siglip_for_unique_pairs(self):
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8)
        torch.manual_seed(0)
        s = torch.randn(4, 16)
        p = torch.randn(4, 16)
        tokens = torch.arange(4).unsqueeze(1).expand(-1, 5)
        charge = torch.ones(4, dtype=torch.long)

        loss, _ = loss_fn(s, p, tokens, charge)

        with torch.no_grad():
            s_proj = F.normalize(loss_fn.spectrum_proj(s), dim=-1)
            p_proj = F.normalize(loss_fn.peptide_proj(p), dim=-1)
            z = loss_fn.logit_scale.exp().clamp(max=100.0) * (s_proj @ p_proj.T) + loss_fn.logit_bias
            eye = torch.eye(s.shape[0], dtype=torch.bool)
            manual = (F.softplus(-z.diag()) + (F.softplus(z) * (~eye).float()).sum(dim=1)).mean()

        assert torch.allclose(loss, manual)

    def test_diagnostics_populated(self):
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8)
        tokens = torch.randint(1, 20, (4, 10))
        charge = torch.randint(1, 5, (4,))
        _, metrics = loss_fn(torch.randn(4, 16), torch.randn(4, 16), tokens, charge)

        assert torch.isfinite(metrics["pos_cosine"])
        assert torch.isfinite(metrics["mean_pos_per_row"])
        assert torch.isfinite(metrics["frac_multi_pos"])
        assert torch.isfinite(metrics["pos_logit_mean"])
        assert torch.isfinite(metrics["neg_logit_mean"])

    def test_corrupted_embeddings_add_negative_columns_without_new_positives(self):
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8, max_length=5)
        spectrum_embed = torch.randn(2, 16)
        peptide_embed = torch.randn(2, 16)
        corrupted_embed = torch.randn(4, 16)
        tokens = torch.tensor([[1, 2, 0], [3, 4, 0]])
        corrupted_tokens = torch.tensor(
            [
                [[1, 2, 0], [5, 6, 0]],
                [[7, 8, 0], [9, 10, 0]],
            ]
        )
        changed = torch.tensor([[False, True], [True, True]])
        fallback = torch.tensor([[False, False], [False, True]])
        charge = torch.tensor([2, 3])

        loss, metrics = loss_fn(
            spectrum_embed,
            peptide_embed,
            tokens,
            charge,
            corruptions=ContrastiveCorruptionBatch(
                peptide_embed=corrupted_embed,
                tokens=corrupted_tokens,
                changed=changed,
                fallback=fallback,
            ),
        )

        assert loss.dim() == 0
        assert metrics["mean_pos_per_row"].item() == pytest.approx(1.0)
        assert metrics["corruptions_used"].item() == pytest.approx(2.0)
        assert metrics["corruption_unchanged_fraction"].item() == pytest.approx(0.25)
        assert metrics["corruption_fallback_fraction"].item() == pytest.approx(0.25)
        assert metrics["corruption_accidental_match_fraction"].item() == pytest.approx(0.125)


def _gradient_payload(rank: int, state_dict: dict) -> float:
    """Return the summed absolute gradient this rank's peptide embeddings receive."""
    loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8, max_length=10)
    loss_fn.load_state_dict(state_dict)
    torch.manual_seed(rank)
    s = torch.randn(4, 16)
    p = torch.randn(4, 16, requires_grad=True)
    tokens = torch.randint(1, 20, (4, 10))
    charge = torch.randint(1, 5, (4,))
    loss, _ = loss_fn(s, p, tokens, charge)
    loss.backward()
    return float(p.grad.abs().sum().item())


def _loss_match_payload(rank: int, state_dict: dict) -> float:
    """Return this rank's loss for its shard of a batch the parent also scores single-process."""
    loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8, max_length=10)
    loss_fn.load_state_dict(state_dict)
    torch.manual_seed(0)
    s_full = torch.randn(8, 16)
    p_full = torch.randn(8, 16)
    tokens_full = torch.randint(1, 20, (8, 10))
    charge_full = torch.randint(1, 5, (8,))
    rows = slice(rank * 4, (rank + 1) * 4)
    loss, _ = loss_fn(s_full[rows], p_full[rows], tokens_full[rows], charge_full[rows])
    return float(loss.item())


def _variable_length_payload(rank: int, state_dict: dict) -> float:
    """Return this rank's loss when ranks hold caller-padded token labels of differing true length."""
    loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8, max_length=20)
    loss_fn.load_state_dict(state_dict)
    seq_len = 7 if rank == 0 else 13
    s = torch.randn(4, 16)
    p = torch.randn(4, 16)
    tokens = torch.randint(1, 20, (4, seq_len))
    tokens = F.pad(tokens, (0, loss_fn.max_length - tokens.shape[1]), value=0)
    charge = torch.randint(1, 5, (4,))
    loss, _ = loss_fn(s, p, tokens, charge)
    return float(loss.item())


def _contrastive_worker(
    rank: int, world_size: int, init_method: str, state_dict: dict, varlen_state_dict: dict, queue
) -> None:
    """Run every distributed contrastive scenario inside one gloo process group.

    Parameters
    ----------
    rank : int
        The rank of the current process.
    world_size : int
        The total number of processes.
    init_method : str
        URL specifying how to initialize the process group.
    state_dict : dict
        Parent-built ``ContrastiveLoss`` state for the ``max_length=10`` scenarios.
    varlen_state_dict : dict
        Parent-built ``ContrastiveLoss`` state for the ``max_length=20`` scenario.
    queue : multiprocessing.Queue
        Queue used to send ``(rank, payloads)`` back to the parent process.
    """
    try:
        timeout_s = int(os.environ.get("DDP_TIMEOUT_SECONDS", "300"))
        dist.init_process_group(
            "gloo",
            init_method=init_method,
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=timeout_s),
        )
        try:
            payloads = {
                "gradient": _gradient_payload(rank, state_dict),
                "loss_match": _loss_match_payload(rank, state_dict),
                "variable_length": _variable_length_payload(rank, varlen_state_dict),
            }
            queue.put((rank, payloads))
        finally:
            dist.destroy_process_group()
    except Exception as exc:  # noqa: BLE001 - surfaced to the parent for a readable failure
        queue.put((rank, {"__error__": f"{type(exc).__name__}: {exc}"}))


@pytest.fixture(scope="module")
def distributed_contrastive_results() -> dict:
    """Spawn one 2-rank gloo group that produces every distributed payload, plus the reference loss."""
    torch.manual_seed(42)
    loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8, max_length=10)
    varlen_loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8, max_length=20)
    state_dict = {k: v.clone() for k, v in loss_fn.state_dict().items()}
    varlen_state_dict = {k: v.clone() for k, v in varlen_loss_fn.state_dict().items()}

    torch.manual_seed(0)
    s_full = torch.randn(8, 16)
    p_full = torch.randn(8, 16)
    tokens_full = torch.randint(1, 20, (8, 10))
    charge_full = torch.randint(1, 5, (8,))
    single_process_loss, _ = loss_fn(s_full, p_full, tokens_full, charge_full)

    ranks = dict(
        run_spawn_workers(
            _contrastive_worker,
            extra_args=(state_dict, varlen_state_dict),
            world_size=2,
            timeout=60.0,
            hang_message="Distributed contrastive workers appear to have hung (timeout=60.0s).",
        )
    )
    for rank, payloads in ranks.items():
        assert "__error__" not in payloads, f"rank {rank} failed: {payloads['__error__']}"
    return {"ranks": ranks, "single_process_loss": float(single_process_loss.item())}


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo backend not available")
class TestDistributedContrastiveLoss:
    def test_gradient_reaches_remote_peptides(self, distributed_contrastive_results):
        """Peptide embeddings on rank 0 should receive gradient from
        spectrum rows computed on rank 1 and vice versa."""
        ranks = distributed_contrastive_results["ranks"]
        assert ranks[0]["gradient"] > 0
        assert ranks[1]["gradient"] > 0

    def test_loss_matches_single_process(self, distributed_contrastive_results):
        """Distributed loss across 2 ranks should equal single-process
        loss on the concatenated batch."""
        ranks = distributed_contrastive_results["ranks"]
        loss_single = distributed_contrastive_results["single_process_loss"]
        dist_loss = (ranks[0]["loss_match"] + ranks[1]["loss_match"]) / 2
        assert abs(dist_loss - loss_single) < 1e-5, (
            f"Distributed loss {dist_loss:.6f} != single-process {loss_single:.6f}"
        )

    def test_variable_length_tokens_across_ranks(self, distributed_contrastive_results):
        """Ranks with caller-padded token labels should not hang or error."""
        ranks = distributed_contrastive_results["ranks"]
        assert not math.isnan(ranks[0]["variable_length"])
        assert not math.isnan(ranks[1]["variable_length"])
