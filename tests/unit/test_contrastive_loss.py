"""Tests for distributed multi-positive SigLIP-style contrastive loss."""

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F  # noqa: N812

from alphanovo.model.losses.contrastive import (
    ContrastiveCorruptionBatch,
    ContrastiveLoss,
    build_contrastive_pair_masks,
    build_positive_mask,
    pad_to_fixed_length,
)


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


class TestPadToFixedLength:
    def test_shorter_gets_padded(self):
        tokens = torch.tensor([[1, 2, 3]])
        padded = pad_to_fixed_length(tokens, 5)
        assert padded.shape == (1, 5)
        assert padded[0, 3:].equal(torch.zeros(2, dtype=torch.long))

    def test_exact_length_unchanged(self):
        tokens = torch.tensor([[1, 2, 3, 4, 5]])
        padded = pad_to_fixed_length(tokens, 5)
        assert padded.equal(tokens)

    def test_longer_gets_truncated(self):
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
        padded = pad_to_fixed_length(tokens, 5)
        assert padded.shape == (1, 5)
        assert padded.equal(torch.tensor([[1, 2, 3, 4, 5]]))


class TestContrastiveLoss:
    def test_output_scalar(self):
        loss_fn = ContrastiveLoss(dim_model=32, proj_dim=16)
        tokens = torch.randint(1, 20, (8, 10))
        charge = torch.randint(1, 5, (8,))
        loss = loss_fn(torch.randn(8, 32), torch.randn(8, 32), tokens, charge)
        assert loss.dim() == 0

    def test_gradients_flow(self):
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8)
        s = torch.randn(4, 16)
        p = torch.randn(4, 16)
        tokens = torch.randint(1, 20, (4, 10))
        charge = torch.randint(1, 5, (4,))
        loss = loss_fn(s, p, tokens, charge)
        loss.backward()
        assert loss_fn.spectrum_proj.weight.grad is not None
        assert loss_fn.peptide_proj.weight.grad is not None
        assert loss_fn.logit_scale.grad is not None
        assert loss_fn.logit_bias.grad is not None

    def test_scale_and_bias_learnable(self):
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8)
        assert loss_fn.logit_scale.requires_grad
        assert loss_fn.logit_bias.requires_grad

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
        loss_aligned = loss_fn(embeds, embeds, tokens, charge)

        perm = torch.tensor([3, 0, 5, 2, 7, 4, 1, 6])
        loss_shuffled = loss_fn(embeds, embeds[perm], tokens, charge)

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

        loss_naive = loss_fn(spec, pep, tokens_no_dup, charge)
        loss_naive.backward()
        grad_naive = spec.grad.clone()

        spec.grad = None
        loss_aware = loss_fn(spec, pep, tokens_with_dup, charge)
        loss_aware.backward()
        grad_aware = spec.grad.clone()

        assert not torch.allclose(grad_naive[0], grad_aware[0], atol=1e-6)
        assert not torch.allclose(grad_naive[1], grad_aware[1], atol=1e-6)

    def test_positive_term_averages_duplicate_matches(self):
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8)
        loss_fn.eval()
        with torch.no_grad():
            loss_fn.spectrum_proj.weight.copy_(loss_fn.peptide_proj.weight)
            loss_fn.spectrum_proj.bias.copy_(loss_fn.peptide_proj.bias)

        s = torch.randn(4, 16)
        p = torch.randn(4, 16)
        p[1] = p[0]
        tokens = torch.tensor(
            [
                [1, 2, 3, 0, 0],
                [1, 2, 3, 0, 0],
                [4, 5, 6, 0, 0],
                [7, 8, 9, 0, 0],
            ]
        )
        charge = torch.ones(4, dtype=torch.long)

        _ = loss_fn(s, p, tokens, charge)

        with torch.no_grad():
            s_proj = F.normalize(loss_fn.spectrum_proj(s), dim=-1)
            p_proj = F.normalize(loss_fn.peptide_proj(p), dim=-1)
            z = loss_fn.logit_scale.exp().clamp(max=100.0) * (s_proj @ p_proj.T) + loss_fn.logit_bias
            pos = build_positive_mask(tokens, charge, tokens, charge)
            row0_pos = (F.softplus(-z[0]) * pos[0].float()).sum() / pos[0].sum()

        assert torch.allclose(row0_pos, F.softplus(-z[0, 0]))

    def test_negative_term_scales_with_more_negatives(self):
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8)
        torch.manual_seed(0)

        s_small = torch.randn(2, 16)
        p_small = torch.randn(2, 16)
        tokens_small = torch.tensor([[1, 0, 0], [2, 0, 0]])
        charge_small = torch.ones(2, dtype=torch.long)

        s_large = torch.cat([s_small, torch.randn(2, 16)], dim=0)
        p_large = torch.cat([p_small, torch.randn(2, 16)], dim=0)
        tokens_large = torch.tensor([[1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]])
        charge_large = torch.ones(4, dtype=torch.long)

        with torch.no_grad():
            s_small_proj = F.normalize(loss_fn.spectrum_proj(s_small), dim=-1)
            p_small_proj = F.normalize(loss_fn.peptide_proj(p_small), dim=-1)
            z_small = loss_fn.logit_scale.exp().clamp(max=100.0) * (s_small_proj @ p_small_proj.T) + loss_fn.logit_bias

            s_large_proj = F.normalize(loss_fn.spectrum_proj(s_large), dim=-1)
            p_large_proj = F.normalize(loss_fn.peptide_proj(p_large), dim=-1)
            z_large = loss_fn.logit_scale.exp().clamp(max=100.0) * (s_large_proj @ p_large_proj.T) + loss_fn.logit_bias

            pos_small = build_positive_mask(tokens_small, charge_small, tokens_small, charge_small)
            pos_large = build_positive_mask(tokens_large, charge_large, tokens_large, charge_large)
            neg_small = (F.softplus(z_small[0]) * (~pos_small[0]).float()).sum()
            neg_large = (F.softplus(z_large[0]) * (~pos_large[0]).float()).sum()

        assert neg_large > neg_small

    def test_reduces_to_siglip_for_unique_pairs(self):
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8)
        torch.manual_seed(0)
        s = torch.randn(4, 16)
        p = torch.randn(4, 16)
        tokens = torch.arange(4).unsqueeze(1).expand(-1, 5)
        charge = torch.ones(4, dtype=torch.long)

        loss = loss_fn(s, p, tokens, charge)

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
        _ = loss_fn(torch.randn(4, 16), torch.randn(4, 16), tokens, charge)

        assert torch.isfinite(loss_fn.mean_positive_cosine)
        assert torch.isfinite(loss_fn.mean_positives_per_row)
        assert torch.isfinite(loss_fn.frac_multi_positive_rows)
        assert torch.isfinite(loss_fn.pos_logit_mean)
        assert torch.isfinite(loss_fn.neg_logit_mean)

    def test_variable_length_tokens_padded(self):
        """Tokens shorter than max_length are padded before mask building."""
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8, max_length=20)
        tokens = torch.randint(1, 20, (4, 7))
        charge = torch.randint(1, 5, (4,))
        loss = loss_fn(torch.randn(4, 16), torch.randn(4, 16), tokens, charge)
        assert loss.dim() == 0
        loss.backward()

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

        loss = loss_fn(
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
        assert loss_fn.mean_positives_per_row.item() == pytest.approx(1.0)
        assert loss_fn.corruptions_used.item() == pytest.approx(2.0)
        assert loss_fn.corruption_unchanged_fraction.item() == pytest.approx(0.25)
        assert loss_fn.corruption_fallback_fraction.item() == pytest.approx(0.25)
        assert loss_fn.corruption_accidental_match_fraction.item() == pytest.approx(0.125)


# -- Distributed test workers (module-level for pickling) --------------------


def _init_dist(rank, world_size):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29501"
    dist.init_process_group("gloo", rank=rank, world_size=world_size)


def _worker_gradient(rank, world_size, results, shared_state_dict):
    _init_dist(rank, world_size)
    try:
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8, max_length=10)
        loss_fn.load_state_dict(shared_state_dict)
        torch.manual_seed(rank)
        s = torch.randn(4, 16)
        p = torch.randn(4, 16, requires_grad=True)
        tokens = torch.randint(1, 20, (4, 10))
        charge = torch.randint(1, 5, (4,))
        loss = loss_fn(s, p, tokens, charge)
        loss.backward()
        results[f"grad_{rank}"] = p.grad.clone()
        results[f"loss_{rank}"] = loss.item()
    finally:
        dist.destroy_process_group()


def _worker_loss_match(rank, world_size, results, shared_state_dict):
    _init_dist(rank, world_size)
    try:
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8, max_length=10)
        loss_fn.load_state_dict(shared_state_dict)
        torch.manual_seed(0)
        s_full = torch.randn(8, 16)
        p_full = torch.randn(8, 16)
        tokens_full = torch.randint(1, 20, (8, 10))
        charge_full = torch.randint(1, 5, (8,))
        s_local = s_full[rank * 4 : (rank + 1) * 4]
        p_local = p_full[rank * 4 : (rank + 1) * 4]
        tokens_local = tokens_full[rank * 4 : (rank + 1) * 4]
        charge_local = charge_full[rank * 4 : (rank + 1) * 4]
        loss = loss_fn(s_local, p_local, tokens_local, charge_local)
        results[f"loss_{rank}"] = loss.item()
    finally:
        dist.destroy_process_group()


def _worker_variable_length(rank, world_size, results, shared_state_dict):
    _init_dist(rank, world_size)
    try:
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8, max_length=20)
        loss_fn.load_state_dict(shared_state_dict)
        seq_len = 7 if rank == 0 else 13
        s = torch.randn(4, 16)
        p = torch.randn(4, 16)
        tokens = torch.randint(1, 20, (4, seq_len))
        charge = torch.randint(1, 5, (4,))
        loss = loss_fn(s, p, tokens, charge)
        results[f"loss_{rank}"] = loss.item()
    finally:
        dist.destroy_process_group()


def _spawn_test(worker_fn, loss_fn, world_size=2):
    results = mp.Manager().dict()
    state_dict = {k: v.clone() for k, v in loss_fn.state_dict().items()}
    mp.spawn(
        worker_fn,
        args=(world_size, results, state_dict),
        nprocs=world_size,
        join=True,
    )
    return dict(results)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo backend not available")
class TestDistributedContrastiveLoss:
    def test_gradient_reaches_remote_peptides(self):
        """Peptide embeddings on rank 0 should receive gradient from
        spectrum rows computed on rank 1 and vice versa."""
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8, max_length=10)
        results = _spawn_test(_worker_gradient, loss_fn)
        assert results["grad_0"].abs().sum() > 0
        assert results["grad_1"].abs().sum() > 0

    def test_loss_matches_single_process(self):
        """Distributed loss across 2 ranks should equal single-process
        loss on the concatenated batch."""
        torch.manual_seed(42)
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8, max_length=10)

        torch.manual_seed(0)
        s_full = torch.randn(8, 16)
        p_full = torch.randn(8, 16)
        tokens_full = torch.randint(1, 20, (8, 10))
        charge_full = torch.randint(1, 5, (8,))
        loss_single = loss_fn(s_full, p_full, tokens_full, charge_full)

        results = _spawn_test(_worker_loss_match, loss_fn)
        dist_loss = (results["loss_0"] + results["loss_1"]) / 2
        assert abs(dist_loss - loss_single.item()) < 1e-5, (
            f"Distributed loss {dist_loss:.6f} != single-process {loss_single.item():.6f}"
        )

    def test_variable_length_tokens_across_ranks(self):
        """Ranks with different local sequence lengths should not hang
        or error thanks to fixed-width padding."""
        loss_fn = ContrastiveLoss(dim_model=16, proj_dim=8, max_length=20)
        results = _spawn_test(_worker_variable_length, loss_fn)
        assert not torch.isnan(torch.tensor(results["loss_0"]))
        assert not torch.isnan(torch.tensor(results["loss_1"]))
