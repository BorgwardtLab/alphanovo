"""Tests for Rotary Positional Embeddings (RoPE) on continuous mass values."""

import math

import pytest
import torch

import alphanovo.model.rope as rope_module
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.decoder import PeptideDecoder
from alphanovo.model.encoder import SpectrumEncoder
from alphanovo.model.rope import (
    MassBasis,
    RoPEDecoderLayer,
    RoPEEncoderLayer,
    aggregate_grouped_head_scores,
    apply_multislope_cross_attn_rope,
    apply_rope,
    build_cross_attn_head_group_ids,
    build_retrieval_group_head_mask,
    compute_cumulative_mass,
    negate_rope,
)


def _manual_multislope_cross_attn_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    rope_q_pos: torch.Tensor,
    rope_q_neg: torch.Tensor,
    rope_k_pos: torch.Tensor,
    rope_k_pos_charge2: torch.Tensor,
    group_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_expected = torch.empty_like(q)
    k_expected = torch.empty_like(k)
    for group_idx in range(4):
        head_mask = group_ids == group_idx
        q_rope = rope_q_pos if group_idx in (0, 1) else rope_q_neg
        k_rope = rope_k_pos if group_idx in (0, 2) else rope_k_pos_charge2
        q_expected[:, :, head_mask, :] = apply_rope(q[:, :, head_mask, :], q_rope)
        k_expected[:, :, head_mask, :] = apply_rope(k[:, :, head_mask, :], k_rope)
    return q_expected, k_expected


@pytest.fixture(scope="session")
def mass_basis():
    return MassBasis(dim=4, lambda_max=1e4, lambda_min=1e-5)


@pytest.fixture(scope="session")
def mass_basis_dim2():
    return MassBasis(dim=2, lambda_max=1e4, lambda_min=1e-5)


@pytest.fixture(scope="session")
def mass_basis_dim64():
    return MassBasis(dim=64, lambda_max=1e4, lambda_min=1e-5)


@pytest.fixture(scope="session")
def encoder_layer():
    torch.manual_seed(42)
    return RoPEEncoderLayer(
        dim_model=16,
        n_head=2,
        dim_feedforward=32,
        dropout=0.0,
        activation="gelu",
    )


@pytest.fixture(scope="session")
def decoder_layer():
    torch.manual_seed(42)
    return RoPEDecoderLayer(
        dim_model=16,
        n_head=2,
        dim_feedforward=32,
        dropout=0.0,
        activation="gelu",
    )


class TestMassBasis:
    def test_zero_mass(self, mass_basis):
        """sin(0)=0 and cos(0)=1 for all frequencies."""
        out = mass_basis(torch.tensor(0.0))
        # dim=4 → [sin0, sin1, cos0, cos1] = [0, 0, 1, 1]
        expected = torch.tensor([0.0, 0.0, 1.0, 1.0])
        torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)

    def test_output_shape(self, mass_basis):
        mass = torch.randn(2, 5)
        out = mass_basis(mass)
        assert out.shape == (2, 5, 4)

    def test_anti_symmetry(self, mass_basis):
        """sin(-x) = -sin(x), cos(-x) = cos(x)."""
        m = torch.tensor(150.0)
        pos = mass_basis(m)
        neg = mass_basis(-m)
        sin_pos, cos_pos = pos.chunk(2, dim=-1)
        sin_neg, cos_neg = neg.chunk(2, dim=-1)
        torch.testing.assert_close(sin_neg, -sin_pos, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(cos_neg, cos_pos, atol=1e-6, rtol=1e-6)

    def test_frequency_range(self, mass_basis_dim64):
        """Smallest div_term resolves < 1 Da, largest spans > 2000 Da."""
        div = torch.exp(mass_basis_dim64.log_div_term)
        # Smallest frequency → smallest div_term → resolves small masses
        # A full period is 2*pi*div_term, so the smallest resolves sub-Da
        smallest_period = 2 * math.pi * div.min().item()
        assert smallest_period < 1.0, f"Smallest period {smallest_period} should be < 1 Da"
        # Largest frequency → largest div_term → spans large masses
        largest_period = 2 * math.pi * div.max().item()
        assert largest_period > 2000.0, f"Largest period {largest_period} should be > 2000 Da"


class TestApplyRope:
    def test_identity_at_zero_mass(self, mass_basis):
        """Rotation by mass 0 is the identity."""
        x = torch.tensor([[[[3.0, 4.0, 1.0, 2.0]]]])  # (1, 1, 1, 4)
        sin_cos = mass_basis(torch.tensor([[0.0]]))  # (1, 1, 4)
        out = apply_rope(x, sin_cos)
        torch.testing.assert_close(out, x, atol=1e-6, rtol=1e-6)

    def test_norm_preservation(self, mass_basis):
        """RoPE rotation is orthogonal → preserves vector norm."""
        x = torch.tensor([[[[3.0, 4.0, 0.0, 0.0]]]])  # norm = 5
        for m in [50.0, 200.0, 1000.0]:
            sin_cos = mass_basis(torch.tensor([[m]]))
            out = apply_rope(x, sin_cos)
            out_norm = torch.linalg.norm(out).item()
            assert abs(out_norm - 5.0) < 1e-4, f"Norm {out_norm} != 5.0 for mass={m}"

    def test_composition(self, mass_basis):
        """R(a) R(b) = R(a+b) — rotation composition property."""
        x = torch.randn(1, 1, 1, 4)
        a, b = 100.0, 250.0

        # Apply a then b
        sin_cos_a = mass_basis(torch.tensor([[a]]))
        sin_cos_b = mass_basis(torch.tensor([[b]]))
        step1 = apply_rope(x, sin_cos_a)
        step2 = apply_rope(step1, sin_cos_b)

        # Apply a+b directly
        sin_cos_ab = mass_basis(torch.tensor([[a + b]]))
        direct = apply_rope(x, sin_cos_ab)

        torch.testing.assert_close(step2, direct, atol=1e-3, rtol=1e-3)

    def test_90_degree_rotation(self):
        """Exact rotation with crafted sin_cos = [1, 0, 0, 1]."""
        # sin_cos = [sin0, sin1, cos0, cos1] = [1, 0, 0, 1]
        # After chunk: sin = [1, 0], cos = [0, 1]
        # x = [5, 3, 7, 11]; x0 = [5, 7], x1 = [3, 11]
        # Pair 0: rotated_x0 = 5*0 - 3*1 = -3, rotated_x1 = 3*0 + 5*1 = 5
        # Pair 1: rotated_x0 = 7*1 - 11*0 = 7, rotated_x1 = 11*1 + 7*0 = 11
        # Interleaved: [-3, 5, 7, 11]
        x = torch.tensor([[[[5.0, 3.0, 7.0, 11.0]]]])  # (1,1,1,4)
        sin_cos = torch.tensor([[[1.0, 0.0, 0.0, 1.0]]])  # (1,1,4)
        out = apply_rope(x, sin_cos)
        expected = torch.tensor([[[[-3.0, 5.0, 7.0, 11.0]]]])
        torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)


class TestRelativePositionProperty:
    def test_shift_invariance(self, mass_basis):
        """dot(R(q,m1), R(k,m2)) depends only on (m1-m2)."""
        q = torch.randn(1, 1, 1, 4)
        k = torch.randn(1, 1, 1, 4)

        # Pair 1: m1=100, m2=300, delta = -200
        sc1_q = mass_basis(torch.tensor([[100.0]]))
        sc1_k = mass_basis(torch.tensor([[300.0]]))
        rq1 = apply_rope(q, sc1_q).squeeze()
        rk1 = apply_rope(k, sc1_k).squeeze()
        dot1 = (rq1 * rk1).sum()

        # Pair 2: m1=500, m2=700, delta = -200
        sc2_q = mass_basis(torch.tensor([[500.0]]))
        sc2_k = mass_basis(torch.tensor([[700.0]]))
        rq2 = apply_rope(q, sc2_q).squeeze()
        rk2 = apply_rope(k, sc2_k).squeeze()
        dot2 = (rq2 * rk2).sum()

        torch.testing.assert_close(dot1, dot2, atol=1e-3, rtol=1e-3)

    def test_same_position_vanilla_dot(self, mass_basis):
        """When masses are equal, rotated dot == vanilla dot."""
        q = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]])
        k = torch.tensor([[[[5.0, 6.0, 7.0, 8.0]]]])
        vanilla_dot = (q.squeeze() * k.squeeze()).sum()  # 5+12+21+32 = 70

        sc = mass_basis(torch.tensor([[500.0]]))
        rq = apply_rope(q, sc).squeeze()
        rk = apply_rope(k, sc).squeeze()
        rotated_dot = (rq * rk).sum()

        torch.testing.assert_close(rotated_dot, vanilla_dot, atol=1e-3, rtol=1e-3)

    def test_analytical_formula(self, mass_basis_dim2):
        """For dim=2, q=[1,0], k=[1,0], delta=100: dot = cos(100/div_term)."""
        q = torch.tensor([[[[1.0, 0.0]]]])
        k = torch.tensor([[[[1.0, 0.0]]]])

        # q at mass 0, k at mass 100
        sc_q = mass_basis_dim2(torch.tensor([[0.0]]))
        sc_k = mass_basis_dim2(torch.tensor([[100.0]]))
        rq = apply_rope(q, sc_q).squeeze()
        rk = apply_rope(k, sc_k).squeeze()
        dot = (rq * rk).sum()

        # Analytical: dot = cos(100 / div_term[0])
        div = torch.exp(mass_basis_dim2.log_div_term[0])
        expected = torch.cos(torch.tensor(100.0) / div)
        torch.testing.assert_close(dot, expected, atol=1e-3, rtol=1e-3)

    def test_multihead_shift_invariance(self, mass_basis):
        """Multi-head attention scores are shift-invariant when Q/K content is the same."""
        # Use the same Q and K content at every position to test pure shift invariance
        torch.manual_seed(42)
        q_single = torch.randn(1, 1, 2, 4)
        k_single = torch.randn(1, 1, 2, 4)

        # Repeat to 3 positions (same content everywhere)
        q = q_single.expand(1, 3, 2, 4)
        k = k_single.expand(1, 3, 2, 4)

        mz = torch.tensor([[100.0, 200.0, 300.0]])
        sc = mass_basis(mz)

        rq = apply_rope(q, sc)
        rk = apply_rope(k, sc)

        # (B, H, S, D) for attention
        rq = rq.transpose(1, 2)
        rk = rk.transpose(1, 2)
        scores = torch.matmul(rq, rk.transpose(-1, -2))  # (1, 2, 3, 3)

        # scores[0, :, 0, 1] is Δ=100 (pos 0→1)
        # scores[0, :, 1, 2] is Δ=100 (pos 1→2)
        torch.testing.assert_close(
            scores[0, :, 0, 1],
            scores[0, :, 1, 2],
            atol=1e-4,
            rtol=1e-4,
        )


class TestCrossAttnGeometryHelpers:
    @pytest.mark.parametrize(
        ("decode_direction", "semantic_head_parity"),
        [("n_to_c", (0, 0, 1, 1)), ("c_to_n", (1, 1, 0, 0))],
    )
    def test_parity_retrieval_masks_follow_decoded_terminus(self, decode_direction, semantic_head_parity):
        mask = build_retrieval_group_head_mask(8, "parity", decode_direction)
        expected = torch.tensor([[head_idx % 2 == parity for head_idx in range(8)] for parity in semantic_head_parity])
        assert torch.equal(mask, expected)

    def test_multislope_group_ids_repeat_four_way_pattern(self):
        group_ids = build_cross_attn_head_group_ids(8)
        expected = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
        assert torch.equal(group_ids, expected)

    @pytest.mark.parametrize(
        ("decode_direction", "semantic_group_ids"),
        [("n_to_c", (0, 1, 2, 3)), ("c_to_n", (2, 3, 0, 1))],
    )
    def test_multislope_retrieval_masks_follow_decoded_terminus(self, decode_direction, semantic_group_ids):
        mask = build_retrieval_group_head_mask(8, "multislope", decode_direction)
        expected = torch.tensor(
            [[head_idx % 4 == group_idx for head_idx in range(8)] for group_idx in semantic_group_ids]
        )
        assert torch.equal(mask, expected)

    def test_aggregate_grouped_head_scores_matches_manual_logsumexp(self):
        head_scores = torch.tensor([[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]])
        group_mask = build_retrieval_group_head_mask(8, "multislope")

        grouped = aggregate_grouped_head_scores(head_scores, group_mask)

        expected = torch.stack(
            (
                torch.logsumexp(head_scores[..., [0, 4]], dim=-1),
                torch.logsumexp(head_scores[..., [1, 5]], dim=-1),
                torch.logsumexp(head_scores[..., [2, 6]], dim=-1),
                torch.logsumexp(head_scores[..., [3, 7]], dim=-1),
            ),
            dim=-1,
        )
        torch.testing.assert_close(grouped, expected)

    @pytest.mark.parametrize(
        ("batch_size", "query_len", "key_len", "n_head", "head_dim", "rotary_dim"),
        [(2, 3, 5, 8, 8, 8), (1, 1, 257, 16, 64, 32)],
    )
    def test_multislope_cyclic_path_matches_manual_rotation(
        self, batch_size, query_len, key_len, n_head, head_dim, rotary_dim
    ):
        q = torch.randn(batch_size, query_len, n_head, head_dim)
        k = torch.randn(batch_size, key_len, n_head, head_dim)
        mb = MassBasis(rotary_dim)
        q_mass = torch.rand(batch_size, query_len) * 500.0
        k_mass = torch.rand(batch_size, key_len) * 2000.0
        q_pos = mb(q_mass)
        q_neg = negate_rope(q_pos)
        k_pos = mb(k_mass)
        k_pos_charge2 = mb(2.0 * k_mass)
        group_ids = build_cross_attn_head_group_ids(n_head)

        q_out, k_out = apply_multislope_cross_attn_rope(q, k, q_pos, q_neg, k_pos, k_pos_charge2, group_ids)
        q_expected, k_expected = _manual_multislope_cross_attn_rope(q, k, q_pos, q_neg, k_pos, k_pos_charge2, group_ids)

        torch.testing.assert_close(q_out, q_expected)
        torch.testing.assert_close(k_out, k_expected)

    def test_multislope_backward_matches_manual_rotation(self):
        torch.manual_seed(7)
        batch_size, query_len, key_len, n_head, head_dim, rotary_dim = 2, 2, 3, 8, 8, 4
        q = torch.randn(batch_size, query_len, n_head, head_dim, requires_grad=True)
        k = torch.randn(batch_size, key_len, n_head, head_dim, requires_grad=True)
        q_ref = q.detach().clone().requires_grad_()
        k_ref = k.detach().clone().requires_grad_()
        q_weight = torch.randn_like(q)
        k_weight = torch.randn_like(k)
        q_mass = torch.rand(batch_size, query_len) * 500.0
        k_mass = torch.rand(batch_size, key_len) * 2000.0
        mb = MassBasis(rotary_dim)
        mb_ref = MassBasis(rotary_dim)
        with torch.no_grad():
            mb_ref.log_div_term.copy_(mb.log_div_term)
        group_ids = build_cross_attn_head_group_ids(n_head)

        q_pos = mb(q_mass)
        q_neg = negate_rope(q_pos)
        k_pos = mb(k_mass)
        k_pos_charge2 = mb(2.0 * k_mass)
        q_out, k_out = apply_multislope_cross_attn_rope(q, k, q_pos, q_neg, k_pos, k_pos_charge2, group_ids)
        loss = (q_out * q_weight).sum() + (k_out * k_weight).sum()
        loss.backward()

        q_pos_ref = mb_ref(q_mass)
        q_neg_ref = negate_rope(q_pos_ref)
        k_pos_ref = mb_ref(k_mass)
        k_pos_charge2_ref = mb_ref(2.0 * k_mass)
        q_expected, k_expected = _manual_multislope_cross_attn_rope(
            q_ref, k_ref, q_pos_ref, q_neg_ref, k_pos_ref, k_pos_charge2_ref, group_ids
        )
        ref_loss = (q_expected * q_weight).sum() + (k_expected * k_weight).sum()
        ref_loss.backward()

        torch.testing.assert_close(q.grad, q_ref.grad)
        torch.testing.assert_close(k.grad, k_ref.grad)
        torch.testing.assert_close(mb.log_div_term.grad, mb_ref.log_div_term.grad)

    def test_multislope_rejects_noncyclic_head_groups(self):
        q = torch.randn(1, 2, 4, 4)
        k = torch.randn(1, 3, 4, 4)
        mb = MassBasis(4)
        q_mass = torch.tensor([[100.0, 200.0]])
        k_mass = torch.tensor([[150.0, 250.0, 350.0]])
        q_pos = mb(q_mass)
        q_neg = negate_rope(q_pos)
        k_pos = mb(k_mass)
        k_pos_charge2 = mb(2.0 * k_mass)
        group_ids = torch.tensor([0, 0, 1, 1])

        with pytest.raises(ValueError, match="cyclic head groups"):
            apply_multislope_cross_attn_rope(q, k, q_pos, q_neg, k_pos, k_pos_charge2, group_ids)

    def test_multislope_rotation_preserves_bf16_values_and_dtype(self):
        q = torch.randn(1, 2, 8, 4, dtype=torch.bfloat16)
        k = torch.randn(1, 3, 8, 4, dtype=torch.bfloat16)
        mb = MassBasis(4)
        q_mass = torch.tensor([[100.0, 200.0]])
        k_mass = torch.tensor([[150.0, 250.0, 350.0]])
        q_pos = mb(q_mass)
        q_neg = negate_rope(q_pos)
        k_pos = mb(k_mass)
        k_pos_charge2 = mb(2.0 * k_mass)
        group_ids = build_cross_attn_head_group_ids(8)

        q_out, k_out = apply_multislope_cross_attn_rope(q, k, q_pos, q_neg, k_pos, k_pos_charge2, group_ids)
        q_expected, k_expected = _manual_multislope_cross_attn_rope(
            q,
            k,
            q_pos,
            q_neg,
            k_pos,
            k_pos_charge2,
            group_ids,
        )

        assert q_out.dtype == torch.bfloat16
        assert k_out.dtype == torch.bfloat16
        torch.testing.assert_close(q_out, q_expected)
        torch.testing.assert_close(k_out, k_expected)


class TestComputeCumulativeMass:
    def test_reverse_order_tracks_decoded_suffix_mass(self, alphabet):
        """C-to-N cumulative mass is the mass of the decoded C-terminal suffix."""
        a_idx = alphabet.tok_to_idx["A"]
        g_idx = alphabet.tok_to_idx["G"]
        p_idx = alphabet.tok_to_idx["P"]
        reverse_tokens = torch.tensor([[alphabet.cls_idx, p_idx, g_idx, a_idx, alphabet.eos_idx]])

        cumulative = compute_cumulative_mass(reverse_tokens, alphabet.token_masses)
        total_mass = alphabet.masses["A"] + alphabet.masses["G"] + alphabet.masses["P"]

        torch.testing.assert_close(
            cumulative[0, 1],
            torch.tensor(alphabet.masses["P"], dtype=torch.float32),
            rtol=1e-5,
            atol=1e-4,
        )
        torch.testing.assert_close(
            cumulative[0, 2],
            torch.tensor(alphabet.masses["P"] + alphabet.masses["G"], dtype=torch.float32),
            rtol=1e-5,
            atol=1e-4,
        )
        torch.testing.assert_close(
            total_mass - cumulative[0, 2],
            torch.tensor(alphabet.masses["A"], dtype=torch.float32),
            atol=1e-4,
            rtol=1e-5,
        )

    def test_known_peptide(self, alphabet):
        """Cumulative mass for 'AG' matches expected values."""
        # Encode "AG" without special tokens
        a_idx = alphabet.tok_to_idx["A"]
        g_idx = alphabet.tok_to_idx["G"]
        tokens = torch.tensor([[a_idx, g_idx]])

        cum = compute_cumulative_mass(tokens, alphabet.token_masses)
        a_mass = alphabet.masses["A"]
        g_mass = alphabet.masses["G"]

        torch.testing.assert_close(cum[0, 0], torch.tensor(a_mass, dtype=torch.float32), atol=0.01, rtol=1e-3)
        torch.testing.assert_close(cum[0, 1], torch.tensor(a_mass + g_mass, dtype=torch.float32), atol=0.01, rtol=1e-3)

    def test_special_tokens_zero(self, alphabet):
        """Special tokens contribute 0 mass."""
        tokens = torch.tensor([[alphabet.cls_idx, alphabet.padding_idx, alphabet.eos_idx]])
        cum = compute_cumulative_mass(tokens, alphabet.token_masses)
        torch.testing.assert_close(cum, torch.zeros(1, 3), atol=1e-6, rtol=1e-6)

    def test_batch_independence(self, alphabet):
        """Each row in a batch is an independent cumsum."""
        a_idx = alphabet.tok_to_idx["A"]
        g_idx = alphabet.tok_to_idx["G"]
        p_idx = alphabet.tok_to_idx["P"]

        tokens = torch.tensor([[a_idx, g_idx], [p_idx, a_idx]])
        cum = compute_cumulative_mass(tokens, alphabet.token_masses)

        # Row 0: A, A+G
        expected_row0 = torch.tensor(
            [alphabet.masses["A"], alphabet.masses["A"] + alphabet.masses["G"]], dtype=torch.float32
        )
        torch.testing.assert_close(cum[0], expected_row0, atol=0.01, rtol=1e-3)

        # Row 1: P, P+A
        expected_row1 = torch.tensor(
            [alphabet.masses["P"], alphabet.masses["P"] + alphabet.masses["A"]], dtype=torch.float32
        )
        torch.testing.assert_close(cum[1], expected_row1, atol=0.01, rtol=1e-3)

    def test_mask_token_contributes_zero_mass(self, alphabet):
        """Mask tokens contribute 0 mass, so downstream positions lose the masked mass."""
        a_idx = alphabet.tok_to_idx["A"]
        g_idx = alphabet.tok_to_idx["G"]
        l_idx = alphabet.tok_to_idx["L"]

        original = torch.tensor([[a_idx, g_idx, l_idx]])
        masked = torch.tensor([[a_idx, alphabet.mask_idx, l_idx]])

        cum_orig = compute_cumulative_mass(original, alphabet.token_masses)
        cum_masked = compute_cumulative_mass(masked, alphabet.token_masses)

        a_mass = alphabet.masses["A"]
        g_mass = alphabet.masses["G"]
        l_mass = alphabet.masses["L"]

        # Original: [A, A+G, A+G+L]
        torch.testing.assert_close(
            cum_orig[0],
            torch.tensor([a_mass, a_mass + g_mass, a_mass + g_mass + l_mass], dtype=torch.float32),
            atol=0.01,
            rtol=1e-3,
        )
        # Masked: [A, A+0, A+0+L] — G's mass is gone
        torch.testing.assert_close(
            cum_masked[0],
            torch.tensor([a_mass, a_mass, a_mass + l_mass], dtype=torch.float32),
            atol=0.01,
            rtol=1e-3,
        )


class TestRoPEEncoderLayer:
    def test_output_shape(self, encoder_layer):
        x = torch.randn(2, 5, 16)
        mb = MassBasis(8)  # head_dim = 16/2 = 8
        mz = torch.rand(2, 5) * 1000
        rope = mb(mz)
        out = encoder_layer(x, rope, negate_rope(rope))
        assert out.shape == (2, 5, 16)

    def test_gradient_flow(self, encoder_layer):
        x = torch.randn(2, 5, 16, requires_grad=True)
        mb = MassBasis(8)
        mz = torch.rand(2, 5) * 1000
        rope = mb(mz)
        out = encoder_layer(x, rope, negate_rope(rope))
        loss = out.sum()
        loss.backward()
        for name, p in encoder_layer.named_parameters():
            assert p.grad is not None, f"No grad for {name}"
            assert p.grad.abs().sum() > 0, f"Zero grad for {name}"

    def test_mz_affects_output(self, encoder_layer):
        torch.manual_seed(123)
        x = torch.randn(1, 3, 16)
        mb = MassBasis(8)

        mz_a = torch.tensor([[100.0, 200.0, 300.0]])
        mz_b = torch.tensor([[300.0, 200.0, 100.0]])

        rope_a = mb(mz_a)
        rope_b = mb(mz_b)
        out_a = encoder_layer(x, rope_a, negate_rope(rope_a))
        out_b = encoder_layer(x, rope_b, negate_rope(rope_b))

        assert not torch.allclose(out_a, out_b, atol=1e-5), "Different m/z should produce different outputs"

    def test_padding_respected(self, encoder_layer):
        torch.manual_seed(456)
        x = torch.randn(1, 4, 16)
        mb = MassBasis(8)
        mz = torch.tensor([[100.0, 200.0, 300.0, 0.0]])
        mask = torch.tensor([[False, False, False, True]])  # last position padded
        rope = mb(mz)
        rope_neg = negate_rope(rope)

        out1 = encoder_layer(x, rope, rope_neg, padding_mask=mask)

        # Modify the padded position
        x2 = x.clone()
        x2[0, 3, :] = 999.0
        out2 = encoder_layer(x2, rope, rope_neg, padding_mask=mask)

        # Real positions should be unchanged
        torch.testing.assert_close(out1[0, :3], out2[0, :3], atol=1e-5, rtol=1e-5)


class TestRoPEDecoderLayer:
    def test_causal_masking(self, decoder_layer):
        """Modifying a later position doesn't affect earlier positions."""
        torch.manual_seed(789)
        tgt = torch.randn(1, 3, 16)
        mem = torch.randn(1, 5, 16)
        mb = MassBasis(8)

        self_rope = mb(torch.tensor([[0.0, 100.0, 200.0]]))
        self_rope_neg = negate_rope(self_rope)
        cross_q = self_rope
        cross_q_neg = self_rope_neg
        cross_k = mb(torch.rand(1, 5) * 500)

        out1 = decoder_layer(tgt, mem, self_rope, self_rope_neg, cross_q, cross_q_neg, cross_k)

        # Modify position 2 (last)
        tgt2 = tgt.clone()
        tgt2[0, 2, :] = 999.0
        out2 = decoder_layer(tgt2, mem, self_rope, self_rope_neg, cross_q, cross_q_neg, cross_k)

        # Positions 0 and 1 should be unchanged
        torch.testing.assert_close(out1[0, :2], out2[0, :2], atol=1e-5, rtol=1e-5)

    def test_cross_attention_shape(self, decoder_layer):
        tgt = torch.randn(2, 4, 16)
        mem = torch.randn(2, 6, 16)
        mb = MassBasis(8)

        self_rope = mb(torch.rand(2, 4) * 500)
        self_rope_neg = negate_rope(self_rope)
        cross_q = self_rope
        cross_q_neg = self_rope_neg
        cross_k = mb(torch.rand(2, 6) * 1000)

        out = decoder_layer(tgt, mem, self_rope, self_rope_neg, cross_q, cross_q_neg, cross_k)
        assert out.shape == (2, 4, 16)

    def test_cross_attention_mass_sensitivity(self, decoder_layer):
        """Different peak m/z → different cross-attention → different outputs."""
        torch.manual_seed(101)
        tgt = torch.randn(1, 3, 16)
        mem = torch.randn(1, 5, 16)
        mb = MassBasis(8)

        self_rope = mb(torch.tensor([[0.0, 100.0, 200.0]]))
        self_rope_neg = negate_rope(self_rope)
        cross_q = self_rope
        cross_q_neg = self_rope_neg

        # Two different m/z patterns for encoder keys
        cross_k_a = mb(torch.tensor([[100.0, 200.0, 300.0, 400.0, 500.0]]))
        cross_k_b = mb(torch.tensor([[500.0, 400.0, 300.0, 200.0, 100.0]]))

        out_a = decoder_layer(tgt, mem, self_rope, self_rope_neg, cross_q, cross_q_neg, cross_k_a)
        out_b = decoder_layer(tgt, mem, self_rope, self_rope_neg, cross_q, cross_q_neg, cross_k_b)

        assert not torch.allclose(out_a, out_b, atol=1e-5), "Different m/z should produce different outputs"


class TestEncoderIntegration:
    def test_drop_in_shape(self):
        encoder = SpectrumEncoder(dim_model=32, n_head=4, n_layers=1, dim_feedforward=64)
        spectra = torch.randn(2, 10, 2).abs()  # positive m/z and intensity
        latent, mask, mz, _ = encoder(spectra)

        assert latent.shape == (2, 11, 32), f"Expected (2,11,32) got {latent.shape}"
        assert mask.shape == (2, 11), f"Expected (2,11) got {mask.shape}"
        assert mz.shape == (2, 11), f"Expected (2,11) got {mz.shape}"

    def test_permutation_sensitivity(self):
        """Swapping peaks changes output ordering (RoPE encodes position via m/z)."""
        torch.manual_seed(42)
        encoder = SpectrumEncoder(dim_model=32, n_head=4, n_layers=2, dim_feedforward=64)

        spectra = torch.tensor([[[100.0, 0.5], [200.0, 0.8], [300.0, 0.3], [0.0, 0.0]]])

        # Swap peaks 0 and 2
        spectra_swapped = torch.tensor([[[300.0, 0.3], [200.0, 0.8], [100.0, 0.5], [0.0, 0.0]]])

        out1, _, _, _ = encoder(spectra)
        out2, _, _, _ = encoder(spectra_swapped)

        # Peak 1 (index 1 in output) should differ because its RoPE
        # context changes when neighbors have swapped m/z values
        assert not torch.allclose(out1[0, 1], out2[0, 1], atol=1e-5), (
            "Peak representations should differ when their m/z-based RoPE positions differ"
        )

    def test_real_spectra(self, create_test_batch):
        torch.manual_seed(42)
        encoder = SpectrumEncoder(dim_model=32, n_head=4, n_layers=1, dim_feedforward=64)

        batch = create_test_batch(batch_size=2, n_peaks=10)
        spectra = batch["spectra"]

        latent, _mask, mz, _ = encoder(spectra)

        assert torch.isfinite(latent).all(), "Latent contains non-finite values"
        assert torch.isfinite(mz).all(), "encoder_mz contains non-finite values"

        # Check gradient flow
        loss = latent.sum()
        loss.backward()
        for name, p in encoder.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No grad for {name}"


class TestDecoderIntegration:
    @pytest.mark.parametrize(
        ("geometry_mode", "expected_head_indices"),
        [("parity", ([1, 3], [1, 3], [0, 2], [0, 2])), ("multislope", ([2], [3], [0], [1]))],
    )
    def test_reverse_direction_reassigns_retrieval_heads(self, alphabet, geometry_mode, expected_head_indices):
        decoder = PeptideDecoder(
            dim_model=32,
            n_head=4,
            n_layers=1,
            dim_feedforward=64,
            alphabet=alphabet,
            cross_attn_geometry_mode=geometry_mode,
            decode_direction="c_to_n",
        )

        mask = decoder.layers[0].retrieval_group_head_mask
        actual_head_indices = tuple(torch.where(group_mask)[0].tolist() for group_mask in mask)
        assert actual_head_indices == expected_head_indices

    def test_interface_shape(self, alphabet, create_test_batch):
        torch.manual_seed(42)
        dim_model = 32
        n_head = 4

        encoder = SpectrumEncoder(dim_model=dim_model, n_head=n_head, n_layers=1, dim_feedforward=64)
        decoder = PeptideDecoder(
            dim_model=dim_model,
            n_head=n_head,
            n_layers=1,
            dim_feedforward=64,
            max_length=50,
            alphabet=alphabet,
        )

        batch = create_test_batch(batch_size=2, n_peaks=10)
        memory, mem_mask, enc_mz, _ = encoder(batch["spectra"])
        logits = decoder(batch["gt_tokens"], batch["precursors"], memory, mem_mask, enc_mz).logits

        b = batch["gt_tokens"].shape[0]
        seq_len = batch["gt_tokens"].shape[1]
        v = alphabet.vocab_size
        assert logits.shape == (b, seq_len + 1, v), f"Expected ({b},{seq_len + 1},{v}) got {logits.shape}"

    def test_real_batch(self, alphabet, create_test_batch):
        torch.manual_seed(42)
        dim_model = 32
        n_head = 4

        encoder = SpectrumEncoder(dim_model=dim_model, n_head=n_head, n_layers=1, dim_feedforward=64)
        decoder = PeptideDecoder(
            dim_model=dim_model,
            n_head=n_head,
            n_layers=1,
            dim_feedforward=64,
            max_length=50,
            alphabet=alphabet,
        )

        batch = create_test_batch(batch_size=2, n_peaks=10)
        memory, mem_mask, enc_mz, _ = encoder(batch["spectra"])
        logits = decoder(batch["gt_tokens"], batch["precursors"], memory, mem_mask, enc_mz).logits

        assert torch.isfinite(logits).all(), "Logits contain non-finite values"

        loss = logits.sum()
        loss.backward()
        for name, p in list(encoder.named_parameters()) + list(decoder.named_parameters()):
            if p.requires_grad:
                assert p.grad is not None, f"No grad for {name}"


class TestEndToEnd:
    def test_training_step(self, tiny_model_kwargs, mock_trainer, create_test_batch):
        model = AlphaNovo(**{**tiny_model_kwargs, "dim_feedforward": 16})
        model._trainer = mock_trainer

        batch = create_test_batch(batch_size=2, n_peaks=10)
        loss = model.training_step(batch)

        assert loss.dim() == 0, "Loss should be scalar"
        assert torch.isfinite(loss), "Loss should be finite"
        loss.backward()

    def test_varlen_multislope_pseudo_peak_decoder_wiring(
        self,
        tiny_model_kwargs,
        mock_trainer,
        create_test_batch,
        monkeypatch,
    ):
        pytest.importorskip("flash_attn", reason="flash_attn not installed")

        def fake_flash_attn_varlen_func(
            q,
            _k,
            _v,
            _cu_seqlens_q,
            _cu_seqlens_k,
            _max_seqlen_q,
            _max_seqlen_k,
            dropout_p=0.0,
            **_kwargs,
        ):
            return torch.zeros_like(q)

        monkeypatch.setattr(rope_module, "flash_attn_varlen_func", fake_flash_attn_varlen_func)
        model = AlphaNovo(
            **{
                **tiny_model_kwargs,
                "dim_model": 32,
                "n_head": 4,
                "dim_feedforward": 64,
                "varlen": True,
                "cross_attn_geometry_mode": "multislope",
                "encoder_use_precursor_pseudo_peak": True,
                "encoder_pseudo_peak_charge2": True,
            }
        )
        model._trainer = mock_trainer

        batch = create_test_batch(batch_size=2, n_peaks=10)
        encoder_output = model.encoder(batch["spectra"], precursors=batch["precursors"])
        decoder_output = model.decoder(
            batch["gt_tokens"],
            batch["precursors"],
            encoder_output.last_hidden_state,
            encoder_output.attention_mask,
            encoder_output.encoder_mz,
            packed_encoder=encoder_output.packed_encoder,
            return_aux_cache=True,
        )
        logits = decoder_output.logits
        aux_cache = decoder_output.aux

        assert torch.isfinite(logits).all()
        assert aux_cache.cross_tgt.shape[:2] == logits.shape[:2]
        assert aux_cache.memory.shape == encoder_output.last_hidden_state.shape

    def test_overfit_tiny_batch(self, tiny_model_kwargs, mock_trainer, create_test_batch):
        torch.manual_seed(42)
        model = AlphaNovo(**{**tiny_model_kwargs, "max_length": 50})
        model._trainer = mock_trainer

        batch = create_test_batch(batch_size=2, n_peaks=10)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        initial_loss = None
        final_loss = None
        for step in range(100):
            optimizer.zero_grad()
            loss = model.training_step(batch)
            loss.backward()
            optimizer.step()
            if step == 0:
                initial_loss = loss.item()
            final_loss = loss.item()

        assert final_loss < 0.15 * initial_loss, (
            f"Model did not overfit: initial={initial_loss:.4f}, final={final_loss:.4f}"
        )

    def test_greedy_inference(self, tiny_model_kwargs, mock_trainer, alphabet, create_test_batch):
        model = AlphaNovo(**{**tiny_model_kwargs, "dim_feedforward": 16})
        model._trainer = mock_trainer
        model.eval()

        batch = create_test_batch(batch_size=2, n_peaks=10)
        with torch.inference_mode():
            output = model.inference_step(batch, prediction_method="greedy")

        assert output.prediction is not None
        assert output.prediction.shape[0] == 2  # batch size

        # Predictions should be valid token sequences (all values in vocab range)
        assert (output.prediction >= 0).all()
        assert (output.prediction < alphabet.vocab_size).all()

        # Confidence scores should exist and be finite
        assert output.conf is not None
        assert torch.isfinite(output.conf).all()
