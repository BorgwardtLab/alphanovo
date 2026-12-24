"""Tests for Rotary Positional Embeddings (RoPE) on continuous mass values."""

import math

import pytest
import torch
from alphabase.constants.atom import MASS_H2O, MASS_PROTON

import alphanovo.model.rope as rope_module
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.cache import DecoderCache
from alphanovo.model.decoder import PeptideDecoder
from alphanovo.model.encoder import SpectrumEncoder
from alphanovo.model.packing import PackedEncoderOutput, PackedQueries
from alphanovo.model.rope import (
    MassBasis,
    RoPEDecoderLayer,
    RoPEEncoderLayer,
    aggregate_grouped_head_scores,
    apply_rope,
    compute_cumulative_mass,
    fragment_query_coordinates,
    peak_key_coordinates,
    signed_mass_coordinates,
    spectrum_query_coordinates,
)


def _decoder_layer_rope(
    mass_basis: MassBasis, step_mass: torch.Tensor, peak_mz: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    self_rope_q = mass_basis(signed_mass_coordinates(step_mass))
    precursor_mass = torch.full((step_mass.shape[0], 1), 1000.0)
    cross_rope_q = mass_basis(fragment_query_coordinates(step_mass, precursor_mass, "n_to_c"))
    return self_rope_q, self_rope_q[:, :, :1], cross_rope_q, mass_basis(peak_key_coordinates(peak_mz))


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
def fragment_ladder():
    residue_masses = torch.tensor([57.02146, 71.03711, 87.03203, 97.05276, 99.06841], dtype=torch.float64)
    prefix_masses = residue_masses.cumsum(0)[:-1]
    suffix_masses = residue_masses.sum() - prefix_masses
    return {
        "precursor_mass": residue_masses.sum() + MASS_H2O,
        "prefix_masses": prefix_masses,
        "suffix_masses": suffix_masses,
        "b_mz": {charge: (prefix_masses + charge * MASS_PROTON) / charge for charge in (1, 2)},
        "y_mz": {charge: (suffix_masses + MASS_H2O + charge * MASS_PROTON) / charge for charge in (1, 2)},
    }


@pytest.fixture(scope="session")
def decoder_layer():
    torch.manual_seed(42)
    return RoPEDecoderLayer(
        dim_model=16,
        n_head=4,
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
        sin_cos = mass_basis(torch.tensor([[[0.0]]]))  # (1, 1, 1, 4)
        out = apply_rope(x, sin_cos)
        torch.testing.assert_close(out, x, atol=1e-6, rtol=1e-6)

    def test_norm_preservation(self, mass_basis):
        """RoPE rotation is orthogonal → preserves vector norm."""
        x = torch.tensor([[[[3.0, 4.0, 0.0, 0.0]]]])  # norm = 5
        for m in [50.0, 200.0, 1000.0]:
            sin_cos = mass_basis(torch.tensor([[[m]]]))
            out = apply_rope(x, sin_cos)
            out_norm = torch.linalg.norm(out).item()
            assert abs(out_norm - 5.0) < 1e-4, f"Norm {out_norm} != 5.0 for mass={m}"

    def test_composition(self, mass_basis):
        """R(a) R(b) = R(a+b) — rotation composition property."""
        x = torch.randn(1, 1, 1, 4)
        a, b = 100.0, 250.0

        # Apply a then b
        sin_cos_a = mass_basis(torch.tensor([[[a]]]))
        sin_cos_b = mass_basis(torch.tensor([[[b]]]))
        step1 = apply_rope(x, sin_cos_a)
        step2 = apply_rope(step1, sin_cos_b)

        # Apply a+b directly
        sin_cos_ab = mass_basis(torch.tensor([[[a + b]]]))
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
        sin_cos = torch.tensor([[[[1.0, 0.0, 0.0, 1.0]]]])  # (1,1,1,4)
        out = apply_rope(x, sin_cos)
        expected = torch.tensor([[[[-3.0, 5.0, 7.0, 11.0]]]])
        torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)

    def test_heads_use_their_group_cyclically(self, mass_basis):
        x = torch.randn(2, 3, 8, 4)
        sin_cos = mass_basis(torch.rand(2, 3, 4) * 500.0)

        out = apply_rope(x, sin_cos)

        for head_idx in range(8):
            expected = apply_rope(x[:, :, [head_idx]], sin_cos[:, :, [head_idx % 4]])
            torch.testing.assert_close(out[:, :, [head_idx]], expected)

    def test_partial_rotation_keeps_remaining_dimensions(self, mass_basis):
        x = torch.randn(2, 3, 2, 10)

        out = apply_rope(x, mass_basis(torch.rand(2, 3, 1) * 500.0))

        assert torch.equal(out[..., 4:], x[..., 4:])
        assert not torch.allclose(out[..., :4], x[..., :4])

    def test_partial_rotation_preserves_bf16_dtype_and_tail(self):
        x = torch.tensor([[[[5.0, 3.0, 7.0, 11.0]]]], dtype=torch.bfloat16)
        sin_cos = torch.tensor([[[[1.0, 0.0]]]], dtype=torch.float32)

        out = apply_rope(x, sin_cos)

        assert out.dtype == torch.bfloat16
        assert torch.equal(out[..., 2:], x[..., 2:])

    def test_rejects_heads_not_divisible_by_groups(self):
        with pytest.raises(AssertionError, match=r"n_head \(3\) must be divisible by n_group \(2\)"):
            apply_rope(torch.zeros(1, 1, 3, 4), torch.zeros(1, 1, 2, 4))

    def test_rejects_rotary_dim_larger_than_head_dim(self):
        with pytest.raises(AssertionError, match=r"rotary_dim \(6\) exceeds head_dim \(4\)"):
            apply_rope(torch.zeros(1, 1, 2, 4), torch.zeros(1, 1, 2, 6))

    def test_packed_input_matches_padded(self, mass_basis):
        x = torch.randn(2, 3, 4, 4)
        coordinates = torch.rand(2, 3, 2) * 500.0

        padded = apply_rope(x, mass_basis(coordinates))
        packed = apply_rope(x.flatten(0, 1), mass_basis(coordinates.flatten(0, 1)))

        torch.testing.assert_close(packed, padded.flatten(0, 1))

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_90_degree_rotation_with_half_precision_inputs(self, dtype):
        x = torch.tensor([[[[5.0, 3.0, 7.0, 11.0]]]], dtype=dtype)
        sin_cos = torch.tensor([[[[1.0, 0.0, 0.0, 1.0]]]], dtype=dtype)

        out = apply_rope(x, sin_cos)

        assert out.dtype == dtype
        torch.testing.assert_close(out, torch.tensor([[[[-3.0, 5.0, 7.0, 11.0]]]], dtype=dtype), atol=0, rtol=0)

    def test_float64_input_keeps_its_precision(self):
        x = torch.tensor([[[[1.0 + 1e-12, 0.0]]]], dtype=torch.float64)
        identity = torch.tensor([[[[0.0, 1.0]]]])

        assert torch.equal(apply_rope(x, identity), x)

    def test_rotation_preserves_bf16_dtype(self, mass_basis):
        x = torch.randn(1, 2, 8, 4, dtype=torch.bfloat16)
        sin_cos = mass_basis(torch.tensor([[100.0, 200.0]]).unsqueeze(-1).expand(-1, -1, 4))

        out = apply_rope(x, sin_cos)

        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(out.float(), apply_rope(x.float(), sin_cos), atol=2e-2, rtol=2e-2)


class TestRelativePositionProperty:
    def test_shift_invariance(self, mass_basis):
        """dot(R(q,m1), R(k,m2)) depends only on (m1-m2)."""
        q = torch.randn(1, 1, 1, 4)
        k = torch.randn(1, 1, 1, 4)

        # Pair 1: m1=100, m2=300, delta = -200
        sc1_q = mass_basis(torch.tensor([[[100.0]]]))
        sc1_k = mass_basis(torch.tensor([[[300.0]]]))
        rq1 = apply_rope(q, sc1_q).squeeze()
        rk1 = apply_rope(k, sc1_k).squeeze()
        dot1 = (rq1 * rk1).sum()

        # Pair 2: m1=500, m2=700, delta = -200
        sc2_q = mass_basis(torch.tensor([[[500.0]]]))
        sc2_k = mass_basis(torch.tensor([[[700.0]]]))
        rq2 = apply_rope(q, sc2_q).squeeze()
        rk2 = apply_rope(k, sc2_k).squeeze()
        dot2 = (rq2 * rk2).sum()

        torch.testing.assert_close(dot1, dot2, atol=1e-3, rtol=1e-3)

    def test_same_position_vanilla_dot(self, mass_basis):
        """When masses are equal, rotated dot == vanilla dot."""
        q = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]])
        k = torch.tensor([[[[5.0, 6.0, 7.0, 8.0]]]])
        vanilla_dot = (q.squeeze() * k.squeeze()).sum()  # 5+12+21+32 = 70

        sc = mass_basis(torch.tensor([[[500.0]]]))
        rq = apply_rope(q, sc).squeeze()
        rk = apply_rope(k, sc).squeeze()
        rotated_dot = (rq * rk).sum()

        torch.testing.assert_close(rotated_dot, vanilla_dot, atol=1e-3, rtol=1e-3)

    def test_analytical_formula(self, mass_basis_dim2):
        """For dim=2, q=[1,0], k=[1,0], delta=100: dot = cos(100/div_term)."""
        q = torch.tensor([[[[1.0, 0.0]]]])
        k = torch.tensor([[[[1.0, 0.0]]]])

        # q at mass 0, k at mass 100
        sc_q = mass_basis_dim2(torch.tensor([[[0.0]]]))
        sc_k = mass_basis_dim2(torch.tensor([[[100.0]]]))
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
        sc = mass_basis(mz.unsqueeze(-1))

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


class TestFragmentGroups:
    def test_fragment_groups_reject_head_count_not_divisible_by_four(self):
        with pytest.raises(AssertionError, match="divisible by 4"):
            RoPEDecoderLayer(dim_model=24, n_head=6, dim_feedforward=32, dropout=0.0, activation="gelu")
        with pytest.raises(ValueError, match="divisible by 4"):
            aggregate_grouped_head_scores(torch.zeros(6))

    def test_aggregate_grouped_head_scores_matches_manual_logsumexp(self):
        head_scores = torch.tensor([[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]])

        grouped = aggregate_grouped_head_scores(head_scores)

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


class TestMassCoordinates:
    @pytest.mark.parametrize("decode_direction", ["n_to_c", "c_to_n"])
    def test_fragment_query_equals_key_of_theoretical_peak(self, fragment_ladder, decode_direction):
        key_coordinates = torch.stack(
            (
                peak_key_coordinates(fragment_ladder["b_mz"][1])[:, 0],
                peak_key_coordinates(fragment_ladder["b_mz"][2])[:, 1],
                peak_key_coordinates(fragment_ladder["y_mz"][1])[:, 0],
                peak_key_coordinates(fragment_ladder["y_mz"][2])[:, 1],
            ),
            dim=-1,
        )
        if decode_direction == "n_to_c":
            step_mass = fragment_ladder["prefix_masses"]
        else:
            step_mass = fragment_ladder["suffix_masses"].flip(0)
            key_coordinates = key_coordinates.flip(0)

        query_coordinates = fragment_query_coordinates(step_mass, fragment_ladder["precursor_mass"], decode_direction)

        torch.testing.assert_close(query_coordinates, key_coordinates, atol=1e-9, rtol=0)

    def test_spectrum_query_points_at_own_and_complementary_fragment(self, fragment_ladder):
        b_mz = fragment_ladder["b_mz"][1]
        y_mz = fragment_ladder["y_mz"][1]

        b_coordinates = spectrum_query_coordinates(b_mz, fragment_ladder["precursor_mass"])
        y_coordinates = spectrum_query_coordinates(y_mz, fragment_ladder["precursor_mass"])

        torch.testing.assert_close(b_coordinates, torch.stack((b_mz, y_mz), dim=-1), atol=1e-9, rtol=0)
        torch.testing.assert_close(y_coordinates, torch.stack((y_mz, b_mz), dim=-1), atol=1e-9, rtol=0)

    def test_matching_peak_scores_like_unrotated_content(self, fragment_ladder):
        mass_basis = MassBasis(dim=8).double()
        q = torch.randn(4, 4, 8, dtype=torch.float64)
        k = torch.randn(4, 4, 8, dtype=torch.float64)
        query_coordinates = fragment_query_coordinates(
            fragment_ladder["prefix_masses"], fragment_ladder["precursor_mass"], "n_to_c"
        )

        q_rotated = apply_rope(q, mass_basis(query_coordinates))
        k_rotated = apply_rope(k, mass_basis(peak_key_coordinates(fragment_ladder["y_mz"][1])))

        torch.testing.assert_close((q_rotated * k_rotated).sum(-1)[:, 2], (q * k).sum(-1)[:, 2])
        assert not torch.allclose((q_rotated * k_rotated).sum(-1)[:, 0], (q * k).sum(-1)[:, 0])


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
        rope_q = mb(signed_mass_coordinates(mz))
        out = encoder_layer(x, rope_q, rope_q[:, :, :1])
        assert out.shape == (2, 5, 16)

    def test_gradient_flow(self, encoder_layer):
        x = torch.randn(2, 5, 16, requires_grad=True)
        mb = MassBasis(8)
        mz = torch.rand(2, 5) * 1000
        rope_q = mb(signed_mass_coordinates(mz))
        out = encoder_layer(x, rope_q, rope_q[:, :, :1])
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

        rope_a = mb(signed_mass_coordinates(mz_a))
        rope_b = mb(signed_mass_coordinates(mz_b))
        out_a = encoder_layer(x, rope_a, rope_a[:, :, :1])
        out_b = encoder_layer(x, rope_b, rope_b[:, :, :1])

        assert not torch.allclose(out_a, out_b, atol=1e-5), "Different m/z should produce different outputs"

    def test_padding_respected(self, encoder_layer):
        torch.manual_seed(456)
        x = torch.randn(1, 4, 16)
        mb = MassBasis(8)
        mz = torch.tensor([[100.0, 200.0, 300.0, 0.0]])
        mask = torch.tensor([[False, False, False, True]])  # last position padded
        rope_q = mb(signed_mass_coordinates(mz))
        rope_k = rope_q[:, :, :1]

        out1 = encoder_layer(x, rope_q, rope_k, padding_mask=mask)

        # Modify the padded position
        x2 = x.clone()
        x2[0, 3, :] = 999.0
        out2 = encoder_layer(x2, rope_q, rope_k, padding_mask=mask)

        # Real positions should be unchanged
        torch.testing.assert_close(out1[0, :3], out2[0, :3], atol=1e-5, rtol=1e-5)


class TestRoPEDecoderLayer:
    def test_causal_masking(self, decoder_layer):
        """Modifying a later position doesn't affect earlier positions."""
        torch.manual_seed(789)
        tgt = torch.randn(1, 3, 16)
        mem = torch.randn(1, 5, 16)
        rope = _decoder_layer_rope(MassBasis(4), torch.tensor([[0.0, 100.0, 200.0]]), torch.rand(1, 5) * 500)

        out1 = decoder_layer(tgt, mem, *rope)

        # Modify position 2 (last)
        tgt2 = tgt.clone()
        tgt2[0, 2, :] = 999.0
        out2 = decoder_layer(tgt2, mem, *rope)

        # Positions 0 and 1 should be unchanged
        torch.testing.assert_close(out1[0, :2], out2[0, :2], atol=1e-5, rtol=1e-5)

    def test_cross_attention_shape(self, decoder_layer):
        tgt = torch.randn(2, 4, 16)
        mem = torch.randn(2, 6, 16)
        rope = _decoder_layer_rope(MassBasis(4), torch.rand(2, 4) * 500, torch.rand(2, 6) * 1000)

        out = decoder_layer(tgt, mem, *rope)
        assert out.shape == (2, 4, 16)

    def test_cross_attention_mass_sensitivity(self, decoder_layer):
        """Different peak m/z → different cross-attention → different outputs."""
        torch.manual_seed(101)
        tgt = torch.randn(1, 3, 16)
        mem = torch.randn(1, 5, 16)
        mb = MassBasis(4)
        step_mass = torch.tensor([[0.0, 100.0, 200.0]])

        out_a = decoder_layer(
            tgt, mem, *_decoder_layer_rope(mb, step_mass, torch.tensor([[100.0, 200.0, 300.0, 400.0, 500.0]]))
        )
        out_b = decoder_layer(
            tgt, mem, *_decoder_layer_rope(mb, step_mass, torch.tensor([[500.0, 400.0, 300.0, 200.0, 100.0]]))
        )

        assert not torch.allclose(out_a, out_b, atol=1e-5), "Different m/z should produce different outputs"


class TestEncoderIntegration:
    def test_drop_in_shape(self):
        encoder = SpectrumEncoder(dim_model=32, n_head=4, n_layers=1, dim_feedforward=64)
        spectra = torch.randn(2, 10, 2).abs()  # positive m/z and intensity
        latent, mask, mz, _ = encoder(
            spectra, torch.tensor([[1000.0, 2.0, 501.0]]).expand(2, -1), mass_basis=MassBasis(8)
        )

        assert latent.shape == (2, 11, 32), f"Expected (2,11,32) got {latent.shape}"
        assert mask.shape == (2, 11), f"Expected (2,11) got {mask.shape}"
        assert mz.shape == (2, 11), f"Expected (2,11) got {mz.shape}"

    def test_rejects_mass_basis_larger_than_head_dim(self):
        encoder = SpectrumEncoder(dim_model=32, n_head=4, n_layers=1, dim_feedforward=64)
        spectra = torch.zeros(1, 1, 2)
        precursors = torch.tensor([[1000.0, 2.0, 501.0]])

        with pytest.raises(ValueError, match=r"mass_basis rotary_dim \(10\) exceeds encoder head_dim \(8\)"):
            encoder(spectra, precursors, mass_basis=MassBasis(10))

    def test_permutation_sensitivity(self):
        """Swapping peaks changes output ordering (RoPE encodes position via m/z)."""
        torch.manual_seed(42)
        encoder = SpectrumEncoder(dim_model=32, n_head=4, n_layers=2, dim_feedforward=64)
        mass_basis = MassBasis(8)
        precursors = torch.tensor([[1000.0, 2.0, 501.0]])

        spectra = torch.tensor([[[100.0, 0.5], [200.0, 0.8], [300.0, 0.3], [0.0, 0.0]]])

        # Swap peaks 0 and 2
        spectra_swapped = torch.tensor([[[300.0, 0.3], [200.0, 0.8], [100.0, 0.5], [0.0, 0.0]]])

        out1, _, _, _ = encoder(spectra, precursors, mass_basis=mass_basis)
        out2, _, _, _ = encoder(spectra_swapped, precursors, mass_basis=mass_basis)

        # Peak 1 (index 1 in output) should differ because its RoPE
        # context changes when neighbors have swapped m/z values
        assert not torch.allclose(out1[0, 1], out2[0, 1], atol=1e-5), (
            "Peak representations should differ when their m/z-based RoPE positions differ"
        )


class TestDecoderIntegration:
    @pytest.mark.parametrize("use_cache", [False, True])
    def test_rejects_mass_basis_larger_than_head_dim(self, alphabet, use_cache):
        decoder = PeptideDecoder(dim_model=16, n_head=4, dim_feedforward=32, alphabet=alphabet)
        precursors = torch.tensor([[1000.0, 2.0, 501.0]])
        memory = torch.zeros(1, 2, 16)
        memory_mask = torch.zeros(1, 2, dtype=torch.bool)
        encoder_mz = torch.zeros(1, 2)
        cache = DecoderCache(beams=1) if use_cache else None

        with pytest.raises(ValueError, match=r"mass_basis rotary_dim \(6\) exceeds decoder head_dim \(4\)"):
            decoder(None, precursors, memory, memory_mask, encoder_mz, mass_basis=MassBasis(6), past_key_values=cache)

    def test_real_batch(self, alphabet, create_test_batch):
        """Encoder plus decoder on a real batch: logit shape, finiteness and gradient flow."""
        torch.manual_seed(42)
        dim_model = 32
        n_head = 4

        mass_basis = MassBasis(dim_model // n_head)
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
        memory, mem_mask, enc_mz, _ = encoder(batch["spectra"], batch["precursors"], mass_basis=mass_basis)
        logits = decoder(
            batch["gt_tokens"], batch["precursors"], memory, mem_mask, enc_mz, mass_basis=mass_basis
        ).logits

        b = batch["gt_tokens"].shape[0]
        seq_len = batch["gt_tokens"].shape[1]
        v = alphabet.vocab_size
        assert logits.shape == (b, seq_len + 1, v), f"Expected ({b},{seq_len + 1},{v}) got {logits.shape}"
        assert torch.isfinite(memory).all(), "Latent contains non-finite values"
        assert torch.isfinite(enc_mz).all(), "encoder_mz contains non-finite values"
        assert torch.isfinite(logits).all(), "Logits contain non-finite values"

        loss = logits.sum()
        loss.backward()
        for name, p in list(encoder.named_parameters()) + list(decoder.named_parameters()):
            if p.requires_grad:
                assert p.grad is not None, f"No grad for {name}"
        assert mass_basis.log_div_term.grad is not None


class TestEndToEnd:
    def test_training_step(self, tiny_model_kwargs, mock_trainer, create_test_batch):
        model = AlphaNovo(**{**tiny_model_kwargs, "dim_feedforward": 16})
        model._trainer = mock_trainer

        batch = create_test_batch(batch_size=2, n_peaks=10)
        loss = model.training_step(batch)

        assert loss.dim() == 0, "Loss should be scalar"
        assert torch.isfinite(loss), "Loss should be finite"
        loss.backward()

    def test_varlen_pseudo_peak_decoder_wiring(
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
                "final_layer_norm": True,
                "encoder_use_precursor_pseudo_peak": True,
                "encoder_pseudo_peak_charge2": True,
            }
        )
        model._trainer = mock_trainer

        batch = create_test_batch(batch_size=2, n_peaks=10)
        encoder_output = model.encoder(batch["spectra"], precursors=batch["precursors"], mass_basis=model.mass_basis)
        assert torch.equal(
            encoder_output.packed_encoder.mz_k_packed, encoder_output.encoder_mz[~encoder_output.attention_mask]
        )
        decoder_output = model.decoder(
            batch["gt_tokens"],
            batch["precursors"],
            encoder_output.last_hidden_state,
            encoder_output.attention_mask,
            encoder_output.encoder_mz,
            packed_encoder=encoder_output.packed_encoder,
            mass_basis=model.mass_basis,
            return_aux_cache=True,
        )
        logits = decoder_output.logits
        aux_cache = decoder_output.aux

        assert torch.isfinite(logits).all()
        assert aux_cache.cross_tgt.shape[:2] == logits.shape[:2]
        assert aux_cache.memory.shape == encoder_output.last_hidden_state.shape
        torch.testing.assert_close(model.decoder.final(aux_cache.hidden_states), logits, rtol=0, atol=0)

    def test_encoder_and_decoders_share_one_mass_basis(self, tiny_model_kwargs):
        model = AlphaNovo(**tiny_model_kwargs)

        assert [key for key in model.state_dict() if key.endswith("log_div_term")] == ["mass_basis.log_div_term"]
        assert [name for name, _ in model.named_parameters() if name.endswith("log_div_term")] == [
            "mass_basis.log_div_term"
        ]
        assert model.mass_basis.log_div_term not in set(model.encoder.parameters())
        assert all(
            model.mass_basis.log_div_term not in set(decoder.parameters()) for decoder in model.decoders.values()
        )

    def test_first_decoder_position_points_at_precursor_pseudo_peaks(self, tiny_model_kwargs, create_test_batch):
        model = AlphaNovo(
            **{**tiny_model_kwargs, "encoder_use_precursor_pseudo_peak": True, "encoder_pseudo_peak_charge2": True}
        )
        batch = create_test_batch(batch_size=2, n_peaks=10)

        encoder_output = model.encoder(batch["spectra"], precursors=batch["precursors"], mass_basis=model.mass_basis)
        decoder_output = model.decoders["n_to_c"](
            batch["gt_tokens"],
            batch["precursors"],
            encoder_output.last_hidden_state,
            encoder_output.attention_mask,
            encoder_output.encoder_mz,
            mass_basis=model.mass_basis,
            return_aux_cache=True,
        )

        coordinates_first = decoder_output.aux.cross_query_coordinates[:, 0]
        pseudo_peak_keys = peak_key_coordinates(encoder_output.encoder_mz[:, 1:3])
        torch.testing.assert_close(coordinates_first[:, 2], pseudo_peak_keys[:, 0, 0])
        torch.testing.assert_close(coordinates_first[:, 3], pseudo_peak_keys[:, 1, 1])

    def test_overfit_tiny_batch(self, tiny_model_kwargs, mock_trainer, create_test_batch):
        torch.manual_seed(42)
        model = AlphaNovo(**{**tiny_model_kwargs, "max_length": 50})
        model._trainer = mock_trainer

        batch = create_test_batch(batch_size=2, n_peaks=10)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

        initial_loss = None
        final_loss = None
        for step in range(30):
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


@pytest.mark.parametrize("repeats", [1, 1024])
def test_query_layout_includes_precursors_and_omits_padding(repeats):
    tokens = torch.tensor([[2, 3, 0, 0], [4, 0, 0, 0]]).repeat(repeats, 1)
    queries = PackedQueries.from_tokens(tokens, padding_idx=0, compact=True)
    assert queries.max_seqlen == 3
    assert queries.cu_seqlens.dtype == torch.int32
    assert queries.cu_seqlens.diff().tolist() == [3, 2] * repeats
    assert queries.indices[:5].tolist() == [0, 1, 2, 5, 6]
    if repeats == 1:
        assert queries.inverse is None
    else:
        assert queries.inverse[:10].tolist() == [0, 1, 2, -1, -1, 3, 4, -1, -1, -1]
        assert torch.equal(queries.inverse[queries.indices], torch.arange(5 * repeats))


def test_only_compact_queries_require_right_padding():
    tokens = torch.tensor([[1, 0, 3]])
    queries = PackedQueries.from_tokens(tokens, padding_idx=0, compact=False)
    assert queries.indices.tolist() == [0, 1, 3]
    with pytest.raises(ValueError, match="right-padded"):
        PackedQueries.from_tokens(tokens, padding_idx=0, compact=True)


def test_shared_query_layout_rejects_different_masks():
    with pytest.raises(ValueError, match="identical"):
        PackedQueries.from_tokens(
            torch.tensor([[1, 2, 0]]), 0, compact=True, other_directions=[torch.tensor([[2, 0, 0]])]
        )


def test_packed_memory_views_share_storage_and_keep_separate_gradients():
    indices = torch.tensor([0, 1, 3])
    source = torch.rand(3, 5, requires_grad=True)
    padded = torch.zeros(4, 5).index_copy(0, indices, source).view(2, 2, 5)
    cast = source.detach().bfloat16()
    packed = PackedEncoderOutput(
        memory_packed=source,
        cu_seqlens_k=torch.tensor([0, 2, 3], dtype=torch.int32),
        max_seqlen_k=2,
        seq_len_k=2,
        indices_k=indices,
        mz_k_packed=torch.rand(3),
        projection_bf16=cast,
    )
    with pytest.raises(ValueError, match="Padded memory"):
        packed.auxiliary_memory(padded[:, :1])
    memory = packed.auxiliary_memory(padded)
    k, v = packed.projection_input(), packed.projection_input()
    assert memory.data_ptr() == padded.data_ptr()
    assert k.data_ptr() == v.data_ptr() == cast.data_ptr()
    # Summing the two branches in BF16 would lose the smaller derivative.
    loss = memory.sum() + k.float().sum() * 512 + v.float().sum()
    grad, padded_grad = torch.autograd.grad(loss, (source, padded), allow_unused=True)
    assert padded_grad is None
    torch.testing.assert_close(grad, torch.full_like(source, 514), rtol=0, atol=0)
