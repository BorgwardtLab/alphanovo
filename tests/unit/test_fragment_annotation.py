"""Tests for the open-set fragment annotation head and target mapping."""

from unittest.mock import MagicMock, patch

import pytest
import torch
from alphabase.peptide.fragment import FRAGMENT_TYPES
from torch import nn

from alphanovo.model.losses.fragment_annotation import (
    C_TERM_ION_CLASSES,
    ION_FAMILIES,
    N_TERM_ION_CLASSES,
    RETRIEVAL_GROUP_NAMES,
    FragmentAnnotationHead,
    FragmentRetrievalInputs,
    _map_fragment_charges,
    _map_fragment_types,
    build_fragment_annotation_targets,
)
from alphanovo.model.rope import (
    MassBasis,
    aggregate_grouped_head_scores,
    apply_multislope_cross_attn_rope,
    apply_rope_split,
    build_cross_attn_head_group_ids,
    build_retrieval_group_head_mask,
    negate_rope,
)


@pytest.fixture
def head():
    return FragmentAnnotationHead(dim_model=16, open_set_margin=0.0)


class TestMapFragmentTypes:
    def test_label_mapping(self):
        raw = torch.tensor([97, 98, 99, 120, 121, 122, 255, -100])
        mapped = _map_fragment_types(raw)
        expected = torch.tensor([0, 1, 2, 3, 4, 5, -100, -100])
        assert torch.equal(mapped, expected)


class TestMapFragmentCharges:
    def test_charge_mapping(self):
        raw = torch.tensor([1, 2, 255, -100])
        mapped = _map_fragment_charges(raw)
        expected = torch.tensor([0, 1, -100, -100])
        assert torch.equal(mapped, expected)


class TestBuildFragmentAnnotationTargets:
    def test_only_supervises_labeled_one_plus_and_two_plus(self):
        raw_types = torch.tensor([[98, 121, 255, -100]])
        raw_charges = torch.tensor([[1, 2, 255, -100]])

        ion_targets, charge_targets, labeled_mask, open_set_mask = build_fragment_annotation_targets(
            raw_types,
            raw_charges,
        )

        assert torch.equal(ion_targets, torch.tensor([[1, 4, -100, -100]]))
        assert torch.equal(charge_targets, torch.tensor([[0, 1, -100, -100]]))
        assert torch.equal(labeled_mask, torch.tensor([[True, True, False, False]]))
        assert torch.equal(open_set_mask, torch.tensor([[False, False, True, False]]))


class TestFragmentAnnotationHead:
    def test_output_scalars_with_grad(self, head):
        embeds = torch.randn(2, 10, 16, requires_grad=True)
        raw_types = torch.full((2, 10), 255, dtype=torch.long)
        raw_charges = torch.full((2, 10), 255, dtype=torch.long)
        raw_types[:, :3] = 98
        raw_charges[:, :3] = 1
        raw_types[:, 3:6] = 121
        raw_charges[:, 3:6] = 2

        losses, _ = head(embeds, raw_types, raw_charges)

        assert set(losses) == {"fragment_ion", "fragment_charge", "fragment_open_set"}
        total = sum(losses.values())
        assert total.dim() == 0
        assert total.requires_grad
        total.backward()
        assert embeds.grad is not None

    def test_padding_ignored(self, head):
        embeds = torch.randn(1, 5, 16)
        raw_types = torch.tensor([[98, 121, -100, -100, -100]])
        raw_charges = torch.tensor([[1, 2, -100, -100, -100]])

        losses_with_padding, _ = head(embeds, raw_types, raw_charges)
        losses_no_padding, _ = head(embeds[:, :2], raw_types[:, :2], raw_charges[:, :2])

        for key in losses_with_padding:
            assert torch.allclose(losses_with_padding[key], losses_no_padding[key], atol=1e-5)

    def test_open_set_loss_uses_spectrum_local_pairs_only(self, head):
        logits = torch.tensor([[2.0, 0.0], [0.0, 3.0]])
        labeled_mask = torch.tensor([[True, False], [False, False]])
        open_set_mask = torch.tensor([[False, False], [False, True]])
        lab_max = int(labeled_mask.sum(dim=1).max())
        unl_max = int(open_set_mask.sum(dim=1).max())

        loss = head._open_set_ranking_loss(logits, labeled_mask, open_set_mask, lab_max, unl_max)

        assert torch.isclose(loss, torch.tensor(0.0))

    def test_emits_expected_metric_keys(self, head):
        embeds = torch.randn(1, 4, 16)
        raw_types = torch.tensor([[98, 121, 255, -100]])
        raw_charges = torch.tensor([[1, 2, 255, -100]])

        _, metrics = head(embeds, raw_types, raw_charges)

        assert set(metrics) == {
            "ion_accuracy",
            "charge_accuracy",
            "open_set_support_gap",
        }
        assert all(torch.isfinite(value) for value in metrics.values())


class TestBuildGroupPriors:
    def test_priors_aggregate_by_direction_not_fixed_slice(self, head):
        torch.manual_seed(0)
        ion_logits = torch.randn(2, 4, len(ION_FAMILIES))
        charge_logits = torch.randn(2, 4, 2)

        priors = head._build_group_priors(ion_logits, charge_logits)

        ion_log_probs = torch.log_softmax(ion_logits, dim=-1)
        charge_log_probs = torch.log_softmax(charge_logits, dim=-1)
        nterm_prior = torch.logsumexp(ion_log_probs[..., N_TERM_ION_CLASSES], dim=-1)
        cterm_prior = torch.logsumexp(ion_log_probs[..., C_TERM_ION_CLASSES], dim=-1)
        expected = torch.stack(
            (
                nterm_prior + charge_log_probs[..., 0],
                nterm_prior + charge_log_probs[..., 1],
                cterm_prior + charge_log_probs[..., 0],
                cterm_prior + charge_log_probs[..., 1],
            ),
            dim=-1,
        )

        assert priors.shape == (2, 4, len(RETRIEVAL_GROUP_NAMES))
        assert torch.allclose(priors, expected)

    def test_nterm_prior_excludes_cterm_mass(self, head):
        """A peak that is purely C-terminal must not leak probability into the N-term prior."""
        cterm_family = next(fam for fam in ION_FAMILIES if FRAGMENT_TYPES[fam].direction_id == -1)
        cterm_class = ION_FAMILIES.index(cterm_family)

        ion_logits = torch.full((1, 1, len(ION_FAMILIES)), -20.0)
        ion_logits[0, 0, cterm_class] = 20.0
        charge_logits = torch.zeros(1, 1, 2)

        priors = head._build_group_priors(ion_logits, charge_logits)
        nterm_charge1 = priors[0, 0, RETRIEVAL_GROUP_NAMES.index("nterm_charge1")]
        cterm_charge1 = priors[0, 0, RETRIEVAL_GROUP_NAMES.index("cterm_charge1")]

        assert cterm_charge1 > nterm_charge1
        assert nterm_charge1 < -10.0


class TestFragmentRetrieval:
    def test_dual_direction_losses_share_size_read_and_are_averaged(self):
        head = FragmentAnnotationHead(
            dim_model=16,
            open_set_margin=0.0,
            retrieval_enabled=True,
        )
        peak_embeddings = torch.randn(2, 4, 16)
        raw_types = torch.tensor([[98, 121, 255, 255], [98, 121, 255, 255]])
        raw_charges = torch.tensor([[1, 2, 255, 255], [1, 2, 255, 255]])
        forward_inputs = MagicMock(decode_direction="n_to_c")
        reverse_inputs = MagicMock(decode_direction="c_to_n")

        def direction_loss(*, retrieval_inputs, **_kwargs):
            return peak_embeddings.new_tensor(2.0 if retrieval_inputs.decode_direction == "n_to_c" else 4.0)

        with (
            patch.object(head, "_retrieval_sizes", return_value=(3, 2)) as read_sizes,
            patch.object(head, "_fragment_retrieval_loss", side_effect=direction_loss) as retrieval_loss,
        ):
            losses, metrics = head(
                peak_embeddings,
                raw_types,
                raw_charges,
                retrieval_inputs=(forward_inputs, reverse_inputs),
            )

        read_sizes.assert_called_once_with(forward_inputs, raw_types, raw_charges)
        assert retrieval_loss.call_count == 2
        assert torch.equal(losses["fragment_retrieval"], torch.tensor(3.0))
        assert torch.equal(metrics["retrieval_n_to_c"], torch.tensor(2.0))
        assert torch.equal(metrics["retrieval_c_to_n"], torch.tensor(4.0))

    @pytest.mark.parametrize(
        ("decode_direction", "expected_nterm_candidate", "expected_cterm_candidate"),
        [("n_to_c", 0, 3), ("c_to_n", 1, 2)],
    )
    def test_positive_fragment_numbers_follow_decoded_terminus(
        self,
        head,
        decode_direction,
        expected_nterm_candidate,
        expected_cterm_candidate,
    ):
        cand_types = torch.tensor([[98, 98, 121, 121]])
        cand_charges = torch.ones_like(cand_types)
        cand_numbers = torch.tensor([[1, 4, 1, 4]])

        positive_masks, supervised = head._retrieval_positive_masks(
            cand_types,
            cand_charges,
            cand_numbers,
            residue_counts=torch.tensor([5]),
            max_cleavage_steps=4,
            decode_direction=decode_direction,
        )

        nterm_group = RETRIEVAL_GROUP_NAMES.index("nterm_charge1")
        cterm_group = RETRIEVAL_GROUP_NAMES.index("cterm_charge1")
        assert positive_masks[0, 0, expected_nterm_candidate, nterm_group]
        assert positive_masks[0, 0, expected_cterm_candidate, cterm_group]
        assert supervised[0, 0, nterm_group]
        assert supervised[0, 0, cterm_group]

    # TODO: Extract focused fixtures/helpers so the PLR0915 suppression can be removed.
    def test_fragment_retrieval_matches_naive_loop(self):  # noqa: PLR0915
        class DummyDecoderLayer(nn.Module):
            def __init__(self, dim_model: int, n_head: int) -> None:
                super().__init__()
                self.n_head = n_head
                self.head_dim = dim_model // n_head
                self.cross_attn_geometry_mode = "parity"
                self.cross_q = nn.Linear(dim_model, dim_model, bias=False)
                self.cross_k = nn.Linear(dim_model, dim_model, bias=False)
                self.register_buffer(
                    "retrieval_group_head_mask",
                    build_retrieval_group_head_mask(n_head, "parity"),
                    persistent=False,
                )
                self.register_buffer("cross_attn_head_group_ids", torch.empty(0, dtype=torch.long), persistent=False)
                with torch.no_grad():
                    self.cross_q.weight.copy_(torch.eye(dim_model))
                    self.cross_k.weight.copy_(torch.eye(dim_model))

        # TODO: Break the naive reference implementation into helpers so the PLR0915 suppression can be removed.
        def naive_retrieval_loss(  # noqa: PLR0915
            head: FragmentAnnotationHead,
            *,
            ion_logits: torch.Tensor,
            charge_logits: torch.Tensor,
            raw_types: torch.Tensor,
            raw_charges: torch.Tensor,
            retrieval_inputs: FragmentRetrievalInputs,
        ) -> torch.Tensor:
            raw_numbers = retrieval_inputs.fragment_numbers
            cross_tgt = retrieval_inputs.cross_tgt
            peak_memory = retrieval_inputs.memory[:, retrieval_inputs.peak_token_start_idx :]
            peak_mask = retrieval_inputs.memory_padding_mask[:, retrieval_inputs.peak_token_start_idx :]
            peak_mz = retrieval_inputs.encoder_mz[:, retrieval_inputs.peak_token_start_idx :]

            layer = retrieval_inputs.decoder_layer
            q = layer.cross_q(cross_tgt).view(cross_tgt.shape[0], cross_tgt.shape[1], layer.n_head, layer.head_dim)
            k = layer.cross_k(peak_memory).view(
                peak_memory.shape[0],
                peak_memory.shape[1],
                layer.n_head,
                layer.head_dim,
            )
            rope_q = retrieval_inputs.mass_basis(retrieval_inputs.step_mass)
            rope_q_neg = negate_rope(rope_q)
            rope_k = retrieval_inputs.mass_basis(peak_mz)
            if layer.cross_attn_geometry_mode == "parity":
                q, k = apply_rope_split(q, k, rope_q, rope_q_neg, rope_k_pos=rope_k)
            else:
                rope_k_charge2 = retrieval_inputs.mass_basis(2.0 * peak_mz)
                q, k = apply_multislope_cross_attn_rope(
                    q,
                    k,
                    rope_q,
                    rope_q_neg,
                    rope_k,
                    rope_k_charge2,
                    layer.cross_attn_head_group_ids,
                )

            prior_scores = head._build_group_priors(ion_logits, charge_logits)
            loss_terms: list[torch.Tensor] = []

            for batch_idx in range(cross_tgt.shape[0]):
                residue_mask = (
                    (retrieval_inputs.gt_tokens[batch_idx] != retrieval_inputs.padding_idx)
                    & (retrieval_inputs.gt_tokens[batch_idx] != retrieval_inputs.cls_idx)
                    & (retrieval_inputs.gt_tokens[batch_idx] != retrieval_inputs.eos_idx)
                )
                residue_count = int(residue_mask.sum().item())
                if residue_count <= 1:
                    continue

                query_positions = torch.arange(2, residue_count + 1, device=cross_tgt.device)
                cleavage_steps = torch.arange(1, residue_count, device=cross_tgt.device)

                annotated_peak_mask = (
                    ~peak_mask[batch_idx]
                    & (raw_types[batch_idx] != -100)
                    & (raw_charges[batch_idx] != -100)
                    & (raw_numbers[batch_idx] != -100)
                    & (raw_types[batch_idx] != 255)
                    & (raw_charges[batch_idx] != 255)
                    & (raw_numbers[batch_idx] != 255)
                )
                candidate_idx = annotated_peak_mask.nonzero(as_tuple=False).squeeze(-1)
                if candidate_idx.numel() == 0:
                    continue

                q_spec = q[batch_idx, query_positions]
                k_spec = k[batch_idx, candidate_idx]
                head_scores = torch.einsum("qhd,phd->qph", q_spec, k_spec) / (layer.head_dim**0.5)
                content_scores = aggregate_grouped_head_scores(head_scores, layer.retrieval_group_head_mask)

                prior_spec = prior_scores[batch_idx, candidate_idx]
                group_scores = (
                    content_scores + head.retrieval_prior_scale * prior_spec.unsqueeze(0)
                ) / head.retrieval_temperature

                cand_types = raw_types[batch_idx, candidate_idx]
                cand_charges = raw_charges[batch_idx, candidate_idx]
                cand_numbers = raw_numbers[batch_idx, candidate_idx]
                nterm_mask = (cand_types == 97) | (cand_types == 98) | (cand_types == 99)
                cterm_mask = (cand_types == 120) | (cand_types == 121) | (cand_types == 122)

                step_match = cand_numbers.unsqueeze(0) == cleavage_steps.unsqueeze(1)
                complement_match = cand_numbers.unsqueeze(0) == (residue_count - cleavage_steps).unsqueeze(1)
                positive_masks = torch.stack(
                    (
                        step_match & nterm_mask.unsqueeze(0) & (cand_charges.unsqueeze(0) == 1),
                        step_match & nterm_mask.unsqueeze(0) & (cand_charges.unsqueeze(0) == 2),
                        complement_match & cterm_mask.unsqueeze(0) & (cand_charges.unsqueeze(0) == 1),
                        complement_match & cterm_mask.unsqueeze(0) & (cand_charges.unsqueeze(0) == 2),
                    ),
                    dim=-1,
                )

                for group_idx in range(len(RETRIEVAL_GROUP_NAMES)):
                    pos_mask = positive_masks[:, :, group_idx]
                    supervised_queries = pos_mask.any(dim=1)
                    if not supervised_queries.any():
                        continue

                    scores = group_scores[:, :, group_idx]
                    pos_scores = scores.masked_fill(~pos_mask, float("-inf"))
                    pos_lse = torch.logsumexp(pos_scores, dim=1)
                    denom_lse = torch.logsumexp(scores, dim=1)
                    loss_terms.append((-(pos_lse - denom_lse))[supervised_queries])

            if loss_terms:
                return torch.cat(loss_terms).mean()
            return head._zero_like(cross_tgt, peak_memory)

        torch.manual_seed(0)
        dim_model = 8
        n_head = 2
        batch_size = 2
        n_peaks = 5
        prefix_tokens = 1
        token_length = 6

        head = FragmentAnnotationHead(
            dim_model=dim_model,
            retrieval_enabled=True,
            retrieval_temperature=1.0,
            retrieval_prior_scale=0.5,
        )
        layer = DummyDecoderLayer(dim_model=dim_model, n_head=n_head)
        mass_basis = MassBasis(dim_model // n_head)

        peak_embeddings = torch.randn(batch_size, n_peaks, dim_model)
        memory = torch.randn(batch_size, prefix_tokens + n_peaks, dim_model)
        memory[:, prefix_tokens:] = peak_embeddings
        cross_tgt = torch.randn(batch_size, token_length + 1, dim_model)
        step_mass = torch.rand(batch_size, token_length + 1) * 1000.0
        encoder_mz = torch.rand(batch_size, prefix_tokens + n_peaks) * 1000.0
        memory_padding_mask = torch.zeros(batch_size, prefix_tokens + n_peaks, dtype=torch.bool)
        gt_tokens = torch.tensor(
            [
                [1, 10, 11, 12, 2, 0],
                [1, 13, 14, 2, 0, 0],
            ],
            dtype=torch.long,
        )
        raw_types = torch.tensor(
            [
                [98, 98, 121, 121, 255],
                [98, 121, 255, 255, 255],
            ],
            dtype=torch.long,
        )
        raw_charges = torch.tensor(
            [
                [1, 2, 1, 2, 255],
                [1, 1, 255, 255, 255],
            ],
            dtype=torch.long,
        )
        raw_numbers = torch.tensor(
            [
                [1, 1, 2, 2, 255],
                [1, 1, 255, 255, 255],
            ],
            dtype=torch.long,
        )

        retrieval_inputs = FragmentRetrievalInputs(
            cross_tgt=cross_tgt,
            memory=memory,
            step_mass=step_mass,
            memory_padding_mask=memory_padding_mask,
            encoder_mz=encoder_mz,
            fragment_numbers=raw_numbers,
            gt_tokens=gt_tokens,
            decoder_layer=layer,
            mass_basis=mass_basis,
            peak_token_start_idx=prefix_tokens,
            padding_idx=0,
            cls_idx=1,
            eos_idx=2,
        )

        features = head.trunk(peak_embeddings)
        ion_logits = head.ion_head(features)
        charge_logits = head.charge_head(features)

        vectorized_loss = head._fragment_retrieval_loss(
            ion_logits=ion_logits,
            charge_logits=charge_logits,
            raw_types=raw_types,
            raw_charges=raw_charges,
            retrieval_inputs=retrieval_inputs,
            retrieval_sizes=head._retrieval_sizes(retrieval_inputs, raw_types, raw_charges),
        )
        naive_loss = naive_retrieval_loss(
            head,
            ion_logits=ion_logits,
            charge_logits=charge_logits,
            raw_types=raw_types,
            raw_charges=raw_charges,
            retrieval_inputs=retrieval_inputs,
        )

        assert torch.allclose(vectorized_loss, naive_loss, atol=1e-6)

    @pytest.mark.parametrize("geometry", ["parity", "multislope"])
    def test_fragment_retrieval_accepts_bf16_cached_decoder_states(self, geometry):
        class DummyDecoderLayer(nn.Module):
            def __init__(self, dim_model: int, n_head: int) -> None:
                super().__init__()
                self.n_head = n_head
                self.head_dim = dim_model // n_head
                self.cross_attn_geometry_mode = geometry
                self.cross_q = nn.Linear(dim_model, dim_model, bias=False)
                self.cross_k = nn.Linear(dim_model, dim_model, bias=False)
                self.register_buffer(
                    "retrieval_group_head_mask",
                    build_retrieval_group_head_mask(n_head, geometry),
                    persistent=False,
                )
                head_group_ids = (
                    build_cross_attn_head_group_ids(n_head)
                    if geometry == "multislope"
                    else torch.empty(0, dtype=torch.long)
                )
                self.register_buffer("cross_attn_head_group_ids", head_group_ids, persistent=False)

        dim_model = 8
        n_head = 4
        prefix_tokens = 1
        n_peaks = 4
        token_length = 4

        head = FragmentAnnotationHead(
            dim_model=dim_model,
            retrieval_enabled=True,
            retrieval_temperature=1.0,
            retrieval_prior_scale=0.5,
        )
        layer = DummyDecoderLayer(dim_model=dim_model, n_head=n_head)
        mass_basis = MassBasis(dim_model // n_head)

        peak_embeddings = torch.randn(1, n_peaks, dim_model)
        memory = torch.randn(1, prefix_tokens + n_peaks, dim_model).to(torch.bfloat16)
        memory[:, prefix_tokens:] = peak_embeddings.to(torch.bfloat16)
        cross_tgt = torch.randn(1, token_length + 1, dim_model).to(torch.bfloat16)
        step_mass = (torch.rand(1, token_length + 1) * 1000.0).to(torch.bfloat16)
        encoder_mz = (torch.rand(1, prefix_tokens + n_peaks) * 1000.0).to(torch.bfloat16)
        memory_padding_mask = torch.zeros(1, prefix_tokens + n_peaks, dtype=torch.bool)
        gt_tokens = torch.tensor([[1, 10, 11, 2]], dtype=torch.long)
        raw_types = torch.tensor([[98, 121, 255, 255]], dtype=torch.long)
        raw_charges = torch.tensor([[1, 1, 255, 255]], dtype=torch.long)
        raw_numbers = torch.tensor([[1, 1, 255, 255]], dtype=torch.long)

        retrieval_inputs = FragmentRetrievalInputs(
            cross_tgt=cross_tgt,
            memory=memory,
            step_mass=step_mass,
            memory_padding_mask=memory_padding_mask,
            encoder_mz=encoder_mz,
            fragment_numbers=raw_numbers,
            gt_tokens=gt_tokens,
            decoder_layer=layer,
            mass_basis=mass_basis,
            peak_token_start_idx=prefix_tokens,
            padding_idx=0,
            cls_idx=1,
            eos_idx=2,
        )

        features = head.trunk(peak_embeddings)
        ion_logits = head.ion_head(features)
        charge_logits = head.charge_head(features)
        loss = head._fragment_retrieval_loss(
            ion_logits=ion_logits,
            charge_logits=charge_logits,
            raw_types=raw_types,
            raw_charges=raw_charges,
            retrieval_inputs=retrieval_inputs,
            retrieval_sizes=head._retrieval_sizes(retrieval_inputs, raw_types, raw_charges),
        )

        assert torch.isfinite(loss)
        assert loss.item() > 0


class TestBagOfPositivesLoss:
    def test_all_unsupervised_stays_finite_and_grad_safe(self):
        """Pinning the torch.where rewrite: an all-unsupervised batch must not raise 0 * inf -> NaN.

        A naive ``masked_fill`` + weighted-mean reduction produces
        ``logsumexp(all -inf) == -inf`` for every unsupervised row, so
        ``per_query_loss`` becomes ``+inf`` and ``+inf * weight(=0) == nan``. The
        ``torch.where`` guard must zero those rows out before the reduction.
        """
        group_scores = torch.randn(2, 3, 4, 4, requires_grad=True)
        positive_masks = torch.zeros(2, 3, 4, 4, dtype=torch.bool)
        supervised = torch.zeros(2, 3, 4, dtype=torch.bool)

        loss = FragmentAnnotationHead._bag_of_positives_loss(group_scores, positive_masks, supervised)

        assert torch.isfinite(loss)
        assert loss.item() == 0.0

        loss.backward()

        assert group_scores.grad is not None
        assert torch.isfinite(group_scores.grad).all()
        assert torch.equal(group_scores.grad, torch.zeros_like(group_scores.grad))

    def test_mixed_supervised_rows_match_manual_logsumexp_mean(self):
        """With some supervised and some unsupervised queries, only supervised rows contribute."""
        group_scores = torch.tensor(
            [
                [
                    [[1.0], [2.0], [3.0]],
                    [[0.5], [-0.5], [1.5]],
                ],
                [
                    [[2.0], [0.0], [-1.0]],
                    [[1.0], [1.0], [1.0]],
                ],
            ]
        )
        positive_masks = torch.tensor(
            [
                [
                    [[True], [False], [False]],
                    [[False], [True], [False]],
                ],
                [
                    [[False], [False], [True]],
                    [[True], [True], [False]],
                ],
            ]
        )
        supervised = torch.tensor(
            [
                [[True], [False]],
                [[True], [True]],
            ]
        )

        loss = FragmentAnnotationHead._bag_of_positives_loss(group_scores, positive_masks, supervised)

        per_query_losses = []
        for batch_idx, query_idx in [(0, 0), (1, 0), (1, 1)]:
            candidate_scores = group_scores[batch_idx, query_idx, :, 0]
            positive_scores = candidate_scores[positive_masks[batch_idx, query_idx, :, 0]]
            per_query_losses.append(torch.logsumexp(candidate_scores, dim=0) - torch.logsumexp(positive_scores, dim=0))
        expected = torch.stack(per_query_losses).mean()

        assert torch.allclose(loss, expected)
