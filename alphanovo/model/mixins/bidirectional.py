"""Mixin implementing the joint bidirectional decoding protocol."""

from pathlib import Path
from typing import Any, Literal

import torch
from torch.nn import functional
from transformers.modeling_outputs import BaseModelOutput

from alphanovo.dataset.types import BatchDict
from alphanovo.model.outputs import InferenceOutput
from alphanovo.tokenizers import (
    DECODER_DIRECTIONS,
    DecodeDirection,
    reverse_peptide_token_tensors,
    validate_decode_direction,
)

_CHECKPOINT_DECODER_DIRECTIONS_KEY = "alphanovo_decoder_directions"


class BidirectionalDecodingMixin:
    """Joint bidirectional decoding: directional inference, fusion, diagnostics, checkpoint metadata.

    Must precede ``lightning.pytorch.LightningModule`` in the inheriting class's
    base list so that ``on_save_checkpoint`` overrides Lightning's no-op hook.

    Notes
    -----
    The inheriting class must provide the following attributes:

    - alphabet : Alphabet
        Alphabet object with padding and reversal support.
    - encoder : SpectrumEncoder
        Shared spectrum encoder.
    - decoders : torch.nn.ModuleDict
        Direction-specific decoders keyed by ``DECODER_DIRECTIONS``.
    - num_return_sequences : int
        Number of fused sequences returned per spectrum for beam decoding,
        at most twice the per-direction beam count.
    - gradient_cosine_interval : int | None
        Optimizer-step interval for the gradient-cosine diagnostic.
    - _last_gradient_cosine_step : int | None
        Deduplication marker for the diagnostic.
    - encode_inputs, _get_context, _autoregressive_greedy_decode, _constrained_generation
        Inference helpers (see ``InferenceHelpersMixin``).
    - global_step, log
        Provided by ``LightningModule``.
    """

    def _tokens_for_direction(self, canonical_tokens: torch.Tensor, direction: DecodeDirection) -> torch.Tensor:
        """Convert canonical training targets to one decoder's model order."""
        if direction == "n_to_c":
            return canonical_tokens
        return reverse_peptide_token_tensors(canonical_tokens, self.alphabet)

    def _directional_inference_step(
        self,
        batch: BatchDict,
        *,
        prediction_method: Literal["greedy", "constrained"],
    ) -> dict[DecodeDirection, InferenceOutput]:
        """Encode spectra once, decode them in both directions and score each candidate with the other decoder."""
        context = self._get_context(batch)
        encoder_outputs, encoder_attention_mask, encoder_mz = self.encode_inputs(
            batch["spectra"],
            precursors=batch["precursors"],
            context=context,
            peak_features=batch.get("peak_features"),
        )

        outputs: dict[DecodeDirection, InferenceOutput] = {}
        for direction in DECODER_DIRECTIONS:
            decode_kwargs = {
                "encoder_outputs": encoder_outputs,
                "encoder_attention_mask": encoder_attention_mask,
                "batch": batch,
                "context": context,
                "encoder_mz": encoder_mz,
                "decode_direction": direction,
            }
            if prediction_method == "greedy":
                outputs[direction] = self._autoregressive_greedy_decode(**decode_kwargs)
            elif prediction_method == "constrained":
                outputs[direction] = self._constrained_generation(**decode_kwargs)
            else:
                raise ValueError(f"prediction_method must be 'greedy' or 'constrained', got {prediction_method!r}")
        for direction, other_direction in zip(DECODER_DIRECTIONS, reversed(DECODER_DIRECTIONS), strict=True):
            outputs[direction].other_decoder_conf = self._teacher_forced_confidence(
                outputs[direction].prediction,
                other_direction,
                encoder_outputs=encoder_outputs,
                encoder_attention_mask=encoder_attention_mask,
                encoder_mz=encoder_mz,
                precursors=batch["precursors"],
                context=context,
            )
        return outputs

    def _teacher_forced_confidence(  # noqa: PLR0913
        self,
        prediction: torch.Tensor,
        decode_direction: DecodeDirection,
        *,
        encoder_outputs: BaseModelOutput,
        encoder_attention_mask: torch.Tensor,
        encoder_mz: torch.Tensor,
        precursors: torch.Tensor,
        context: torch.Tensor | None,
    ) -> torch.Tensor:
        """Score finished candidates with one decoder under teacher forcing.

        Parameters
        ----------
        prediction : torch.Tensor
            Canonical N-to-C candidates, shape (B, L) for greedy decoding or
            (B, N, L) with a leading CLS for beam decoding. Padding beyond the
            decoder's ``max_length`` positions is dropped.
        decode_direction : DecodeDirection
            Direction whose decoder scores the candidates.
        encoder_outputs : BaseModelOutput
            Encoder hidden states of the B spectra.
        encoder_attention_mask : torch.Tensor
            Attention mask for the encoder outputs.
        encoder_mz : torch.Tensor
            Encoder m/z values for cross-attention RoPE.
        precursors : torch.Tensor
            Precursor information of the B spectra.
        context : torch.Tensor | None
            Projected context vectors for conditioning.

        Returns
        -------
        torch.Tensor
            Geometric mean of the per-token probabilities the decoder assigns to
            each candidate up to its EOS, shape (B,) or (B, N).
        """
        tokens = prediction.reshape(-1, prediction.size(-1))
        if prediction.dim() == 2:
            tokens = functional.pad(tokens, (1, 0), value=self.alphabet.cls_idx)
        tokens = self._tokens_for_direction(tokens[:, : self.max_length + 1], decode_direction)
        candidates_per_spectrum = tokens.size(0) // precursors.size(0)
        logits = self.decoders[decode_direction](
            tokens,
            precursors.repeat_interleave(candidates_per_spectrum, dim=0),
            encoder_outputs.last_hidden_state.repeat_interleave(candidates_per_spectrum, dim=0),
            encoder_attention_mask.repeat_interleave(candidates_per_spectrum, dim=0),
            encoder_mz.repeat_interleave(candidates_per_spectrum, dim=0),
            context=context.repeat_interleave(candidates_per_spectrum, dim=0) if context is not None else None,
        ).logits
        log_probs = logits[:, :-1].float().log_softmax(dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        scored = tokens != self.alphabet.padding_idx
        scored[:, 0] = False
        mean_log_prob = log_probs.masked_fill(~scored, 0.0).sum(dim=1) / scored.sum(dim=1).clamp_min(1)
        return mean_log_prob.exp().view(prediction.shape[:-1])

    @staticmethod
    def _beams_and_scores(
        output: InferenceOutput,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Normalize one decoder's output to beam form: (B, N, L) predictions, (B, N) scores of
        its own and of the other decoder, and optional (B, N, L) per-token scores."""
        if output.prediction is None or output.conf is None or output.other_decoder_conf is None:
            raise RuntimeError(
                "Bidirectional fusion requires predictions and confidence scores from both decoders for every candidate."
            )
        if output.prediction.dim() == 2 and output.conf.dim() == 1:
            token_scores = output.token_scores.unsqueeze(1) if output.token_scores is not None else None
            return (
                output.prediction.unsqueeze(1),
                output.conf.unsqueeze(1),
                output.other_decoder_conf.unsqueeze(1),
                token_scores,
            )
        if output.prediction.dim() == 3 and output.conf.dim() == 2:
            return output.prediction, output.conf, output.other_decoder_conf, output.token_scores
        raise ValueError(
            "Expected prediction/confidence shapes (B, L)/(B,) or (B, N, L)/(B, N), "
            f"got {tuple(output.prediction.shape)} and {tuple(output.conf.shape)}."
        )

    def _fuse_direction_outputs(
        self,
        outputs: dict[DecodeDirection, InferenceOutput],
    ) -> InferenceOutput:
        """Merge both decoders' candidate pools and keep the sequences both decoders score highest.

        Candidates are ranked by the product of their own decoder's confidence
        and the other decoder's teacher-forced confidence. The precursor-mass
        penalty of 1.0 is subtracted from that product, so penalized candidates
        rank below all others. Greedy (2-D) inputs yield the higher-ranking
        direction's prediction; beam (3-D) inputs yield the
        ``num_return_sequences`` highest-ranking candidates across both
        directions. ``conf`` reports each selected candidate's own-decoder
        confidence and is therefore not sorted.
        """
        n_output = outputs["n_to_c"]
        c_output = outputs["c_to_n"]
        n_prediction, n_confidence, n_other_confidence, n_token_scores = self._beams_and_scores(n_output)
        c_prediction, c_confidence, c_other_confidence, c_token_scores = self._beams_and_scores(c_output)
        max_length = max(n_prediction.size(-1), c_prediction.size(-1))
        n_prediction = self.alphabet.pad_to_length(n_prediction, max_length)
        c_prediction = self.alphabet.pad_to_length(c_prediction, max_length)

        if (n_token_scores is None) != (c_token_scores is None):
            raise ValueError("Bidirectional fusion requires per-token scores from both decoders or neither.")
        pool_token_scores = None
        if n_token_scores is not None and c_token_scores is not None:
            n_token_scores = self.alphabet.pad_to_length(n_token_scores, max_length)
            c_token_scores = self.alphabet.pad_to_length(c_token_scores, max_length)
            pool_token_scores = torch.cat([n_token_scores, c_token_scores], dim=1)

        greedy_inputs = n_output.prediction.dim() == 2 and c_output.prediction.dim() == 2
        num_fused = 1 if greedy_inputs else self.num_return_sequences
        # n_to_c candidates come first so the stable sort resolves ties N-to-C.
        pool_prediction = torch.cat([n_prediction, c_prediction], dim=1)
        pool_confidence = torch.cat([n_confidence, c_confidence], dim=1)
        if num_fused > pool_confidence.size(1):
            raise ValueError(
                f"num_return_sequences={num_fused} exceeds the fused candidate pool of "
                f"{pool_confidence.size(1)} sequences from both decode directions."
            )
        penalty = (pool_confidence <= 0).to(dtype=pool_confidence.dtype)
        pool_other_confidence = torch.cat([n_other_confidence, c_other_confidence], dim=1)
        rank_score = (pool_confidence + penalty) * pool_other_confidence - penalty
        order = rank_score.argsort(dim=1, descending=True, stable=True)[:, :num_fused]
        conf = pool_confidence.gather(1, order)
        prediction = pool_prediction.gather(1, order.unsqueeze(-1).expand(-1, -1, max_length))
        token_scores = (
            pool_token_scores.gather(1, order.unsqueeze(-1).expand(-1, -1, max_length))
            if pool_token_scores is not None
            else None
        )
        # Pool positions >= the n_to_c candidate count belong to c_to_n.
        chosen_direction = (order >= n_confidence.size(1)).long()
        if greedy_inputs:
            prediction = prediction.squeeze(1)
            conf = conf.squeeze(1)
            chosen_direction = chosen_direction.squeeze(1)
            token_scores = token_scores.squeeze(1) if token_scores is not None else None
        return InferenceOutput(
            prediction=prediction,
            conf=conf,
            chosen_direction=chosen_direction,
            spec_idx=n_output.spec_idx,
            gt_tokens=n_output.gt_tokens,
            precursors=n_output.precursors,
            isolation_windows=n_output.isolation_windows,
            gen_config=n_output.gen_config,
            token_scores=token_scores,
        )

    def inference_step(
        self,
        batch: BatchDict,
        *,
        prediction_method: Literal["greedy", "constrained"] = "greedy",
    ) -> InferenceOutput:
        """Decode in both directions and return the merged candidates both decoders score highest.

        Both decoders reuse one spectrum-encoder pass. Each decoder scores its own
        candidates while decoding and the other decoder's candidates under teacher
        forcing; the candidate pools are merged and ranked by the product of both
        scores. Ties select the N-to-C direction.

        Parameters
        ----------
        batch : BatchDict
            Batched spectra, precursors, spectrum indices, and optional targets.
        prediction_method : {"greedy", "constrained"}, optional
            Decoding strategy used independently by both decoders.

        Returns
        -------
        InferenceOutput
            Canonical predictions ranked by the product of both decoders'
            scores, with each prediction's own-decoder confidence: shapes
            (B, L)/(B,) for greedy decoding, or (B, N, L)/(B, N) with
            N = ``num_return_sequences`` for constrained decoding.
            Direction-specific greedy logits remain available only from the
            directional inference method because fused rows may come from
            different decoder coordinate systems.
        """
        return self._fuse_direction_outputs(
            self._directional_inference_step(batch, prediction_method=prediction_method)
        )

    def _log_encoder_gradient_cosine(self, ce_losses: dict[DecodeDirection, torch.Tensor]) -> None:
        """Sample exact encoder-parameter gradient agreement without host synchronization."""
        interval = self.gradient_cosine_interval
        if interval is None:
            return

        step = self.global_step
        if step % interval != 0 or self._last_gradient_cosine_step == step:
            return
        self._last_gradient_cosine_step = step

        parameters = tuple(parameter for parameter in self.encoder.parameters() if parameter.requires_grad)
        forward_grads = torch.autograd.grad(
            ce_losses["n_to_c"],
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        reverse_grads = torch.autograd.grad(
            ce_losses["c_to_n"],
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        gradient_pairs = [
            (forward.float(), reverse.float())
            for forward, reverse in zip(forward_grads, reverse_grads, strict=True)
            if forward is not None and reverse is not None
        ]
        if not gradient_pairs:
            raise RuntimeError("No shared encoder parameters received gradients from both decoder losses.")

        dot = torch.stack([torch.sum(forward * reverse) for forward, reverse in gradient_pairs]).sum()
        forward_norm_sq = torch.stack([torch.sum(forward.square()) for forward, _ in gradient_pairs]).sum()
        reverse_norm_sq = torch.stack([torch.sum(reverse.square()) for _, reverse in gradient_pairs]).sum()
        denominator = torch.sqrt(forward_norm_sq * reverse_norm_sq).clamp_min(torch.finfo(dot.dtype).tiny)
        cosine = dot / denominator
        self.log("train/encoder_gradient_cosine", cosine.detach(), on_step=True, sync_dist=True)

    def validate_checkpoint_decoder_directions(
        self,
        checkpoint: dict[str, Any],
        checkpoint_path: str | Path | None = None,
    ) -> None:
        """Ensure a checkpoint contains both direction-specific decoders.

        Parameters
        ----------
        checkpoint : dict[str, Any]
            Loaded Lightning checkpoint.
        checkpoint_path : str | pathlib.Path | None, optional
            Source path used to make validation errors actionable.

        Raises
        ------
        ValueError
            If the checkpoint does not declare the joint decoder architecture.
        """
        checkpoint_source = f" {str(checkpoint_path)!r}" if checkpoint_path is not None else ""
        checkpoint_directions = checkpoint.get(_CHECKPOINT_DECODER_DIRECTIONS_KEY)
        if checkpoint_directions is None:
            raise ValueError(
                f"Checkpoint{checkpoint_source} has no {_CHECKPOINT_DECODER_DIRECTIONS_KEY!r} metadata and is not "
                "a joint bidirectional AlphaNovo checkpoint. Legacy single-decoder checkpoints cannot be "
                "converted; train a new joint checkpoint."
            )
        checkpoint_directions = tuple(validate_decode_direction(direction) for direction in checkpoint_directions)
        if checkpoint_directions != DECODER_DIRECTIONS:
            raise ValueError(
                f"Checkpoint{checkpoint_source} decoder architecture mismatch: "
                f"{_CHECKPOINT_DECODER_DIRECTIONS_KEY}={checkpoint_directions!r}, expected {DECODER_DIRECTIONS!r}."
            )

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Store immutable joint-decoder metadata outside Lightning hyperparameters.

        Parameters
        ----------
        checkpoint : dict[str, Any]
            Lightning checkpoint being assembled.

        Notes
        -----
        The top-level metadata distinguishes joint bidirectional checkpoints
        from incompatible legacy single-decoder checkpoints.
        """
        checkpoint[_CHECKPOINT_DECODER_DIRECTIONS_KEY] = DECODER_DIRECTIONS
