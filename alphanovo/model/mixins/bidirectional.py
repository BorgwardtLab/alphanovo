"""Mixin implementing the joint bidirectional decoding protocol."""

from pathlib import Path
from typing import Any, Literal

import torch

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
        """Encode spectra once and decode them in both directions."""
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
        return outputs

    @staticmethod
    def _top1_prediction_and_confidence(output: InferenceOutput) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract one decoder's top-ranked prediction and score."""
        if output.prediction is None or output.conf is None:
            raise RuntimeError("Bidirectional fusion requires predictions and confidence scores from both decoders.")
        if output.prediction.dim() == 2 and output.conf.dim() == 1:
            return output.prediction, output.conf
        if output.prediction.dim() == 3 and output.conf.dim() == 2:
            return output.prediction[:, 0], output.conf[:, 0]
        raise ValueError(
            "Expected prediction/confidence shapes (B, L)/(B,) or (B, N, L)/(B, N), "
            f"got {tuple(output.prediction.shape)} and {tuple(output.conf.shape)}."
        )

    def _fuse_direction_outputs(
        self,
        outputs: dict[DecodeDirection, InferenceOutput],
    ) -> InferenceOutput:
        """Select each spectrum's higher-scoring decoder top-1 prediction."""
        n_output = outputs["n_to_c"]
        c_output = outputs["c_to_n"]
        n_prediction, n_confidence = self._top1_prediction_and_confidence(n_output)
        c_prediction, c_confidence = self._top1_prediction_and_confidence(c_output)
        max_length = max(n_prediction.size(-1), c_prediction.size(-1))
        n_prediction = self.alphabet.pad_to_length(n_prediction, max_length)
        c_prediction = self.alphabet.pad_to_length(c_prediction, max_length)

        choose_n_to_c = n_confidence >= c_confidence
        return InferenceOutput(
            prediction=torch.where(choose_n_to_c.unsqueeze(-1), n_prediction, c_prediction),
            conf=torch.where(choose_n_to_c, n_confidence, c_confidence),
            spec_idx=n_output.spec_idx,
            gt_tokens=n_output.gt_tokens,
            precursors=n_output.precursors,
            isolation_windows=n_output.isolation_windows,
            gen_config=n_output.gen_config,
        )

    def inference_step(
        self,
        batch: BatchDict,
        *,
        prediction_method: Literal["greedy", "constrained"] = "greedy",
    ) -> InferenceOutput:
        """Decode in both directions and return the higher-scoring top-1 per spectrum.

        Both decoders reuse one spectrum-encoder pass. Each direction computes its
        existing confidence score independently. Ties select the N-to-C direction.

        Parameters
        ----------
        batch : BatchDict
            Batched spectra, precursors, spectrum indices, and optional targets.
        prediction_method : {"greedy", "constrained"}, optional
            Decoding strategy used independently by both decoders.

        Returns
        -------
        InferenceOutput
            Canonical top-1 predictions and their winning confidence scores.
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
