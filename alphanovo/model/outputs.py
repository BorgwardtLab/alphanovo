"""Dataclasses for the de novo peptide sequencing model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import torch
from transformers.utils.generic import ModelOutput

from alphanovo.tokenizers import Alphabet


@dataclass
class InferenceOutput(ModelOutput):
    """Container for batched inference results.

    Attributes
    ----------
    logits : torch.Tensor | None
        Autoregressive decoder logits with shape ``(batch, seq_len, vocab)`` when
        greedy decoding is used.
    conf : torch.Tensor | None
        Confidence or sequence score tensor. This is ``None`` when the decoding
        path does not emit scores (for example, when mocks only provide tokens or
        when a generation backend omits sequence probabilities).
    prediction : torch.Tensor | None
        Predicted token ids. Beam-search outputs keep the beam dimension
        (``batch, num_return_sequences, seq_len``).
    spec_idx : torch.Tensor | None
        Global integer index identifying each spectrum across all loaded HDF
        files. Originates from the ``spec_idx`` column in the HDF
        ``precursor_df``; when that column is unset, the dataset assigns a
        sequential 0-based index over the merged files. Used internally for
        DDP deduplication and as a join key in the predictions DataFrame. Not
        human-readable — use ``build_spectrum_id_mapping`` (in
        ``scripts/inference.py``) to obtain ``"raw_file:scan_number"`` strings.
    gen_config : dict[str, Any] | None
        Hugging Face generation configuration used for constrained decoding.
    gt_tokens : torch.Tensor | None
        Ground-truth token ids for supervised evaluation.
    precursors : torch.Tensor | None
        Precursor information (m/z, charge, mass) aligned with each spectrum.
    beam_margin : torch.Tensor | None
        Beam search margin: log_prob(top1) - log_prob(top2). Higher values indicate
        more confident predictions where the model strongly prefers the top choice.
        Shape ``(batch,)``. Only available when ``num_return_sequences >= 2``.
    beam_entropy : torch.Tensor | None
        Entropy of the beam search score distribution, measuring uncertainty across
        candidate sequences. Lower entropy indicates more confident predictions.
        Shape ``(batch,)``. Only available when ``num_return_sequences >= 2``.
    """

    logits: torch.Tensor | None = None
    conf: torch.Tensor | None = None
    prediction: torch.Tensor | None = None
    spec_idx: torch.Tensor | None = None
    gen_config: dict[str, Any] | None = None
    gt_tokens: torch.Tensor | None = None
    precursors: torch.Tensor | None = None
    beam_margin: torch.Tensor | None = None
    beam_entropy: torch.Tensor | None = None

    def to_cpu(self) -> InferenceOutput:
        def _cpu(x: torch.Tensor | None) -> torch.Tensor | None:
            if x is None:
                return None
            return x.detach().cpu()

        return InferenceOutput(
            logits=_cpu(self.logits),
            conf=_cpu(self.conf),
            prediction=_cpu(self.prediction),
            spec_idx=_cpu(self.spec_idx),
            gen_config=self.gen_config,
            gt_tokens=_cpu(self.gt_tokens),
            precursors=_cpu(self.precursors),
            beam_margin=_cpu(self.beam_margin),
            beam_entropy=_cpu(self.beam_entropy),
        )

    @staticmethod
    def _gather_attribute(outputs_cpu: list[InferenceOutput], attr: str) -> torch.Tensor | None:
        """Helper to gather and concatenate attributes (works for 1D, 2D, etc.)."""
        vals = [getattr(o, attr) for o in outputs_cpu]
        present = [v for v in vals if v is not None]
        if len(present) == 0:
            return None
        if len(present) != len(vals):
            raise ValueError(f"Some outputs have '{attr}' while others don't; cannot concatenate.")
        return torch.cat(present, dim=0)

    @staticmethod
    def _gather_attribute_unequal_shape(
        outputs_cpu: list[InferenceOutput], alphabet: Alphabet, attr: str
    ) -> torch.Tensor | None:
        """Helper to gather and pad sequences with potentially unequal lengths."""
        vals = [getattr(o, attr) for o in outputs_cpu]
        present = [v for v in vals if v is not None]
        if len(present) == 0:
            return None
        if len(present) != len(vals):
            raise ValueError(f"Some outputs have `{attr}` while others don't; cannot concatenate.")

        # Determine which dimension represents sequence length for the given attribute.
        # - For logits tensors of shape (B, L, V), the sequence dimension is -2 (dim=1).
        # - For token tensors (prediction, gt_tokens) of shape (..., L), the sequence
        #   dimension is the last dimension (-1).
        if attr == "logits":
            max_seq_len = max(tensor.size(-2) for tensor in present)
            padded_tensors = []
            for tensor in present:
                if tensor.dim() != 3:
                    raise ValueError(f"Expected 3D logits tensor, got {tensor.dim()}D for attr `{attr}`")
                padded, mask = alphabet.pad_to_length(tensor, max_seq_len, dim=1, return_mask=True)
                padded_tensors.append(padded.masked_fill(mask, 0.0))
        else:
            # Token-like tensors: pad along last dimension using alphabet utility.
            max_seq_len = max(tensor.size(-1) for tensor in present)
            padded_tensors = [alphabet.pad_to_length(tensor, max_seq_len) for tensor in present]

        # Concatenate along batch dimension (dim=0)
        return torch.cat(padded_tensors, dim=0)

    @staticmethod
    def concat(outputs: list[InferenceOutput] | None, alphabet: Alphabet) -> InferenceOutput:
        """Concatenate multiple InferenceOutput instances into a single instance.

        This method combines multiple InferenceOutput instances by concatenating
        their tensor attributes along the batch dimension. All outputs are first
        moved to CPU before concatenation. Sequences with unequal lengths (e.g.,
        predictions, ground truth tokens) are padded to the maximum length using
        the provided alphabet.

        Parameters
        ----------
        outputs : list[InferenceOutput] | None
            List of InferenceOutput instances to concatenate. Must not be None
            or empty.
        alphabet : Alphabet
            Alphabet instance used for padding sequences with unequal lengths.

        Returns
        -------
        InferenceOutput
            A new InferenceOutput instance containing concatenated tensors from
            all input outputs.

        Raises
        ------
        ValueError
            If outputs is None or empty, if gen_config configs differ
            between outputs, or if confidence tensors have inconsistent shapes.

        Notes
        -----
        - All outputs are moved to CPU before concatenation.
        - Prediction tensors are padded to the maximum sequence length if they
          have unequal shapes (3D tensors).
        - Ground truth tokens are always padded to the maximum length.
        - Confidence tensors must have consistent shapes (except batch dimension).
        - The generate_prediction config is merged, and all outputs must have
          the same config if present.
        """
        if outputs is None or len(outputs) == 0:
            raise ValueError("No InferenceOutput instances to concatenate.")

        outputs_cpu = [o.to_cpu() for o in outputs]

        configs = [o.gen_config for o in outputs_cpu if o.gen_config is not None]
        if len(configs) > 1 and any(cfg != configs[0] for cfg in configs[1:]):
            raise ValueError("gen_config differs between InferenceOutput instances.")
        merged_config = configs[0] if len(configs) > 0 else None

        prediction = InferenceOutput._gather_attribute_unequal_shape(outputs_cpu, alphabet, "prediction")

        # Handle confidence scores: can be 1D (greedy) or 2D (beam search)
        # Validate all conf tensors have same shape (except batch dimension)
        conf_vals = [o.conf for o in outputs_cpu if o.conf is not None]
        if len(conf_vals) > 0:
            conf_shapes = [tuple(v.shape[1:]) for v in conf_vals]
            if len(set(conf_shapes)) > 1:
                raise ValueError(
                    f"Confidence tensors have inconsistent shapes: {[v.shape for v in conf_vals]}. "
                    "All confidence tensors must have the same shape except for batch dimension."
                )
            conf = InferenceOutput._gather_attribute(outputs_cpu, "conf")
        else:
            conf = None
        return InferenceOutput(
            logits=InferenceOutput._gather_attribute_unequal_shape(outputs_cpu, alphabet, "logits"),
            conf=conf,
            prediction=prediction,
            spec_idx=InferenceOutput._gather_attribute(outputs_cpu, "spec_idx"),
            gen_config=merged_config,
            gt_tokens=InferenceOutput._gather_attribute_unequal_shape(outputs_cpu, alphabet, "gt_tokens"),
            precursors=InferenceOutput._gather_attribute(outputs_cpu, "precursors"),
            beam_margin=InferenceOutput._gather_attribute(outputs_cpu, "beam_margin"),
            beam_entropy=InferenceOutput._gather_attribute(outputs_cpu, "beam_entropy"),
        )

    def to_df(self) -> pd.DataFrame:
        """Convert inference outputs to a pandas DataFrame.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns:
            - truth: Ground truth tokens (if available)
            - prec_charge: Precursor charge
            - prec_mz: Precursor m/z
            - peptide_prediction: Predicted peptide tokens
            - conf: Confidence scores (1D for greedy, 2D for beam search)
            - spec_idx: Spectrum indices
            - beam_margin: Beam search margin (if available)
            - beam_entropy: Beam search entropy (if available)

        Notes
        -----
        Expects `prediction` to be available. Fields with None values will
        be represented as None in the DataFrame columns.
        """
        data = {
            "truth": self.gt_tokens.tolist() if self.gt_tokens is not None else None,
            "prec_charge": self.precursors[:, 1].tolist() if self.precursors is not None else None,
            "prec_mz": self.precursors[:, 2].tolist() if self.precursors is not None else None,
            "peptide_prediction": self.prediction.tolist() if self.prediction is not None else None,
            "conf": self.conf.tolist() if self.conf is not None else None,
            "spec_idx": self.spec_idx.tolist() if self.spec_idx is not None else None,
            "beam_margin": self.beam_margin.tolist() if self.beam_margin is not None else None,
            "beam_entropy": self.beam_entropy.tolist() if self.beam_entropy is not None else None,
        }

        # Find length from first non-None value, or use empty list if all None
        length = next((len(v) for v in data.values() if v is not None), 0)
        data = {k: v if v is not None else ([None] * length if length > 0 else []) for k, v in data.items()}

        return pd.DataFrame(data) if length > 0 else pd.DataFrame(columns=data.keys())
