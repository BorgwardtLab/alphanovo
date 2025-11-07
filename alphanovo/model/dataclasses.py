"""Dataclasses for the de novo peptide sequencing model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import torch
from transformers.cache_utils import EncoderDecoderCache
from transformers.utils import ModelOutput

from alphanovo.tokenizers import Alphabet


@dataclass
class ForwardOutput(ModelOutput):
    logits: torch.Tensor
    attention_mask: torch.Tensor | None = None
    past_key_values: EncoderDecoderCache | None = None


@dataclass
class InferenceOutput(ModelOutput):
    logits: torch.Tensor | None = None
    conf: torch.Tensor | None = None
    prediction: torch.Tensor | None = None
    spec_idx: torch.Tensor | None = None
    generate_prediction: dict[str, Any] | None = None
    gt_tokens: torch.Tensor | None = None
    precursors: torch.Tensor | None = None
    scores_available: bool | None = None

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
            generate_prediction=self.generate_prediction,
            gt_tokens=_cpu(self.gt_tokens),
            precursors=_cpu(self.precursors),
            scores_available=self.scores_available,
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

        max_seq_len = max(tensor.size(-1) for tensor in present)

        # Pad each tensor to max_seq_len using alphabet.pad_to_length
        # This works for 1D, 2D, and 3D tensors
        padded_tensors = [alphabet.pad_to_length(tensor, max_seq_len) for tensor in present]

        # Concatenate along batch dimension (dim=0)
        return torch.cat(padded_tensors, dim=0)

    @staticmethod
    def _validate_scores_available(outputs_cpu: list[InferenceOutput]) -> bool:
        """Validate that scores_available is consistent across all outputs.

        Parameters
        ----------
        outputs_cpu : list[InferenceOutput]
            List of InferenceOutput instances to validate.

        Returns
        -------
        bool
            The scores_available value (must be the same for all outputs).

        Raises
        ------
        ValueError
            If scores_available is not available for all outputs or differs between outputs.
        """
        scores_available_vals = [o.scores_available for o in outputs_cpu]
        if not all(v is not None for v in scores_available_vals):
            raise ValueError("scores_available must be set for all InferenceOutput instances; cannot concatenate.")
        if len(set(scores_available_vals)) > 1:
            raise ValueError("scores_available differs between InferenceOutput instances; cannot concatenate.")
        return scores_available_vals[0]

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
            If outputs is None or empty, if generate_prediction configs differ
            between outputs, if confidence tensors have inconsistent shapes, or
            if scores_available differs between outputs.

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

        configs = [o.generate_prediction for o in outputs_cpu if o.generate_prediction is not None]
        if len(configs) > 1 and any(cfg != configs[0] for cfg in configs[1:]):
            raise ValueError("gen_config differs between InferenceOutput instances.")
        merged_config = configs[0] if len(configs) > 0 else None

        pred_vals = [o.prediction for o in outputs_cpu if o.prediction is not None]
        if len(pred_vals) > 0 and pred_vals[0].dim() == 3:
            prediction = InferenceOutput._gather_attribute_unequal_shape(outputs_cpu, alphabet, "prediction")
        else:
            prediction = InferenceOutput._gather_attribute(outputs_cpu, "prediction")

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

        # Handle scores_available: validate that all outputs have the same value
        scores_available = InferenceOutput._validate_scores_available(outputs_cpu)

        return InferenceOutput(
            logits=InferenceOutput._gather_attribute(outputs_cpu, "logits"),
            conf=conf,
            prediction=prediction,
            spec_idx=InferenceOutput._gather_attribute(outputs_cpu, "spec_idx"),
            generate_prediction=merged_config,
            gt_tokens=InferenceOutput._gather_attribute_unequal_shape(outputs_cpu, alphabet, "gt_tokens"),
            precursors=InferenceOutput._gather_attribute(outputs_cpu, "precursors"),
            scores_available=scores_available,
        )

    def to_df(self) -> pd.DataFrame:
        if self.prediction is None and self.logits is None:
            raise ValueError("prediction and logits are not available.")

        # Determine length from available prediction
        length = (self.prediction if self.prediction is not None else self.logits).shape[0]

        # Helper function to convert attributes to lists
        def to_list_or_none(attr: str) -> list[Any]:
            val = getattr(self, attr)
            return val.tolist() if val is not None else [None] * length

        gt_tokens = to_list_or_none("gt_tokens")
        prediction = to_list_or_none("prediction")
        # Handle conf: can be 1D or 2D
        if self.conf is not None:
            if self.conf.dim() == 2:
                # 2D: flatten to list of lists
                conf = self.conf.tolist()
            else:
                # 1D: convert to list
                conf = self.conf.tolist()
        else:
            conf = [None] * length
        spec_idx = to_list_or_none("spec_idx")

        # Handle precursors specially since we need to slice columns
        if self.precursors is not None:
            prec_charge = self.precursors[:, 1].tolist()
            prec_mz = self.precursors[:, 2].tolist()
        else:
            prec_charge = [None] * length
            prec_mz = [None] * length

        return pd.DataFrame(
            {
                "truth": gt_tokens,
                "prec_charge": prec_charge,
                "prec_mz": prec_mz,
                "peptide_prediction": prediction,
                "conf": conf,
                "spec_idx": spec_idx,
            },
        )
