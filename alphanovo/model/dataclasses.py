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
        )

    @staticmethod
    def _gather_attribute(outputs_cpu: list[InferenceOutput], attr: str) -> torch.Tensor | None:
        """Helper to gather and concatenate a single attribute from outputs."""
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
    def concat(outputs: list[InferenceOutput] | None, alphabet: Alphabet) -> InferenceOutput:
        if outputs is None or len(outputs) == 0:
            raise ValueError("No InferenceOutput instances to concatenate.")

        outputs_cpu = [o.to_cpu() for o in outputs]

        configs = [o.generate_prediction for o in outputs_cpu if o.generate_prediction is not None]
        if len(configs) > 1 and any(cfg != configs[0] for cfg in configs[1:]):
            raise ValueError("gen_config differs between InferenceOutput instances.")
        merged_config = configs[0] if len(configs) > 0 else None

        # Determine if prediction needs padding (3D tensor) or not (2D tensor)
        # Check first non-None prediction to determine dimensionality
        pred_vals = [o.prediction for o in outputs_cpu if o.prediction is not None]
        if len(pred_vals) > 0 and pred_vals[0].dim() == 3:
            # 3D tensor (batch, num_sequences, length) - needs padding
            prediction = InferenceOutput._gather_attribute_unequal_shape(outputs_cpu, alphabet, "prediction")
        else:
            # 2D tensor (batch, length) - standard concatenation
            prediction = InferenceOutput._gather_attribute(outputs_cpu, "prediction")

        return InferenceOutput(
            logits=InferenceOutput._gather_attribute(outputs_cpu, "logits"),
            conf=InferenceOutput._gather_attribute(outputs_cpu, "conf"),
            prediction=prediction,
            spec_idx=InferenceOutput._gather_attribute(outputs_cpu, "spec_idx"),
            generate_prediction=merged_config,
            gt_tokens=InferenceOutput._gather_attribute_unequal_shape(outputs_cpu, alphabet, "gt_tokens"),
            precursors=InferenceOutput._gather_attribute(outputs_cpu, "precursors"),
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
        conf = to_list_or_none("conf")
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
