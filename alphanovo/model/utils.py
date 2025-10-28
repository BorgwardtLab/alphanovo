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
class InferenceOutput:
    # TODO: see if concat needs to be a static method. This is ugly now.
    logits: torch.Tensor | None = None
    conf: torch.Tensor | None = None
    argmax_pred: torch.Tensor | None = None
    gen_pred: torch.Tensor | None = None
    spec_idx: torch.Tensor | None = None
    gen_config: dict[str, Any] | None = None
    seq_tokens: torch.Tensor | None = None
    precursors: torch.Tensor | None = None

    def to_cpu(self) -> InferenceOutput:
        def _cpu(x: torch.Tensor | None) -> torch.Tensor | None:
            if x is None:
                return None
            return x.detach().cpu()

        return InferenceOutput(
            logits=_cpu(self.logits),
            conf=_cpu(self.conf),
            argmax_pred=_cpu(self.argmax_pred),
            gen_pred=_cpu(self.gen_pred),
            spec_idx=_cpu(self.spec_idx),
            seq_tokens=_cpu(self.seq_tokens),
            precursors=_cpu(self.precursors),
            gen_config=self.gen_config,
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
        """Helper to gather and pad gen_pred sequences."""
        vals = [getattr(o, attr) for o in outputs_cpu]
        present = [v for v in vals if v is not None]
        if len(present) == 0:
            return None
        if len(present) != len(vals):
            raise ValueError(f"Some outputs have `{attr}` while others don't; cannot concatenate.")

        max_seq_len = max(tensor.size(-1) for tensor in present)
        padded_attr = []
        for tensor in present:
            if tensor.size(-1) < max_seq_len:
                pad_length = max_seq_len - tensor.size(-1)
                padding_shape = [*list(tensor.shape[:-1]), pad_length]
                padding_tensor = torch.full(
                    padding_shape,
                    alphabet.padding_idx,
                    dtype=tensor.dtype,
                    device=tensor.device,
                )
                padded_attr.append(torch.cat([tensor, padding_tensor], dim=-1))
            else:
                padded_attr.append(tensor)
        return torch.cat(padded_attr, dim=0)

    @staticmethod
    def concat(outputs: list[InferenceOutput] | None, alphabet: Alphabet) -> InferenceOutput:
        if outputs is None or len(outputs) == 0:
            raise ValueError("No InferenceOutput instances to concatenate.")

        outputs_cpu = [o.to_cpu() for o in outputs]

        configs = [o.gen_config for o in outputs_cpu if o.gen_config is not None]
        if len(configs) > 1 and any(cfg != configs[0] for cfg in configs[1:]):
            raise ValueError("gen_config differs between InferenceOutput instances.")
        merged_config = configs[0] if len(configs) > 0 else None

        return InferenceOutput(
            logits=InferenceOutput._gather_attribute(outputs_cpu, "logits"),
            conf=InferenceOutput._gather_attribute(outputs_cpu, "conf"),
            argmax_pred=InferenceOutput._gather_attribute(outputs_cpu, "argmax_pred"),
            gen_pred=InferenceOutput._gather_attribute_unequal_shape(outputs_cpu, alphabet, "gen_pred"),
            spec_idx=InferenceOutput._gather_attribute(outputs_cpu, "spec_idx"),
            seq_tokens=InferenceOutput._gather_attribute_unequal_shape(outputs_cpu, alphabet, "seq_tokens"),
            precursors=InferenceOutput._gather_attribute(outputs_cpu, "precursors"),
            gen_config=merged_config,
        )

    def to_df(self) -> pd.DataFrame:
        if self.gen_pred is None and self.logits is None:
            raise ValueError("gen_pred and logits are not available.")

        # Determine length from available prediction
        if self.gen_pred is not None:
            length = self.gen_pred.shape[0]
        elif self.logits is not None:
            length = self.logits.shape[0]
        else:
            length = 0

        # Helper function to convert attributes to lists
        def to_list_or_none(attr: str) -> list[Any]:
            val = getattr(self, attr)
            return val.tolist() if val is not None else [None] * length

        seq_tokens = to_list_or_none("seq_tokens")
        gen_pred = to_list_or_none("gen_pred")
        argmax_pred = to_list_or_none("argmax_pred")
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
                "truth": seq_tokens,
                "prec_charge": prec_charge,
                "prec_mz": prec_mz,
                "peptide_prediction": gen_pred,
                "argmax_pred": argmax_pred,
                "conf": conf,
                "spec_idx": spec_idx,
            },
        )
