"""Dataclasses and mixins for the de novo peptide sequencing model."""

# Required for self-referencing type annotations (e.g., InferenceOutput methods returning InferenceOutput)
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import torch
from transformers.cache_utils import EncoderDecoderCache
from transformers.modeling_outputs import BaseModelOutput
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
    greedy_prediction: torch.Tensor | None = None
    gen_pred: torch.Tensor | None = None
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
            greedy_prediction=_cpu(self.greedy_prediction),
            gen_pred=_cpu(self.gen_pred),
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
        """Helper to gather and pad gen_pred sequences."""
        vals = [getattr(o, attr) for o in outputs_cpu]
        present = [v for v in vals if v is not None]
        if len(present) == 0:
            return None
        if len(present) != len(vals):
            raise ValueError(f"Some outputs have `{attr}` while others don't; cannot concatenate.")

        max_seq_len = max(tensor.size(-1) for tensor in present)

        # Pad each tensor to max_seq_len before concatenating
        # This handles tensors with different sequence lengths
        padded_tensors = []
        for tensor in present:
            if tensor.dim() == 3:
                # For 3D tensors (batch, beams, seq_len), pad along last dimension
                batch_size, beams, seq_len = tensor.size()
                if max_seq_len > seq_len:
                    pad = torch.full(
                        (batch_size, beams, max_seq_len - seq_len),
                        alphabet.padding_idx,
                        dtype=tensor.dtype,
                        device=tensor.device,
                    )
                    padded_tensor = torch.cat([tensor, pad], dim=2)
                else:
                    padded_tensor = tensor[:, :, :max_seq_len]
            elif tensor.dim() == 2:
                # For 2D tensors (batch, seq_len), use alphabet.pad_to_length
                padded_tensor = alphabet.pad_to_length(tensor, max_seq_len)
            elif tensor.dim() == 1:
                # For 1D tensors (seq_len), use alphabet.pad_to_length
                padded_tensor = alphabet.pad_to_length(tensor, max_seq_len)
            padded_tensors.append(padded_tensor)

        # Now concatenate along batch dimension (dim=0)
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

        return InferenceOutput(
            logits=InferenceOutput._gather_attribute(outputs_cpu, "logits"),
            conf=InferenceOutput._gather_attribute(outputs_cpu, "conf"),
            greedy_prediction=InferenceOutput._gather_attribute(outputs_cpu, "greedy_prediction"),
            gen_pred=InferenceOutput._gather_attribute_unequal_shape(outputs_cpu, alphabet, "gen_pred"),
            spec_idx=InferenceOutput._gather_attribute(outputs_cpu, "spec_idx"),
            generate_prediction=merged_config,
            gt_tokens=InferenceOutput._gather_attribute_unequal_shape(outputs_cpu, alphabet, "gt_tokens"),
            precursors=InferenceOutput._gather_attribute(outputs_cpu, "precursors"),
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

        gt_tokens = to_list_or_none("gt_tokens")
        gen_pred = to_list_or_none("gen_pred")
        greedy_prediction = to_list_or_none("greedy_prediction")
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
                "peptide_prediction": gen_pred,
                "greedy_prediction": greedy_prediction,
                "conf": conf,
                "spec_idx": spec_idx,
            },
        )


class EncoderDecoderGenerationMixin:
    """
    Mixin class that provides GenerationMixin compatibility for encoder-decoder models.

    This class contains all the methods required to make a model compatible with
    HuggingFace's GenerationMixin. It assumes the inheriting class has the following
    attributes:
    - encoder: The encoder model component
    - decoder: The decoder model component
    - config: A PretrainedConfig object
    - alphabet: An Alphabet object with padding_idx, eos_idx, cls_idx

    Class Properties Required for GenerationMixin
    ----------------------------------------------
    base_model_prefix : str
        Prefix for the base model (default: "alphanovo")
    main_input_name : str
        Name of the main input (default: "spectra")
    _is_stateful : bool
        Whether the model is stateful (default: True)
    _supports_cache_class : bool
        Whether the model supports cache class (default: False)
    """

    # Properties required for GenerationMixin
    base_model_prefix: str = "alphanovo"
    main_input_name: str = "spectra"
    _is_stateful: bool = True
    _supports_cache_class: bool = False

    def get_encoder(self) -> Any:
        """
        Get the encoder component.

        This method is required for the GenerationMixin to work.

        Returns
        -------
        Any
            The encoder model component.
        """
        return self.encoder  # type: ignore[attr-defined]

    def get_decoder(self) -> Any:
        """
        Get the decoder component.

        This method is required for the GenerationMixin to work.

        Returns
        -------
        Any
            The decoder model component.
        """
        return self.decoder  # type: ignore[attr-defined]

    def encode_inputs(self, spectra: torch.Tensor) -> tuple[BaseModelOutput, torch.Tensor]:
        """
        Encode the input spectra.

        Parameters
        ----------
        spectra : torch.Tensor
            The input spectra to encode.

        Returns
        -------
        tuple[BaseModelOutput, torch.Tensor]
            A tuple containing:
            - BaseModelOutput with the encoded representations
            - Attention mask tensor
        """
        memories, mem_masks = self.encoder(spectra)  # type: ignore[attr-defined]
        return BaseModelOutput(last_hidden_state=memories), mem_masks

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **model_kwargs: Any) -> dict[str, Any]:
        """
        Prepare the inputs for generation.

        Parameters
        ----------
        input_ids : torch.Tensor
            The input token IDs.
        **model_kwargs : Any
            Additional model keyword arguments.

        Returns
        -------
        dict[str, Any]
            Dictionary containing prepared inputs for generation.
        """
        return {
            "input_ids": input_ids,
            "encoder_outputs": model_kwargs.get("encoder_outputs"),
            "encoder_attention_mask": model_kwargs.get("encoder_attention_mask"),
            "precursors": model_kwargs.get("precursors"),
            # NOTE: beam_scorer is passed through but not actually used by forward().
            # It's included here to satisfy HuggingFace's validation.
            "beam_scorer": model_kwargs.get("beam_scorer"),
        }

    def prepare_logits_for_generation(self, logits: torch.Tensor, cur_len: int, **kwargs: dict) -> torch.Tensor:
        """
        Prepare the logits for generation.

        This method can be used to modify logits before generation, e.g., to disallow
        special tokens by setting their logits to -inf.

        Parameters
        ----------
        logits : torch.Tensor
            The logits to prepare.
        cur_len : int
            The current sequence length.
        **kwargs : dict
            Additional keyword arguments.

        Returns
        -------
        torch.Tensor
            The prepared logits.
        """
        return logits

    def _expand_inputs_for_generation(
        self, input_ids: torch.Tensor, expand_size: int = 1, **model_kwargs: Any
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """
        Expand the inputs for generation.

        This method is required for beam search and other generation strategies that
        require duplicating inputs.

        Parameters
        ----------
        input_ids : torch.Tensor
            The input token IDs.
        expand_size : int, optional
            The expansion factor (default: 1).
        **model_kwargs : Any
            Additional model keyword arguments.

        Returns
        -------
        tuple[torch.Tensor, dict[str, Any]]
            A tuple containing:
            - Expanded input_ids
            - Dictionary with expanded model kwargs
        """
        config = self.config  # type: ignore[attr-defined]
        if config.is_encoder_decoder:
            enc_out = model_kwargs.get("encoder_outputs")
            model_kwargs["encoder_outputs"] = BaseModelOutput(
                last_hidden_state=enc_out.last_hidden_state.repeat_interleave(expand_size, dim=0)  # type: ignore[possibly-unbound]
            )

        if model_kwargs.get("encoder_attention_mask") is not None:
            model_kwargs["encoder_attention_mask"] = model_kwargs["encoder_attention_mask"].repeat_interleave(
                expand_size, dim=0
            )

        if model_kwargs.get("precursors") is not None:
            model_kwargs["precursors"] = model_kwargs["precursors"].repeat_interleave(expand_size, dim=0)

        input_ids = input_ids.repeat_interleave(expand_size, dim=0)

        return input_ids, model_kwargs
