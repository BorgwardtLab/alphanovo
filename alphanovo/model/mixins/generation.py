"""Mixin class for GenerationMixin compatibility in encoder-decoder models."""

from typing import Any

import torch
from transformers.modeling_outputs import BaseModelOutput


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

    def encode_inputs(
        self, spectra: torch.Tensor, context: torch.Tensor | None = None
    ) -> tuple[BaseModelOutput, torch.Tensor]:
        """
        Encode the input spectra.

        Parameters
        ----------
        spectra : torch.Tensor
            The input spectra to encode.
        context : torch.Tensor, optional
            Projected context vectors for conditioning.

        Returns
        -------
        tuple[BaseModelOutput, torch.Tensor]
            A tuple containing:
            - BaseModelOutput with the encoded representations
            - Attention mask tensor
        """
        memories, mem_masks = self.encoder(spectra, context=context)  # type: ignore[attr-defined]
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
            "context": model_kwargs.get("context"),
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

        if model_kwargs.get("context") is not None:
            model_kwargs["context"] = model_kwargs["context"].repeat_interleave(expand_size, dim=0)

        input_ids = input_ids.repeat_interleave(expand_size, dim=0)

        return input_ids, model_kwargs
