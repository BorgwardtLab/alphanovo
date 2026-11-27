"""Mixin class for GenerationMixin compatibility in encoder-decoder models."""

from typing import Any

import torch
from transformers.cache_utils import DynamicCache, EncoderDecoderCache
from transformers.modeling_outputs import BaseModelOutput

from alphanovo.model.rope import compute_cumulative_mass


class EncoderDecoderGenerationMixin:
    """Mixin class for HuggingFace GenerationMixin compatibility.

    This class provides methods required to make an encoder-decoder model
    compatible with HuggingFace's GenerationMixin.

    Attributes
    ----------
    base_model_prefix : str
        Prefix for the base model (default: "alphanovo").
    main_input_name : str
        Name of the main input (default: "spectra").
    _is_stateful : bool
        Whether the model is stateful (default: True).
    _supports_cache_class : bool
        Whether the model supports cache class (default: False).

    Notes
    -----
    The inheriting class must provide the following attributes:

    - encoder : torch.nn.Module
        The encoder model component.
    - decoders : torch.nn.ModuleDict
        Direction-specific decoder components.
    - config : PretrainedConfig
        HuggingFace pretrained configuration object.
    - alphabet : Alphabet
        Alphabet object with padding_idx, eos_idx, cls_idx.
    """

    # Properties required for GenerationMixin
    base_model_prefix: str = "alphanovo"
    main_input_name: str = "spectra"
    _is_stateful: bool = True
    _supports_cache_class: bool = False

    @staticmethod
    def _create_kv_cache() -> EncoderDecoderCache:
        """Create an empty Hugging Face cache for AlphaNovo's decoder.

        AlphaNovo uses Hugging Face cache objects for storage and beam reordering,
        while its custom attention computes and updates the projected, RoPE-rotated
        keys and values. ``GenerationMixin`` skips automatic cache construction for
        stateful models; that path also expects decoder metadata such as
        ``num_hidden_layers``, which AlphaNovo's generic ``PretrainedConfig`` lacks.
        Empty ``DynamicCache`` objects instead initialize lazily on their first update.

        Returns
        -------
        EncoderDecoderCache
            Empty self- and cross-attention caches.
        """
        return EncoderDecoderCache(DynamicCache(), DynamicCache())

    def get_encoder(self) -> Any:
        """Get the encoder component.

        Required by HuggingFace GenerationMixin.

        Returns
        -------
        Any
            The encoder model component.
        """
        return self.encoder

    def get_decoder(self) -> Any:
        """Get the decoder component.

        Required by HuggingFace GenerationMixin.

        Returns
        -------
        Any
            The decoder model component.
        """
        return self.decoder

    def encode_inputs(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        context: torch.Tensor | None = None,
        peak_features: torch.Tensor | None = None,
    ) -> tuple[BaseModelOutput, torch.Tensor, torch.Tensor]:
        """Encode the input spectra.

        Parameters
        ----------
        spectra : torch.Tensor
            The input spectra to encode.
        precursors : torch.Tensor
            Precursor mass, charge and m/z of shape (batch, 3). The mass sets
            the complement coordinate of the encoder self-attention and the
            precursor pseudo-peaks.
        context : torch.Tensor, optional
            Projected context vectors for conditioning.
        peak_features : torch.Tensor, optional
            Engineered per-peak features of shape (batch, n_peaks, 8).

        Returns
        -------
        encoder_outputs : BaseModelOutput
            BaseModelOutput with the encoded representations.
        attention_mask : torch.Tensor
            Attention mask tensor.
        encoder_mz : torch.Tensor
            Encoder m/z values for cross-attention RoPE.
        """
        encoder_output = self.encoder(
            spectra,
            precursors,
            context=context,
            peak_features=peak_features,
            mass_basis=self.mass_basis,
        )
        return (
            BaseModelOutput(last_hidden_state=encoder_output.last_hidden_state),
            encoder_output.attention_mask,
            encoder_output.encoder_mz,
        )

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **model_kwargs: Any) -> dict[str, Any]:
        """Prepare inputs for generation.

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

        Notes
        -----
        On cached decoding steps, ``input_ids`` contains the full beam-reordered
        sequence. Compute the newest token's absolute cumulative mass before slicing,
        then forward only ``input_ids[:, -1:]``. This relies on generation starting
        with one token and appending exactly one token per step.
        """
        past = model_kwargs.get("past_key_values")
        decode_direction = model_kwargs.get("decode_direction")
        decoder = self._decoder_for_direction(decode_direction)
        step_mass_last = None
        if past is not None and past.get_seq_length() > 0:
            cum_mass = compute_cumulative_mass(input_ids, decoder.token_masses)
            step_mass_last = cum_mass[:, -1:]
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "encoder_outputs": model_kwargs.get("encoder_outputs"),
            "encoder_attention_mask": model_kwargs.get("encoder_attention_mask"),
            "precursors": model_kwargs.get("precursors"),
            "encoder_mz": model_kwargs.get("encoder_mz"),
            "context": model_kwargs.get("context"),
            "decode_direction": decode_direction,
            "past_key_values": past,
            "step_mass_last": step_mass_last,
            # NOTE: beam_scorer is passed through but not actually used by forward().
            # It's included here to satisfy HuggingFace's validation.
            "beam_scorer": model_kwargs.get("beam_scorer"),
        }

    def prepare_logits_for_generation(self, logits: torch.Tensor, cur_len: int, **kwargs: dict) -> torch.Tensor:
        """Prepare logits for generation.

        This method can modify logits before generation, e.g., to disallow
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
        """Expand inputs for beam search and other generation strategies.

        Parameters
        ----------
        input_ids : torch.Tensor
            The input token IDs.
        expand_size : int, default=1
            The expansion factor.
        **model_kwargs : Any
            Additional model keyword arguments.

        Returns
        -------
        expanded_input_ids : torch.Tensor
            Expanded input_ids.
        expanded_model_kwargs : dict[str, Any]
            Dictionary with expanded model kwargs.
        """
        config = self.config
        if config.is_encoder_decoder:
            enc_out = model_kwargs.get("encoder_outputs")
            model_kwargs["encoder_outputs"] = BaseModelOutput(
                last_hidden_state=enc_out.last_hidden_state.repeat_interleave(expand_size, dim=0)
            )

        if model_kwargs.get("encoder_attention_mask") is not None:
            model_kwargs["encoder_attention_mask"] = model_kwargs["encoder_attention_mask"].repeat_interleave(
                expand_size, dim=0
            )

        if model_kwargs.get("precursors") is not None:
            model_kwargs["precursors"] = model_kwargs["precursors"].repeat_interleave(expand_size, dim=0)

        if model_kwargs.get("encoder_mz") is not None:
            model_kwargs["encoder_mz"] = model_kwargs["encoder_mz"].repeat_interleave(expand_size, dim=0)

        if model_kwargs.get("context") is not None:
            model_kwargs["context"] = model_kwargs["context"].repeat_interleave(expand_size, dim=0)

        input_ids = input_ids.repeat_interleave(expand_size, dim=0)

        return input_ids, model_kwargs

    @staticmethod
    def _reorder_cache(past_key_values: EncoderDecoderCache, beam_idx: torch.Tensor) -> EncoderDecoderCache:
        """Reorder only beam-dependent decoder state after beam selection.

        Cross-attention K/V is identical across all beams for each spectrum, so
        reordering it copies memory without changing its contents.
        """
        past_key_values.self_attention_cache.reorder_cache(beam_idx)
        return past_key_values
