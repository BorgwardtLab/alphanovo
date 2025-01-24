"""A de novo peptide sequencing model."""

from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import lightning.pytorch as pl
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from depthcharge.components.encoders import FloatEncoder, PeakEncoder
from loguru import logger
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    LlamaConfig,
    LlamaModel,
)
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.llama.modeling_llama import (
    FlashAttentionKwargs,
    LlamaMLP,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from transformers.processing_utils import Unpack

from alphapeptseq.model.evaluate import get_metrics
from alphapeptseq.tokenization.sequence_tokeniser import Alphabet, tokens
from alphapeptseq.model.schedulers import CosineWarmupScheduler


class LlamaAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        self.num_key_value_groups = (
            config.num_attention_heads // config.num_key_value_heads
        )
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        if self.config.use_cross_attention:
            self.cross_q_proj = nn.Linear(
                config.hidden_size,
                config.num_attention_heads * self.head_dim,
                bias=config.attention_bias,
            )
            self.cross_k_proj = nn.Linear(
                config.hidden_size,
                config.num_key_value_heads * self.head_dim,
                bias=config.attention_bias,
            )
            self.cross_v_proj = nn.Linear(
                config.hidden_size,
                config.num_key_value_heads * self.head_dim,
                bias=config.attention_bias,
            )
            self.cross_o_proj = nn.Linear(
                config.num_attention_heads * self.head_dim,
                config.hidden_size,
                bias=config.attention_bias,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Tuple[
        torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]
    ]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        # Self attention
        query_states = (
            self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        )
        key_states = (
            self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        )
        value_states = (
            self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        )

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin
        )

        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {
                "sin": sin,
                "cos": cos,
                "cache_position": cache_position,
            }
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            if self.config._attn_implementation == "sdpa" and kwargs.get(
                "output_attentions", False
            ):
                logger.warning_once(
                    "`torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. Falling back to "
                    'eager attention. This warning can be removed using the argument `attn_implementation="eager"` when loading the model.'
                )
            else:
                attention_interface = ALL_ATTENTION_FUNCTIONS[
                    self.config._attn_implementation
                ]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        if (
            self.config.use_cross_attention
            and encoder_hidden_states is not None
        ):
            cross_query_states = (
                self.cross_q_proj(hidden_states)
                .view(hidden_shape)
                .transpose(1, 2)
            )
            cross_key_states = (
                self.cross_k_proj(encoder_hidden_states)
                .view(hidden_shape)
                .transpose(1, 2)
            )
            cross_value_states = (
                self.cross_v_proj(encoder_hidden_states)
                .view(hidden_shape)
                .transpose(1, 2)
            )

            cross_attn_output, cross_attn_weights = attention_interface(
                self,
                cross_query_states,
                cross_key_states,
                cross_value_states,
                encoder_attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                **kwargs,
            )

            cross_attn_output = cross_attn_output.reshape(
                *input_shape, -1
            ).contiguous()
            cross_attn_output = self.cross_o_proj(cross_attn_output)

            # Combine self attention and cross attention
            attn_output = attn_output + cross_attn_output

        # TODO, do we also optionally return cross_attn_weights?
        return attn_output, attn_weights


# We override the LlamaDecoderLayer to add cross-attention
class LlamaDecoderLayer(torch.nn.Module):
    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()

        self.hidden_size = config.hidden_size
        self.self_attn = LlamaAttention(config, layer_idx)  # Self-attention
        self.mlp = LlamaMLP(config)  # Feed-forward network
        self.input_layernorm = LlamaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )  # Layer norm before self-attention
        self.post_attention_layernorm = LlamaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )  # Layer norm after self-attention

        # TODO: check this is set properly
        self.has_cross_attention = getattr(config, "use_cross_attention", False)
        if self.has_cross_attention:
            self.cross_attn = LlamaAttention(config, layer_idx)
            self.cross_attention_layernorm = LlamaRMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor]]]:
        """
        Args:
            hidden_states (torch.Tensor): Input hidden states (B, seq_len, hidden_size).
            attention_mask (torch.Tensor): Causal mask (B, 1, seq_len, seq_len).
            past_key_value (Optional[Tuple[torch.Tensor]]): Past key-value states for caching.
            encoder_hidden_states (Optional[torch.Tensor]): Cross-attention input (B, encoder_seq_len, hidden_size).
            encoder_attention_mask (Optional[torch.Tensor]): Cross-attention mask (B, 1, 1, encoder_seq_len).
            use_cache (bool): Whether to output cache.
            output_attentions (bool): Whether to output attention weights.
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        Returns:
            Tuple:
                - hidden_states: Output hidden states (B, seq_len, hidden_size).
                - present_key_value: Optional cache of key-value pairs (for incremental decoding).
        """
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        self_attention_outputs = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
            output_attentions=output_attentions,
            position_embeddings=position_embeddings,
        )
        hidden_states = self_attention_outputs[0]
        hidden_states = residual + hidden_states

        if use_cache:
            present_key_value = self_attention_outputs[1]
        else:
            present_key_value = None

        if self.has_cross_attention and encoder_hidden_states is not None:
            residual = hidden_states
            hidden_states = self.cross_attention_layernorm(hidden_states)
            cross_attention_outputs = self.cross_attn(
                hidden_states=hidden_states,
                attention_mask=encoder_attention_mask,
                encoder_hidden_states=encoder_hidden_states,
                output_attentions=output_attentions,
                position_embeddings=position_embeddings,
            )
            hidden_states = cross_attention_outputs[0]
            hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)
        if use_cache:
            outputs += (present_key_value,)
        if output_attentions:
            attention_outputs = (
                self_attention_outputs[2:]
                if not self.has_cross_attention
                else cross_attention_outputs[2:]
            )
            outputs += attention_outputs

        return outputs


class LlamaWithEncoder(LlamaModel):
    """Custom Llama with cross-attention on encoded spectrograms."""

    def __init__(
        self,
        config: LlamaConfig,
        peak_encoder: torch.nn.Module,
        mass_encoder: torch.nn.Module,
        charge_encoder: torch.nn.Module,
    ):
        super().__init__(config)
        self.peak_encoder = peak_encoder
        self.mass_encoder = mass_encoder
        self.charge_encoder = charge_encoder

        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )
        self.layers = nn.ModuleList(
            [
                LlamaDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )
        # Initialize weights and apply final processing
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        labels: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        spectra: Optional[torch.Tensor] = None,
        precursors: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        num_logits_to_keep: int = 0,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        use_cache = (
            use_cache if use_cache is not None else self.config.use_cache
        )
        return_dict = (
            return_dict
            if return_dict is not None
            else self.config.use_return_dict
        )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You must specify exactly one of input_ids or inputs_embeds"
            )

        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once(
                "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
            )
            use_cache = False

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        if cache_position is None:
            past_seen_tokens = (
                past_key_values.get_seq_length()
                if past_key_values is not None
                else 0
            )
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = self._update_causal_mask(
            attention_mask,
            inputs_embeds,
            cache_position,
            past_key_values,
            output_attentions,
        )

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        spectra_embeds, spectra_embeds_mask = self.embed_spectra(
            spectra, precursors
        )

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )

            hidden_states = layer_outputs[0]

            # if output_attentions:
            #     all_self_attns += (layer_outputs[1],)

        output_dict = {}
        hidden_states = self.norm(hidden_states)
        output_dict["last_hidden_state"] = hidden_states

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
            output_dict["hidden_states"] = all_hidden_states

        logits = self.lm_head(hidden_states[:, -num_logits_to_keep:, :])
        output_dict["logits"] = logits
        # if labels is not None:
        #     loss = self.loss_function(
        #         logits=logits,
        #         labels=labels,
        #         vocab_size=self.config.vocab_size,
        #     )
        #     output_dict["loss"] = loss

        return output_dict


class LlamaSpectrumDecoder(pl.LightningModule):
    """
    Decoder only transformer based on Llama
    """

    def __init__(
        self,
        dim_intensity: Optional[int] = None,
        max_length: int = 100,
        max_charge: int = 5,
        precursor_mass_tol: float = 50,
        isotope_error_range: Tuple[int, int] = (0, 1),
        min_peptide_len: int = 6,
        model_size_params: Dict = None,
        model_params: Dict = None,
        peak_encoder: bool = True,
        warmup_iters: int = 100_000,
        cosine_schedule_period_iters: int = 600_000,
        **kwargs: Dict,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.train_loss = torch.nn.CrossEntropyLoss(ignore_index=0)
        self.valid_loss = torch.nn.CrossEntropyLoss(ignore_index=0)
        self.test_loss = torch.nn.CrossEntropyLoss(ignore_index=0)

        # Data properties.
        self.max_length = max_length
        self.precursor_mass_tol = precursor_mass_tol
        self.isotope_error_range = isotope_error_range
        self.min_peptide_len = min_peptide_len
        self.alphabet = Alphabet(tokens=tokens)
        self.stop_token = self.alphabet.eos_idx
        self.padding_idx = self.alphabet.padding_idx
        self.opt_kwargs = kwargs
        self.warmup_iters = warmup_iters
        self.cosine_schedule_period_iters = cosine_schedule_period_iters

        self.val_metrics = get_metrics("val", self.alphabet)
        self.test_metrics = get_metrics("test", self.alphabet)

        if model_params["peak_encoder"]:
            self.peak_encoder = PeakEncoder(
                dim_model=model_size_params["hidden_size"],
                dim_intensity=dim_intensity,
                learned_intensity_encoding=model_params[
                    "learned_intensity_encoding"
                ],
            )
        else:
            self.peak_encoder = torch.nn.Linear(
                2, model_size_params["hidden_size"]
            )
        self.mass_encoder = FloatEncoder(
            dim_model=model_size_params["hidden_size"],
        )
        self.charge_encoder = torch.nn.Embedding(
            max_charge, model_size_params["hidden_size"]
        )

        ### Model init
        vocab_params = {
            "vocab_size": self.alphabet.vocab_size,
            "bos_token_id": self.alphabet.cls_idx,
            "eos_token_id": self.alphabet.eos_idx,
            "pad_token_id": self.alphabet.padding_idx,
        }
        self.model = LlamaWithEncoder(
            config=transformers.LlamaConfig(
                **vocab_params,
                **model_size_params,
                **model_params,
                **kwargs,
                is_encoder_decoder=True,
                use_cache=False,
                use_cross_attention=True,
            ),
            peak_encoder=self.peak_encoder,
            mass_encoder=self.mass_encoder,
            charge_encoder=self.charge_encoder,
        )
        self.peptide_encoder = torch.nn.Embedding(
            self.alphabet.vocab_size, model_size_params["hidden_size"]
        )

    def embed_spectra(
        self, spectra: torch.Tensor, precursors: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Should we add this information to the decoded sequence?
        zeros = ~spectra.sum(dim=2).bool()
        spectra_embeds_mask = [
            torch.zeros(
                (spectra.shape[0], 1), dtype=torch.bool, device=zeros.device
            ),
            zeros,
        ]
        spectra_embeds_mask = (~torch.cat(spectra_embeds_mask, dim=1)).int()

        peaks = self.peak_encoder(spectra)
        masses = self.mass_encoder(precursors[:, None, 0])
        charges = self.charge_encoder(precursors[:, 1].int() - 1)
        precursors = masses + charges[:, None, :]

        spectra_embeds = torch.cat(
            [peaks, precursors],
            dim=1,
        )
        return spectra_embeds, spectra_embeds_mask

    def forward(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, List[str]],
        train: bool = False,
    ) -> List[List[Tuple[float, np.ndarray, str]]]:
        spectra, precursors, peptides = batch
        spectra_embeds, spectra_embeds_mask = self.embed_spectra(
            spectra, precursors
        )
        peptides_embeds = self.peptide_encoder(peptides)
        peptides_mask = (peptides == self.padding_idx).int()

        embeds = torch.cat(
            [
                spectra_embeds,
                peptides_embeds,
            ],
            dim=1,
        )
        attention_mask = torch.cat(
            [
                spectra_embeds_mask,
                peptides_mask,
            ],
            dim=1,
        )
        # TODO: clean this up
        if train:
            labels = torch.cat(
                [
                    torch.full(
                        spectra_embeds.shape[:2], -100, device=self.device
                    ),
                    torch.where(peptides == self.padding_idx, -100, peptides),
                ],
                dim=1,
            )
            outputs = self.model(
                inputs_embeds=embeds,
                attention_mask=attention_mask,
                labels=labels,
            )
            return outputs, spectra_embeds_mask
        else:
            outputs = self.model(
                inputs_embeds=embeds,
                attention_mask=attention_mask,
            )
            return outputs, spectra_embeds_mask

    def training_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        outputs, spectra_embeds_mask = self(
            batch,
            train=True,
        )
        pred, truth = self._post_process_predictions(
            batch, outputs, spectra_embeds_mask
        )
        self.log(
            "train_loss",
            outputs.loss.detach(),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )
        return outputs.loss

    def validation_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, List[str]], *args
    ) -> torch.Tensor:
        outputs, spectra_embeds_mask = self(batch, train=False)
        pred, truth = self._post_process_predictions(
            batch, outputs, spectra_embeds_mask
        )
        self._log_valid_metrics(pred, truth)
        return outputs

    def test_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], *args
    ) -> torch.Tensor:
        pass

    def on_test_epoch_end(self) -> None:
        for k, v in self.test_metrics.items():
            v.reset()

    def predict_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], *args
    ) -> List[Tuple[np.ndarray, float, float, str, float, np.ndarray]]:
        pass

    def on_train_epoch_end(self) -> None:
        pass

    def on_validation_epoch_end(self) -> None:
        for k, v in self.val_metrics.items():
            v.reset()

    def on_predict_batch_end(
        self,
        outputs: List[Tuple[np.ndarray, List[str], torch.Tensor]],
        *args,
    ) -> None:
        pass

    def configure_optimizers(
        self,
    ) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
        optimizer = torch.optim.AdamW(self.parameters(), **self.opt_kwargs)
        # Apply learning rate scheduler per step.
        lr_scheduler = CosineWarmupScheduler(
            optimizer,
            self.warmup_iters,
            self.cosine_schedule_period_iters,
        )
        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}

    def _log_valid_metrics(self, peptides_pred, peptide_truth):
        device = self.device

        if peptide_truth.shape[0] != len(peptides_pred):
            raise ValueError(
                f"Mismatch between true ({peptide_truth.shape[0]}) and "
                f"predicted ({len(peptides_pred)}) peptide counts"
            )

        peptide_truth_list = [seq for seq in peptide_truth]

        peptide_truth = pad_sequence(
            peptide_truth_list, batch_first=True, padding_value=self.padding_idx
        ).to(device)

        peptides_pred = pad_sequence(
            peptides_pred, batch_first=True, padding_value=self.padding_idx
        ).to(device)

        max_len = max(peptide_truth.shape[1], peptides_pred.shape[1])
        if peptide_truth.shape[1] < max_len:
            peptide_truth = F.pad(
                peptide_truth,
                (0, max_len - peptide_truth.shape[1]),
                value=self.padding_idx,
            )

        if peptides_pred.shape[1] < max_len:
            peptides_pred = F.pad(
                peptides_pred,
                (0, max_len - peptides_pred.shape[1]),
                value=self.padding_idx,
            )

        for k, m in self.val_metrics.items():
            m = m.to(device)
            m.update(peptides_pred, peptide_truth)
            step_value = m.compute()
            self.log(
                k,
                step_value,
                on_step=True,
                on_epoch=True,
                sync_dist=True,
                prog_bar=False,
            )

    def _log_test_metrics(self, peptides_pred, peptide_truth):
        device = self.device

        if peptide_truth.shape[0] != len(peptides_pred):
            raise ValueError(
                f"Mismatch between true ({peptide_truth.shape[0]}) and "
                f"predicted ({len(peptides_pred)}) peptide counts"
            )

        peptide_truth_list = [seq for seq in peptide_truth]

        peptide_truth = pad_sequence(
            peptide_truth_list, batch_first=True, padding_value=self.padding_idx
        ).to(device)

        peptides_pred = pad_sequence(
            peptides_pred, batch_first=True, padding_value=self.padding_idx
        ).to(device)

        max_len = max(peptide_truth.shape[1], peptides_pred.shape[1])
        if peptide_truth.shape[1] < max_len:
            peptide_truth = F.pad(
                peptide_truth,
                (0, max_len - peptide_truth.shape[1]),
                value=self.padding_idx,
            )

        if peptides_pred.shape[1] < max_len:
            peptides_pred = F.pad(
                peptides_pred,
                (0, max_len - peptides_pred.shape[1]),
                value=self.padding_idx,
            )

        for k, m in self.test_metrics.items():
            m = m.to(device)
            m.update(peptides_pred, peptide_truth)
            step_value = m.compute()
            self.log(
                k,
                step_value,
                on_step=True,
                on_epoch=True,
                sync_dist=True,
                prog_bar=False,
            )

    def _post_process_predictions(self, batch, outputs, spectra_embeds_mask):
        spectra, precursors, peptides = batch
        logits = outputs.logits[:, spectra_embeds_mask.shape[1] :, :].argmax(
            dim=-1
        )
        return logits, peptides
