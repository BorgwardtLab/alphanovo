"""Decoder module."""

import math
from dataclasses import dataclass
from typing import Literal, get_args

import torch
import torch.nn.functional as F  # noqa: N812
from depthcharge.components.encoders import FloatEncoder
from torch import nn
from transformers.cache_utils import EncoderDecoderCache

from alphanovo.model.packing import PackedEncoderOutput

try:  # noqa: SIM105
    from flash_attn.bert_padding import pad_input, unpad_input
except ImportError:
    pass
from alphanovo.model.rope import (
    CachedDecoderState,
    MassBasis,
    RoPEDecoderLayer,
    compute_cumulative_mass,
    negate_rope,
)
from alphanovo.tokenizers import DecodeDirection, validate_decode_direction
from alphanovo.tokenizers.converters import BatchConverter
from alphanovo.tokenizers.tokenizers import Alphabet

PrecursorEncodingMode = Literal["sum", "concat"]


@dataclass
class DecoderAuxCache:
    """Cached last-layer activations for auxiliary supervision.

    Captured only when ``return_aux_cache=True`` is passed to
    :meth:`PeptideDecoder.forward`. All fields are populated together in a
    single construction, so none are optional.

    Attributes
    ----------
    cross_tgt : torch.Tensor
        Normalized decoder states fed into the last cross-attention block,
        shape ``(B, T, D)``.
    memory : torch.Tensor
        Encoder memory used by the last decoder layer, shape ``(B, S, D)``.
    step_mass : torch.Tensor
        Cumulative decoder mass at each position, shape ``(B, T)``.
    hidden_states : torch.Tensor
        Final decoder hidden states before vocabulary projection, shape ``(B, T, D)``.
    tokens : torch.Tensor
        Decoder token ids in the decoder's actual order, shape ``(B, L)``.
    """

    cross_tgt: torch.Tensor
    memory: torch.Tensor
    step_mass: torch.Tensor
    hidden_states: torch.Tensor
    tokens: torch.Tensor


@dataclass
class DecoderOutput:
    """Output of :meth:`PeptideDecoder.forward`.

    Attributes
    ----------
    logits : torch.Tensor
        Raw vocabulary logits before softmax, shape ``(B, T, V)``.
    tokens : torch.Tensor
        Decoder input token ids used to produce the logits, shape ``(B, L)``.
    aux : DecoderAuxCache, optional
        Cached last-layer activations for auxiliary supervision. ``None`` unless
        ``return_aux_cache=True`` was passed to :meth:`PeptideDecoder.forward`.
    """

    logits: torch.Tensor
    tokens: torch.Tensor
    aux: DecoderAuxCache | None = None


class PeptideDecoder(nn.Module):
    """A transformer decoder for peptide sequences with RoPE.

    Uses Rotary Positional Embeddings on continuous mass values for both
    self-attention (cumulative peptide mass) and cross-attention (encoder
    peak m/z). A learned integer position embedding is added to content
    vectors to distinguish positions with equal mass (e.g., leucine vs
    isoleucine).

    Parameters
    ----------
    dim_model : int
        The latent dimensionality to represent the amino acids in a peptide sequence.
    n_head : int
        The number of attention heads in each layer. ``dim_model`` must be divisible by ``n_head``.
    dim_feedforward : int
        The dimensionality of the fully connected layers in the Transformer layers of the model.
    n_layers : int
        The number of Transformer layers.
    activation : str, optional
        The activation function to use in the Transformer layers.
    dropout : float
        The dropout probability for all layers.
    max_charge : int
        The maximum charge to embed.
    max_length : int
        Maximum peptide length for learned position embeddings.
    use_context : bool
        If True, accept optional context vectors for conditioning.
    rope_lambda_max : float, optional
        Maximum wavelength for RoPE frequency schedule. Default: 1e4.
    rope_lambda_min : float, optional
        Minimum wavelength for RoPE frequency schedule. Default: 1e-5.
    partial_rotary_factor : float, optional
        Fraction of head dimensions that receive RoPE (0, 1]. The remaining
        dimensions are position-free content channels. Default: 1.0 (full RoPE).
    decode_direction : DecodeDirection, optional
        Biological token order fixed for this checkpoint.
    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        dim_model: int = 128,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 1,
        activation: str = "gelu",
        dropout: float = 0,
        max_charge: int = 5,
        max_length: int = 100,
        alphabet: Alphabet | None = None,
        *,
        pos_encoder: bool = True,
        precursor_encoding_mode: PrecursorEncodingMode = "sum",
        include_rt: bool = False,
        use_context: bool = False,
        final_layer_norm: bool = False,
        scale_embeddings: bool = False,
        tie_embeddings: bool = False,
        rope_lambda_max: float = 1e4,
        rope_lambda_min: float = 1e-5,
        partial_rotary_factor: float = 1.0,
        token_dropout: float = 0.0,
        cross_attn_geometry_mode: Literal["parity", "multislope"] = "parity",
        decode_direction: DecodeDirection = "n_to_c",
    ) -> None:
        super().__init__()
        self.alphabet = alphabet
        self.token_dropout = token_dropout
        self.use_context = use_context
        self.scale_embeddings = scale_embeddings
        self.cross_attn_geometry_mode = cross_attn_geometry_mode
        self.decode_direction = validate_decode_direction(decode_direction)
        self.embed_scale = math.sqrt(dim_model) if scale_embeddings else 1.0
        self.batch_converter = BatchConverter(self.alphabet, decode_direction=self.decode_direction)

        self.pos_embedding = nn.Embedding(max_length + 2, dim_model)

        self.register_buffer("token_masses", alphabet.token_masses.clone())
        self.register_buffer(
            "_special_token_ids",
            torch.tensor(sorted(alphabet.special_indices), dtype=torch.long),
            persistent=False,
        )

        self.precursor_encoding_mode = precursor_encoding_mode
        self.include_rt = include_rt
        valid_geometry_modes = {"parity", "multislope"}
        if self.cross_attn_geometry_mode not in valid_geometry_modes:
            raise ValueError(
                "cross_attn_geometry_mode must be one of "
                f"{sorted(valid_geometry_modes)}, got '{self.cross_attn_geometry_mode}'"
            )
        valid_modes = get_args(PrecursorEncodingMode)
        if self.precursor_encoding_mode not in valid_modes:
            raise ValueError(
                f"precursor_encoding_mode must be one of {sorted(valid_modes)}, got '{self.precursor_encoding_mode}'"
            )

        n_precursor_features = 2 + (1 if include_rt else 0)  # mass + charge + (optional rt)

        if precursor_encoding_mode == "concat":
            if dim_model % n_precursor_features != 0:
                raise ValueError(
                    f"dim_model ({dim_model}) must be divisible by number of "
                    f"precursor features ({n_precursor_features}) in concat mode"
                )
            feature_dim = dim_model // n_precursor_features
        else:
            feature_dim = dim_model

        self._feature_dim = feature_dim
        self._n_precursor_features = n_precursor_features

        self.charge_encoder = nn.Embedding(max_charge, feature_dim)
        self.max_charge = max_charge
        self.mass_encoder = FloatEncoder(feature_dim)
        self.rt_encoder = FloatEncoder(feature_dim) if include_rt else None

        if precursor_encoding_mode == "concat":
            self.precursor_projection = nn.Linear(dim_model, dim_model)
        else:
            self.precursor_projection = None

        self.aa_encoder = nn.Embedding(
            self.alphabet.vocab_size,
            dim_model,
            padding_idx=self.alphabet.padding_idx,
        )

        head_dim = dim_model // n_head
        rotary_dim = int(head_dim * partial_rotary_factor) // 2 * 2
        self.mass_basis = MassBasis(rotary_dim, lambda_max=rope_lambda_max, lambda_min=rope_lambda_min)

        self.embed_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            [
                RoPEDecoderLayer(
                    dim_model=dim_model,
                    n_head=n_head,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation=activation,
                    cross_attn_geometry_mode=self.cross_attn_geometry_mode,
                    decode_direction=self.decode_direction,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(dim_model) if final_layer_norm else None

        self.final = nn.Linear(dim_model, self.alphabet.vocab_size)

        if tie_embeddings:
            self.final.weight = self.aa_encoder.weight

    def _encode_precursors(
        self,
        precursors: torch.Tensor,
    ) -> torch.Tensor:
        """Encode precursor features into embeddings.

        Parameters
        ----------
        precursors : torch.Tensor
            Precursor tensor with columns:
            - [:, 0]: neutral_mass
            - [:, 1]: charge
            - [:, 2]: precursor_mz (ignored)
            - [:, 3]: rt_norm (optional, only used if include_rt=True)

        Returns
        -------
        torch.Tensor
            Encoded precursor embedding of shape (batch, 1, dim_model)
        """
        masses = self.mass_encoder(precursors[:, None, 0])  # (batch, 1, feature_dim)
        charges_int = torch.clamp(precursors[:, 1].int(), 1, self.max_charge)
        charges = self.charge_encoder(charges_int - 1)[:, None, :]  # (batch, 1, feature_dim)

        if self.precursor_encoding_mode == "sum":
            encoded = masses + charges
            if self.include_rt:
                encoded = encoded + self.rt_encoder(precursors[:, None, 3])
        elif self.precursor_encoding_mode == "concat":
            embeddings = [masses, charges]
            if self.include_rt:
                embeddings.append(self.rt_encoder(precursors[:, None, 3]))
            encoded = torch.cat(embeddings, dim=-1)
            encoded = self.precursor_projection(encoded)
        else:
            raise ValueError(f"Unknown precursor_encoding_mode: {self.precursor_encoding_mode}")

        return encoded

    def _apply_token_dropout(self, tokens: torch.Tensor) -> torch.Tensor:
        """Replace a random fraction of non-special tokens with ``<mask>``.

        Parameters
        ----------
        tokens : torch.Tensor
            Token indices of shape (B, L).

        Returns
        -------
        torch.Tensor
            A copy of *tokens* where eligible positions are replaced with
            ``self.alphabet.mask_idx`` with probability ``self.token_dropout``.
        """
        tokens = tokens.clone()
        eligible = ~torch.isin(tokens, self._special_token_ids)
        drop = torch.rand_like(tokens, dtype=torch.float) < self.token_dropout
        tokens[eligible & drop] = self.alphabet.mask_idx
        return tokens

    def _resolve_input_tokens(
        self, sequences: list[str] | torch.Tensor | None, precursors: torch.Tensor
    ) -> torch.Tensor:
        """Normalise ``sequences`` into a ``(B, L)`` token tensor.

        ``None`` yields an empty ``(B, 0)`` tensor (precursor-only decoding),
        a token tensor passes through, and a list of strings is tokenised via
        the batch converter.
        """
        if sequences is None:
            return torch.empty((precursors.shape[0], 0), dtype=torch.long, device=self.device)
        if isinstance(sequences[0], str):
            _, tokens = self.batch_converter(sequences)
            return tokens
        if isinstance(sequences[0], torch.Tensor):
            assert isinstance(sequences, torch.Tensor)
            return sequences
        raise ValueError("Invalid input type for sequences.")

    # TODO: Split decoder forward into smaller helpers so PLR0912 and C901 suppressions can be removed.
    def forward(  # noqa: PLR0913, PLR0912, C901
        self,
        sequences: list[str] | torch.Tensor | None,
        precursors: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
        encoder_mz: torch.Tensor,
        context: torch.Tensor | None = None,
        packed_encoder: PackedEncoderOutput | None = None,
        *,
        return_aux_cache: bool = False,
        past_key_values: EncoderDecoderCache | None = None,
        step_mass_last: torch.Tensor | None = None,
    ) -> DecoderOutput:
        """
        Generate amino acid predictions for all positions in the sequences.

        For each position in the sequence, predicts probabilities for the next amino acid,
        using only information from previous positions (via causal masking in RoPE self-attention).

        Parameters
        ----------
        sequences : list[str] | torch.Tensor | None
            Input peptide sequences.
            - If a torch.Tensor of shape (B, L): token indices for the sequences.
            - If None: decoding is conditioned only on the precursor embedding (no sequence tokens).
            - Note: The list[str] case is not fully implemented in the current code.
        precursors : torch.Tensor
            Precursor features of shape (B, 3) or (B, 4) with columns:
            - [:, 0]: neutral_mass
            - [:, 1]: charge
            - [:, 2]: precursor_mz (ignored)
            - [:, 3]: rt_norm (optional, only used if include_rt=True)
        memory : torch.Tensor
            Encoder outputs of shape (B, P+1, D), where:
            - P+1 = n_peaks + 1 (the extra position is the learned latent spectrum token)
            - D = dim_model
        memory_key_padding_mask : torch.Tensor
            Boolean mask of shape (B, P+1), dtype=bool.
            True indicates positions in ``memory`` that should be masked (padding).
        encoder_mz : torch.Tensor
            Encoder peak m/z values of shape (B, P+1), used for cross-attention
            RoPE keys. Includes 0.0 for the spectrum token at index 0.
        context : torch.Tensor, optional
            Projected context vectors of shape (B, D) to add to precursor embedding.
            Only used if use_context=True was set during initialization.
        packed_encoder : PackedEncoderOutput, optional
            Packed encoder output for varlen flash cross-attention. When
            provided, cross-attention uses ``flash_attn_varlen_func`` instead
            of padded SDPA. Typically provided during training; ``None``
            during inference (padded path used for HF ``generate()``
            compatibility).
        return_aux_cache : bool, optional
            Whether to return last-layer activations for auxiliary supervision.
            This is not supported on the KV-cache path.
        past_key_values : EncoderDecoderCache, optional
            Mutable self- and cross-attention cache. An empty cache performs
            prefill; a populated cache performs an incremental decode step.
        step_mass_last : torch.Tensor, optional
            Absolute cumulative mass of the newest token, shape ``(B, 1)``.
            Required for cached increments and unused during prefill.

        Returns
        -------
        DecoderOutput
            Structured output with:

            - ``logits``: raw logits before softmax over the vocabulary.
              - If ``sequences`` is provided: (B, L+1, V) where position 0 is the
                precursor embedding and positions 1 to L are sequence positions.
              - If ``sequences`` is None: (B, 1, V) for the precursor step only.
            - ``tokens``: the input token tensor used by the decoder.
              - If ``sequences`` is provided: shape (B, L)
              - If ``sequences`` is None: shape (B, 0) - one empty sequence per batch row
            - ``aux``: a :class:`DecoderAuxCache` when ``return_aux_cache=True``,
              otherwise ``None``.
        """
        if past_key_values is not None:
            self._validate_cached_forward(
                return_aux_cache=return_aux_cache,
                packed_encoder=packed_encoder,
            )
            return self._forward_cached(
                sequences,
                precursors,
                memory,
                memory_key_padding_mask,
                encoder_mz,
                context,
                past_key_values,
                step_mass_last,
            )

        tokens = self._resolve_input_tokens(sequences, precursors)

        embed_tokens = tokens
        if self.training and self.token_dropout > 0 and sequences is not None:
            embed_tokens = self._apply_token_dropout(tokens)

        precursor_embedding = self._encode_precursors(precursors)  # (batch, 1, dim_model)

        if self.use_context and context is not None:
            precursor_embedding = precursor_embedding + context.unsqueeze(1)  # (B, D) -> (B, 1, D)

        aa_embeddings = self.aa_encoder(embed_tokens) * self.embed_scale if sequences is not None else None
        tgt = precursor_embedding if sequences is None else torch.cat([precursor_embedding, aa_embeddings], dim=1)

        positions = torch.arange(tgt.shape[1], device=self.device)
        tgt = self.embed_dropout(tgt + self.pos_embedding(positions))

        if sequences is not None:
            # also mask the cumulative mass to ensure that we don't leak masked token information
            cum_mass = compute_cumulative_mass(embed_tokens, self.token_masses)  # (B, L)

            step_mass = F.pad(cum_mass, (1, 0), value=0.0)  # (B, L+1) — 0 for precursor
        else:
            step_mass = torch.zeros(tgt.shape[0], 1, device=self.device)  # (B, 1)

        self_rope = self.mass_basis(step_mass)
        self_rope_neg = negate_rope(self_rope)

        aux_cross_tgt: torch.Tensor | None = None
        aux_memory: torch.Tensor | None = None

        if packed_encoder is not None:
            tgt, aux_cross_tgt, aux_memory = self._forward_varlen_cross(
                tgt,
                packed_encoder,
                self_rope,
                self_rope_neg,
                step_mass,
                tokens,
                return_aux_cache=return_aux_cache,
            )
        else:
            cross_rope_q = self_rope
            cross_rope_q_neg = self_rope_neg
            cross_rope_k = self.mass_basis(encoder_mz)
            cross_rope_k_charge2 = (
                self.mass_basis(2.0 * encoder_mz) if self.cross_attn_geometry_mode == "multislope" else None
            )

            for layer_idx, layer in enumerate(self.layers):
                if return_aux_cache and layer_idx == len(self.layers) - 1:
                    tgt, cross_tgt = layer(
                        tgt,
                        memory,
                        self_rope,
                        self_rope_neg,
                        cross_rope_q,
                        cross_rope_q_neg,
                        cross_rope_k,
                        memory_padding_mask=memory_key_padding_mask,
                        cross_rope_k_charge2=cross_rope_k_charge2,
                        return_cross_inputs=True,
                    )
                    aux_cross_tgt = cross_tgt
                    aux_memory = memory
                else:
                    tgt = layer(
                        tgt,
                        memory,
                        self_rope,
                        self_rope_neg,
                        cross_rope_q,
                        cross_rope_q_neg,
                        cross_rope_k,
                        memory_padding_mask=memory_key_padding_mask,
                        cross_rope_k_charge2=cross_rope_k_charge2,
                    )

        if self.final_norm is not None:
            tgt = self.final_norm(tgt)

        logits = self.final(tgt)

        aux_cache = None
        if return_aux_cache:
            if aux_cross_tgt is None or aux_memory is None:
                raise RuntimeError(
                    "Decoder aux cache requested but last-layer activations were not captured "
                    "(the decoder must have at least one layer)."
                )
            aux_cache = DecoderAuxCache(
                cross_tgt=aux_cross_tgt,
                memory=aux_memory,
                step_mass=step_mass,
                hidden_states=tgt,
                tokens=tokens,
            )

        return DecoderOutput(logits=logits, tokens=tokens, aux=aux_cache)

    @staticmethod
    def _validate_cached_forward(
        *,
        return_aux_cache: bool,
        packed_encoder: PackedEncoderOutput | None,
    ) -> None:
        """Validate options that the KV-cache decoder path cannot support."""
        if return_aux_cache:
            raise ValueError("return_aux_cache is not supported on the KV-cache decode path.")
        if packed_encoder is not None:
            raise ValueError("packed_encoder is not supported on the KV-cache decode path.")

    def _forward_cached(  # noqa: PLR0913
        self,
        sequences: torch.Tensor | None,
        precursors: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
        encoder_mz: torch.Tensor,
        context: torch.Tensor | None,
        past_key_values: EncoderDecoderCache,
        step_mass_last: torch.Tensor | None,
    ) -> DecoderOutput:
        """Incremental forward pass backed by an encoder-decoder KV cache.

        Two regimes, selected by the current self-attention cache length:

        - **Prefill** (cache empty): embeds the precursor slot plus any seed tokens
          exactly as the no-cache path, populating self- and cross-attention caches.
        - **Increment** (cache non-empty): embeds a single new token, using its
          absolute position (``self_attention_cache.get_seq_length()``) and cumulative
          mass (``step_mass_last``) so cached post-RoPE keys never need re-rotation.

        Parameters
        ----------
        sequences : torch.Tensor or None
            Token ids. Seed tokens ``(B, L_seed)`` on prefill; a single new token
            ``(B, 1)`` on increments. ``None`` (precursor-only) is allowed at prefill.
        precursors : torch.Tensor
            Precursor features, shape ``(B, >=3)``.
        memory : torch.Tensor
            Encoder outputs, shape ``(B, S, D)``.
        memory_key_padding_mask : torch.Tensor
            Boolean encoder padding mask, shape ``(B, S)``, True = masked.
        encoder_mz : torch.Tensor
            Encoder peak m/z, shape ``(B, S)``.
        context : torch.Tensor or None
            Projected context vectors, shape ``(B, D)``; only added at the precursor
            slot during prefill.
        past_key_values : EncoderDecoderCache
            Cache holding self- and cross-attention states.
        step_mass_last : torch.Tensor or None
            Cumulative mass of the new token, shape ``(B, 1)``. Required on increments.

        Returns
        -------
        DecoderOutput
            Logits ``(B, T, V)`` (``T = L_self`` on prefill, ``1`` on increments).
        """
        tokens = sequences
        past_len = past_key_values.get_seq_length()

        if past_len == 0:
            precursor_embedding = self._encode_precursors(precursors)
            if self.use_context and context is not None:
                precursor_embedding = precursor_embedding + context.unsqueeze(1)
            if tokens is None or tokens.shape[1] == 0:
                tgt = precursor_embedding
                step_mass = torch.zeros(tgt.shape[0], 1, device=self.device)
            else:
                aa_embeddings = self.aa_encoder(tokens) * self.embed_scale
                tgt = torch.cat([precursor_embedding, aa_embeddings], dim=1)
                cum_mass = compute_cumulative_mass(tokens, self.token_masses)
                step_mass = F.pad(cum_mass, (1, 0), value=0.0)
            positions = torch.arange(tgt.shape[1], device=self.device)
            tgt = self.embed_dropout(tgt + self.pos_embedding(positions))
        else:
            if step_mass_last is None:
                raise ValueError("step_mass_last is required on KV-cache increments.")
            if tokens is None:
                raise ValueError("A new token is required on KV-cache increments.")
            pos = torch.tensor([past_len], device=self.device)
            tgt = self.aa_encoder(tokens) * self.embed_scale
            tgt = tgt + self.pos_embedding(pos)
            tgt = self.embed_dropout(tgt)
            step_mass = step_mass_last

        self_rope = self.mass_basis(step_mass)
        self_rope_neg = negate_rope(self_rope)
        needs_cross_rope = any(
            not past_key_values.is_updated.get(layer_idx, False) for layer_idx in range(len(self.layers))
        )
        cross_rope_k = self.mass_basis(encoder_mz) if needs_cross_rope else None
        cross_rope_k_charge2 = (
            self.mass_basis(2.0 * encoder_mz)
            if needs_cross_rope and self.cross_attn_geometry_mode == "multislope"
            else None
        )
        cached_state = CachedDecoderState(
            self_attention=self_rope,
            self_attention_neg=self_rope_neg,
            cross_attention_key=cross_rope_k,
            cross_attention_key_charge2=cross_rope_k_charge2,
            cache=past_key_values,
        )

        for layer_idx, layer in enumerate(self.layers):
            tgt = layer.forward_cached(
                tgt,
                memory,
                cached_state,
                memory_key_padding_mask,
                layer_idx,
            )

        if self.final_norm is not None:
            tgt = self.final_norm(tgt)

        logits = self.final(tgt)
        out_tokens = (
            tokens
            if tokens is not None
            else torch.empty((precursors.shape[0], 0), dtype=torch.long, device=self.device)
        )
        return DecoderOutput(logits=logits, tokens=out_tokens, aux=None)

    def _forward_varlen_cross(  # noqa: PLR0913
        self,
        tgt: torch.Tensor,
        packed_encoder: PackedEncoderOutput,
        self_rope: torch.Tensor,
        self_rope_neg: torch.Tensor,
        step_mass: torch.Tensor,
        tokens: torch.Tensor,
        *,
        return_aux_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run decoder layers with varlen cross-attention.

        Parameters
        ----------
        tgt : torch.Tensor
            Padded decoder hidden states, shape ``(B, T, D)``.
        packed_encoder : PackedEncoderOutput
            Packed encoder data (memory, cu_seqlens, indices, RoPE).
        self_rope : torch.Tensor
            Self-attention RoPE, shape ``(B, T, rotary_dim)``.
        self_rope_neg : torch.Tensor
            Negated self-attention RoPE, same shape.
        step_mass : torch.Tensor
            Cumulative mass at each decoder position, shape ``(B, T)``.
        tokens : torch.Tensor
            Token indices, shape ``(B, L)`` where ``T = L + 1``.

        Returns
        -------
        tgt : torch.Tensor
            Decoder output, shape ``(B, T, D)``.
        aux_cross_tgt : torch.Tensor or None
            Normalized last-layer cross-attention input, shape ``(B, T, D)``;
            ``None`` unless ``return_aux_cache`` is set.
        aux_memory : torch.Tensor or None
            Last-layer encoder memory padded to ``(B, S, D)``; ``None`` unless
            ``return_aux_cache`` is set.
        """
        b, t = tgt.shape[0], tgt.shape[1]

        dec_valid = torch.ones(b, t, dtype=torch.bool, device=tgt.device)
        dec_valid[:, 1:] = tokens != self.alphabet.padding_idx
        _, indices_q, cu_seqlens_q, max_seqlen_q, _ = unpad_input(
            tgt,
            dec_valid,
        )

        step_mass_packed = step_mass.reshape(-1)[indices_q]
        cross_rope_q_packed = self.mass_basis(step_mass_packed)
        cross_rope_q_neg_packed = negate_rope(cross_rope_q_packed)
        cross_rope_k_packed_charge2 = (
            self.mass_basis(2.0 * packed_encoder.mz_k_packed) if self.cross_attn_geometry_mode == "multislope" else None
        )
        aux_cross_tgt = None
        aux_memory = None
        for layer_idx, layer in enumerate(self.layers):
            if return_aux_cache and layer_idx == len(self.layers) - 1:
                tgt, cross_tgt = layer.forward_varlen_cross(
                    tgt,
                    packed_encoder.memory_packed,
                    self_rope,
                    self_rope_neg,
                    cross_rope_q_packed,
                    cross_rope_q_neg_packed,
                    packed_encoder.rope_k_packed,
                    cu_seqlens_q,
                    packed_encoder.cu_seqlens_k,
                    max_seqlen_q,
                    packed_encoder.max_seqlen_k,
                    indices_q,
                    t,
                    cross_rope_k_packed_charge2=cross_rope_k_packed_charge2,
                    return_cross_inputs=True,
                )
                aux_cross_tgt = cross_tgt
                aux_memory = pad_input(
                    packed_encoder.memory_packed,
                    packed_encoder.indices_k,
                    b,
                    packed_encoder.seq_len_k,
                )
            else:
                tgt = layer.forward_varlen_cross(
                    tgt,
                    packed_encoder.memory_packed,
                    self_rope,
                    self_rope_neg,
                    cross_rope_q_packed,
                    cross_rope_q_neg_packed,
                    packed_encoder.rope_k_packed,
                    cu_seqlens_q,
                    packed_encoder.cu_seqlens_k,
                    max_seqlen_q,
                    packed_encoder.max_seqlen_k,
                    indices_q,
                    t,
                    cross_rope_k_packed_charge2=cross_rope_k_packed_charge2,
                )

        return tgt, aux_cross_tgt, aux_memory

    @property
    def device(self) -> torch.device:
        """The current device for the model."""
        return next(self.parameters()).device
