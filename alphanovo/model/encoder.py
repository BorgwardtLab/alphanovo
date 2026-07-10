"""Encoder module."""

import torch
from alphabase.constants.atom import MASS_PROTON
from depthcharge.components.encoders import PeakEncoder

from alphanovo.dataset.peak_features import NUM_PEAK_FEATURES
from alphanovo.model.packing import EncoderOutput, PackedEncoderOutput

try:
    from flash_attn.bert_padding import pad_input, unpad_input

    _FLASH_ATTN_AVAILABLE = True
except ImportError:
    _FLASH_ATTN_AVAILABLE = False
from alphanovo.model.rope import MassBasis, RoPEEncoderLayer, negate_rope


class SpectrumEncoder(torch.nn.Module):
    """A Transformer-based encoder for tandem mass spectra with RoPE.

    This module embeds a batch of variable-length spectra into a fixed-width
    latent representation suitable for cross-attending peptide decoders.
    Rotary Positional Embeddings (RoPE) on continuous m/z values encode
    peak spacing directly inside the attention dot product.

    Each input spectrum is provided as a padded list of peaks with m/z and
    intensity. A learned "spectrum token" is prepended to the peak embeddings
    so the encoder output length becomes (n_peaks + 1). A boolean key-padding
    mask is returned alongside the latents to indicate padding positions.

    Parameters
    ----------
    dim_model : int, optional
        Latent dimensionality D for peak and spectrum embeddings. Default: 128.
    n_head : int, optional
        Number of attention heads per encoder layer. ``dim_model`` must be
        divisible by ``n_head``. Default: 8.
    dim_feedforward : int, optional
        Hidden size of the feed-forward layers in Transformer blocks. Default: 1024.
    n_layers : int, optional
        Number of encoder layers. Default: 1.
    activation : str, optional
        Activation used by encoder layers (e.g., "gelu", "relu"). Default: "gelu".
    dropout : float, optional
        Dropout probability for Transformer layers. Default: 0.0.
    peak_encoder : bool, optional
        If True, use a ``PeakEncoder`` to embed m/z and intensity; otherwise, use
        a linear layer over the raw 2D inputs. Default: True.
    dim_intensity : int | None, optional
        When using ``PeakEncoder``, number of channels reserved for intensity
        features; the remainder of ``dim_model`` is used for m/z encoding. If None,
        intensity is projected to ``dim_model`` and combined with m/z internally.
    use_context : bool, optional
        If True, accept optional context vectors for conditioning. Default: False.
    use_precursor_pseudo_peak : bool, optional
        If True, prepend a precursor pseudo-peak after the spectrum token.
        The pseudo-peak is built from precursor z=1 m/z and a learned
        intensity scalar. Default: False.
    use_precursor_pseudo_peak_charge2 : bool, optional
        If True, prepend an independent synthetic z=2 precursor pseudo-peak
        after any z=1 precursor pseudo-peak. Default: False.
    final_layer_norm : bool, optional
        If True, apply LayerNorm after all encoder layers. Default: False.
    varlen : bool, optional
        If True, use flash-attn varlen packing to eliminate padding waste in
        self-attention. Requires ``flash-attn`` to be installed; raises
        ``ImportError`` at init if missing. Default: False.
    rope_lambda_max : float, optional
        Maximum wavelength for RoPE frequency schedule. Default: 1e4.
    rope_lambda_min : float, optional
        Minimum wavelength for RoPE frequency schedule. Default: 1e-5.
    partial_rotary_factor : float, optional
        Fraction of head dimensions that receive RoPE (0, 1]. The remaining
        dimensions are position-free content channels. Default: 1.0 (full RoPE).

    Attributes
    ----------
    latent_spectrum : torch.nn.Parameter
        Learnable spectrum token of shape (1, 1, D) that is prepended to peak
        embeddings for every spectrum in the batch.
    peak_encoder : torch.nn.Module
        Module that maps raw peak pairs (m/z, intensity) to D-dimensional embeddings.
    layers : torch.nn.ModuleList
        Stack of :class:`RoPEEncoderLayer` operating over the sequence
        [spectrum_token, peak_1, ..., peak_P].
    mass_basis : MassBasis
        Computes RoPE sin/cos embeddings from m/z values.

    Input
    -----
    spectra : torch.Tensor
        Shape (B, P, 2). Padded peaks per spectrum. Padding
        positions must be all-zeros across both channels (m/z and intensity).
    context : torch.Tensor, optional
        Shape (B, D). Projected context vectors to add to the spectrum token.
        Only used if use_context=True.

    Output
    ------
    latent : torch.Tensor
        Shape (B, P+1, D). Encoder representations for the spectrum token (index 0)
        followed by each peak.
    mem_mask : torch.Tensor
        Shape (B, P+1), dtype=bool. True indicates positions that should be
        masked (ignored) by attention. The prepended spectrum token is always
        unmasked (False). Padded peak positions are True.
    encoder_mz : torch.Tensor
        Shape (B, P+1). The m/z values used for RoPE, with 0.0 for the
        spectrum token. Returned for the decoder's cross-attention RoPE.
    packed_encoder : PackedEncoderOutput | None
        Packed encoder data for varlen cross-attention in the decoder.
        None when flash_attn is not available or packing cannot be used.

    Notes
    -----
    - Padding detection uses ``zeros = ~spectra.sum(dim=2).bool()``. Ensure padded
      peaks have both m/z and intensity equal to 0.
    - The returned ``mem_mask`` is suitable for PyTorch's ``src_key_padding_mask``
      (True = masked) in ``nn.TransformerEncoder``.

    Example
    -------
    >>> B, P, D = 8, 150, 128
    >>> spectra = torch.zeros(B, P, 2).float()         # (B, P, 2)
    >>> encoder = SpectrumEncoder(dim_model=D, n_layers=2, n_head=8)
    >>> latent, mem_mask, encoder_mz, packed = encoder(spectra)
    >>> latent.shape, mem_mask.shape, encoder_mz.shape
    (torch.Size([8, 151, 128]), torch.Size([8, 151]), torch.Size([8, 151]))
    """

    main_input_name = "spectra"

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        dim_model: int = 128,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 1,
        activation: str = "gelu",
        dropout: float = 0,
        dim_intensity: int | None = None,
        *,
        peak_encoder: bool = True,
        use_context: bool = False,
        use_precursor_pseudo_peak: bool = False,
        use_precursor_pseudo_peak_charge2: bool = False,
        enable_peak_features: bool = False,
        final_layer_norm: bool = False,
        varlen: bool = False,
        rope_lambda_max: float = 1e4,
        rope_lambda_min: float = 1e-5,
        partial_rotary_factor: float = 1.0,
    ) -> None:
        """Initialize a SpectrumEncoder."""
        super().__init__()

        if varlen and not _FLASH_ATTN_AVAILABLE:
            raise ImportError("flash-attn is required when varlen=True. Install with: pip install flash-attn")
        self.varlen = varlen

        self.use_context = use_context
        self.use_precursor_pseudo_peak = use_precursor_pseudo_peak
        self.use_precursor_pseudo_peak_charge2 = use_precursor_pseudo_peak_charge2
        self.latent_spectrum = torch.nn.Parameter(torch.randn(1, 1, dim_model))
        self.precursor_peak_intensity = (
            torch.nn.Parameter(torch.randn(1, 1, 1)) if self.use_precursor_pseudo_peak else None
        )
        self.precursor_peak_intensity_charge2 = (
            torch.nn.Parameter(torch.randn(1, 1, 1)) if self.use_precursor_pseudo_peak_charge2 else None
        )

        if peak_encoder:
            self.peak_encoder = PeakEncoder(
                dim_model,
                dim_intensity=dim_intensity,
            )
        else:
            self.peak_encoder = torch.nn.Linear(2, dim_model)

        head_dim = dim_model // n_head
        rotary_dim = int(head_dim * partial_rotary_factor) // 2 * 2
        self.mass_basis = MassBasis(rotary_dim, lambda_max=rope_lambda_max, lambda_min=rope_lambda_min)

        self.layers = torch.nn.ModuleList(
            [
                RoPEEncoderLayer(
                    dim_model=dim_model,
                    n_head=n_head,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(n_layers)
            ]
        )

        self.peak_feature_proj = (
            torch.nn.Linear(NUM_PEAK_FEATURES, dim_model, bias=False) if enable_peak_features else None
        )

        self.final_norm = torch.nn.LayerNorm(dim_model) if final_layer_norm else None

    def forward(
        self,
        spectra: torch.Tensor,
        context: torch.Tensor | None = None,
        peak_features: torch.Tensor | None = None,
        precursors: torch.Tensor | None = None,
        encoder_shift: torch.Tensor | None = None,
    ) -> EncoderOutput:
        """The forward pass.

        Parameters
        ----------
        spectra : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra to embed. Axis 0 represents a mass spectrum, axis 1
            contains the peaks in the mass spectrum, and axis 2 is essentially
            a 2-tuple specifying the m/z-intensity pair for each peak. These
            should be zero-padded, such that all of the spectra in the batch
            are the same length.
        precursors : torch.Tensor of shape (n_spectra, 3+) or None, optional
            Precursor information with neutral mass in column 0. Required when
            encoder precursor pseudo-peaks are enabled.
        context : torch.Tensor of shape (n_spectra, dim_model), optional
            Projected context vectors to add to the spectrum token. Only used
            if use_context=True was set during initialization.
        peak_features : torch.Tensor of shape (n_spectra, n_peaks, 8), optional
            Engineered per-peak features. Only used if enable_peak_features=True
            was set during initialization.

        Returns
        -------
        latent : torch.Tensor of shape (n_spectra, n_peaks + 1, dim_model)
            The latent representations for the spectrum and each of its
            peaks.
        mem_mask : torch.Tensor
            The memory mask specifying which elements were padding in `spectra`.
        encoder_mz : torch.Tensor of shape (n_spectra, n_peaks + 1)
            The m/z values used for RoPE (0.0 for the spectrum token),
            needed by the decoder for cross-attention RoPE.
        packed_encoder : PackedEncoderOutput or None
            Packed encoder data for varlen cross-attention in the decoder.
            None when flash_attn is not available or packing cannot be used.
        """
        zeros = ~spectra.sum(dim=2).bool()
        peaks = self.peak_encoder(spectra)

        if self.peak_feature_proj is not None and peak_features is not None:
            peaks = peaks + self.peak_feature_proj(peak_features)

        latent_spectra = self.latent_spectrum.expand(peaks.shape[0], -1, -1)

        if encoder_shift is not None:
            if encoder_shift.shape[-1] != latent_spectra.shape[-1]:
                raise ValueError(
                    f"encoder_shift width must match dim_model: {encoder_shift.shape[-1]} != {latent_spectra.shape[-1]}"
                )
            shift = encoder_shift
            if shift.ndim == 1:
                shift = shift.view(1, 1, -1)
            elif shift.ndim == 2:
                shift = shift.unsqueeze(1)
            else:
                raise ValueError("encoder_shift must have shape (D,) or (B, D).")
            latent_spectra = latent_spectra + shift

        if self.use_context and context is not None:
            latent_spectra = latent_spectra + context.unsqueeze(1)  # (B, D) -> (B, 1, D)

        prefix_embeddings = [latent_spectra]
        prefix_mask = [torch.zeros((spectra.shape[0], 1), dtype=torch.bool, device=zeros.device)]
        prefix_mz = [torch.zeros((spectra.shape[0], 1), dtype=spectra.dtype, device=spectra.device)]

        if self.use_precursor_pseudo_peak:
            precursor_embed, precursor_mz = self._encode_precursor_pseudo_peak(
                precursors,
                spectra,
            )
            prefix_embeddings.append(precursor_embed)
            prefix_mask.append(torch.zeros((spectra.shape[0], 1), dtype=torch.bool, device=zeros.device))
            prefix_mz.append(precursor_mz)

        if self.use_precursor_pseudo_peak_charge2:
            precursor_embed, precursor_mz = self._encode_precursor_pseudo_peak_charge2(
                precursors,
                spectra,
            )
            prefix_embeddings.append(precursor_embed)
            prefix_mask.append(torch.zeros((spectra.shape[0], 1), dtype=torch.bool, device=zeros.device))
            prefix_mz.append(precursor_mz)

        mask = torch.cat([*prefix_mask, zeros], dim=1)
        encoder_mz = torch.cat([*prefix_mz, spectra[:, :, 0]], dim=1)
        peaks = torch.cat([*prefix_embeddings, peaks], dim=1)

        if self.varlen:
            peaks, packed_encoder = self._forward_varlen(peaks, mask, encoder_mz)
        else:
            peaks, packed_encoder = self._forward_padded(peaks, mask, encoder_mz), None

        return EncoderOutput(peaks, mask, encoder_mz, packed_encoder)

    def _forward_varlen(
        self,
        peaks: torch.Tensor,
        mask: torch.Tensor,
        encoder_mz: torch.Tensor,
    ) -> tuple[torch.Tensor, PackedEncoderOutput]:
        valid_mask = ~mask
        b = peaks.shape[0]
        seq_len = peaks.shape[1]

        peaks_packed, indices, cu_seqlens, max_seqlen, _ = unpad_input(peaks, valid_mask)

        mz_packed = encoder_mz.reshape(-1)[indices]
        rope_packed = self.mass_basis(mz_packed)
        rope_neg_packed = negate_rope(rope_packed)

        for layer in self.layers:
            peaks_packed = layer.forward_varlen(peaks_packed, rope_packed, rope_neg_packed, cu_seqlens, max_seqlen)

        if self.final_norm is not None:
            peaks_packed = self.final_norm(peaks_packed)

        rope_k_packed = self.mass_basis(mz_packed)

        packed_encoder = PackedEncoderOutput(
            memory_packed=peaks_packed,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_k=max_seqlen,
            seq_len_k=seq_len,
            indices_k=indices,
            rope_k_packed=rope_k_packed,
            mz_k_packed=mz_packed,
        )

        peaks = pad_input(peaks_packed, indices, b, seq_len)
        return peaks, packed_encoder

    def _forward_padded(
        self,
        peaks: torch.Tensor,
        mask: torch.Tensor,
        encoder_mz: torch.Tensor,
    ) -> torch.Tensor:
        rope = self.mass_basis(encoder_mz)
        rope_neg = negate_rope(rope)

        for layer in self.layers:
            peaks = layer(peaks, rope, rope_neg, padding_mask=mask)

        if self.final_norm is not None:
            peaks = self.final_norm(peaks)

        return peaks

    def _encode_precursor_pseudo_peak(
        self,
        precursors: torch.Tensor | None,
        spectra: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a z=1 precursor pseudo-peak."""
        if precursors is None:
            raise ValueError("precursors must be provided when use_precursor_pseudo_peak=True.")

        precursor_mz = precursors[:, None, [0]].to(device=spectra.device, dtype=spectra.dtype) + MASS_PROTON
        intensity = self.precursor_peak_intensity.expand(spectra.shape[0], -1, -1).to(dtype=spectra.dtype)
        pseudo_peak = torch.cat([precursor_mz, intensity], dim=2)
        return self.peak_encoder(pseudo_peak), precursor_mz.squeeze(-1)

    def _encode_precursor_pseudo_peak_charge2(
        self,
        precursors: torch.Tensor | None,
        spectra: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a synthetic z=2 precursor pseudo-peak."""
        if precursors is None:
            raise ValueError("precursors must be provided when use_precursor_pseudo_peak_charge2=True.")

        precursor_mz = (
            precursors[:, None, [0]].to(device=spectra.device, dtype=spectra.dtype) + (2.0 * MASS_PROTON)
        ) / 2.0
        intensity = self.precursor_peak_intensity_charge2.expand(spectra.shape[0], -1, -1).to(dtype=spectra.dtype)
        pseudo_peak = torch.cat([precursor_mz, intensity], dim=2)
        return self.peak_encoder(pseudo_peak), precursor_mz.squeeze(-1)

    @property
    def peak_token_start_idx(self) -> int:
        """Index of the first real observed peak in encoder outputs."""
        return 1 + int(self.use_precursor_pseudo_peak) + int(self.use_precursor_pseudo_peak_charge2)

    @property
    def device(self) -> torch.device:
        """The current device for the model."""
        return next(self.parameters()).device
