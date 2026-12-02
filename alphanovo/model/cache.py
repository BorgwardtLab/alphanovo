"""Inference storage for per-beam peptide history and per-spectrum encoder projections."""

from typing import NamedTuple

import torch
from torch import Tensor


class PackedProjections(NamedTuple):
    """Concatenated decoder-layer weights that replace several matrix multiplies per cached step."""

    self_weight: Tensor
    self_bias: Tensor
    gate_up: Tensor | None


class DecoderCache:
    """Attention state for one directional generation call.

    Prefill runs once per spectrum and copies its seed keys and values to every beam.
    Each later step appends one position per beam. Encoder keys, values and the peak
    padding mask are stored once per spectrum and shared by its beams.
    ``PeptideDecoder.forward_candidates`` reads whole candidates as beams and keeps no
    peptide history.

    Parameters
    ----------
    beams : int
        Number of peptide histories per input spectrum.
    """

    def __init__(self, beams: int) -> None:
        self.beams = beams
        self.length = 0
        self.div_term: Tensor
        self.projections: list[PackedProjections]
        self.self_kv: Tensor
        self.cross_kv: Tensor
        self.cross_mask: Tensor
        self.reorder_scratch: Tensor | None = None

    def allocate(self, *, layers: int, capacity: int, cross_keys: Tensor) -> None:
        """Allocate storage on the device and in the dtype of the first layer's encoder keys.

        Parameters
        ----------
        layers : int
            Number of decoder layers.
        capacity : int
            Maximum peptide positions, including the precursor slot.
        cross_keys : Tensor
            Projected encoder keys of shape ``(spectra, heads, peaks, head_dim)``.
        """
        spectra, heads, peaks, head_dim = cross_keys.shape
        self.self_kv = cross_keys.new_zeros((2, layers, spectra * self.beams, heads, capacity, head_dim))
        self.cross_kv = cross_keys.new_zeros((2, layers, spectra, heads, peaks, head_dim))
        self.cross_mask = cross_keys.new_zeros((spectra, 1, 1, peaks))

    def get_seq_length(self) -> int:
        """Return the number of populated peptide positions for Hugging Face generation."""
        return self.length

    @torch.inference_mode()
    def reorder_cache(self, beam_idx: Tensor) -> None:
        """Gather each surviving beam's history from its parent after Hugging Face beam selection."""
        if self.reorder_scratch is None:
            self.reorder_scratch = torch.empty_like(self.self_kv)
        history = self.self_kv[..., : self.length, :]
        scratch = self.reorder_scratch[..., : self.length, :]
        parents = beam_idx.view(1, 1, -1, 1, 1, 1).expand_as(history)
        # Gather into scratch first: parents may be overwritten before they are read.
        torch.gather(history, 2, parents, out=scratch)
        self.self_kv, self.reorder_scratch = self.reorder_scratch, self.self_kv
