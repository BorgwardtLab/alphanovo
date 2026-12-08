"""Inference storage for per-beam peptide history and per-spectrum encoder projections."""

from typing import NamedTuple

import torch
from torch import Tensor


class PackedProjections(NamedTuple):
    """Decoder-layer weights in the decoding dtype, cast once per generation call instead of at every step.

    The self-attention and SwiGLU input weights are concatenated so that each replaces several matrix
    multiplies. ``gate_up`` and ``down`` are None for a feed-forward block other than SwiGLU.
    """

    self_weight: Tensor
    self_bias: Tensor
    self_out_weight: Tensor
    self_out_bias: Tensor
    cross_query_weight: Tensor
    cross_query_bias: Tensor
    cross_out_weight: Tensor
    cross_out_bias: Tensor
    gate_up: Tensor | None
    down: Tensor | None


HISTORY_BLOCK_POSITIONS = 32
"""Peptide positions by which the history grows.

Few peptides need more than one block, so a history sized for ``max_length`` would mostly hold unused positions.
Growing in whole blocks keeps the tensor sizes few, so the caching allocator can reuse them across batches.
"""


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
        self.self_kv: list[Tensor]
        self.cross_kv: list[Tensor]
        self.cross_mask: Tensor

    def allocate(self, *, cross_kv: list[Tensor], padding_mask: Tensor) -> None:
        """Keep the encoder keys and values and start an empty peptide history in their dtype and on their device.

        Parameters
        ----------
        cross_kv : list[Tensor]
            Each decoder layer's stacked encoder keys and values, shape ``(2, spectra, heads, peaks, head_dim)``.
        padding_mask : Tensor
            True at padded peaks, shape ``(spectra, peaks)``.

        Notes
        -----
        Every layer has its own tensors, each a fraction of a GiB at large batches. The caching allocator can place
        those in memory that the encoder's intermediate tensors freed, where a stack of all layers needs a separate
        contiguous block of several GiB, and for the encoder keys and values one whose size changes with each batch.
        """
        _, spectra, heads, peaks, head_dim = cross_kv[0].shape
        self.self_kv = [layer.new_empty((2, spectra * self.beams, heads, 0, head_dim)) for layer in cross_kv]
        self.cross_kv = cross_kv
        self.cross_mask = cross_kv[0].new_zeros((spectra, 1, 1, peaks))
        self.cross_mask.masked_fill_(padding_mask[:, None, None, :], -torch.inf)

    def reserve(self, positions: int) -> None:
        """Grow the peptide history in whole blocks to hold ``positions`` positions per beam.

        Parameters
        ----------
        positions : int
            Peptide positions, including the precursor slot, that the next write needs.
        """
        if positions <= self.self_kv[0].size(-2):
            return
        capacity = -(-positions // HISTORY_BLOCK_POSITIONS) * HISTORY_BLOCK_POSITIONS
        for i, history in enumerate(self.self_kv):
            # Positions past ``length`` are never read, so they need no initial values.
            grown = history.new_empty((*history.shape[:-2], capacity, history.size(-1)))
            grown[..., : self.length, :] = history[..., : self.length, :]
            self.self_kv[i] = grown

    def get_seq_length(self) -> int:
        """Return the number of populated peptide positions for Hugging Face generation."""
        return self.length

    @torch.inference_mode()
    def reorder_cache(self, beam_idx: Tensor) -> None:
        """Gather each surviving beam's history from its parent after Hugging Face beam selection."""
        # index_select reads whole rows, where a gather with the beam index expanded to the history shape is an
        # order of magnitude slower on MPS. It selects into a new tensor because parents may be overwritten before
        # they are read, and because MPS in torch 2.10 writes a strided ``out`` as if it were contiguous.
        for layer in self.self_kv:
            history = layer[..., : self.length, :]
            history.copy_(history.index_select(1, beam_idx))
