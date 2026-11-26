"""Inference storage for per-beam peptide history and per-spectrum encoder projections."""

from weakref import ReferenceType, ref

import torch
from torch import Tensor
from torch._dynamo import mark_static_address


class DecoderBuffers:
    """Fixed-size attention storage for a batch of spectra and its beams.

    Parameters
    ----------
    shape : tuple[int, int, int, int, int]
        Decoder layers, spectra, attention heads, peptide capacity and head width.
    beams : int
        Number of beams per spectrum.
    peaks : int
        Padded spectrum width.
    reference : Tensor
        Supplies the projection device and dtype.
    """

    def __init__(self, shape: tuple[int, int, int, int, int], beams: int, peaks: int, reference: Tensor) -> None:
        layers, spectra, heads, capacity, width = shape
        self.self_kv = reference.new_zeros((2, layers, spectra * beams, heads, capacity, width))
        # Give the compiler disjoint writable inputs. Slicing the whole allocation
        # inside the graph makes functionalization copy every layer on each update.
        keys, values = self.self_kv.unbind()
        self.layer_keys = keys.unbind()
        self.layer_values = values.unbind()
        self.reserve_peaks(spectra, peaks)
        self.positions = torch.arange(capacity, device=reference.device)
        self.position = torch.zeros(1, device=reference.device, dtype=torch.long)
        self.reorder_buffer = torch.empty_like(self.self_kv) if beams > 1 else None

    def reserve_peaks(self, spectra: int, peaks: int) -> None:
        """Replace the spectrum projections and their padding mask before the next prefill."""
        _, layers, _, heads, _, width = self.self_kv.shape
        # Publish the pair together so a failed allocation preserves the previous capacity.
        self.cross_kv, self.cross_mask = (
            self.self_kv.new_zeros((2, layers, spectra, heads, peaks, width)),
            self.self_kv.new_full((spectra, 1, 1, peaks), -torch.inf),
        )

    @torch.inference_mode()
    def reorder(self, indices: Tensor, length: int) -> None:
        """Gather live peptide histories before overwriting their parent beams."""
        assert self.reorder_buffer is not None
        history = self.self_kv[..., :length, :]
        scratch = self.reorder_buffer[..., :length, :]
        parents = indices.view(1, 1, -1, 1, 1, 1).expand_as(history)
        torch.gather(history, 2, parents, out=scratch)
        history.copy_(scratch)


class DecoderCache:
    """State for one directional generation call.

    Parameters
    ----------
    beams : int
        Number of peptide histories per input spectrum.
    compile_decoder : bool
        Whether to request compiled single-token increments on CUDA.
    """

    def __init__(self, beams: int, *, compile_decoder: bool) -> None:
        self.beams = beams
        self.compile_decoder = compile_decoder
        self.length = 0
        self.buffers: DecoderBuffers
        self.div_term: Tensor

    def get_seq_length(self) -> int:
        """Return the number of populated peptide positions for Hugging Face generation."""
        return self.length

    def reorder_cache(self, beam_idx: Tensor) -> None:
        """Reorder peptide histories after Hugging Face beam selection."""
        self.buffers.reorder(beam_idx, self.length)


class DecoderBufferPool:
    """Share attention storage across sequential decoder directions and batches."""

    def __init__(self) -> None:
        self.buffers: DecoderBuffers | None = None
        self.owner: ReferenceType[DecoderCache] | None = None

    def clear(self) -> None:
        """Release the decoder's graph storage when model mode, device or dtype changes."""
        self.buffers = self.owner = None

    def acquire(self, cache: DecoderCache, shape: tuple[int, int, int, int, int], reference: Tensor) -> DecoderBuffers:
        """Lease graph storage, growing the encoder projections between generation calls."""
        batch, _, peaks, _ = reference.shape
        buffers = self.buffers
        in_use = self.owner is not None and self.owner() is not None
        compatible = buffers is None or (
            buffers.cross_kv.size(2) == batch
            and buffers.self_kv.size(2) == batch * cache.beams
            and buffers.cross_kv.dtype == reference.dtype
            and buffers.cross_kv.device == reference.device
        )
        if not cache.compile_decoder or in_use or not compatible:
            cache.compile_decoder = False
            return DecoderBuffers(shape, cache.beams, peaks, reference)

        if buffers is None or peaks > buffers.cross_kv.size(-2):
            capacity = 1 << (peaks - 1).bit_length()
            if buffers is None:
                buffers = DecoderBuffers(shape, cache.beams, capacity, reference)
                self.buffers = buffers
            else:
                # The previous generation released its lease. Inductor records the
                # larger projections while peptide histories keep their addresses.
                buffers.reserve_peaks(batch, capacity)
            for tensor in (
                *buffers.layer_keys,
                *buffers.layer_values,
                buffers.cross_kv,
                buffers.cross_mask,
                buffers.positions,
                buffers.position,
            ):
                mark_static_address(tensor, guard=False)
        self.owner = ref(cache)
        return buffers
