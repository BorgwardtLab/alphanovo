from typing import Required, TypedDict

import torch


class BatchDict(TypedDict, total=False):
    """Type describing a batched input for AlphaNovo models.

    Attributes
    ----------
    spectra : torch.Tensor
        Padded MS/MS spectra with peak m/z and intensity values.
        Shape: (batch, n_peaks, 2) where the last dimension contains [m/z, intensity].
    precursors : torch.Tensor
        Precursor information containing neutral mass, charge, and m/z.
        Shape: (batch, 3) where the last dimension contains [neutral mass, charge, m/z].
    gt_tokens : torch.Tensor | None
        Tokenized peptide sequences.
        Shape: (batch, max_length). None during inference/prediction when
        ground-truth tokens are unavailable.
    spec_idx : torch.Tensor
        Spectrum identifiers, unique within the dataset: ``InMemoryDataset`` emits the row
        position and restores the stored ``(source_file, spec_idx)`` after prediction,
        streaming datasets emit the stored ``spec_idx``.
        Shape: (batch,).
    context : torch.Tensor
        Instrument context vectors for conditioning.
        Shape: (batch, context_dim). Optional, only present when context is enabled.
    isolation_windows : torch.Tensor
        Optional per-spectrum isolation windows with columns
        ``[target_mz, lower_offset, upper_offset]`` in m/z units.
        Shape: (batch, 3).
    peak_features : torch.Tensor
        Engineered per-peak features (signal-to-noise, rank statistics, etc.).
        Shape: (batch, n_peaks, 8).
    fragment_types : torch.Tensor
        Padded raw fragment type annotations per peak.
        Shape: (batch, n_peaks).
    fragment_charges : torch.Tensor
        Padded raw fragment charge annotations per peak.
        Shape: (batch, n_peaks).
    fragment_numbers : torch.Tensor
        Padded raw fragment ladder numbers per peak.
        Shape: (batch, n_peaks).
    """

    spectra: Required[torch.Tensor]
    precursors: Required[torch.Tensor]
    gt_tokens: Required[torch.Tensor | None]
    spec_idx: Required[torch.Tensor]
    context: torch.Tensor
    isolation_windows: torch.Tensor
    peak_features: torch.Tensor
    fragment_types: torch.Tensor
    fragment_charges: torch.Tensor
    fragment_numbers: torch.Tensor
