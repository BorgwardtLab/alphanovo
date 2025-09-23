from __future__ import annotations

from typing import Required, TypedDict

import torch


class BatchDict(TypedDict, total=False):
    """Type describing a batched input for AlphaNovo models.

    Keys
    ----
    spectra: torch.Tensor
        Padded MS/MS spectra, shape (batch, n_peaks, 2).
    precursors: torch.Tensor
        Precursor neutral mass / charge / m/z / rt_norm, shape (batch, 4).
    seq_tokens: torch.Tensor
        Tokenised peptide sequences, shape (batch, L).
    spec_idx: torch.Tensor
        Spectrum indices within original file/library, shape (batch,).
    rt_norm: torch.Tensor
        Retention time, shape (batch,).
    """

    spectra: Required[torch.Tensor]
    precursors: Required[torch.Tensor]
    seq_tokens: Required[torch.Tensor]
    spec_idx: Required[torch.Tensor]
    rt_norm: Required[torch.Tensor]
