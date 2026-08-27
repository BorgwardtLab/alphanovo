from typing import Literal, cast, get_args

import torch

from alphanovo.tokenizers.tokenizers import Alphabet

DecodeDirection = Literal["n_to_c", "c_to_n"]

DECODER_DIRECTIONS: tuple[DecodeDirection, DecodeDirection] = get_args(DecodeDirection)


def validate_decode_direction(direction: str) -> DecodeDirection:
    """Validate and normalize a peptide decoding direction.

    Parameters
    ----------
    direction : str
        Direction to validate.

    Returns
    -------
    DecodeDirection
        The validated direction.

    Raises
    ------
    ValueError
        If ``direction`` is not ``"n_to_c"`` or ``"c_to_n"``.
    """
    valid_directions = get_args(DecodeDirection)
    if direction not in valid_directions:
        raise ValueError(f"decode_direction must be one of {valid_directions}, got {direction!r}")
    return cast("DecodeDirection", direction)


def reverse_peptide_token_tensors(tokens: torch.Tensor, alphabet: Alphabet) -> torch.Tensor:
    """Reverse peptide tokens while preserving sequence-control positions.

    An optional leading CLS token remains first. The first EOS token and all
    trailing padding remain at their original positions. Every token between
    those boundaries is reversed, including standalone terminal modifications.

    Parameters
    ----------
    tokens : torch.Tensor
        Token tensor of shape ``(..., sequence_length)``.
    alphabet : Alphabet
        Peptide alphabet defining CLS, EOS, and padding indices.

    Returns
    -------
    torch.Tensor
        A copy with each peptide's biological token span reversed.
    """
    if tokens.ndim == 0:
        raise ValueError("tokens must have at least one dimension")

    sequence_length = tokens.shape[-1]
    if sequence_length == 0:
        return tokens.clone()

    flat = tokens.reshape(-1, sequence_length)
    gather_indices = _peptide_reversal_indices(flat, alphabet)
    return flat.gather(dim=1, index=gather_indices).reshape(tokens.shape)


def _peptide_reversal_indices(flat_tokens: torch.Tensor, alphabet: Alphabet) -> torch.Tensor:
    """Gather indices that reverse each row's biological token span in place."""
    sequence_length = flat_tokens.shape[-1]
    positions = torch.arange(sequence_length, device=flat_tokens.device).unsqueeze(0)
    starts = (flat_tokens[:, 0] == alphabet.cls_idx).to(dtype=torch.long).unsqueeze(1)

    eos_mask = flat_tokens == alphabet.eos_idx
    eos_with_sentinel = torch.cat(
        (eos_mask, torch.ones_like(eos_mask[:, :1])),
        dim=1,
    )
    first_eos = eos_with_sentinel.to(dtype=torch.long).argmax(dim=1, keepdim=True)
    last_non_padding = torch.where(flat_tokens != alphabet.padding_idx, positions + 1, 0).amax(dim=1, keepdim=True)
    ends = torch.where(eos_mask.any(dim=1, keepdim=True), first_eos, last_non_padding)

    in_peptide = (positions >= starts) & (positions < ends)
    reversed_positions = starts + ends - 1 - positions
    return torch.where(in_peptide, reversed_positions, positions).expand_as(flat_tokens)


def reverse_aligned_with_peptide(values: torch.Tensor, tokens: torch.Tensor, alphabet: Alphabet) -> torch.Tensor:
    """Reverse per-position values with the same permutation their tokens undergo.

    Use this to keep a companion tensor (for example per-token probabilities)
    aligned with :func:`reverse_peptide_token_tensors` output: the permutation is
    derived from ``tokens`` and applied to ``values``.

    Parameters
    ----------
    values : torch.Tensor
        Per-position values of the same shape as ``tokens``.
    tokens : torch.Tensor
        Token tensor of shape ``(..., sequence_length)`` in its pre-reversal order.
    alphabet : Alphabet
        Peptide alphabet defining CLS, EOS, and padding indices.

    Returns
    -------
    torch.Tensor
        ``values`` with each row's biological span reversed.
    """
    if values.shape != tokens.shape:
        raise ValueError(f"values shape {tuple(values.shape)} must match tokens shape {tuple(tokens.shape)}")
    sequence_length = tokens.shape[-1]
    if sequence_length == 0:
        return values.clone()
    flat_tokens = tokens.reshape(-1, sequence_length)
    gather_indices = _peptide_reversal_indices(flat_tokens, alphabet)
    return values.reshape(-1, sequence_length).gather(dim=1, index=gather_indices).reshape(values.shape)


def aligned_values_to_canonical_order(
    values: torch.Tensor,
    tokens: torch.Tensor,
    direction: "DecodeDirection",
    alphabet: Alphabet,
) -> torch.Tensor:
    """Convert per-position values aligned with checkpoint-order tokens to canonical order.

    Companion to :func:`to_canonical_token_order`: values stay aligned with their
    tokens through the same reversal (or lack of one). Pass the tokens in their
    pre-canonicalization order.

    Parameters
    ----------
    values : torch.Tensor
        Per-position values of the same shape as ``tokens``.
    tokens : torch.Tensor
        Token tensor of shape ``(..., sequence_length)`` in checkpoint order.
    direction : DecodeDirection
        Checkpoint decoding direction.
    alphabet : Alphabet
        Peptide alphabet defining control-token indices.

    Returns
    -------
    torch.Tensor
        ``values`` in canonical N-to-C alignment.
    """
    validate_decode_direction(direction)
    if direction == "n_to_c":
        return values
    return reverse_aligned_with_peptide(values, tokens, alphabet)


def to_canonical_token_order(
    tokens: torch.Tensor | None,
    direction: DecodeDirection,
    alphabet: Alphabet,
) -> torch.Tensor | None:
    """Convert checkpoint-order peptide tokens to canonical N-to-C order.

    Parameters
    ----------
    tokens : torch.Tensor | None
        Token tensor of shape ``(..., sequence_length)`` or ``None``.
    direction : DecodeDirection
        Checkpoint decoding direction.
    alphabet : Alphabet
        Peptide alphabet defining control-token indices.

    Returns
    -------
    torch.Tensor | None
        Canonical N-to-C tokens, or ``None`` when ``tokens`` is ``None``.
    """
    validate_decode_direction(direction)
    if tokens is None or direction == "n_to_c":
        return tokens
    return reverse_peptide_token_tensors(tokens, alphabet)
