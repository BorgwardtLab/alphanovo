"""Token-level peptide corruptions for contrastive negatives.

The contrastive objective can add corrupted versions of each ground-truth
peptide as extra peptide columns. Corruptions are generated at token level while
preserving special tokens such as padding, class, and end-of-sequence markers.
The available corruption types are ``"swap"`` (exchange two eligible tokens),
``"substitution"`` (replace one token with another candidate),
``"mass_preserving"`` (replace one token with a near-isobaric candidate),
``"shuffle"`` (permute the whole bag of non-special tokens), and
``"local_shuffle"`` (swap one adjacent non-special token pair). When
``ensure_changed`` is enabled and the requested type cannot change a row, a
different configured corruption type may be used as a fallback. The result
records which corruptions changed and which used a fallback so contrastive
diagnostics can report how often synthetic negatives were actually produced.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class PeptideCorruptionResult:
    """Generated peptide corruption batch.

    Attributes
    ----------
    tokens : Tensor
        Corrupted tokens of shape ``(B, k, L)``.
    changed : Tensor
        Boolean mask of shape ``(B, k)`` indicating corruptions that
        differ from the source sequence.
    fallback : Tensor
        Boolean mask of shape ``(B, k)`` indicating corruptions produced
        by a different configured corruption type after the requested type
        left a row unchanged.
    """

    tokens: Tensor
    changed: Tensor
    fallback: Tensor


@dataclass(frozen=True)
class PeptideCorruptionOptions:
    """Options for generating peptide corruptions.

    Attributes
    ----------
    k : int
        Number of corruptions to generate per peptide.
    types : Sequence[str]
        Ordered corruption types to try. Supported values are ``"swap"``,
        ``"substitution"``, ``"mass_preserving"``, ``"shuffle"``, and
        ``"local_shuffle"``.
    special_token_ids : Tensor or sequence of int
        Token ids that must not be edited.
    candidate_token_ids : Tensor or sequence of int, optional
        Valid replacement token ids for substitution-based corruptions.
    token_masses : Tensor, optional
        Token mass lookup used by ``"mass_preserving"``.
    mass_tolerance_da : float
        Maximum absolute mass difference for mass-preserving substitutions.
    ensure_changed : bool
        If True, prefer edits that actually change the peptide and use other
        configured corruption types as fallbacks when needed.
    """

    k: int
    types: Sequence[str]
    special_token_ids: Tensor | Sequence[int]
    candidate_token_ids: Tensor | Sequence[int] | None = None
    token_masses: Tensor | None = None
    mass_tolerance_da: float = 0.01
    ensure_changed: bool = True


def _as_1d_long_tensor(values: Tensor | Sequence[int], device: torch.device) -> Tensor:
    if isinstance(values, Tensor):
        return values.to(device=device, dtype=torch.long).flatten()
    return torch.tensor(list(values), dtype=torch.long, device=device)


def build_non_special_mask(tokens: Tensor, special_token_ids: Tensor | Sequence[int]) -> Tensor:
    """Return positions that may be corrupted.

    Parameters
    ----------
    tokens : Tensor
        Token tensor of shape ``(..., L)``.
    special_token_ids : Tensor or sequence of int
        Token ids that must be preserved.

    Returns
    -------
    Tensor
        Boolean mask with ``True`` at corruptible positions.
    """
    special_ids = _as_1d_long_tensor(special_token_ids, tokens.device)
    if special_ids.numel() == 0:
        return torch.ones(tokens.shape, dtype=torch.bool, device=tokens.device)
    return ~(tokens.unsqueeze(-1) == special_ids).any(dim=-1)


def _filter_candidates(
    candidate_token_ids: Tensor | Sequence[int], special_token_ids: Tensor | Sequence[int]
) -> Tensor:
    device = candidate_token_ids.device if isinstance(candidate_token_ids, Tensor) else torch.device("cpu")
    candidates = _as_1d_long_tensor(candidate_token_ids, device)
    if candidates.numel() == 0:
        return candidates
    special_ids = _as_1d_long_tensor(special_token_ids, candidates.device)
    if special_ids.numel() == 0:
        return candidates
    keep = ~(candidates.unsqueeze(-1) == special_ids).any(dim=-1)
    return candidates[keep]


def _random_positions_from_mask(mask: Tensor) -> tuple[Tensor, Tensor]:
    counts = mask.sum(dim=1)
    has_choice = counts > 0
    ranks = (torch.rand(mask.shape[0], device=mask.device) * counts.clamp_min(1)).long() + 1
    positions = (mask.long().cumsum(dim=1) >= ranks.unsqueeze(1)).long().argmax(dim=1)
    return positions, has_choice


def _random_values_from_mask(values: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    counts = mask.sum(dim=-1)
    has_choice = counts > 0
    ranks = (torch.rand(mask.shape[:-1], device=mask.device) * counts.clamp_min(1)).long() + 1
    indices = (mask.long().cumsum(dim=-1) >= ranks.unsqueeze(-1)).long().argmax(dim=-1)
    return values.gather(dim=-1, index=indices.unsqueeze(-1)).squeeze(-1), has_choice


def _changed_mask(source: Tensor, corrupted: Tensor) -> Tensor:
    return (source != corrupted).any(dim=-1)


def corrupt_by_swap(
    tokens: Tensor,
    special_token_ids: Tensor | Sequence[int],
    *,
    ensure_changed: bool = True,
) -> tuple[Tensor, Tensor]:
    """Swap two non-special token positions in each row when possible.

    Parameters
    ----------
    tokens : Tensor
        Token tensor of shape ``(B, L)``.
    special_token_ids : Tensor or sequence of int
        Token ids that must be preserved.
    ensure_changed : bool
        Prefer positions whose values differ so the row changes when
        such a swap is possible.

    Returns
    -------
    tuple of Tensor
        Corrupted tokens and a ``(B,)`` changed mask.
    """
    corrupted = tokens.clone()
    eligible_mask = build_non_special_mask(tokens, special_token_ids)
    first_pos, has_first = _random_positions_from_mask(eligible_mask)
    row_idx = torch.arange(tokens.shape[0], device=tokens.device)
    first_values = tokens[row_idx, first_pos]
    position_ids = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
    if ensure_changed:
        second_mask = eligible_mask & (tokens != first_values.unsqueeze(1))
    else:
        second_mask = eligible_mask & (position_ids != first_pos.unsqueeze(1))
    second_pos, has_second = _random_positions_from_mask(second_mask)
    rows_to_swap = has_first & has_second
    first_selected = corrupted[row_idx, first_pos].clone()
    second_selected = corrupted[row_idx, second_pos].clone()
    corrupted[row_idx[rows_to_swap], first_pos[rows_to_swap]] = second_selected[rows_to_swap]
    corrupted[row_idx[rows_to_swap], second_pos[rows_to_swap]] = first_selected[rows_to_swap]
    return corrupted, _changed_mask(tokens, corrupted)


def corrupt_by_substitution(
    tokens: Tensor,
    special_token_ids: Tensor | Sequence[int],
    candidate_token_ids: Tensor | Sequence[int],
    *,
    ensure_changed: bool = True,
) -> tuple[Tensor, Tensor]:
    """Replace one non-special token with a candidate token in each row.

    Parameters
    ----------
    tokens : Tensor
        Token tensor of shape ``(B, L)``.
    special_token_ids : Tensor or sequence of int
        Token ids that must be preserved.
    candidate_token_ids : Tensor or sequence of int
        Valid replacement token ids.
    ensure_changed : bool
        Exclude the source token from the replacement choices when
        possible.

    Returns
    -------
    tuple of Tensor
        Corrupted tokens and a ``(B,)`` changed mask.
    """
    candidates = _filter_candidates(candidate_token_ids, special_token_ids).to(tokens.device)
    corrupted = tokens.clone()
    if candidates.numel() == 0:
        return corrupted, _changed_mask(tokens, corrupted)

    eligible_mask = build_non_special_mask(tokens, special_token_ids)
    positions, has_position = _random_positions_from_mask(eligible_mask)
    row_idx = torch.arange(tokens.shape[0], device=tokens.device)
    source_tokens = tokens[row_idx, positions]
    candidate_values = candidates.unsqueeze(0).expand(tokens.shape[0], -1)
    if ensure_changed:
        replacement_mask = candidate_values != source_tokens.unsqueeze(1)
    else:
        replacement_mask = torch.ones_like(candidate_values, dtype=torch.bool)
    replacements, has_replacement = _random_values_from_mask(candidate_values, replacement_mask)
    rows_to_replace = has_position & has_replacement
    corrupted[row_idx[rows_to_replace], positions[rows_to_replace]] = replacements[rows_to_replace]
    return corrupted, _changed_mask(tokens, corrupted)


def corrupt_by_mass_preserving_substitution(
    tokens: Tensor,
    special_token_ids: Tensor | Sequence[int],
    token_masses: Tensor,
    *,
    mass_tolerance_da: float = 0.01,
    ensure_changed: bool = True,
) -> tuple[Tensor, Tensor]:
    """Replace one token with a different token of matching mass.

    Parameters
    ----------
    tokens : Tensor
        Token tensor of shape ``(B, L)``.
    special_token_ids : Tensor or sequence of int
        Token ids that must be preserved.
    token_masses : Tensor
        Mass lookup of shape ``(V,)``.
    mass_tolerance_da : float
        Maximum absolute mass difference in Dalton.
    ensure_changed : bool
        Use only different replacement token ids.

    Returns
    -------
    tuple of Tensor
        Corrupted tokens and a ``(B,)`` changed mask.
    """
    masses = token_masses.to(tokens.device)
    candidate_ids = torch.arange(masses.shape[0], dtype=torch.long, device=tokens.device)
    candidates = _filter_candidates(candidate_ids, special_token_ids).to(tokens.device)
    corrupted = tokens.clone()
    if candidates.numel() == 0:
        return corrupted, _changed_mask(tokens, corrupted)

    eligible_mask = build_non_special_mask(tokens, special_token_ids)
    source_masses = masses[tokens]
    candidate_masses = masses[candidates]
    replacement_mask = (source_masses.unsqueeze(-1) - candidate_masses).abs() <= mass_tolerance_da
    if ensure_changed:
        replacement_mask &= candidates.view(1, 1, -1) != tokens.unsqueeze(-1)
    position_mask = eligible_mask & replacement_mask.any(dim=-1)
    positions, has_position = _random_positions_from_mask(position_mask)
    row_idx = torch.arange(tokens.shape[0], device=tokens.device)
    selected_replacement_mask = replacement_mask[row_idx, positions]
    candidate_values = candidates.unsqueeze(0).expand(tokens.shape[0], -1)
    replacements, has_replacement = _random_values_from_mask(candidate_values, selected_replacement_mask)
    rows_to_replace = has_position & has_replacement
    corrupted[row_idx[rows_to_replace], positions[rows_to_replace]] = replacements[rows_to_replace]
    return corrupted, _changed_mask(tokens, corrupted)


def corrupt_by_shuffle(
    tokens: Tensor,
    special_token_ids: Tensor | Sequence[int],
    *,
    ensure_changed: bool = True,
) -> tuple[Tensor, Tensor]:
    """Shuffle the bag of non-special tokens in each row.

    Parameters
    ----------
    tokens : Tensor
        Token tensor of shape ``(B, L)``.
    special_token_ids : Tensor or sequence of int
        Token ids that must be preserved.
    ensure_changed : bool
        Prefer a non-identity shuffle when possible.

    Returns
    -------
    tuple of Tensor
        Corrupted tokens and a ``(B,)`` changed mask.
    """
    corrupted = tokens.clone()
    eligible_mask = build_non_special_mask(tokens, special_token_ids)
    random_scores = torch.rand(tokens.shape, device=tokens.device).masked_fill(~eligible_mask, float("inf"))
    random_order = random_scores.argsort(dim=1)
    shuffled_values = tokens.gather(dim=1, index=random_order)
    eligible_rank = eligible_mask.long().cumsum(dim=1) - 1
    safe_rank = eligible_rank.clamp_min(0)
    proposed = shuffled_values.gather(dim=1, index=safe_rank)
    corrupted = torch.where(eligible_mask, proposed, corrupted)

    if ensure_changed:
        changed = _changed_mask(tokens, corrupted)
        counts = eligible_mask.sum(dim=1)
        max_values = tokens.masked_fill(~eligible_mask, torch.iinfo(tokens.dtype).min).max(dim=1).values
        min_values = tokens.masked_fill(~eligible_mask, torch.iinfo(tokens.dtype).max).min(dim=1).values
        can_change = (counts > 1) & (max_values != min_values)
        fallback_rows = can_change & ~changed
        natural_scores = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
        natural_order = natural_scores.masked_fill(~eligible_mask, tokens.shape[1]).argsort(dim=1)
        compact_values = tokens.gather(dim=1, index=natural_order.clamp(max=tokens.shape[1] - 1))
        source_rank = (eligible_rank - 1).remainder(counts.clamp_min(1).unsqueeze(1)).clamp_min(0)
        rolled = compact_values.gather(dim=1, index=source_rank)
        fallback = torch.where(eligible_mask, rolled, tokens)
        corrupted = torch.where(fallback_rows.unsqueeze(1), fallback, corrupted)
    return corrupted, _changed_mask(tokens, corrupted)


def corrupt_by_local_shuffle(
    tokens: Tensor,
    special_token_ids: Tensor | Sequence[int],
    *,
    ensure_changed: bool = True,
) -> tuple[Tensor, Tensor]:
    """Shuffle one local adjacent non-special token pair per row.

    Parameters
    ----------
    tokens : Tensor
        Token tensor of shape ``(B, L)``.
    special_token_ids : Tensor or sequence of int
        Token ids that must be preserved.
    ensure_changed : bool
        Prefer adjacent pairs whose values differ.

    Returns
    -------
    tuple of Tensor
        Corrupted tokens and a ``(B,)`` changed mask.
    """
    corrupted = tokens.clone()
    eligible_mask = build_non_special_mask(tokens, special_token_ids)
    pair_mask = eligible_mask[:, :-1] & eligible_mask[:, 1:]
    if ensure_changed:
        pair_mask &= tokens[:, :-1] != tokens[:, 1:]
    start_pos, has_pair = _random_positions_from_mask(pair_mask)
    row_idx = torch.arange(tokens.shape[0], device=tokens.device)
    left = corrupted[row_idx, start_pos].clone()
    right = corrupted[row_idx, start_pos + 1].clone()
    rows_to_swap = has_pair
    corrupted[row_idx[rows_to_swap], start_pos[rows_to_swap]] = right[rows_to_swap]
    corrupted[row_idx[rows_to_swap], start_pos[rows_to_swap] + 1] = left[rows_to_swap]
    return corrupted, _changed_mask(tokens, corrupted)


def _apply_corruption_type(
    tokens: Tensor,
    corruption_type: str,
    options: PeptideCorruptionOptions,
) -> tuple[Tensor, Tensor]:
    if corruption_type == "swap":
        return corrupt_by_swap(tokens, options.special_token_ids, ensure_changed=options.ensure_changed)
    if corruption_type == "substitution":
        if options.candidate_token_ids is None:
            raise ValueError("candidate_token_ids is required for substitution corruption")
        return corrupt_by_substitution(
            tokens,
            options.special_token_ids,
            options.candidate_token_ids,
            ensure_changed=options.ensure_changed,
        )
    if corruption_type == "mass_preserving":
        if options.token_masses is None:
            raise ValueError("token_masses is required for mass_preserving corruption")
        return corrupt_by_mass_preserving_substitution(
            tokens,
            options.special_token_ids,
            options.token_masses,
            mass_tolerance_da=options.mass_tolerance_da,
            ensure_changed=options.ensure_changed,
        )
    if corruption_type == "shuffle":
        return corrupt_by_shuffle(tokens, options.special_token_ids, ensure_changed=options.ensure_changed)
    if corruption_type == "local_shuffle":
        return corrupt_by_local_shuffle(tokens, options.special_token_ids, ensure_changed=options.ensure_changed)
    raise ValueError(f"Unknown peptide corruption type: {corruption_type}")


def generate_peptide_corruptions(
    tokens: Tensor,
    options: PeptideCorruptionOptions,
) -> PeptideCorruptionResult:
    """Generate ``k`` corruptions per peptide sequence.

    Parameters
    ----------
    tokens : Tensor
        Source tokens of shape ``(B, L)``.
    options : PeptideCorruptionOptions
        Corruption count, type sequence, token constraints, and mass
        tolerance.

    Returns
    -------
    PeptideCorruptionResult
        Corrupted tokens and diagnostics.
    """
    if options.k < 0:
        raise ValueError("k must be non-negative")
    if options.k == 0:
        empty_tokens = tokens.new_empty((tokens.shape[0], 0, tokens.shape[1]))
        empty_mask = torch.empty((tokens.shape[0], 0), dtype=torch.bool, device=tokens.device)
        return PeptideCorruptionResult(tokens=empty_tokens, changed=empty_mask, fallback=empty_mask.clone())

    type_names = tuple(options.types)
    if not type_names:
        raise ValueError("At least one peptide corruption type is required when k > 0")

    corrupted_batches = []
    changed_batches = []
    fallback_batches = []
    for corruption_idx in range(options.k):
        requested_type = type_names[corruption_idx % len(type_names)]
        corrupted, changed = _apply_corruption_type(tokens, requested_type, options)
        fallback = torch.zeros_like(changed)

        if options.ensure_changed and (~changed).any() and len(type_names) > 1:
            unresolved = ~changed
            for fallback_type in type_names:
                if fallback_type == requested_type:
                    continue
                fallback_tokens, fallback_changed = _apply_corruption_type(tokens, fallback_type, options)
                take = unresolved & fallback_changed
                if take.any():
                    corrupted[take] = fallback_tokens[take]
                    changed[take] = True
                    fallback[take] = True
                    unresolved = ~changed
                if not unresolved.any():
                    break

        corrupted_batches.append(corrupted)
        changed_batches.append(changed)
        fallback_batches.append(fallback)

    return PeptideCorruptionResult(
        tokens=torch.stack(corrupted_batches, dim=1),
        changed=torch.stack(changed_batches, dim=1),
        fallback=torch.stack(fallback_batches, dim=1),
    )
