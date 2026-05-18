"""Tests for peptide corruption negatives."""

import pytest
import torch

from alphanovo.model.peptide_corruptions import (
    PeptideCorruptionOptions,
    corrupt_by_local_shuffle,
    corrupt_by_mass_preserving_substitution,
    corrupt_by_shuffle,
    corrupt_by_substitution,
    corrupt_by_swap,
    generate_peptide_corruptions,
)


@pytest.fixture
def special_token_ids(alphabet):
    return torch.tensor(sorted(alphabet.special_indices), dtype=torch.long)


@pytest.fixture
def simple_tokens(alphabet):
    return torch.tensor(
        [
            [
                alphabet.cls_idx,
                alphabet.tok_to_idx["A"],
                alphabet.tok_to_idx["C"],
                alphabet.tok_to_idx["D"],
                alphabet.eos_idx,
                alphabet.padding_idx,
            ],
            [
                alphabet.cls_idx,
                alphabet.tok_to_idx["P"],
                alphabet.tok_to_idx["E"],
                alphabet.tok_to_idx["P"],
                alphabet.eos_idx,
                alphabet.padding_idx,
            ],
        ],
        dtype=torch.long,
    )


@pytest.fixture
def substitution_candidates(alphabet):
    return torch.tensor(
        [
            alphabet.tok_to_idx["A"],
            alphabet.tok_to_idx["C"],
            alphabet.tok_to_idx["D"],
            alphabet.tok_to_idx["E"],
            alphabet.tok_to_idx["P"],
        ],
        dtype=torch.long,
    )


@pytest.mark.parametrize(
    "corrupt_fn",
    [
        corrupt_by_swap,
        corrupt_by_shuffle,
        corrupt_by_local_shuffle,
    ],
)
def test_order_corruptions_preserve_special_tokens(corrupt_fn, simple_tokens, special_token_ids, alphabet):
    corrupted, changed = corrupt_fn(simple_tokens, special_token_ids)

    special_positions = (
        (simple_tokens == alphabet.cls_idx)
        | (simple_tokens == alphabet.eos_idx)
        | (simple_tokens == alphabet.padding_idx)
    )
    assert torch.equal(corrupted[special_positions], simple_tokens[special_positions])
    assert changed.all()


def test_substitution_preserves_special_tokens_and_changes_rows(
    simple_tokens, special_token_ids, substitution_candidates
):
    corrupted, changed = corrupt_by_substitution(
        simple_tokens,
        special_token_ids,
        substitution_candidates,
    )

    special_positions = ~torch.isin(simple_tokens, substitution_candidates)
    assert torch.equal(corrupted[special_positions], simple_tokens[special_positions])
    assert changed.all()


def test_shuffle_preserves_bag_composition(simple_tokens, special_token_ids):
    corrupted, changed = corrupt_by_shuffle(simple_tokens, special_token_ids)
    non_special = ~torch.isin(simple_tokens, special_token_ids)

    assert changed.all()
    for source_row, corrupted_row, mask in zip(simple_tokens, corrupted, non_special, strict=True):
        assert torch.equal(source_row[mask].sort().values, corrupted_row[mask].sort().values)


def test_local_shuffle_preserves_composition_and_changes_adjacent_pair(simple_tokens, special_token_ids):
    corrupted, changed = corrupt_by_local_shuffle(simple_tokens, special_token_ids)
    non_special = ~torch.isin(simple_tokens, special_token_ids)
    changed_positions = simple_tokens != corrupted

    assert changed.all()
    assert changed_positions.sum(dim=1).eq(2).all()
    for source_row, corrupted_row, mask, changed_row in zip(
        simple_tokens,
        corrupted,
        non_special,
        changed_positions,
        strict=True,
    ):
        changed_idx = torch.where(changed_row)[0]
        assert int(changed_idx[1] - changed_idx[0]) == 1
        assert torch.equal(source_row[mask].sort().values, corrupted_row[mask].sort().values)


def test_mass_preserving_substitution_respects_mass_group(alphabet, special_token_ids):
    tokens = torch.tensor(
        [
            [
                alphabet.cls_idx,
                alphabet.tok_to_idx["I"],
                alphabet.eos_idx,
                alphabet.padding_idx,
            ],
            [
                alphabet.cls_idx,
                alphabet.tok_to_idx["L"],
                alphabet.eos_idx,
                alphabet.padding_idx,
            ],
        ],
        dtype=torch.long,
    )

    corrupted, changed = corrupt_by_mass_preserving_substitution(
        tokens,
        special_token_ids,
        alphabet.token_masses,
        mass_tolerance_da=0.0001,
    )

    changed_positions = tokens != corrupted
    assert changed.all()
    assert changed_positions.sum(dim=1).eq(1).all()
    source_masses = alphabet.token_masses[tokens[changed_positions]]
    corrupted_masses = alphabet.token_masses[corrupted[changed_positions]]
    torch.testing.assert_close(source_masses, corrupted_masses, atol=0.0001, rtol=0.0)


def test_generate_peptide_corruptions_returns_k_per_source(simple_tokens, special_token_ids, substitution_candidates):
    result = generate_peptide_corruptions(
        simple_tokens,
        PeptideCorruptionOptions(
            k=4,
            types=["swap", "substitution", "local_shuffle", "shuffle"],
            special_token_ids=special_token_ids,
            candidate_token_ids=substitution_candidates,
        ),
    )

    assert result.tokens.shape == (simple_tokens.shape[0], 4, simple_tokens.shape[1])
    assert result.changed.shape == (simple_tokens.shape[0], 4)
    assert result.changed.all()
