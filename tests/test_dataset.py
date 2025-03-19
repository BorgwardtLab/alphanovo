import os

import numpy as np
import pytest
import torch
from pyprojroot import here

from alphapeptseq.dataset.collate import custom_collate
from alphapeptseq.dataset.dataset import SpectraDataset, UniformSpectraDataset
from alphapeptseq.tokenization.sequence_tokeniser import (
    Alphabet,
    BatchConverter,
    tokens,
)


@pytest.fixture
def test_data():
    """Set up test environment with paths to test data."""
    dataset_path = here() / "tests/test_data/"
    alphabet = Alphabet(tokens)
    batch_converter = BatchConverter(alphabet, truncation_seq_length=100)

    # Setup VHKPHK example
    test_vhkphk_sequence = "VHKPHK"
    test_vhkphk_mod_sites = ""
    test_vhkphk_mods = ""

    expected_vhkphk_tokens = torch.tensor([2, 25, 12, 14, 19, 12, 14, 4])
    expected_vhkphk_precursor = np.array(
        [744.4404296875, 2.0, 373.2275085449219]
    )

    vhkphk_mzs = np.load(os.path.join(dataset_path, "vhkphk_mzs.npy"))
    vhkphk_intensities = np.load(
        os.path.join(dataset_path, "vhkphk_intensities.npy")
    )
    expected_vhkphk_spectrum = np.column_stack((vhkphk_mzs, vhkphk_intensities))

    test_rpisadsaimnpask_sequence = "RPISADSAIMNPASK"
    test_rpisadsaimnpask_mod_sites = "10"
    test_rpisadsaimnpask_mods = "Oxidation@M"

    expected_rpisadsaimnpask_tokens = torch.tensor(
        [2, 21, 19, 13, 22, 6, 8, 22, 6, 13, 39, 17, 19, 6, 22, 14, 4]
    )
    expected_rpisadsaimnpask_precursor = np.array(
        [1573.7925640898432, 3.0, 525.604797363281]
    )

    rpisadsaimnpask_mzs = np.load(
        os.path.join(dataset_path, "rpisadsaimnpask_mzs.npy")
    )
    rpisadsaimnpask_intensities = np.load(
        os.path.join(dataset_path, "rpisadsaimnpask_intensities.npy")
    )
    expected_rpisadsaimnpask_spectrum = np.column_stack(
        (rpisadsaimnpask_mzs, rpisadsaimnpask_intensities)
    )

    return {
        "dataset_path": dataset_path,
        "alphabet": alphabet,
        "batch_converter": batch_converter,
        "vhkphk": {
            "sequence": test_vhkphk_sequence,
            "mod_sites": test_vhkphk_mod_sites,
            "mods": test_vhkphk_mods,
            "expected_tokens": expected_vhkphk_tokens,
            "expected_precursor": expected_vhkphk_precursor,
            "expected_spectrum": expected_vhkphk_spectrum,
        },
        "rpisadsaimnpask": {
            "sequence": test_rpisadsaimnpask_sequence,
            "mod_sites": test_rpisadsaimnpask_mod_sites,
            "mods": test_rpisadsaimnpask_mods,
            "expected_tokens": expected_rpisadsaimnpask_tokens,
            "expected_precursor": expected_rpisadsaimnpask_precursor,
            "expected_spectrum": expected_rpisadsaimnpask_spectrum,
        },
    }


def _create_dataloader(dataset, batch_size=32, shuffle=True):
    """Helper method to create a dataloader with standard parameters."""
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=custom_collate,
    )


def _test_peaks_from_batch(dataloader, target_pattern, expected_spectrum):
    """
    Helper method that tests peaks extracted directly from a batch.

    Parameters:
        dataloader: The DataLoader to iterate through
        target_pattern: The tokenized sequence pattern to find
        expected_spectrum: The expected spectrum to compare against

    Returns:
        bool: Whether a matching sequence was found
    """
    for batch in dataloader:
        mzs_intensities, _precursors, tokenized_sequence = batch

        for seq_idx, sequence in enumerate(tokenized_sequence):
            pattern_length = min(len(target_pattern), len(sequence))

            if torch.all(
                sequence[:pattern_length] == target_pattern[:pattern_length]
            ):
                spectrum = mzs_intensities[seq_idx].numpy()

                non_zero_mask = spectrum[:, 0] != 0
                actual_mzs = spectrum[non_zero_mask, 0]
                actual_intensities = spectrum[non_zero_mask, 1]

                np.testing.assert_allclose(
                    actual_mzs,
                    expected_spectrum[: len(actual_mzs), 0],
                    rtol=1e-4,
                    atol=1e-4,
                )
                np.testing.assert_allclose(
                    actual_intensities,
                    expected_spectrum[: len(actual_intensities), 1],
                    rtol=1e-4,
                    atol=1e-4,
                )

                return True

    return False


def test_tokenization_consistency(test_data):
    """Test that tokenization correctly handles sequences with modifications."""
    # Test VHKPHK
    batch = {
        "sequence": [test_data["vhkphk"]["sequence"]],
        "mod_sites": [test_data["vhkphk"]["mod_sites"]],
        "mods": [test_data["vhkphk"]["mods"]],
    }

    result = test_data["batch_converter"].process_batch(batch)
    labels, tokenized = result

    assert labels[0] == test_data["vhkphk"]["sequence"]
    assert torch.allclose(
        tokenized, test_data["vhkphk"]["expected_tokens"].unsqueeze(0)
    )

    # Test RPISADSAIMNPASK
    batch = {
        "sequence": [test_data["rpisadsaimnpask"]["sequence"]],
        "mod_sites": [test_data["rpisadsaimnpask"]["mod_sites"]],
        "mods": [test_data["rpisadsaimnpask"]["mods"]],
    }

    result = test_data["batch_converter"].process_batch(batch)
    labels, tokenized = result

    assert labels[0] == test_data["rpisadsaimnpask"]["sequence"]
    assert torch.allclose(
        tokenized, test_data["rpisadsaimnpask"]["expected_tokens"].unsqueeze(0)
    )


def test_data_loader_and_collate(test_data):
    """Test that DataLoader with custom_collate works correctly with the dataset."""
    dataset = SpectraDataset(test_data["dataset_path"], n_peaks=50)
    dataloader = _create_dataloader(dataset, batch_size=8)

    batch = next(iter(dataloader))

    assert len(batch) == 3  # (mzs_intensities, precursors, tokenized_sequence)
    mzs_intensities, precursors, tokenized_sequence = batch

    assert mzs_intensities.shape[0] == 8  # Batch size
    assert mzs_intensities.shape[2] == 2  # (m/z, intensity) pairs
    assert mzs_intensities.shape[1] == 50  # Number of peaks
    assert precursors.shape[0] == 8  # Batch size
    assert precursors.shape[1] == 3  # (neutral mass, charge, precursor m/z)
    assert tokenized_sequence.shape[0] == 8  # Batch size

    # Check padding
    max_padded_length = tokenized_sequence.shape[1]
    assert max_padded_length >= torch.count_nonzero(
        tokenized_sequence[0] != test_data["alphabet"].padding_idx
    )


def test_spectra_dataset(test_data):
    dataset = SpectraDataset(test_data["dataset_path"])

    assert dataset is not None
    assert len(dataset) > 0

    dataloader = _create_dataloader(dataset)

    found_match_vhkphk = _test_peaks_from_batch(
        dataloader,
        test_data["vhkphk"]["expected_tokens"],
        test_data["vhkphk"]["expected_spectrum"],
    )

    found_match_rpisadsaimnpask = _test_peaks_from_batch(
        dataloader,
        test_data["rpisadsaimnpask"]["expected_tokens"],
        test_data["rpisadsaimnpask"]["expected_spectrum"],
    )

    assert (
        found_match_vhkphk
    ), "Failed to find VHKPHK sequence in UniformSpectraDataset"
    assert (
        found_match_rpisadsaimnpask
    ), "Failed to find RPISADSAIMNPASK sequence in UniformSpectraDataset"


def test_uniform_dataset(test_data):
    """Test the UniformSpectraDataset for OOM scenarios."""
    dataset = UniformSpectraDataset(test_data["dataset_path"])

    assert dataset is not None
    assert len(dataset) > 0

    dataloader = _create_dataloader(dataset)

    found_match_vhkphk = _test_peaks_from_batch(
        dataloader,
        test_data["vhkphk"]["expected_tokens"],
        test_data["vhkphk"]["expected_spectrum"],
    )

    found_match_rpisadsaimnpask = _test_peaks_from_batch(
        dataloader,
        test_data["rpisadsaimnpask"]["expected_tokens"],
        test_data["rpisadsaimnpask"]["expected_spectrum"],
    )

    assert (
        found_match_vhkphk
    ), "Failed to find VHKPHK sequence in UniformSpectraDataset"
    assert (
        found_match_rpisadsaimnpask
    ), "Failed to find RPISADSAIMNPASK sequence in UniformSpectraDataset"
