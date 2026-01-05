import functools

import numpy as np
import torch

from alphanovo.dataset.collate import custom_collate
from alphanovo.dataset.dataset import SpectraDataset, SpectraIterableDataset, UniformSpectraDataset


def _create_dataloader(dataset, batch_size=32, *, shuffle=True, alphabet=None, include_rt=False):
    """Helper method to create a dataloader with standard parameters."""
    if alphabet is None:
        raise ValueError("Alphabet is required for creating dataloader")

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=functools.partial(custom_collate, alphabet=alphabet, include_rt=include_rt),
    )


def _test_peaks_from_batch(dataloader, target_pattern, expected_spectrum) -> bool:
    """
    Helper method that tests peaks extracted directly from a batch.

    Parameters
    ----------
        dataloader: The DataLoader to iterate through
        target_pattern: The tokenized sequence pattern to find
        expected_spectrum: The expected spectrum to compare against

    Returns
    -------
        bool: Whether a matching sequence was found
    """
    for batch in dataloader:
        mzs_intensities = batch["spectra"]
        tokenized_sequence = batch["gt_tokens"]

        for seq_idx, sequence in enumerate(tokenized_sequence):
            pattern_length = min(len(target_pattern), len(sequence))

            if torch.all(sequence[:pattern_length] == target_pattern[:pattern_length]):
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


def test_tokenization_consistency(test_data) -> None:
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
    assert torch.allclose(tokenized, test_data["vhkphk"]["expected_tokens"].unsqueeze(0))

    # Test RPISADSAIMNPASK
    batch = {
        "sequence": [test_data["rpisadsaimnpask"]["sequence"]],
        "mod_sites": [test_data["rpisadsaimnpask"]["mod_sites"]],
        "mods": [test_data["rpisadsaimnpask"]["mods"]],
    }

    result = test_data["batch_converter"].process_batch(batch)
    labels, tokenized = result

    assert labels[0] == test_data["rpisadsaimnpask"]["sequence"]
    assert torch.allclose(tokenized, test_data["rpisadsaimnpask"]["expected_tokens"].unsqueeze(0))


def test_data_loader_and_collate(test_data) -> None:
    """Test that DataLoader with custom_collate works correctly with the dataset."""
    dataset = SpectraDataset(test_data["dataset_path"], n_peaks=50)
    dataloader = _create_dataloader(dataset, batch_size=8, alphabet=test_data["alphabet"])
    batch = next(iter(dataloader))

    expected_keys = {"spectra", "precursors", "gt_tokens"}
    assert expected_keys.issubset(batch.keys())

    mzs_intensities = batch["spectra"]
    precursors = batch["precursors"]
    tokenized_sequence = batch["gt_tokens"]

    assert mzs_intensities.shape[0] == 8  # Batch size
    assert mzs_intensities.shape[2] == 2  # (m/z, intensity) pairs
    assert mzs_intensities.shape[1] == 50  # Number of peaks
    assert precursors.shape[0] == 8  # Batch size
    assert precursors.shape[1] == 3  # (neutral mass, charge, precursor m/z)
    assert tokenized_sequence.shape[0] == 8  # Batch size

    # Check padding
    max_padded_length = tokenized_sequence.shape[1]
    assert max_padded_length >= torch.count_nonzero(tokenized_sequence[0] != test_data["alphabet"].padding_idx)


def test_data_loader_and_collate_with_rt(test_data) -> None:
    """Test that DataLoader includes rt_norm when include_rt=True."""
    dataset = SpectraDataset(test_data["dataset_path"], n_peaks=50)
    dataloader = _create_dataloader(dataset, batch_size=8, alphabet=test_data["alphabet"], include_rt=True)
    batch = next(iter(dataloader))

    precursors = batch["precursors"]
    assert precursors.shape[0] == 8  # Batch size
    assert precursors.shape[1] == 4  # (neutral mass, charge, precursor m/z, rt_norm)

    rt_norm_values = precursors[:, 3]
    assert (rt_norm_values >= 0).all()
    assert (rt_norm_values <= 1).all()


def test_spectra_dataset(test_data) -> None:
    dataset = SpectraDataset(test_data["dataset_path"])

    assert dataset is not None
    assert len(dataset) > 0

    dataloader = _create_dataloader(dataset, alphabet=test_data["alphabet"])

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

    assert found_match_vhkphk, "Failed to find VHKPHK sequence in UniformSpectraDataset"
    assert found_match_rpisadsaimnpask, "Failed to find RPISADSAIMNPASK sequence in UniformSpectraDataset"


def test_uniform_dataset(test_data) -> None:
    """Test the UniformSpectraDataset for OOM scenarios."""
    dataset = UniformSpectraDataset(test_data["dataset_path"])

    assert dataset is not None
    assert len(dataset) > 0

    dataloader = _create_dataloader(dataset, alphabet=test_data["alphabet"])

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

    assert found_match_vhkphk, "Failed to find VHKPHK sequence in UniformSpectraDataset"
    assert found_match_rpisadsaimnpask, "Failed to find RPISADSAIMNPASK sequence in UniformSpectraDataset"


def test_iterable_dataset(test_data) -> None:
    dataset = SpectraIterableDataset(
        test_data["dataset_path"],
        num_files_in_batch=1,
    )

    # Epoch 0
    dataset.set_epoch(0)
    dataloader_epoch0 = _create_dataloader(dataset, shuffle=False, alphabet=test_data["alphabet"])
    order_ep0 = [row.clone() for row in next(iter(dataloader_epoch0))["gt_tokens"]]

    peptide_cases = [
        (test_data["vhkphk"]["expected_tokens"], test_data["vhkphk"]["expected_spectrum"]),
        (test_data["rpisadsaimnpask"]["expected_tokens"], test_data["rpisadsaimnpask"]["expected_spectrum"]),
    ]

    for tokens, spectrum in peptide_cases:
        assert _test_peaks_from_batch(dataloader_epoch0, tokens, spectrum)

    # Epoch 1
    dataset.set_epoch(1)
    dataloader_epoch1 = _create_dataloader(dataset, shuffle=False, alphabet=test_data["alphabet"])
    order_ep1 = [row.clone() for row in next(iter(dataloader_epoch1))["gt_tokens"]]

    for tokens, spectrum in peptide_cases:
        assert _test_peaks_from_batch(dataloader_epoch1, tokens, spectrum)

    # Repeat epoch 0
    dataset.set_epoch(0)
    order_ep0_repeat = [
        row.clone()
        for row in next(iter(_create_dataloader(dataset, shuffle=False, alphabet=test_data["alphabet"])))["gt_tokens"]
    ]

    # Ordering assertions
    assert any(not torch.equal(a, b) for a, b in zip(order_ep0, order_ep1, strict=False))
    assert len(order_ep0) == len(order_ep0_repeat)
    assert all(torch.equal(a, b) for a, b in zip(order_ep0, order_ep0_repeat, strict=False))
