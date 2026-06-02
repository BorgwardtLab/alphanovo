import numpy as np
import pandas as pd
import pytest
import torch

from alphanovo.dataset.collate import Collator
from alphanovo.dataset.dataset import InMemoryDataset, decoder_position_count
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.model.datamodule import DeNovoDataModule


def _create_dataloader(dataset, batch_size=32, *, shuffle=True, alphabet=None, include_rt=False):
    """Helper method to create a dataloader with standard parameters."""
    if alphabet is None:
        raise ValueError("Alphabet is required for creating dataloader")

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=Collator(alphabet, include_rt=include_rt),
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
    """Test that DataLoader with Collator works correctly with the dataset."""
    dataset = InMemoryDataset(
        test_data["dataset_path"],
        preprocessing=PreprocessingConfig(n_peaks=50),
    )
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
    dataset = InMemoryDataset(
        test_data["dataset_path"],
        preprocessing=PreprocessingConfig(n_peaks=50),
    )
    dataloader = _create_dataloader(dataset, batch_size=8, alphabet=test_data["alphabet"], include_rt=True)
    batch = next(iter(dataloader))

    precursors = batch["precursors"]
    assert precursors.shape[0] == 8  # Batch size
    assert precursors.shape[1] == 4  # (neutral mass, charge, precursor m/z, rt_norm)

    rt_norm_values = precursors[:, 3]
    assert (rt_norm_values >= 0).all()
    assert (rt_norm_values <= 1).all()


def _minimal_collator_item(sequence: str) -> dict:
    return {
        "charge": 2,
        "precursor_mz": 500.0,
        "rt": 10.0,
        "rt_norm": 0.1,
        "mods": "",
        "mod_sites": "",
        "sequence": sequence,
        "nAA": len(sequence),
        "spec_idx": 11,
        "mzs": np.array([100.0, 101.0], dtype=np.float32),
        "intensities": np.array([1.0, 0.5], dtype=np.float32),
    }


def test_collator_preserves_eos_at_max_length_boundary(test_data) -> None:
    alphabet = test_data["alphabet"]
    batch = Collator(alphabet, max_length=100)([_minimal_collator_item("A" * 99)])

    assert batch["gt_tokens"].shape == (1, 101)
    assert batch["gt_tokens"][0, -1] == alphabet.eos_idx


def test_collator_raises_for_targets_exceeding_max_length(test_data) -> None:
    with pytest.raises(ValueError, match="exceeding max_length=100"):
        Collator(test_data["alphabet"], max_length=100)([_minimal_collator_item("A" * 100)])


def test_in_memory_dataset_filters_encoded_length_boundary(monkeypatch: pytest.MonkeyPatch, test_data) -> None:
    alphabet = test_data["alphabet"]
    precursor_df = pd.DataFrame(
        [
            {
                "charge": 2,
                "precursor_mz": 500.0,
                "rt": 10.0,
                "rt_norm": 0.1,
                "mods": "",
                "mod_sites": "",
                "sequence": "A" * 99,
                "nAA": 99,
                "spec_idx": 0,
                "flat_frag_start_idx": 0,
                "flat_frag_stop_idx": 1,
            },
            {
                "charge": 2,
                "precursor_mz": 500.0,
                "rt": 10.0,
                "rt_norm": 0.1,
                "mods": "",
                "mod_sites": "",
                "sequence": "A" * 100,
                "nAA": 100,
                "spec_idx": 1,
                "flat_frag_start_idx": 1,
                "flat_frag_stop_idx": 2,
            },
        ]
    )
    fragment_df = pd.DataFrame({"mz": [100.0, 101.0], "intensity": [1.0, 0.5]})

    monkeypatch.setattr("alphanovo.dataset.dataset.resolve_hdf_paths", lambda root_dir, limit=None: ["fake.hdf"])
    monkeypatch.setattr(
        "alphanovo.dataset.dataset.load_speclibs",
        lambda *args, **kwargs: (precursor_df.copy(), fragment_df.copy()),
    )

    dataset = InMemoryDataset("unused", alphabet=alphabet, max_length=100)

    assert len(dataset) == 1
    row = dataset.speclib_flat.precursor_df.iloc[0]
    assert row["sequence"] == "A" * 99
    assert decoder_position_count(alphabet, row["sequence"], row["mods"], row["mod_sites"]) == 102


def test_spectra_dataset(test_data) -> None:
    dataset = InMemoryDataset(test_data["dataset_path"])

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

    assert found_match_vhkphk, "Failed to find VHKPHK sequence in InMemoryDataset"
    assert found_match_rpisadsaimnpask, "Failed to find RPISADSAIMNPASK sequence in InMemoryDataset"


def test_in_memory_dataset_filters_peptides_exceeding_max_length(test_data) -> None:
    """Peptides whose decoder length exceeds the max_length position budget are excluded.

    The decoder prepends a precursor token and the BatchConverter wraps each peptide in
    ``<cls>``/``<eos>``, so a peptide encoding to ``E`` tokens consumes ``E + 3`` decoder
    positions. The positional embedding provides ``max_length + 2`` slots, so only peptides
    with ``E + 3 <= max_length + 2`` fit; the rest must be filtered out of the dataset.
    """
    alphabet = test_data["alphabet"]
    preprocessing = PreprocessingConfig(n_peaks=50)
    max_length = 20

    unfiltered = InMemoryDataset(test_data["dataset_path"], preprocessing=preprocessing)
    filtered = InMemoryDataset(
        test_data["dataset_path"],
        preprocessing=preprocessing,
        alphabet=alphabet,
        max_length=max_length,
    )

    assert len(filtered) < len(unfiltered), "fixture should contain at least one over-length peptide"

    df = filtered.speclib_flat.precursor_df
    for i in range(len(filtered)):
        row = df.iloc[i]
        encoded_len = len(alphabet.encode(row["sequence"], row["mods"], row["mod_sites"]))
        assert encoded_len + 3 <= max_length + 2


def test_datamodule_filters_train_dataset_by_max_length(test_data) -> None:
    """``DeNovoDataModule(max_length=...)`` propagates the filter to its map-style dataset."""
    common = {
        "train_paths": str(test_data["dataset_path"]),
        "alphabet": test_data["alphabet"],
        "preprocessing": PreprocessingConfig(n_peaks=50),
        "n_workers": 0,
        "hf_shuffle_buffer_size": 100,
        "dataset_type": "in_memory",
    }

    dm_unfiltered = DeNovoDataModule(**common)
    dm_unfiltered.setup("fit")
    dm_filtered = DeNovoDataModule(**common, max_length=20)
    dm_filtered.setup("fit")

    assert len(dm_filtered.train_dataset) < len(dm_unfiltered.train_dataset)
