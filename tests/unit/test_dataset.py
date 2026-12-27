import traceback
from itertools import pairwise

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from alphabase.constants.atom import MASS_PROTON
from alphabase.spectral_library.flat import SpecLibFlat

from alphanovo.dataset.collate import Collator
from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.dataset.dataset import BaseSpectraDataset, InMemoryDataset, decoder_position_count
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.errors import IsolationWindowInvalid, IsolationWindowMissing
from alphanovo.model.datamodule import DeNovoDataModule
from alphanovo.peptides.errors import UnsupportedPeptideEncodingError


def _write_minimal_hdf(path, precursor_extra: dict | None = None) -> None:
    precursor_extra = precursor_extra or {}
    precursor_df = pd.DataFrame(
        {
            "sequence": "PEPTIDE",
            "charge": [2],
            "precursor_mz_observed": 500.0,
            "rt": 10.0,
            "rt_norm": 0.5,
            "mods": "",
            "mod_sites": "",
            "nAA": 7,
            "spec_idx": [0],
            "flat_frag_start_idx": 0,
            "flat_frag_stop_idx": 2,
            **precursor_extra,
        }
    )
    fragment_df = pd.DataFrame(
        {
            "mz": np.array([100.0, 200.0], dtype=np.float32),
            "intensity": np.array([1.0, 0.5], dtype=np.float32),
        }
    )
    speclib = SpecLibFlat()
    speclib._precursor_df = precursor_df
    speclib._fragment_df = fragment_df
    speclib._protein_df = pd.DataFrame()
    speclib.save_hdf(str(path))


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


def test_collate_precursor_values_are_type_stable(test_data) -> None:
    """Collation should produce identical precursor tensors for equivalent float inputs."""
    ds = BaseSpectraDataset()
    ds._columns = [
        "charge",
        "precursor_mz_observed",
        "rt",
        "rt_norm",
        "mods",
        "mod_sites",
        "sequence",
        "nAA",
        "spec_idx",
    ]
    mzs = np.array([100.0, 101.0], dtype=np.float32)
    intensities = np.array([1.0, 0.5], dtype=np.float32)

    def build(float_cast, int_cast) -> dict:
        row = {
            "charge": int_cast(4),
            "precursor_mz_observed": float_cast(1628.708),
            "rt": float_cast(10.0),
            "rt_norm": float_cast(0.1),
            "mods": "",
            "mod_sites": "",
            "sequence": "PEPTIDE",
            "nAA": int_cast(7),
            "spec_idx": int_cast(11),
        }
        return ds._build_item(row, mzs.copy(), intensities.copy())

    collator = Collator(test_data["alphabet"], include_rt=True)
    numpy_precursors = collator([build(np.float64, np.int64)])["precursors"]
    python_precursors = collator([build(float, int)])["precursors"]

    assert torch.equal(numpy_precursors, python_precursors)
    assert numpy_precursors.dtype == torch.float32


def test_collate_prefers_model_precursor_mz_for_precursor_tensor(test_data) -> None:
    batch = [
        {
            "charge": 2,
            "precursor_mz": 500.0,
            "precursor_mz_observed": 501.25,
            "model_precursor_mz": 501.25,
            "rt": 10.0,
            "rt_norm": 0.1,
            "mods": "",
            "mod_sites": "",
            "sequence": "PEPTIDE",
            "nAA": 7,
            "spec_idx": 11,
            "mzs": np.array([100.0, 101.0], dtype=np.float32),
            "intensities": np.array([1.0, 0.5], dtype=np.float32),
        }
    ]

    precursors = Collator(test_data["alphabet"], include_rt=True)(batch)["precursors"]

    assert precursors[0, 2] == pytest.approx(501.25)
    assert precursors[0, 0] == pytest.approx((501.25 - MASS_PROTON) * 2.0)
    assert precursors[0, 3] == pytest.approx(0.1)


def test_model_precursor_is_the_observed_mz(tmp_path, alphabet) -> None:
    _write_minimal_hdf(tmp_path / "psm.hdf", {"precursor_mz": [467.735074], "precursor_mz_observed": [467.2445]})
    dataset = InMemoryDataset(tmp_path, is_preprocessed=True, include_labels=False)
    precursors = Collator(alphabet, include_labels=False)(list(dataset))["precursors"]
    torch.testing.assert_close(precursors[:, 2], torch.tensor([467.2445]), rtol=0, atol=0)


def test_hdf_without_observed_precursor_is_rejected(tmp_path) -> None:
    _write_minimal_hdf(tmp_path / "observed.hdf")
    _write_minimal_hdf(tmp_path / "psm_only.hdf", {"precursor_mz": [520.0]})
    with h5py.File(tmp_path / "psm_only.hdf", "r+") as handle:
        del handle["library/precursor_df/precursor_mz_observed"]
    with pytest.raises(ValueError, match=r"psm_only\.hdf: precursor_mz_observed is required"):
        InMemoryDataset(tmp_path, is_preprocessed=True)


def test_invalid_observed_hdf_precursor_identifies_spectrum(tmp_path) -> None:
    _write_minimal_hdf(tmp_path / "observed.hdf", {"precursor_mz_observed": [np.nan], "spec_idx": [79]})
    dataset = InMemoryDataset(tmp_path, is_preprocessed=True)
    with pytest.raises(ValueError, match=r"observed\.hdf, spectrum 79: expected a finite positive precursor m/z"):
        dataset[0]


def _minimal_collator_item(sequence: str) -> dict:
    return {
        "charge": 2,
        "precursor_mz_observed": 500.0,
        "model_precursor_mz": 500.0,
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


@pytest.mark.parametrize("charge", [0, -2, float("nan"), float("inf")])
def test_collator_raises_for_invalid_charge(test_data, charge) -> None:
    item = _minimal_collator_item("PEPTIDE")
    item["charge"] = charge
    with pytest.raises(ValueError, match="Precursor charge must be finite and positive"):
        Collator(test_data["alphabet"])([item])


@pytest.mark.parametrize("mz", [float("nan"), float("inf")])
def test_collator_raises_for_non_finite_precursor_mz(test_data, mz) -> None:
    item = _minimal_collator_item("PEPTIDE")
    item["model_precursor_mz"] = mz
    with pytest.raises(ValueError, match="Precursor mz contains NaN or Inf values"):
        Collator(test_data["alphabet"])([item])


@pytest.mark.parametrize("mz", [0.0, -1.0])
def test_collator_raises_for_non_positive_precursor_mz(test_data, mz) -> None:
    item = _minimal_collator_item("PEPTIDE")
    item["model_precursor_mz"] = mz
    with pytest.raises(ValueError, match="Precursor mz must be positive"):
        Collator(test_data["alphabet"])([item])


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_collator_raises_for_non_finite_spectra(test_data, bad) -> None:
    item = _minimal_collator_item("PEPTIDE")
    item["mzs"] = np.array([100.0, bad], dtype=np.float32)
    with pytest.raises(ValueError, match="Spectra contain NaN or Inf values"):
        Collator(test_data["alphabet"])([item])


def test_collator_raises_for_negative_intensity(test_data) -> None:
    item = _minimal_collator_item("PEPTIDE")
    item["intensities"] = np.array([1.0, -0.5], dtype=np.float32)
    with pytest.raises(ValueError, match="Spectra intensities must be non-negative"):
        Collator(test_data["alphabet"])([item])


@pytest.mark.parametrize("rt_norm", [-0.1, 1.5])
def test_collator_raises_for_rt_norm_out_of_range(test_data, rt_norm) -> None:
    item = _minimal_collator_item("PEPTIDE")
    item["rt_norm"] = rt_norm
    with pytest.raises(ValueError, match=r"rt_norm must be in \[0, 1\]"):
        Collator(test_data["alphabet"], include_rt=True)([item])


def test_collator_raises_for_non_finite_rt_norm(test_data) -> None:
    item = _minimal_collator_item("PEPTIDE")
    item["rt_norm"] = float("nan")
    with pytest.raises(ValueError, match="rt_norm contains NaN or Inf values"):
        Collator(test_data["alphabet"], include_rt=True)([item])


def test_collator_raises_for_non_finite_context(test_data) -> None:
    item = _minimal_collator_item("PEPTIDE")
    item["context"] = np.array([0.0, float("nan")], dtype=np.float32)
    with pytest.raises(ValueError, match="context contains NaN or Inf values"):
        Collator(test_data["alphabet"], include_context=True)([item])


def _collator_item_with_window(target, lower, upper) -> dict:
    item = _minimal_collator_item("PEPTIDE")
    item["isolation_window_target_mz"] = target
    item["isolation_window_lower_offset"] = lower
    item["isolation_window_upper_offset"] = upper
    return item


def test_collator_accepts_complete_isolation_windows(test_data) -> None:
    batch = Collator(test_data["alphabet"])([_collator_item_with_window(500.1, 0.4, 0.6)])
    assert torch.allclose(batch["isolation_windows"], torch.tensor([[500.1, 0.4, 0.6]]))


@pytest.mark.parametrize(
    "window",
    [(None, None, None), (500.0, None, 0.6)],
    ids=["all_missing", "partial"],
)
def test_collator_raises_for_incomplete_isolation_window(test_data, window) -> None:
    item = _collator_item_with_window(*window)
    with pytest.raises(IsolationWindowMissing):
        Collator(test_data["alphabet"])([item])


def test_collator_raises_for_partial_isolation_window_columns(test_data) -> None:
    item = _minimal_collator_item("PEPTIDE")
    item["isolation_window_target_mz"] = 500.0
    with pytest.raises(IsolationWindowMissing, match="must be present together"):
        Collator(test_data["alphabet"])([item])


@pytest.mark.parametrize(
    "window",
    [(float("inf"), 0.4, 0.6), (500.0, float("inf"), 0.6)],
    ids=["inf_target", "inf_offset"],
)
def test_collator_raises_for_non_finite_isolation_window(test_data, window) -> None:
    item = _collator_item_with_window(*window)
    with pytest.raises(IsolationWindowInvalid):
        Collator(test_data["alphabet"])([item])


@pytest.mark.parametrize(
    "window",
    [(500.0, -0.1, 0.6), (500.0, 0.4, -0.1)],
    ids=["negative_lower", "negative_upper"],
)
def test_collator_raises_for_negative_isolation_window_offset(test_data, window) -> None:
    item = _collator_item_with_window(*window)
    with pytest.raises(IsolationWindowInvalid):
        Collator(test_data["alphabet"])([item])


def test_in_memory_dataset_filters_encoded_length_boundary(test_data) -> None:
    """InMemoryDataset drops peptides whose decoder position count exceeds ``max_length + 2``."""
    alphabet = test_data["alphabet"]
    dataset_path = str(test_data["dataset_path"] / "Homo_sapiens.hdf")

    def decoder_positions(dataset: InMemoryDataset) -> list[int]:
        df = dataset.speclib_flat.precursor_df
        return [
            decoder_position_count(alphabet, str(sequence), str(mods), str(mod_sites))
            for sequence, mods, mod_sites in zip(df["sequence"], df["mods"], df["mod_sites"], strict=True)
        ]

    all_positions = decoder_positions(InMemoryDataset(dataset_path, is_preprocessed=True))

    max_length = 25
    budget = max_length + 2
    expected_kept = sum(positions <= budget for positions in all_positions)
    assert 0 < expected_kept < len(all_positions), "fixture must contain peptides on both sides of the budget"

    filtered = InMemoryDataset(dataset_path, alphabet=alphabet, max_length=max_length, is_preprocessed=True)

    assert len(filtered) == expected_kept
    assert all(positions <= budget for positions in decoder_positions(filtered))
    assert max(all_positions) > budget


def test_in_memory_dataset_names_the_streaming_backend_for_arrow_shards(tmp_path) -> None:
    """An Arrow shard directory, which holds no HDF, fails with the override that reads it."""
    (tmp_path / "data-00000-of-00001.arrow").touch()

    with pytest.raises(FileNotFoundError, match=r"data\.dataset_type=streaming"):
        InMemoryDataset(str(tmp_path), is_preprocessed=True)


def test_in_memory_dataset_loads_isolation_windows_when_requested(tmp_path) -> None:
    """Requested iso loading reads windows when present and fails loudly when absent (no NaN fill)."""
    no_iso = tmp_path / "no_iso.hdf"
    with_iso = tmp_path / "with_iso.hdf"
    _write_minimal_hdf(no_iso)
    _write_minimal_hdf(
        with_iso,
        {
            "isolation_window_target_mz": [500.1],
            "isolation_window_lower_offset": [0.4],
            "isolation_window_upper_offset": [0.6],
        },
    )

    with_iso_ds = InMemoryDataset([str(with_iso)], is_preprocessed=True, load_isolation_windows=True)
    assert with_iso_ds[0]["isolation_window_target_mz"] == 500.1
    assert with_iso_ds[0]["isolation_window_lower_offset"] == 0.4
    assert with_iso_ds[0]["isolation_window_upper_offset"] == 0.6

    # Loading is opt-in: the default does not load iso columns even when the source has them.
    default_ds = InMemoryDataset([str(with_iso)], is_preprocessed=True)
    assert "isolation_window_target_mz" not in default_ds[0]

    # No fabrication: requesting iso loading on a source without the columns fails loudly.
    with pytest.raises(IsolationWindowMissing):
        InMemoryDataset([str(no_iso)], is_preprocessed=True, load_isolation_windows=True)


def test_in_memory_dataset_reads_isolation_windows_stored_as_text(tmp_path) -> None:
    """Text that is no number becomes NaN, so it cannot stop the loading of a spectrum that is not sequenced."""
    path = tmp_path / "text_windows.hdf"
    _write_minimal_hdf(
        path,
        {
            "charge": [2, 0],
            "spec_idx": [0, 1],
            "isolation_window_target_mz": [500.1, 500.1],
            "isolation_window_lower_offset": ["0.7", "N/A"],
            "isolation_window_upper_offset": [0.6, 0.6],
        },
    )

    dataset = InMemoryDataset(
        [str(path)], is_preprocessed=True, load_isolation_windows=True, skip_unavailable_charge=True
    )

    assert len(dataset) == 1
    assert dataset[0]["isolation_window_lower_offset"] == 0.7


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

    retained = [
        item
        for item in unfiltered
        if decoder_position_count(alphabet, item["sequence"], item["mods"], item["mod_sites"]) <= max_length + 2
    ]
    assert 0 < len(retained) < len(unfiltered)
    for index, (expected, actual) in enumerate(zip(retained, filtered, strict=True)):
        assert actual["spec_idx"] == index
        for key in expected.keys() - {"spec_idx"}:
            np.testing.assert_array_equal(actual[key], expected[key])


def test_datamodule_filters_train_dataset_by_max_length(test_data) -> None:
    """``DeNovoDataModule(max_length=...)`` propagates the filter to its map-style dataset."""
    common = {
        "train_paths": str(test_data["dataset_path"]),
        "alphabet": test_data["alphabet"],
        "preprocessing": PreprocessingConfig(n_peaks=50),
        "n_workers": 0,
        "hf_shuffle_buffer_size": 100,
        "dataset_type": "in_memory",
        "precursor_match_mode": "window",
    }

    dm_unfiltered = DeNovoDataModule(**common)
    dm_unfiltered.setup("fit")
    dm_filtered = DeNovoDataModule(**common, max_length=20)
    dm_filtered.setup("fit")

    assert len(dm_filtered.train_dataset) < len(dm_unfiltered.train_dataset)


def test_in_memory_dataset_identifies_spectra_by_file_and_stored_index(test_data) -> None:
    """Items emit their row position; spectrum_identity restores the stored (source_file, spec_idx)."""
    dataset = InMemoryDataset(test_data["dataset_path"])
    precursor = dataset.speclib_flat.precursor_df

    assert sorted(precursor["source_file"].unique()) == ["Apis_mellifera.hdf", "Homo_sapiens.hdf", "Mus_musculus.hdf"]
    assert precursor["spec_idx"].eq(0).sum() == 3
    assert [dataset[row]["spec_idx"] for row in (0, 5, len(dataset) - 1)] == [0, 5, len(dataset) - 1]

    identity = dataset.spectrum_identity(np.array([len(dataset) - 1, 0]))
    assert identity["source_file"].tolist() == [precursor["source_file"].iloc[-1], precursor["source_file"].iloc[0]]
    assert identity["spec_idx"].tolist() == [int(precursor["spec_idx"].iloc[-1]), int(precursor["spec_idx"].iloc[0])]


@pytest.fixture
def encoding_error_hdf_dataset(tmp_path, request) -> InMemoryDataset:
    sequence, mods, sites = request.param
    first = tmp_path / "first.hdf"
    second = tmp_path / "second.hdf"
    _write_minimal_hdf(first)
    _write_minimal_hdf(
        second,
        {
            "sequence": [sequence],
            "mods": [mods],
            "mod_sites": [sites],
            "nAA": [len(sequence)],
            "spec_idx": [79],
        },
    )
    return InMemoryDataset([str(first), str(second)], is_preprocessed=True)


@pytest.mark.parametrize(
    ("encoding_error_hdf_dataset", "error_type", "error_reason", "n_workers"),
    [
        pytest.param(
            ("PEPTIDE", "Succinyl@Any_N-term", "0"),
            UnsupportedPeptideEncodingError,
            "fixed vocabulary",
            0,
            id="unsupported-vocabulary",
        ),
        pytest.param(
            ("CHEGGQSYK", "Ammonia-loss@C^Any_N-term;Carbamidomethyl@C", "1;1"),
            UnsupportedPeptideEncodingError,
            "Multiple residue annotations at site 1",
            0,
            id="stacked-modifications",
        ),
        pytest.param(
            ("PEPTIDE", "Oxidation@M", "1"),
            ValueError,
            "does not match site",
            0,
            id="invalid-placement",
        ),
        pytest.param(
            ("PEPTIDE", "Succinyl@Any_N-term", "0"),
            UnsupportedPeptideEncodingError,
            "fixed vocabulary",
            1,
            id="worker-propagation",
        ),
    ],
    indirect=["encoding_error_hdf_dataset"],
)
def test_collator_encoding_error_identifies_dataset_row(
    encoding_error_hdf_dataset, alphabet, error_type, error_reason, n_workers
) -> None:
    dataset = encoding_error_hdf_dataset
    assert dataset[1]["spec_idx"] == 1
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=2,
        collate_fn=Collator(alphabet),
        num_workers=n_workers,
    )

    with pytest.raises(error_type, match=error_reason) as caught:
        next(iter(loader))

    assert type(caught.value) is error_type
    trace = "".join(traceback.format_exception(caught.value))
    assert (
        "batch_idx=1, source_file='second.hdf', spec_idx=1 (row index in the loaded dataset for InMemoryDataset)"
    ) in trace


def test_spectrum_identity_rejects_repeated_file_and_index(tmp_path) -> None:
    first = tmp_path / "first.hdf"
    second = tmp_path / "second.hdf"
    _write_minimal_hdf(first, {"source_file": ["same.hdf"]})
    _write_minimal_hdf(second, {"source_file": ["same.hdf"]})
    dataset = InMemoryDataset([str(first), str(second)], is_preprocessed=True)

    with pytest.raises(ValueError, match="repeat their"):
        dataset.spectrum_identity(np.array([0]))


@pytest.mark.parametrize("group_size", [1, 5, 16])
def test_prediction_order_groups_by_mass_and_orders_peaks_within_groups(test_data, group_size) -> None:
    dataset = InMemoryDataset(test_data["dataset_path"])
    precursors = dataset.speclib_flat.precursor_df
    mz = precursors[ColumnConfig.precursor_mz_observed_col].to_numpy(np.float32).astype(np.float64)
    mass = ((mz - MASS_PROTON) * precursors["charge"].to_numpy()).astype(np.float32)
    peaks = (precursors["flat_frag_stop_idx"] - precursors["flat_frag_start_idx"]).to_numpy()

    order = dataset.prediction_order(group_size)

    assert sorted(order) == list(range(len(dataset)))
    groups = [order[start : start + group_size] for start in range(0, len(order), group_size)]
    for group in groups:
        assert np.all(np.diff(peaks[group]) >= 0)
    for lighter, heavier in pairwise(groups):
        assert mass[lighter].max() <= mass[heavier].min()
