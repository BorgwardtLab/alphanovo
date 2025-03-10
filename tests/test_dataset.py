import os
import unittest

import numpy as np
import torch

from alphapeptseq.dataset.collate import custom_collate
from alphapeptseq.dataset.dataset import SpectraDataset, UniformSpectraDataset
from alphapeptseq.tokenization.sequence_tokeniser import (
    Alphabet,
    BatchConverter,
    tokens,
)


class TestDatasetFunctionality(unittest.TestCase):
    """
    Test case for verifying dataset functionality with real data examples.
    """

    def setUp(self):
        """Set up test environment with paths to test data."""
        test_dir = os.path.dirname(os.path.abspath(__file__))
        self.dataset_path = os.path.join(test_dir, "test_data")

        self.alphabet = Alphabet(tokens)
        self.batch_converter = BatchConverter(
            self.alphabet, truncation_seq_length=100
        )
        self._setup_vhkphk_example()
        self._setup_rpisadsaimnpask_example()

    def _setup_rpisadsaimnpask_example(self):
        """Setup data for the RPISADSAIMNPASK sequence example."""
        self.test_rpisadsaimnpask_sequence = "RPISADSAIMNPASK"
        self.test_rpisadsaimnpask_mod_sites = "10"
        self.test_rpisadsaimnpask_mods = "Oxidation@M"

        self.expected_rpisadsaimnpask_tokens = torch.tensor(
            [2, 21, 19, 13, 22, 6, 8, 22, 6, 13, 39, 17, 19, 6, 22, 14, 4]
        )
        self.expected_rpisadsaimnpask_precursor = np.array(
            [1573.7925640898432, 3.0, 525.604797363281]
        )

        mzs = np.array(
            [
                1.9193e02,
                2.0711e02,
                2.1023e02,
                2.2179e02,
                3.1690e02,
                3.7003e02,
                4.0223e02,
                4.4004e02,
                4.4574e02,
                4.8378e02,
                5.9726e02,
                6.4033e02,
                6.6331e02,
                7.7042e02,
                7.7142e02,
                7.9841e02,
                7.9942e02,
                8.3221e02,
                8.3305e02,
                8.9048e02,
                9.2760e02,
                9.9958e02,
                1.0427e03,
                1.3375e03,
            ]
        )
        intensities = np.array(
            [
                1.4929e-01,
                2.4441e-01,
                1.4678e-01,
                1.5548e-01,
                1.8298e-01,
                1.6545e-01,
                1.9908e-01,
                1.6314e-01,
                1.7805e-01,
                1.7423e-01,
                1.7998e-01,
                2.9577e-01,
                2.1723e-01,
                2.0604e-01,
                1.9228e-01,
                3.4369e-01,
                1.8474e-01,
                1.9330e-01,
                1.9820e-01,
                2.5003e-01,
                1.8739e-01,
                1.9428e-01,
                1.8654e-01,
                1.9375e-01,
            ]
        )

        self.expected_rpisadsaimnpask_spectrum = np.column_stack(
            (mzs, intensities)
        )

    def _setup_vhkphk_example(self):
        """Setup data for the VHKPHK sequence example."""
        self.test_vhkphk_sequence = "VHKPHK"
        self.test_vhkphk_mod_sites = ""
        self.test_vhkphk_mods = ""

        self.expected_vhkphk_tokens = torch.tensor(
            [2, 25, 12, 14, 19, 12, 14, 4]
        )
        self.expected_vhkphk_precursor = np.array(
            [744.4404296875, 2.0, 373.2275085449219]
        )

        mzs = np.array(
            [
                1.4393e02,
                1.4707e02,
                1.4711e02,
                1.4807e02,
                1.5608e02,
                1.6304e02,
                1.6412e02,
                1.6606e02,
                1.6705e02,
                1.7512e02,
                1.8694e02,
                2.0014e02,
                2.0712e02,
                2.0914e02,
                2.1316e02,
                2.2011e02,
                2.2111e02,
                2.2306e02,
                2.2504e02,
                2.2615e02,
                2.2714e02,
                2.3500e02,
                2.3512e02,
                2.3612e02,
                2.3713e02,
                2.3814e02,
                2.4815e02,
                2.5064e02,
                2.5114e02,
                2.5313e02,
                2.5965e02,
                2.6015e02,
                2.6616e02,
                2.6716e02,
                2.6898e02,
                2.6998e02,
                2.7098e02,
                2.7198e02,
                2.7217e02,
                2.7615e02,
                2.8417e02,
                2.8501e02,
                2.8518e02,
                2.8601e02,
                2.8695e02,
                2.8701e02,
                2.8801e02,
                2.9117e02,
                2.9168e02,
                2.9416e02,
                2.9485e02,
                2.9611e02,
                2.9906e02,
                3.0006e02,
                3.0017e02,
                3.0106e02,
                3.0302e02,
                3.0402e02,
                3.0502e02,
                3.0635e02,
                3.0735e02,
                3.0918e02,
                3.0968e02,
                3.1194e02,
                3.1286e02,
                3.1300e02,
                3.1437e02,
                3.1469e02,
                3.1519e02,
                3.1924e02,
                3.2369e02,
                3.2419e02,
                3.2470e02,
                3.2995e02,
                3.3725e02,
                3.3825e02,
                3.4520e02,
                3.5428e02,
                3.5507e02,
                3.5527e02,
                3.5528e02,
                3.5607e02,
                3.5707e02,
                3.5807e02,
                3.6318e02,
                3.6321e02,
                3.6368e02,
                3.6422e02,
                3.6523e02,
                3.8122e02,
                3.8223e02,
                3.9121e02,
                3.9616e02,
                4.1827e02,
                4.1928e02,
                4.4735e02,
                4.9131e02,
                4.9231e02,
                5.0028e02,
                5.0128e02,
                5.0932e02,
                5.1032e02,
                5.1829e02,
                5.4998e02,
                5.8728e02,
                5.9934e02,
                6.1735e02,
                6.1835e02,
                6.4638e02,
                6.4738e02,
                6.9302e02,
            ]
        )
        intensities = np.array(
            [
                3.5290e-02,
                6.4846e-02,
                1.0791e-01,
                3.0623e-02,
                4.0336e-02,
                8.4375e-02,
                4.3692e-02,
                1.4688e-01,
                3.0865e-02,
                4.5947e-02,
                3.7472e-02,
                3.7265e-02,
                4.1332e-02,
                1.0024e-01,
                3.4503e-02,
                1.2284e-01,
                3.8360e-02,
                3.7651e-02,
                3.7748e-02,
                4.5113e-02,
                3.4239e-02,
                3.3005e-02,
                1.3364e-01,
                3.8926e-02,
                1.8422e-01,
                6.8884e-02,
                7.4188e-02,
                9.4662e-02,
                4.2312e-02,
                9.4611e-02,
                8.7234e-02,
                3.8331e-02,
                1.5928e-01,
                5.9355e-02,
                8.3814e-02,
                7.4232e-02,
                6.6469e-02,
                3.2703e-02,
                4.2537e-02,
                3.3354e-02,
                1.3412e-01,
                2.3289e-01,
                3.3137e-02,
                2.3210e-01,
                8.9825e-02,
                2.0952e-01,
                8.2479e-02,
                3.5014e-02,
                3.2386e-02,
                4.0889e-02,
                6.4027e-02,
                4.3367e-02,
                4.0308e-02,
                6.8851e-02,
                3.3606e-02,
                4.4003e-02,
                9.7630e-02,
                1.0857e-01,
                8.6989e-02,
                3.8863e-02,
                4.2947e-02,
                4.3908e-02,
                3.0590e-02,
                3.3787e-02,
                5.6696e-02,
                3.2596e-02,
                3.7004e-02,
                1.7576e-01,
                1.1056e-01,
                6.1577e-02,
                1.8756e-01,
                1.1208e-01,
                6.5199e-02,
                7.3117e-02,
                9.6067e-02,
                5.7183e-02,
                7.3332e-02,
                1.1398e-01,
                3.0118e-01,
                3.5060e-02,
                3.5422e-02,
                2.5589e-01,
                2.1316e-01,
                1.0731e-01,
                5.5137e-02,
                1.2882e-01,
                6.2685e-02,
                8.0884e-02,
                6.4130e-02,
                1.7417e-01,
                7.2879e-02,
                5.5146e-02,
                3.4748e-02,
                3.7551e-02,
                3.3363e-02,
                6.5389e-02,
                1.1463e-01,
                6.0918e-02,
                8.0082e-02,
                3.6134e-02,
                1.5212e-01,
                8.9047e-02,
                6.5761e-02,
                3.2720e-02,
                4.2283e-02,
                6.7731e-02,
                7.3125e-02,
                3.9433e-02,
                9.4072e-02,
                4.4516e-02,
                3.2337e-02,
            ]
        )

        self.expected_vhkphk_spectrum = np.column_stack((mzs, intensities))

    def _create_dataloader(self, dataset, batch_size=32, shuffle=True):
        """Helper method to create a dataloader with standard parameters."""
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=custom_collate,
        )

    def _verify_spectrum_data(
        self,
        actual_mzs,
        actual_intensities,
        expected_spectrum,
        rtol=1e-4,
        atol=1e-4,
    ):
        """
        Helper method to verify spectrum data against expected values.

        Parameters:
            actual_mzs: Array of m/z values
            actual_intensities: Array of intensity values
            expected_spectrum: 2D array of expected values
            rtol, atol: Relative and absolute tolerance for floating point comparisons
        """
        N = min(len(actual_mzs), len(expected_spectrum))

        self.assertTrue(
            np.allclose(
                actual_mzs[:N], expected_spectrum[:N, 0], rtol=rtol, atol=atol
            ),
            "m/z values do not match expected values",
        )

        self.assertTrue(
            np.allclose(
                actual_intensities[:N],
                expected_spectrum[:N, 1],
                rtol=rtol,
                atol=atol,
            ),
            "Intensity values do not match expected values",
        )

    def _test_peaks_from_batch(
        self, dataloader, target_pattern, expected_spectrum, max_batches=10
    ):
        """
        Helper method that tests peaks extracted directly from a batch.

        Parameters:
            dataloader: The DataLoader to iterate through
            target_pattern: The tokenized sequence pattern to find
            expected_spectrum: The expected spectrum to compare against
            max_batches: Maximum number of batches to check

        Returns:
            bool: Whether a matching sequence was found
        """
        batch_count = 0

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

                    self._verify_spectrum_data(
                        actual_mzs, actual_intensities, expected_spectrum
                    )

                    return True

            batch_count += 1
            if batch_count >= max_batches:
                break

        return False

    def test_tokenization_consistency(self):
        """Test that tokenization correctly handles sequences with modifications."""
        batch = {
            "sequence": [self.test_vhkphk_sequence],
            "mod_sites": [self.test_vhkphk_mod_sites],
            "mods": [self.test_vhkphk_mods],
        }

        result = self.batch_converter.process_batch(batch)
        labels, tokenized = result

        self.assertEqual(labels[0], self.test_vhkphk_sequence)
        self.assertTrue(
            torch.allclose(tokenized, self.expected_vhkphk_tokens.unsqueeze(0))
        )

        batch = {
            "sequence": [self.test_rpisadsaimnpask_sequence],
            "mod_sites": [self.test_rpisadsaimnpask_mod_sites],
            "mods": [self.test_rpisadsaimnpask_mods],
        }

        result = self.batch_converter.process_batch(batch)
        labels, tokenized = result

        self.assertEqual(labels[0], self.test_rpisadsaimnpask_sequence)
        self.assertTrue(
            torch.allclose(
                tokenized, self.expected_rpisadsaimnpask_tokens.unsqueeze(0)
            )
        )

    def test_data_loader_and_collate(self):
        """Test that DataLoader with custom_collate works correctly with the dataset."""
        dataset = SpectraDataset(self.dataset_path, n_peaks=50)
        dataloader = self._create_dataloader(dataset, batch_size=8)

        batch = next(iter(dataloader))

        self.assertEqual(
            len(batch), 3
        )  # (mzs_intensities, precursors, tokenized_sequence)
        mzs_intensities, precursors, tokenized_sequence = batch

        self.assertEqual(mzs_intensities.shape[0], 8)  # Batch size
        self.assertEqual(mzs_intensities.shape[2], 2)  # (m/z, intensity) pairs
        self.assertEqual(mzs_intensities.shape[1], 50)  # Number of peaks
        self.assertEqual(precursors.shape[0], 8)  # Batch size
        self.assertEqual(
            precursors.shape[1], 3
        )  # (neutral mass, charge, precursor m/z)
        self.assertEqual(tokenized_sequence.shape[0], 8)  # Batch size

        # Check padding
        max_padded_length = tokenized_sequence.shape[1]
        self.assertGreaterEqual(
            max_padded_length,
            torch.count_nonzero(
                tokenized_sequence[0] != self.alphabet.padding_idx
            ),
        )

    def test_spectra_dataset(self):
        dataset = SpectraDataset(self.dataset_path)

        self.assertIsNotNone(dataset)
        self.assertGreater(len(dataset), 0)

        dataloader = self._create_dataloader(dataset)

        found_match_vhkphk = self._test_peaks_from_batch(
            dataloader,
            self.expected_vhkphk_tokens,
            self.expected_vhkphk_spectrum,
        )

        found_match_rpisadsaimnpask = self._test_peaks_from_batch(
            dataloader,
            self.expected_rpisadsaimnpask_tokens,
            self.expected_rpisadsaimnpask_spectrum,
        )
        self.assertTrue(
            found_match_vhkphk,
            "Failed to find VHKPHK sequence in UniformSpectraDataset",
        )
        self.assertTrue(
            found_match_rpisadsaimnpask,
            "Failed to find RPISADSAIMNPASK sequence in UniformSpectraDataset",
        )

    def test_uniform_dataset(self):
        """Test the UniformSpectraDataset for OOM scenarios."""
        dataset = UniformSpectraDataset(self.dataset_path)

        self.assertIsNotNone(dataset)
        self.assertGreater(len(dataset), 0)

        dataloader = self._create_dataloader(dataset)

        found_match_vhkphk = self._test_peaks_from_batch(
            dataloader,
            self.expected_vhkphk_tokens,
            self.expected_vhkphk_spectrum,
        )

        found_match_rpisadsaimnpask = self._test_peaks_from_batch(
            dataloader,
            self.expected_rpisadsaimnpask_tokens,
            self.expected_rpisadsaimnpask_spectrum,
        )
        self.assertTrue(
            found_match_vhkphk,
            "Failed to find VHKPHK sequence in UniformSpectraDataset",
        )
        self.assertTrue(
            found_match_rpisadsaimnpask,
            "Failed to find RPISADSAIMNPASK sequence in UniformSpectraDataset",
        )


if __name__ == "__main__":
    unittest.main()
