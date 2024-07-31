import sys
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
import logging

from alphabase.spectral_library.flat import SpecLibFlat


# Ignore warnings
import warnings

warnings.filterwarnings("ignore")


class SpectraDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.speclib_flat = self._load_and_merge(root_dir)

    def _load_and_merge(self, root_dir: str) -> SpecLibFlat:
        precursor_df_list = []
        fragment_df_list = []
        for path in Path(root_dir).rglob("*"):
            if path.is_file() and path.suffix.lower()[1:] == "hdf":
                logging.debug(f"Found a spectral library file: {path}")
                slf = SpecLibFlat()
                slf.load_hdf(path)
                slf.precursor_df.sort_values(
                    "flat_frag_start_idx", ascending=True, inplace=True
                )
                print(slf.precursor_df)
                print(slf.fragment_df)
                precursor_df_list.append(slf.precursor_df)
                fragment_df_list.append(slf.fragment_df)
        precursor_df, fragment_df = self.merge_processed_data(
            precursor_df_list, fragment_df_list
        )
        slf = SpecLibFlat()
        slf.precursor_df = precursor_df
        slf._fragment_df = fragment_df
        return slf

    @staticmethod
    def merge_processed_data(
        precursor_df_list: list, fragment_df_list: list
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Merge the processed data from all raw files.

        Parameters
        ----------
        merged_df_list : list
            List of merged DataFrames from each raw file.
        fragment_df_list : list
            List of fragment DataFrames from each raw file.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            Final merged DataFrame and fragment DataFrame.
        """

        if len(precursor_df_list) == 0:
            logging.error("No merged data found.")
            sys.exit(1)

        merged_df = pd.concat(precursor_df_list).reset_index(drop=True)
        fragment_df = pd.concat(fragment_df_list).reset_index(drop=True)
        spectra_lengths = np.array([i.shape[0] for i in fragment_df_list])

        ends = np.cumsum(spectra_lengths)
        starts = ends - spectra_lengths
        print(ends)
        ends_real = []
        for prec_df, i in zip(precursor_df_list, starts):
            prec_df_len = prec_df.shape[0]
            a = np.empty(prec_df_len)
            a.fill(i)
            ends_real.append(a)
        ends = np.concatenate(ends_real)

        merged_df["flat_frag_stop_idx"] = merged_df["flat_frag_stop_idx"] + ends
        merged_df["flat_frag_start_idx"] = merged_df["flat_frag_start_idx"] + ends
        merged_df["flat_frag_stop_idx"] = merged_df["flat_frag_stop_idx"].astype(int)
        merged_df["flat_frag_start_idx"] = merged_df["flat_frag_start_idx"].astype(int)

        return merged_df, fragment_df

    def __len__(self):
        return len(self.speclib_flat.precursor_df)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        if isinstance(idx, list):
            precursors = self.speclib_flat.precursor_df.iloc[idx]
        else:
            precursors = self.speclib_flat.precursor_df.iloc[[idx]]

        starts = precursors["flat_frag_start_idx"].values
        stops = precursors["flat_frag_stop_idx"].values

        spectra_data = [
            self._get_spectrum_data(start, stop) for start, stop in zip(starts, stops)
        ]
        mzs, intensities = zip(*spectra_data)

        if isinstance(idx, list):
            return precursors, list(mzs), list(intensities)
        else:
            return precursors.iloc[0], mzs[0], intensities[0]

    def _get_spectrum_data(
        self, start: int, stop: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract mz and intensity values for a single spectrum."""
        spectrum = self.speclib_flat.fragment_df.iloc[start:stop]
        return spectrum["mz"].values, spectrum["intensity"].values


dataset = SpectraDataset("/Users/mikhaillebedev/work/alphapeptseq/data/subset")
for i, sample in enumerate(dataset):
    if sample[0]["mod_sites"]:
        print(sample)
        break
