import logging
import os

import numpy as np
import pandas as pd
import yaml

from alpharaw.thermo import ThermoRawData
from alpharaw.mzml import MzMLReader
from alphabase.psm_reader.maxquant_reader import (
    psm_reader_provider as maxquant_psm_reader_provider,
)
from alphabase.psm_reader.sage_reader import (
    psm_reader_provider as sage_psm_reader_provider,
)
from alphabase.spectral_library.base import SpecLibBase
from alphabase.spectral_library.flat import SpecLibFlat
from alphapeptseq import constants
from alphapeptseq.step import dag
from alphapeptseq.step.registry import dag_registry


class SpecLib(dag.DAGStep):
    def __init__(self, threads: int = 1, *args):
        """Base class for performing PSM discovery."""
        super().__init__(args)

        self.required_steps = ["SageDiscovery", "RawDiscovery"]
        self.threads = threads
        self.speclib = SpecLibBase()
        self.speclib_flat = SpecLibFlat()
        self.raw_data = None

    def get_raw_data_object(self, type: str):
        if type == "raw":
            return ThermoRawData()
        elif type == "mzml":
            return MzMLReader()
        else:
            raise NotImplementedError(f"File type {type} not implemented.")

    def get_psm_provider(self, type: str):
        if type == "sage":
            return sage_psm_reader_provider.get_reader("sage_parquet")
        elif type == "maxquant":
            return maxquant_psm_reader_provider.get_reader("maxquant")
        else:
            raise NotImplementedError(f"PSM type {type} not implemented.")

    def prepare_raw_file_indexing(self, raw_index: pd.DataFrame):
        return {
            raw_file_name: i
            for i, raw_file_name in zip(raw_index.index, raw_index["file"].values)
        }

    def merge_psm_w_spectra(self, speclib_flat: SpecLibFlat):
        fragment_df_list = []
        merged_df_list = []
        rawfiles_to_indices = self.prepare_raw_file_indexing(self.raw_index)
        raw_grouper = speclib_flat.precursor_df.groupby("raw_name")
        n_groups = raw_grouper.ngroups

        for i, (raw_name, df) in enumerate(raw_grouper):
            logging.info(f"   ({i+1}/{n_groups}) Loading {raw_name}")
            raw_file_name_stripped = os.path.splitext(raw_name)[0]
            if raw_file_name_stripped not in rawfiles_to_indices:
                raise FileNotFoundError(
                    f"Raw file {raw_file_name_stripped} not found in the raw_index dataframe."
                )
            path_to_raw = self.raw_index.loc[
                rawfiles_to_indices[raw_file_name_stripped], "path"
            ]
            type_of_raw = self.raw_index.loc[
                rawfiles_to_indices[raw_file_name_stripped], "type"
            ]
            self.raw_data = self.get_raw_data_object(type_of_raw)
            self.raw_data.import_raw(path_to_raw)
            _merged_df = pd.merge(
                df, self.raw_data.spectrum_df, on="spec_idx", how="left"
            )
            _merged_df["peak_start_idx"] = _merged_df["peak_start_idx"].astype(int)
            _merged_df["peak_stop_idx"] = _merged_df["peak_stop_idx"].astype(int)
            fragment_df_list.extend(
                [
                    self.raw_data.peak_df.iloc[start:stop]
                    for start, stop in zip(
                        _merged_df["peak_start_idx"], _merged_df["peak_stop_idx"]
                    )
                ]
            )
            merged_df_list.append(_merged_df)

        fragment_df = pd.concat(fragment_df_list).reset_index(drop=True)
        merged_df = pd.concat(merged_df_list).reset_index(drop=True)
        spectra_lengths = np.array([i.shape[0] for i in fragment_df_list])

        ends = np.cumsum(spectra_lengths)
        starts = ends - spectra_lengths
        merged_df["flat_frag_start_idx"] = starts
        merged_df["flat_frag_stop_idx"] = ends

        speclib_flat.precursor_df = merged_df
        speclib_flat._fragment_df = fragment_df

    def run(self, pipeline):
        self.raw_index = pipeline.get_step("RawDiscovery").raw_index
        self.psm_index = pipeline.get_step("SageDiscovery").psm_index

        for i, path, file, _root, type in self.psm_index.itertuples():
            logging.info(f"Processing {file} ({i+1}/{len(self.psm_index)})")
            self.speclib.precursor_df = self.get_psm_provider(type).import_file(path)
            self.speclib.calc_fragment_mz_df()
            self.speclib.calc_precursor_mz()
            self.speclib_flat.parse_base_library(self.speclib)
            self.merge_psm_w_spectra(self.speclib_flat)

            output_folder = os.path.join(
                pipeline.directory, constants.OUTPUT, "speclib"
            )
            os.makedirs(output_folder, exist_ok=True)
            self.speclib_flat.key_numeric_columns.extend(self.speclib_flat.precursor_df.columns.to_list())
            self.speclib_flat.save_hdf(os.path.join(output_folder,  f"{file}_{i}.hdf"))

    def validate(self, pipeline):
        return True


dag_registry.register(SpecLib)
