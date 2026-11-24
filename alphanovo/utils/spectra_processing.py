import logging

import numpy as np
import pandas as pd
from alphabase.peptide.fragment import remove_unused_fragments
from alphabase.spectral_library.flat import SpecLibFlat

from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.dataset.spectra_utils import preprocess_spectrum


# TODO: Split filtering/preprocessing branches so C901, PLR0912, and PLR0915 suppressions can be removed.
def filter_and_preprocess_spectral_library(  # noqa: C901, PLR0912, PLR0915  # too complex, Too many branches, Too many statements
    spectra: SpecLibFlat,
    preprocessing_mode: str = "none",
    activations_to_exclude: list[str] | None = None,
) -> SpecLibFlat:
    """
    Preprocesses a spectral library by filtering by activation type and optionally
    applying denoising, scaling, and peak filtering.

    Parameters
    ----------
    spectra : SpecLibFlat
        The input spectral library.
    preprocessing_mode : str, optional
        Spectra preprocessing mode:
        - "none": Only filter by activation type.
        - "filter_only": Filter by activation type and remove spectra failing
                         preprocessing, but keep original fragment data.
        - "replace": Filter by activation type, remove spectra failing
                     preprocessing, and replace fragment data with preprocessed versions.
        Defaults to "none".
    activations_to_exclude : list[str] | None, optional
        List of activation types to exclude. If None, no activation filtering is done.
        Defaults to None.

    Returns
    -------
    SpecLibFlat
        A new spectral library object containing the processed data.
    """
    processed_lib = SpecLibFlat()
    processed_lib._precursor_df = spectra.precursor_df.copy()
    processed_lib._fragment_df = spectra._fragment_df.copy()
    processed_lib._protein_df = spectra._protein_df.copy()

    if activations_to_exclude:
        if "activation" not in processed_lib.precursor_df.columns:
            logging.warning("No activation column found in precursor df. Skipping activation filtering.")
            activation_mask = np.ones(len(processed_lib.precursor_df), dtype=bool)
        else:
            activation_mask = ~processed_lib.precursor_df["activation"].str.contains(
                "|".join(activations_to_exclude), case=False, na=False
            )
        processed_lib._precursor_df = processed_lib.precursor_df[activation_mask]

        if processed_lib.precursor_df.empty:
            logging.warning("No spectra left after activation filtering.")
            return processed_lib

        processed_lib._precursor_df, fragment_dfs = remove_unused_fragments(
            processed_lib.precursor_df,
            (processed_lib._fragment_df,),
            frag_start_col="flat_frag_start_idx",
            frag_stop_col="flat_frag_stop_idx",
        )
        processed_lib._fragment_df = fragment_dfs[0]

    if processed_lib.precursor_df.empty:
        logging.info("No spectra to process.")
        return processed_lib

    if preprocessing_mode == "none":
        return processed_lib

    if preprocessing_mode in ["filter_only", "replace"]:
        ColumnConfig.require_precursor_mz_observed(processed_lib.precursor_df.columns, source="spectral library")
        preprocessing = PreprocessingConfig(n_peaks=2000)
        preprocessed_mzs_list = []
        preprocessed_intensities_list = []
        success_mask = []
        n_total = len(processed_lib.precursor_df)
        logging.info(f"Preprocessing {n_total:,} spectra (mode: {preprocessing_mode})...")

        for _idx, precursor in processed_lib.precursor_df.iterrows():
            start_idx = precursor["flat_frag_start_idx"]
            stop_idx = precursor["flat_frag_stop_idx"]
            precursor_mz = precursor[ColumnConfig.precursor_mz_observed_col]
            precursor_charge = precursor["charge"]

            mzs = processed_lib._fragment_df["mz"].to_numpy()[start_idx:stop_idx]
            intensities = processed_lib._fragment_df["intensity"].to_numpy()[start_idx:stop_idx]

            try:
                proc_mzs, proc_intensities = preprocess_spectrum(
                    mzs=mzs,
                    intensities=intensities,
                    precursor_mz=precursor_mz,
                    precursor_charge=precursor_charge,
                    preprocessing=preprocessing,
                )
                if len(proc_mzs) == 0:
                    raise ValueError("Preprocessing resulted in zero peaks.")  # noqa: TRY301
                preprocessed_mzs_list.append(proc_mzs)
                preprocessed_intensities_list.append(proc_intensities)
                success_mask.append(True)
            except ValueError:
                success_mask.append(False)
                preprocessed_mzs_list.append(np.array([]))
                preprocessed_intensities_list.append(np.array([]))

        success_mask = np.array(success_mask)
        n_success = success_mask.sum()
        n_failed = n_total - n_success
        logging.info(f"Preprocessing finished. Succeeded: {n_success:,}, Failed: {n_failed:,}")

        if n_success == 0:
            logging.warning("No spectra passed preprocessing.")
            # Return an empty library structure
            processed_lib._precursor_df = processed_lib.precursor_df.iloc[0:0]
            processed_lib._fragment_df = processed_lib._fragment_df.iloc[0:0]
            return processed_lib

        # Filter precursors based on success
        processed_lib._precursor_df = processed_lib.precursor_df[success_mask].copy()

        if preprocessing_mode == "filter_only":
            processed_lib._precursor_df, fragment_dfs = remove_unused_fragments(
                processed_lib.precursor_df,
                (processed_lib._fragment_df,),
                frag_start_col="flat_frag_start_idx",
                frag_stop_col="flat_frag_stop_idx",
            )
            processed_lib._fragment_df = fragment_dfs[0]

        elif preprocessing_mode == "replace":
            successful_mzs = [m for m, s in zip(preprocessed_mzs_list, success_mask, strict=False) if s]
            successful_intensities = [i for i, s in zip(preprocessed_intensities_list, success_mask, strict=False) if s]

            if not successful_mzs:
                logging.warning("No successful spectra to build fragment df for 'replace' mode.")
                processed_lib._precursor_df = processed_lib.precursor_df.iloc[0:0]
                processed_lib._fragment_df = pd.DataFrame({"mz": [], "intensity": []})
                return processed_lib

            new_frag_mz = np.concatenate(successful_mzs)
            new_frag_intensity = np.concatenate(successful_intensities)
            processed_lib._fragment_df = pd.DataFrame({"mz": new_frag_mz, "intensity": new_frag_intensity})

            lengths = [len(mzs) for mzs in successful_mzs]
            indices = np.cumsum([0, *lengths])
            processed_lib._precursor_df = processed_lib.precursor_df.reset_index(drop=True)
            processed_lib._precursor_df["flat_frag_start_idx"] = indices[:-1]
            processed_lib._precursor_df["flat_frag_stop_idx"] = indices[1:]

    else:
        raise ValueError(f"Unknown preprocessing_mode: {preprocessing_mode}")

    return processed_lib
