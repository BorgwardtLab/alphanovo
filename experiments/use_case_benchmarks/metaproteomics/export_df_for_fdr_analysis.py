#!/usr/bin/env python3
"""
Export merged dataframe for FDR analysis.

This script processes and merges results from three sources:
- DDA search results (SAGE)
- InstaNovo predictions
- AlphaNovo predictions

The merged data is saved for downstream FDR control analysis.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from pyprojroot import here


def clean_sequence(peptide: str) -> str:
    """
    Remove modification notations from peptide sequence for comparison.

    Parameters
    ----------
    peptide : str
        Peptide sequence potentially containing modifications in brackets

    Returns
    -------
    str
        Cleaned peptide sequence in uppercase
    """
    if not isinstance(peptide, str):
        return ""
    return re.sub(r"\[.*?\]", "", peptide).upper()


def load_and_process_dda_data(dda_file: Path) -> pd.DataFrame:
    """
    Load and process DDA search results from SAGE.

    Parameters
    ----------
    dda_file : Path
        Path to the DDA results file

    Returns
    -------
    pd.DataFrame
        Processed DDA dataframe with extracted scan numbers and cleaned peptides
    """
    logger.info(f"Loading DDA data from {dda_file}")
    df_dda = pd.read_csv(dda_file, sep="\t", low_memory=False)
    logger.info(f"Loaded DDA results: {len(df_dda):,} rows")

    # Extract scan numbers and clean peptide sequences
    df_dda["scan_number"] = df_dda.scannr.str.extract(r"scan=(\d+)").astype(int)
    df_dda["gt_peptide_cleaned"] = df_dda["peptide"].apply(clean_sequence)

    # Filter high confidence search results (q-value <= 0.01)
    df_dda = df_dda[df_dda.peptide_q <= 0.01]
    logger.info(f"After filtering (q <= 0.01): {len(df_dda):,} rows")

    # Calculate m/z and select relevant columns
    df_dda["sage_mz"] = (df_dda["expmass"].astype(float) + df_dda["charge"].astype(float) * 1.007276467) / df_dda[
        "charge"
    ].astype(float)

    df_dda = df_dda[["sage_mz", "scan_number", "gt_peptide_cleaned"]]

    return df_dda.rename(columns={"gt_peptide_cleaned": "sage_peptide"})


def load_and_process_instanovo_data(instanovo_file: Path) -> pd.DataFrame:
    """
    Load and process InstaNovo prediction results.

    Parameters
    ----------
    instanovo_file : Path
        Path to the InstaNovo results file

    Returns
    -------
    pd.DataFrame
        Processed InstaNovo dataframe with calculated probabilities
    """
    logger.info(f"Loading InstaNovo data from {instanovo_file}")
    df_insta = pd.read_csv(instanovo_file, engine="python")
    logger.info(f"Loaded InstaNovo results: {len(df_insta):,} rows")

    # Convert log probabilities to probabilities
    df_insta["transformer_probabilities"] = df_insta["transformer_log_probabilities"].apply(lambda x: np.exp(x))

    # Rename and select relevant columns
    df_insta.rename(columns={"precursor_mz": "instanovo_mz"}, inplace=True)
    df_insta = df_insta[["scan_number", "instanovo_mz", "transformer_probabilities", "naked_sequence"]]
    df_insta.rename(
        columns={
            "transformer_probabilities": "instanovo_score",
            "naked_sequence": "instanovo_peptide",
        },
        inplace=True,
    )

    return df_insta


def load_and_process_alphanovo_data(alphanovo_file: Path) -> pd.DataFrame:
    """
    Load and process AlphaNovo prediction results.

    Parameters
    ----------
    alphanovo_file : Path
        Path to the AlphaNovo results file

    Returns
    -------
    pd.DataFrame
        Processed AlphaNovo dataframe
    """
    logger.info(f"Loading AlphaNovo data from {alphanovo_file}")
    df_alpha = pd.read_csv(alphanovo_file)
    logger.info(f"Loaded AlphaNovo results: {len(df_alpha):,} rows")

    # Rename and select relevant columns
    df_alpha.rename(columns={"prec_mz": "alphanovo_mz"}, inplace=True)
    df_alpha = df_alpha[["scan_number", "alphanovo_mz", "peptide_prediction_detokenized_unmodified", "score"]]

    return df_alpha.rename(
        columns={
            "peptide_prediction_detokenized_unmodified": "alphanovo_peptide",
            "score": "alphanovo_score",
        }
    )


def merge_datasets(df_instanovo: pd.DataFrame, df_alphanovo: pd.DataFrame, df_dda: pd.DataFrame) -> pd.DataFrame:
    """
    Merge all three datasets on scan_number.

    Parameters
    ----------
    df_instanovo : pd.DataFrame
        Processed InstaNovo dataframe
    df_alphanovo : pd.DataFrame
        Processed AlphaNovo dataframe
    df_dda : pd.DataFrame
        Processed DDA dataframe

    Returns
    -------
    pd.DataFrame
        Merged dataframe containing all three data sources
    """
    logger.info("Merging datasets...")
    df_merged = df_instanovo.merge(df_alphanovo, on="scan_number", how="left").merge(
        df_dda, on="scan_number", how="left"
    )
    logger.info(f"Merged dataset: {len(df_merged):,} rows")
    return df_merged


def main() -> None:
    """
    Main function to export merged dataframe for FDR analysis.
    """
    logger.info("Starting FDR analysis data export")

    # Define file paths
    base_dir = Path(here() / "data/metaproteomics/sample_fdr")
    dda_file = base_dir / "results.sage.tsv"
    instanovo_file = base_dir / "20191024_QX7_PeTr_LC02_SA_MicrobPred_12_instanovo_naked_sequence.csv"
    alphanovo_file = base_dir / "20191024_QX7_PeTr_LC02_SA_MicrobPred_12_predictions_alphanovo.csv"
    output_file = here() / "data" / "metaproteomics" / "sample_fdr" / "fdr_control_data.csv"

    # Verify input files exist
    for file_path in [dda_file, instanovo_file, alphanovo_file]:
        if not file_path.exists():
            raise FileNotFoundError(f"Required input file not found: {file_path}")

    # Load and process each dataset
    df_dda = load_and_process_dda_data(dda_file)
    df_instanovo = load_and_process_instanovo_data(instanovo_file)
    df_alphanovo = load_and_process_alphanovo_data(alphanovo_file)

    # Merge datasets
    df_merged = merge_datasets(df_instanovo, df_alphanovo, df_dda)

    # Save merged dataset
    logger.info(f"Saving merged dataset to {output_file}")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df_merged.to_csv(output_file, index=False)
    logger.info("Export completed successfully")


if __name__ == "__main__":
    main()
