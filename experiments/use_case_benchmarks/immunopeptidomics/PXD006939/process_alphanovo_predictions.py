"""Processes and summarizes AlphaNovo immunopeptidomics predictions.

This script performs the following steps:
- Finds AlphaNovo prediction files (`_predictions.csv`) that have a corresponding InstaNovo prediction.
- Decodes the sequences from token indices into de-modified, plain peptide sequences.
- Aggregates the de-modified peptides from all processed files.
- Outputs a CSV file with all the predictions.
"""

from pathlib import Path

import pandas as pd
from loguru import logger
from tqdm import tqdm

from alphanovo.constants import TOKENS
from alphanovo.tokenizers import Alphabet

alphabet = Alphabet(TOKENS)


def main() -> None:
    alphanovo_df = pd.DataFrame()
    prediction_dir = Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/alphanovo/")
    instanovo_prediction_dir = Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/instanovo/")

    all_alphanovo_files = list(prediction_dir.glob("*_predictions.csv"))
    instanovo_stems = {p.stem for p in instanovo_prediction_dir.glob("*.csv")}

    files_to_process = []
    logger.info("Checking for corresponding InstaNovo files...")
    for file in all_alphanovo_files:
        found = False
        for stem in instanovo_stems:
            if file.name.startswith(stem):
                files_to_process.append(file)
                found = True
                break
        if not found:
            logger.warning(f"No corresponding InstaNovo file found for {file.name}, skipping.")

    logger.info(f"Found {len(files_to_process)} files with corresponding InstaNovo predictions.")

    dfs = []
    for file in tqdm(files_to_process, desc="Reading Alphanovo files"):
        df = pd.read_csv(file)
        df["file_name"] = file.stem
        dfs.append(df)
    alphanovo_df = pd.concat(dfs, ignore_index=True)
    if alphanovo_df.empty:
        print("No valid prediction data found; nothing to process.")
        return
    alphanovo_df.to_csv("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/alphanovo_df.csv", index=False)


if __name__ == "__main__":
    main()
