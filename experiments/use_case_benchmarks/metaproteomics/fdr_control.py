"""fdr_control.py

Here we experiment a bit with selecting a threshold to get a desired FDR.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib_venn import venn3
from pyprojroot import here
from upsetplot import from_contents, plot

from alphanovo.constants import TOKENS
from alphanovo.tokenizers import Alphabet

alphabet = Alphabet(TOKENS)


def load_data() -> pd.DataFrame:
    return pd.read_csv(here() / "data" / "metaproteomics" / "sample_fdr" / "fdr_control_data.csv")


def calculate_fdr(
    df: pd.DataFrame,
    dda_search_peptide_col_name: str,
    denovo_peptide_col_name: str,
    denovo_score_col_name: str,
    fdr: float = 0.05,
) -> float:
    df_has_dda_result = df.dropna(subset=[dda_search_peptide_col_name])
    df_has_dda_result = df_has_dda_result.sort_values(by=[denovo_score_col_name], ascending=False)

    is_match = df_has_dda_result[dda_search_peptide_col_name] == df_has_dda_result[denovo_peptide_col_name]

    cumulative_matches = is_match.cumsum()
    cumulative_total = np.arange(1, len(df_has_dda_result) + 1)
    fdrs = (cumulative_total - cumulative_matches) / cumulative_total

    last_fdr_idx = 0
    for idx, current_fdr in enumerate(fdrs):
        if current_fdr < fdr:
            last_fdr_idx = idx

    score_derived_from_fdr = df_has_dda_result[denovo_score_col_name].iloc[last_fdr_idx]
    fdr_derived_from_score = 1 - (is_match[:last_fdr_idx].sum() / is_match[:last_fdr_idx].shape[0])
    logger.info(f"FDR derived from score: {fdr_derived_from_score}")
    return score_derived_from_fdr


def full_venn_upset_plot(
    search_peptide_list: set[str], alphanovo_peptide_list: set[str], instanovo_peptide_list: set[str]
) -> None:
    upset_data = from_contents(
        {"Search": search_peptide_list, "AlphaNovo": alphanovo_peptide_list, "InstaNovo": instanovo_peptide_list}
    )

    plt.figure(figsize=(10, 5))
    plot(upset_data)
    plt.title("UpSet Plot of Search, AlphaNovo, and InstaNovo Peptides for the immunopeptidomics dataset PXD006939")

    plt.figure(figsize=(8, 8))
    venn3(
        (search_peptide_list, alphanovo_peptide_list, instanovo_peptide_list),
        set_labels=("Search", "AlphaNovo", "InstaNovo"),
    )
    plt.savefig(here() / "data" / "metaproteomics" / "sample_fdr" / "venn_upset_plot.pdf")


def main() -> None:
    logger.info("Loading data...")
    df = load_data()

    peptide_columns = ["alphanovo_peptide", "sage_peptide", "instanovo_peptide"]

    for peptide_column in peptide_columns:
        df[peptide_column] = df[peptide_column].str.replace("I", "L", regex=False)

    score_alphanovo = calculate_fdr(
        df,
        dda_search_peptide_col_name="sage_peptide",
        denovo_peptide_col_name="alphanovo_peptide",
        denovo_score_col_name="alphanovo_score",
        fdr=0.1,
    )
    df_filtered_alphanovo = df[df["alphanovo_score"] >= score_alphanovo]
    logger.info(f"Number of peptides after filtering: {df_filtered_alphanovo.shape[0]}")
    alphanovo_peptides = set(df_filtered_alphanovo.alphanovo_peptide.tolist())

    score_instanovo = calculate_fdr(
        df_filtered_alphanovo,
        dda_search_peptide_col_name="sage_peptide",
        denovo_peptide_col_name="instanovo_peptide",
        denovo_score_col_name="instanovo_score",
        fdr=0.1,
    )
    df_filtered_instanovo = df_filtered_alphanovo[df_filtered_alphanovo["instanovo_score"] >= score_instanovo]
    logger.info(f"Number of peptides after filtering: {df_filtered_instanovo.shape[0]}")
    instanovo_peptides = set(df_filtered_instanovo.instanovo_peptide.tolist())

    sage_peptides = set(df.sage_peptide.dropna().tolist())
    logger.info(f"Number of unique DDA search peptides: {len(sage_peptides)}")
    logger.info(f"Number of unique AlphaNovo peptides: {len(alphanovo_peptides)}")
    logger.info(f"Number of unique InstaNovo peptides: {len(instanovo_peptides)}")

    full_venn_upset_plot(sage_peptides, alphanovo_peptides, instanovo_peptides)


if __name__ == "__main__":
    main()
