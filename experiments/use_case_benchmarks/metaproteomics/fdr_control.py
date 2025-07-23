"""fdr_control.py

Here we experiment a bit with selecting a threshold to get a desired FDR.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from matplotlib_venn import venn3
from pyprojroot import here
from tqdm import tqdm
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
    assert fdr_derived_from_score <= fdr, (
        f"FDR derived from score ({fdr_derived_from_score}) is greater than target FDR ({fdr})"
    )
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


def fixed_fdr_analysis(df: pd.DataFrame) -> None:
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
    full_venn_upset_plot(sage_peptides, alphanovo_peptides, instanovo_peptides)


def get_set_sizes_for_fdr(df: pd.DataFrame, fdr: float, total_peptides: int) -> dict[str, int]:
    score_alphanovo = calculate_fdr(
        df,
        dda_search_peptide_col_name="sage_peptide",
        denovo_peptide_col_name="alphanovo_peptide",
        denovo_score_col_name="alphanovo_score",
        fdr=fdr,
    )
    score_instanovo = calculate_fdr(
        df,
        dda_search_peptide_col_name="sage_peptide",
        denovo_peptide_col_name="instanovo_peptide",
        denovo_score_col_name="instanovo_score",
        fdr=fdr,
    )
    alphanovo_peptides = set(df[df["alphanovo_score"] >= score_alphanovo].alphanovo_peptide.tolist())
    instanovo_peptides = set(df[df["instanovo_score"] >= score_instanovo].instanovo_peptide.tolist())
    sage_peptides = set(df.sage_peptide.dropna().tolist())

    # Calculate the size of all possible intersections and unique sets among sage, alphanovo, and instanovo peptides

    # Only in sage
    only_sage = sage_peptides - alphanovo_peptides - instanovo_peptides
    # Only in alphanovo
    only_alphanovo = alphanovo_peptides - sage_peptides - instanovo_peptides
    # Only in instanovo
    only_instanovo = instanovo_peptides - sage_peptides - alphanovo_peptides

    # In both sage and alphanovo, but not instanovo
    sage_and_alphanovo = (sage_peptides & alphanovo_peptides) - instanovo_peptides
    # In both sage and instanovo, but not alphanovo
    sage_and_instanovo = (sage_peptides & instanovo_peptides) - alphanovo_peptides
    # In both alphanovo and instanovo, but not sage
    alphanovo_and_instanovo = (alphanovo_peptides & instanovo_peptides) - sage_peptides

    # In all three
    all_three = sage_peptides & alphanovo_peptides & instanovo_peptides

    return {
        "only_sage": len(only_sage) / total_peptides,
        "only_alphanovo": len(only_alphanovo) / total_peptides,
        "only_instanovo": len(only_instanovo) / total_peptides,
        "sage_and_alphanovo": len(sage_and_alphanovo) / total_peptides,
        "sage_and_instanovo": len(sage_and_instanovo) / total_peptides,
        "alphanovo_and_instanovo": len(alphanovo_and_instanovo) / total_peptides,
        "all_three": len(all_three) / total_peptides,
        "fdr": fdr,
    }


def dynamic_fdr_analysis(df: pd.DataFrame) -> None:
    alphanovo_peptides = set(df.alphanovo_peptide.dropna().tolist())
    instanovo_peptides = set(df.instanovo_peptide.dropna().tolist())
    sage_peptides = set(df.sage_peptide.dropna().tolist())

    total_peptides = len(sage_peptides | alphanovo_peptides | instanovo_peptides)
    # Get the set sizes for each FDR
    set_sizes_list = []
    for fdr in tqdm(np.arange(0.01, 0.3, 0.01)):
        set_sizes = get_set_sizes_for_fdr(df, fdr, total_peptides)
        set_sizes_list.append(set_sizes)

    set_sizes_df = pd.DataFrame(set_sizes_list)
    set_sizes_df.to_csv(here() / "data" / "metaproteomics" / "sample_fdr" / "set_sizes_df.csv", index=False)


def main() -> None:
    logger.info("Loading data...")
    df = load_data()

    peptide_columns = ["alphanovo_peptide", "sage_peptide", "instanovo_peptide"]

    for peptide_column in peptide_columns:
        df[peptide_column] = df[peptide_column].str.replace("I", "L", regex=False)

    fixed_fdr_analysis(df)

    dynamic_fdr_analysis(df)


if __name__ == "__main__":
    main()
