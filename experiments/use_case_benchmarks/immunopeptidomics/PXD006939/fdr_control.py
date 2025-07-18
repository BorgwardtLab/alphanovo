"""fdr_control.py

Here we experiment a bit with selecting a threshold to get a desired FDR.
"""

import numpy as np
import pandas as pd
from alphabase.psm_reader.msfragger_reader import MSFraggerPepXMLReader
from loguru import logger
from tqdm import tqdm

from alphanovo.constants import TOKENS
from alphanovo.tokenizers import Alphabet

alphabet = Alphabet(TOKENS)


def get_threshold_for_peptide_level_fdr(df: pd.DataFrame, search_peptide_list: set[str], fdr: float = 0.05) -> float:
    df = df.sort_values(by=["score"], ascending=False)
    predictions = set()
    matched_predictions = set()
    fdrs = []
    scores = []
    for score, peptide in tqdm(
        zip(df.score, df.peptide_prediction_detokenized_unmodified, strict=False), total=len(df)
    ):
        if peptide in search_peptide_list:
            matched_predictions.add(peptide)
            predictions.add(peptide)
        else:
            predictions.add(peptide)

        current_fdr = (len(predictions) - len(matched_predictions)) / len(predictions)
        fdrs.append(current_fdr)
        scores.append(score)

    fdrs = np.array(fdrs)
    scores = np.array(scores)
    threshold_indices = np.where(fdrs <= fdr)[0]
    if len(threshold_indices) > 0:
        threshold_idx = threshold_indices[-1]
        fdr_derived_from_score = fdrs[threshold_idx]
        score_threshold = scores[threshold_idx]
    else:
        # Handle case where no threshold satisfies the FDR requirement
        raise ValueError(f"Cannot achieve target FDR of {fdr}")
    logger.info(f"FDR derived from score: {fdr_derived_from_score}")
    logger.info(f"FDR: {fdr}")
    logger.info(f"Score: {score_threshold}")
    assert fdr_derived_from_score <= fdr, (
        f"FDR derived from score {fdr_derived_from_score} does not match expected FDR {fdr}"
    )

    return score_threshold


def get_threshold_for_prediction_level_fdr(df: pd.DataFrame, search_peptide_list: set[str], fdr: float = 0.05) -> float:
    # Sort by score descending
    df = df.sort_values(by=["score"], ascending=False).reset_index(drop=True)

    # Create boolean mask for matches
    is_match = df["peptide_prediction_detokenized_unmodified"].isin(search_peptide_list)

    cumulative_matches = is_match.cumsum()
    cumulative_total = np.arange(1, len(df) + 1)
    fdrs = (cumulative_total - cumulative_matches) / cumulative_total

    last_fdr_idx = 0
    for idx, current_fdr in enumerate(fdrs):
        if current_fdr <= fdr:
            last_fdr_idx = idx

    score_derived_from_fdr = df.score.to_numpy()[last_fdr_idx]
    total_preds_above_threshold = last_fdr_idx + 1
    total_correct_preds_above_threshold = cumulative_matches[last_fdr_idx]

    fdr_derived_from_score = (
        total_preds_above_threshold - total_correct_preds_above_threshold
    ) / total_preds_above_threshold
    logger.info(f"FDR derived from score: {fdr_derived_from_score}")
    logger.info(f"FDR: {fdr}")
    logger.info(f"Score: {score_derived_from_fdr}")
    assert fdr_derived_from_score <= fdr, f"FDR {fdr_derived_from_score} exceeds target {fdr}"

    return score_derived_from_fdr


def read_msfragger_pep_xml(
    path: str,
    fdr: float = 0.001,
    keep_decoy: bool = False,  # noqa: FBT001, FBT002
    keep_unknown_aa_mass_diffs: bool = False,  # noqa: FBT001, FBT002
) -> pd.DataFrame:
    # Create an instance of the reader
    reader = MSFraggerPepXMLReader(
        fdr=fdr,
        keep_decoy=keep_decoy,
        keep_unknown_aa_mass_diffs=keep_unknown_aa_mass_diffs,
    )

    # Load your pep.xml file
    return reader.load(path)


def main() -> None:
    logger.info("Loading data...")
    alphanovo_df = pd.read_csv(
        "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/alphanovo/20170320_QEh1_LC2_FaMaChCh_SA_HLApII_3912-BAM_1_R1_2025-07-15_14-31-29_predictions.csv"
    )
    search_df = pd.read_csv(
        "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/msfragger_search/20170320_QEh1_LC2_FaMaChCh_SA_HLApII_3912-BAM_1_R1_edited.pin",
        sep="\t",
    )
    logger.info("Filtering search peptides...")
    search_peptide_list = set(search_df.Peptide.tolist())
    logger.info("Getting threshold for FDR...")
    alphanovo_threshold = get_threshold_for_prediction_level_fdr(alphanovo_df, search_peptide_list, 0.6)
    alphanovo_threshold_iterative = get_threshold_for_peptide_level_fdr(alphanovo_df, search_peptide_list, 0.6)

    logger.info(f"Alphanovo threshold: {alphanovo_threshold}")
    logger.info(f"Alphanovo threshold iterative: {alphanovo_threshold_iterative}")


if __name__ == "__main__":
    main()
