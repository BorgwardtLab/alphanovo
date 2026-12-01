"""Paired HLA-I nine-mer motifs from genotype-compatible NetMHCpan binders."""

import pandas as pd
from loguru import logger

from experiments.benchmark.evaluation import ENTRY_KEYS
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS
from experiments.immunopeptidomics.shared.denovo_spectra import load_top_beam
from experiments.immunopeptidomics.shared.input_evidence import entry_keys
from experiments.immunopeptidomics.shared.motifs import MirrorPopulation, join_mirror_predictions, sample_alleles

CORE_LEN = 9
GT_ALLELE_BINDERS = BENCHMARKS["hla1_pxd6939"].binding_annotations


def _allele_mask(frame: pd.DataFrame, binders: pd.DataFrame, allele: str, genotypes: dict[str, list[str]]) -> pd.Series:
    """Select PSMs whose sample carries the allele and whose reference peptide binds it."""
    peptides = set(binders.loc[binders["allele"] == allele, "peptide"])
    carriers = {sample for sample, genotype in genotypes.items() if allele in genotype}
    return frame["sample"].isin(carriers) & frame["sequence"].isin(peptides)


def mirror_population(  # noqa: PLR0913 - reference, prediction, genotype and input evidence are separate populations
    lab: pd.DataFrame,
    preds: pd.DataFrame,
    binders: pd.DataFrame,
    allele: str,
    genotypes: dict[str, list[str]],
    *,
    input_spectra: pd.DataFrame | None = None,
) -> MirrorPopulation:
    """Pair predictions to genotype-compatible reference nine-mers.

    Parameters
    ----------
    lab, preds : pd.DataFrame
        Prepared reference PSMs and top-beam predictions, keyed by benchmark entry.
    binders : pd.DataFrame
        NetMHCpan binder memberships by allele and unmodified peptide.
    allele : str
        HLA-I allele to attribute.
    genotypes : dict[str, list[str]]
        Typed alleles per sample.
    input_spectra : pd.DataFrame, optional
        Prepared entry keys supplied to the model.

    Returns
    -------
    MirrorPopulation
        Retained nine-mers, paired sequences and counts for each exclusion.
    """
    reference = lab[_allele_mask(lab, binders, allele, genotypes)]
    attributed = reference[reference["nAA"] == CORE_LEN]
    joined, counts = join_mirror_predictions(attributed, preds, input_spectra)
    usable = joined["prediction_usable"]
    right_length = joined["pep_pred"].fillna("").str.len().eq(CORE_LEN)
    retained = usable & right_length
    counts.update(
        {
            "n_reference": len(reference),
            "n_search_wrong_length": len(reference) - len(attributed),
            "n_prediction_wrong_length": int((usable & ~right_length).sum()),
            "n_search": len(attributed),
            "n_prediction": int(retained.sum()),
            "n_paired": int(retained.sum()),
        }
    )
    predictions = joined.loc[retained, "pep_pred"].tolist()
    return MirrorPopulation(
        attributed["pep_gt"].tolist(),
        predictions,
        joined.loc[retained, "pep_gt"].tolist(),
        predictions,
        counts,
    )


def load_inputs(gt: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Read the PSMs, top-beam predictions, binders and genotypes for an HLA-I reference.

    Parameters
    ----------
    gt : str
        Full or held-out prepared reference Parquet.

    Returns
    -------
    tuple
        Labelled PSMs with I/L-normalized backbones and lengths, predictions,
        allele-peptide binder memberships and the typed alleles for each sample.
    """
    labels = pd.read_parquet(gt, columns=[*ENTRY_KEYS, "sequence", "hla", "sample"])
    entry_keys(labels)
    labels["pep_gt"] = labels["sequence"].fillna("").astype(str).str.upper().str.replace("I", "L", regex=False)
    labels["nAA"] = labels["pep_gt"].str.len()
    predictions = load_top_beam(BENCHMARKS["hla1_pxd6939"].pred_dirs["AlphaNovo"])
    return labels, predictions, pd.read_parquet(GT_ALLELE_BINDERS), sample_alleles(labels)


def best_powered_allele(
    lab: pd.DataFrame, binders: pd.DataFrame, genotypes: dict[str, list[str]], available: list[str]
) -> str:
    """Select the allele with the most attributed search nine-mer PSMs.

    Parameters
    ----------
    lab : pd.DataFrame
        Prepared PSMs with sample, sequence and length.
    binders : pd.DataFrame
        NetMHCpan binder memberships by allele and unmodified peptide.
    genotypes : dict[str, list[str]]
        Typed alleles per sample.
    available : list[str]
        Candidate alleles in tie-breaking order.

    Returns
    -------
    str
        Allele with the greatest number of genotype-compatible binder PSMs.
    """
    is_core = lab["nAA"] == CORE_LEN
    powered = {a: int((_allele_mask(lab, binders, a, genotypes) & is_core).sum()) for a in available}
    best = max(powered, key=lambda a: powered[a])
    logger.info(f"most 9-mer PSMs: {best} ({powered[best]:,})")
    return best
