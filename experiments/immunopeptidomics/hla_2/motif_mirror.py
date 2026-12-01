"""Paired HLA-II motifs with nine-residue NetMHCIIpan cores and three residues per flank."""

import pandas as pd
from loguru import logger

from experiments.benchmark.evaluation import ENTRY_KEYS
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS
from experiments.immunopeptidomics.shared.denovo_spectra import load_top_beam
from experiments.immunopeptidomics.shared.input_evidence import entry_keys
from experiments.immunopeptidomics.shared.motifs import AMINO_ACIDS, MirrorPopulation, join_mirror_predictions
from experiments.immunopeptidomics.shared.panel_style import MODEL_ORDER

CORES = BENCHMARKS["hla2_pxd6939"].binding_annotations
GT_SET, DENOVO = "GT", "AlphaNovo"
BINDER_RANK = 5.0
TOP_ALLELE_COUNT = 3
BINDING_CORE_LENGTH = 9
FLANK_RESIDUES = 3
ALIGNMENT_GAP = "-"
MOTIF_POSITION_LABELS = (
    *(f"-{position}" for position in range(FLANK_RESIDUES, 0, -1)),
    *(str(position) for position in range(1, BINDING_CORE_LENGTH + 1)),
    *(f"+{position}" for position in range(1, FLANK_RESIDUES + 1)),
)
CONTEXT_LABEL_X_BY_ALLELE = {"DRB1*11:01": 15.0}
CONTEXT_LABEL_ALIGNMENT_BY_ALLELE = {"DRB1*11:01": "right"}

type _PeptideCores = dict[str, tuple[str, str]]
type _CoreLookups = dict[tuple[str, str], _PeptideCores]


def _build_core_lookups(cores: pd.DataFrame, alleles: list[str]) -> _CoreLookups:
    """Index the binding status and core of each I/L-normalized peptide."""
    # I/L-equivalent peptides can have different binding calls. Prefer a binder,
    # then explicit unscored and nonbinder calls over missing-core evidence.
    by_status: dict[str, dict[tuple[str, str, str], str]] = {
        status: {} for status in ("missing_core", "nonbinder", "unscored", "binder")
    }
    for row in cores.loc[cores["allele"].isin(alleles)].itertuples(index=False):
        peptide = str(row.peptide).replace("L", "I")
        core = str(row.core).replace("L", "I") if pd.notna(row.core) else ""
        if pd.isna(row.rank_el):
            status = "unscored"
        elif row.rank_el > BINDER_RANK:
            status = "nonbinder"
        elif len(core) != BINDING_CORE_LENGTH or set(core) - set(AMINO_ACIDS):
            status = "missing_core"
        else:
            status = "binder"
        key = (str(row.allele), str(row.set), peptide)
        if by_status[status].setdefault(key, core) != core:
            raise ValueError(f"conflicting I/L-equivalent core assignments for {row.allele}: {peptide}")
    lookups: _CoreLookups = {}
    for status, assignments in by_status.items():
        for (allele, source, peptide), core in assignments.items():
            lookups.setdefault((allele, source), {})[peptide] = (status, core)
    return lookups


def _aligned_windows(peptides: pd.Series, cores: _PeptideCores, counts: dict[str, int], side: str) -> list[str | None]:
    """Align eligible peptides and count each exclusion for this side of the mirror."""
    windows = []
    for value in peptides:
        peptide = str(value).replace("L", "I")
        status, core = cores.get(peptide, ("missing_core", ""))
        if len(peptide) < BINDING_CORE_LENGTH:
            status = "wrong_length"
        elif status == "binder":
            start = peptide.find(core)
            if start >= 0 and peptide.find(core, start + 1) < 0:
                positions = range(start - FLANK_RESIDUES, start + BINDING_CORE_LENGTH + FLANK_RESIDUES)
                windows.append("".join(peptide[p] if 0 <= p < len(peptide) else ALIGNMENT_GAP for p in positions))
                continue
            status = "unalignable_core"
        counts[f"n_{side}_{status}"] += 1
        windows.append(None)
    return windows


def _sample_alleles(gt: pd.DataFrame) -> pd.DataFrame:
    typing = gt.drop_duplicates("sample")[["sample", "dr"]].copy()
    typing["allele"] = typing["dr"].fillna("").astype(str).str.split(";")
    sample_alleles = typing.explode("allele")
    return sample_alleles.loc[sample_alleles["allele"] != "", ["sample", "allele"]]


def mirror_population(
    gt: pd.DataFrame,
    preds: pd.DataFrame,
    core_lookups: _CoreLookups,
    allele: str,
    *,
    input_spectra: pd.DataFrame | None = None,
) -> MirrorPopulation:
    """Return paired binding-core windows for samples carrying the allele.

    Unscored and nonbinder calls require explicit annotations. A peptide absent
    from the core table contributes to the missing-core count.

    Parameters
    ----------
    gt, preds : pd.DataFrame
        Prepared reference PSMs and top-beam predictions, keyed by benchmark entry.
    core_lookups : dict
        Binding status and core by allele, annotation set and normalized peptide.
    allele : str
        HLA-II allele to attribute.
    input_spectra : pd.DataFrame, optional
        Prepared entry keys supplied to the model.

    Returns
    -------
    MirrorPopulation
        Retained reference windows, paired windows and counts for each exclusion.
    """
    carriers = set(_sample_alleles(gt).loc[lambda frame: frame["allele"] == allele, "sample"])
    reference = gt.loc[gt["sample"].isin(carriers)].copy()
    counts = {
        "n_reference": len(reference),
        "n_search_nonbinder": 0,
        "n_search_unscored": 0,
        "n_search_missing_core": 0,
        "n_search_unalignable_core": 0,
        "n_prediction_nonbinder": 0,
        "n_prediction_unscored": 0,
        "n_prediction_missing_core": 0,
        "n_prediction_unalignable_core": 0,
        "n_search_wrong_length": 0,
        "n_prediction_wrong_length": 0,
    }
    reference["search_window"] = _aligned_windows(
        reference.sequence, core_lookups.get((allele, GT_SET), {}), counts, "search"
    )
    attributed = reference.dropna(subset=["search_window"])
    joined, prediction_counts = join_mirror_predictions(attributed, preds, input_spectra)
    usable = joined.loc[joined["prediction_usable"]].copy()
    usable["prediction_window"] = _aligned_windows(
        usable.pep_pred, core_lookups.get((allele, DENOVO), {}), counts, "prediction"
    )
    paired = usable.dropna(subset=["prediction_window"])
    search = attributed["search_window"].tolist()
    prediction = paired["prediction_window"].tolist()
    return MirrorPopulation(
        search,
        prediction,
        paired["search_window"].tolist(),
        prediction,
        {
            **counts,
            **prediction_counts,
            "n_search": len(search),
            "n_prediction": len(prediction),
            "n_paired": len(paired),
        },
    )


def top_powered_alleles(
    gt: pd.DataFrame,
    cores: pd.DataFrame,
    count: int = TOP_ALLELE_COUNT,
) -> list[str]:
    """Rank typed alleles by attributed search binding-core PSM count.

    Parameters
    ----------
    gt : pandas.DataFrame
        Full or deleaked labelled spectra.
    cores : pandas.DataFrame
        Materialized NetMHCIIpan core assignments.
    count : int, optional
        Maximum number of alleles to return.

    Returns
    -------
    list[str]
        Alleles ranked by attributed search-recovered binding-core PSM count.

    Raises
    ------
    ValueError
        If ``count`` is not positive or no typed allele has a binding-core PSM.
    """
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")

    if not cores["set"].isin({GT_SET, *MODEL_ORDER}).all():
        raise ValueError("binding annotation sets require GT or canonical model identities")

    binders = (
        cores.loc[
            (cores["set"] == GT_SET) & (cores["rank_el"] <= BINDER_RANK) & cores["core"].notna(),
            ["allele", "peptide"],
        ]
        .assign(peptide=lambda frame: frame["peptide"].str.replace("L", "I", regex=False))
        .drop_duplicates(["allele", "peptide"])
    )
    psm_counts = (
        gt.dropna(subset=["sample", "sequence"])
        .assign(peptide=lambda frame: frame["sequence"].astype(str).str.replace("L", "I", regex=False))
        .groupby(["sample", "peptide"])
        .size()
        .rename("n_psms")
        .reset_index()
    )
    powered = (
        _sample_alleles(gt)
        .merge(psm_counts, on="sample")
        .merge(binders, on=["allele", "peptide"], validate="many_to_one")
        .groupby("allele")["n_psms"]
        .sum()
        .sort_index()
        .sort_values(ascending=False, kind="stable")
    )
    selected = powered[powered > 0].head(count)
    if selected.empty:
        raise ValueError("no typed allele has a search-recovered binding-core PSM")
    logger.info(
        "top search-powered alleles: " + ", ".join(f"{allele} ({int(n_psms):,})" for allele, n_psms in selected.items())
    )
    return selected.index.tolist()


def top_allele_populations(
    gt: str = BENCHMARKS["hla2_pxd6939"].gt,
    *,
    count: int = TOP_ALLELE_COUNT,
    input_spectra: pd.DataFrame | None = None,
) -> dict[str, MirrorPopulation]:
    """Return paired motifs for the alleles with the most search-supported PSMs.

    Parameters
    ----------
    gt : str
        Full or held-out prepared reference Parquet.
    count : int
        Maximum number of alleles.
    input_spectra : pd.DataFrame, optional
        Prepared entry keys supplied to the model.

    Returns
    -------
    dict[str, MirrorPopulation]
        Motif populations ordered by reference binding-core PSM count.
    """
    labelled = pd.read_parquet(gt, columns=[*ENTRY_KEYS, "sequence", "sample", "dr"])
    entry_keys(labelled)
    predictions = load_top_beam(BENCHMARKS["hla2_pxd6939"].pred_dirs[DENOVO])
    cores = pd.read_parquet(CORES)
    alleles = top_powered_alleles(labelled, cores, count=count)
    lookups = _build_core_lookups(cores, alleles)
    return {
        allele: mirror_population(labelled, predictions, lookups, allele, input_spectra=input_spectra)
        for allele in alleles
    }
