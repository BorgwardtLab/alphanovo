"""Shared data loading for HLA reference binder-count figures."""

import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from alphanovo.utils.immunopeptidomics.motifs import (
    AMINO_ACIDS,
    find_reference_mat,
    load_reference_pssm,
    probability_to_information_matrix,
)

SCRIPTS_DIR = Path(__file__).parent
FIGURE_DATA_DIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla")
DATA_DIR = FIGURE_DATA_DIR / "logo_binder_pipeline" / "data"
REFERENCE_DIR = DATA_DIR / "reference"
BINDER_RECOVERY_DIR = DATA_DIR / "binder_recovery"
PAPER_WIDTH_PT = 597.50787
PAPER_HEIGHT_PT = 845.04684
PAPER_TEXTWIDTH_PT = 372.0
PAPER_TEXTHEIGHT_PT = 552.69478
PAPER_LEFT_MARGIN_PT = 100.44613
PAPER_RIGHT_MARGIN_PT = 125.06174
PAPER_TOP_MARGIN_PT = 73.97717
PAPER_BOTTOM_MARGIN_PT = 218.37489
LOGO_Y_MAX_BITS = 4.4

A375_ALLELES = (
    "HLA-A01:01",
    "HLA-A02:01",
    "HLA-B44:03",
    "HLA-B57:01",
    "HLA-C06:02",
    "HLA-C16:02",
)
DEFAULT_MODELS = ("AlphaNovo", "InstaNovo", "PiPrimeNovo")
DEFAULT_DATASETS = ("10ms", "3ms")
MODEL_DIRS = {
    "AlphaNovo": "bench/ms5_1029_e13",
    "InstaNovo": "instanovo",
    "PiPrimeNovo": "piprimenovo",
}


def display_allele(allele: str) -> str:
    """Format an HLA allele with the conventional star notation."""
    return re.sub(r"HLA-([A-Z])(\d{2}:\d{2})", r"HLA-\1*\2", allele)


def latex_escape(value: str) -> str:
    """Escape text for LaTeX tables."""
    return value.replace("_", r"\_").replace("%", r"\%")


def output_cell_dir(root: Path, model: str, dataset: str, percentile_dir: str | None) -> Path:
    """Return the output directory for a model/dataset/percentile cell."""
    model_dir = MODEL_DIRS.get(model, model)
    base = root / model_dir / dataset
    if percentile_dir is not None:
        base = base / percentile_dir
    return base


def binding_predictions_path(root: Path, model: str, dataset: str, percentile_dir: str | None) -> Path:
    """Return the binding-prediction path for a model/dataset/percentile cell."""
    return output_cell_dir(root, model, dataset, percentile_dir) / "binding_predictions.tsv"


def filtered_peptides_path(root: Path, model: str, dataset: str, percentile_dir: str | None) -> Path:
    """Return the filtered-peptides path for a model/dataset/percentile cell."""
    return output_cell_dir(root, model, dataset, percentile_dir) / "filtered_peptides.tsv"


def load_binder_counts(
    root: Path,
    models: list[str],
    datasets: list[str],
    alleles: tuple[str, ...],
    percentile_dir: str | None,
) -> pd.DataFrame:
    """Load unique binder counts per model and allele across selected datasets."""
    peptides_by_model_allele: dict[tuple[str, str], set[str]] = defaultdict(set)
    peptides_by_model: dict[str, set[str]] = defaultdict(set)

    for model in models:
        for dataset in datasets:
            filtered_path = filtered_peptides_path(root, model, dataset, percentile_dir)
            if not filtered_path.exists():
                raise FileNotFoundError(f"Missing filtered peptides: {filtered_path}")

            filtered_df = pd.read_csv(filtered_path, sep="\t")
            if "peptide" not in filtered_df.columns:
                raise ValueError(f"{filtered_path} must contain a peptide column")
            peptides_by_model[model].update(filtered_df["peptide"].dropna().astype(str))

            binding_path = binding_predictions_path(root, model, dataset, percentile_dir)
            if not binding_path.exists():
                raise FileNotFoundError(f"Missing binding predictions: {binding_path}")

            df = pd.read_csv(binding_path, sep="\t")
            allele_col = "allele" if "allele" in df.columns else "best_allele"
            if allele_col not in df.columns or "peptide" not in df.columns:
                raise ValueError(f"{binding_path} must contain peptide and allele/best_allele columns")

            for allele, group in df.groupby(allele_col):
                peptides_by_model_allele[(model, str(allele))].update(group["peptide"].dropna().astype(str))

    rows = [
        {
            "allele": allele,
            "model": model,
            "n_peptides": len(peptides_by_model[model]),
            "n_binders": len(peptides_by_model_allele[(model, allele)]),
            "binder_ratio": len(peptides_by_model_allele[(model, allele)]) / len(peptides_by_model[model]),
        }
        for allele in alleles
        for model in models
    ]
    return pd.DataFrame(rows)


def reference_information_matrix(allele: str, reference_dir: Path) -> pd.DataFrame:
    """Load one DTU reference PSSM and convert it to information content."""
    mat_path = find_reference_mat(allele, reference_dir)
    if mat_path is None:
        raise FileNotFoundError(f"No DTU reference .mat found for {allele} in {reference_dir}")
    probability_matrix = load_reference_pssm(mat_path)
    information_matrix = probability_to_information_matrix(probability_matrix)
    return pd.DataFrame(information_matrix, columns=list(AMINO_ACIDS))
