"""Calculate correlation between spectrum and peptide distances."""

from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from depthcharge.components.encoders import FloatEncoder
from loguru import logger
from omegaconf import DictConfig
from pyprojroot import here
from scipy.stats import spearmanr
from tqdm import tqdm

from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.model.datamodule import DeNovoDataModule
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import (
    distribute_function,
    flatten_lists,
    make_chunks,
)
from alphanovo.utils.figures.figure import create_figure, label_axes, save_figure
from alphanovo.utils.metrics import PeptideLevenshtein

STATIC_FORMATS = ("pdf", "svg", "png")


def _save_static_bundle(fig: plt.Figure, stem: str, output_dir: Path) -> None:
    for extension in STATIC_FORMATS:
        save_figure(fig, f"{stem}.{extension}", str(output_dir), dpi=300)


def calculate_spectrum_distances(spectra: torch.Tensor) -> np.ndarray:
    """Calculate pairwise cosine distances between spectra.

    Parameters
    ----------
    spectra : torch.Tensor
        Tensor of shape (n_spectra, n_peaks, 2) containing the spectra

    Returns
    -------
    np.ndarray
        Matrix of shape (n_spectra, n_spectra) containing pairwise distances
    """
    # Extract intensities and normalize them
    intensities = spectra[:, :, 1]  # Shape: (n_spectra, n_peaks)
    intensities_norm = torch.nn.functional.normalize(intensities, p=2, dim=1)

    # Calculate pairwise cosine distances
    distances = 1 - torch.mm(intensities_norm, intensities_norm.t())
    return distances.cpu().detach().numpy()


def calculate_peptide_distances(peptides: torch.Tensor, alphabet: Alphabet) -> np.ndarray:
    """Calculate pairwise Levenshtein distances between peptides.

    Parameters
    ----------
    peptides : List[str]
        List of peptide sequences
    alphabet : Alphabet
        Tokenizer alphabet

    Returns
    -------
    np.ndarray
        Matrix of shape (n_peptides, n_peptides) containing pairwise distances
    """
    n_peptides = len(peptides)  # type: ignore[invalid-argument-type] TODO (types): peptides is now torch.Tensor, implementation needs updating for tensor operations
    distances = np.zeros((n_peptides, n_peptides))

    # Calculate pairwise distances
    # Create list of all pairs to process
    pairs = [(i, j) for i in range(n_peptides) for j in range(i + 1, n_peptides)]

    # Split pairs into chunks for parallel processing
    pair_chunks = make_chunks(pairs, n=100)

    def process_chunk(chunk: list[tuple[int, int]]) -> list[tuple[int, int, float]]:
        chunk_results = []
        for i, j in chunk:
            local_lev = PeptideLevenshtein(alphabet=alphabet)
            local_lev.update(peptides[i].unsqueeze(0), peptides[j].unsqueeze(0))
            dist = local_lev.compute().item()
            chunk_results.append((i, j, dist))
            local_lev.reset()
        return chunk_results

    # Process chunks in parallel
    all_results = distribute_function(
        process_chunk,
        pair_chunks,
        n_jobs=-1,
        description="Calculating peptide distances",
    )

    # Flatten results and fill distance matrix
    for i, j, dist in flatten_lists(all_results):
        distances[i, j] = dist
        distances[j, i] = dist

    return distances


def plot_distance_correlation(
    spec_dist_flat: np.ndarray,
    pep_dist_flat: np.ndarray,
    correlation: float,
    output_path: Path,
) -> None:
    """Create a scatter plot of spectrum distances vs peptide distances.

    Parameters
    ----------
    spec_dist_flat : np.ndarray
        Flattened array of spectrum distances
    pep_dist_flat : np.ndarray
        Flattened array of peptide distances
    correlation : float
        Spearman correlation coefficient
    output_path : Path
        Directory in which to save the PDF, SVG, and PNG exports.
    """
    fig, axm = create_figure(figsize=("0.75", "0.5"))
    ax = axm.next()
    sns.scatterplot(x=pep_dist_flat, y=spec_dist_flat, alpha=0.35, color="0.45", s=8, ax=ax)
    label_axes(
        ax,
        xlabel="Peptide Levenshtein distance",
        ylabel="Spectrum cosine distance",
        title=f"Spectrum vs peptide distance (Spearman r = {correlation:.4f})",
    )

    sns.regplot(x=pep_dist_flat, y=spec_dist_flat, scatter=False, color="0.15", ax=ax)

    _save_static_bundle(fig, "distance_correlation_plot", output_path)
    plt.close(fig)


def calculate_distance_correlation(
    spectra: torch.Tensor, peptides: torch.Tensor, alphabet: Alphabet
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Calculate correlation between spectrum and peptide distances.

    Parameters
    ----------
    spectra : torch.Tensor
        Tensor of shape (n_spectra, n_peaks, 2) containing the spectra
    peptides : List[str]
        List of peptide sequences
    alphabet : Alphabet
        Tokenizer alphabet

    Returns
    -------
    Tuple[float, float, np.ndarray, np.ndarray]
        Spearman correlation coefficient, p-value, and flattened distance arrays
    """
    # Calculate distance matrices
    spec_distances = calculate_spectrum_distances(spectra)
    pep_distances = calculate_peptide_distances(peptides, alphabet)

    # Flatten the upper triangular part of both matrices
    triu_indices = np.triu_indices_from(spec_distances, k=1)
    spec_dist_flat = spec_distances[triu_indices]
    pep_dist_flat = pep_distances[triu_indices]

    # Calculate Spearman correlation
    correlation, pvalue = spearmanr(spec_dist_flat, pep_dist_flat)

    return correlation, pvalue, spec_dist_flat, pep_dist_flat


def embed_spectra(spectra: torch.Tensor, precursors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Create mask for zero values
    zeros = ~spectra.sum(dim=2).bool()
    spectra_embeds_mask = [
        torch.zeros((spectra.shape[0], 1), dtype=torch.bool, device=zeros.device),
        zeros,
    ]
    spectra_embeds_mask = (~torch.cat(spectra_embeds_mask, dim=1)).int()

    # Create peak encoder as linear layer
    peak_encoder = torch.nn.Linear(2, 768).to(spectra.device)
    mass_encoder = FloatEncoder(dim_model=768).to(spectra.device)
    charge_encoder = torch.nn.Embedding(5, 768).to(spectra.device)

    peaks = peak_encoder(spectra)
    masses = mass_encoder(precursors[:, None, 0])
    charges = charge_encoder(precursors[:, 1].int() - 1)
    precursors = masses + charges[:, None, :]

    spectra_embeds = torch.cat([peaks, precursors], dim=1)
    return spectra_embeds, spectra_embeds_mask


@hydra.main(
    version_base="1.3",
    config_path=str(here() / "experiments/spectra_peptides_distances"),
    config_name="ms_ms_peptide_distance",
)
def main(cfg: DictConfig) -> None:
    """Main function to calculate distance correlations.

    Parameters
    ----------
    cfg : DictConfig
        Configuration object
    """
    alphabet = Alphabet()
    preprocessing = PreprocessingConfig(
        n_peaks=cfg.n_peaks,
        min_mz=cfg.min_mz,
        max_mz=cfg.max_mz,
        min_intensity=cfg.min_intensity,
        remove_precursor_tol=cfg.remove_precursor_tol,
    )
    datamodule = DeNovoDataModule(
        train_paths=cfg.data.train_paths,
        train_batch_size=1000,
        preprocessing=preprocessing,
        n_workers=cfg.compute.n_workers,
        dataset_type=cfg.data.dataset_type,
        is_preprocessed=cfg.loaders.is_preprocessed,
        limit_loaded_files=cfg.data.limit_loaded_files,
        alphabet=alphabet,
        precursor_match_mode="ppm",
        hf_shuffle_buffer_size=100,
        shuffle_train=False,
    )

    # Setup and get dataloader
    datamodule.setup("fit")
    dataloader = datamodule.train_dataloader()

    # Process batches and calculate correlations
    all_spectra = []
    all_peptides = []

    for _batch_idx, batch in tqdm(
        enumerate(dataloader),
        total=len(dataloader),
        desc="Processing batches",
    ):
        spectra = batch["spectra"]
        precursors = batch["precursors"]
        peptides = batch["gt_tokens"]
        embedded_spectra, _ = embed_spectra(spectra, precursors)
        all_spectra.append(embedded_spectra)
        all_peptides.append(peptides)

    # Concatenate all batches
    spectra = torch.cat(all_spectra)

    # Find max length across all peptides
    max_len = max(p.shape[1] for p in all_peptides)

    # Pad each tensor in all_peptides to max_len
    padded_peptides = []
    for peptide_batch in all_peptides:
        pad_size = max_len - peptide_batch.shape[1]
        if pad_size > 0:
            padded = torch.nn.functional.pad(peptide_batch, (0, pad_size), mode="constant", value=0)
            padded_peptides.append(padded)
        else:
            padded_peptides.append(peptide_batch)

    all_peptides = padded_peptides
    peptides = torch.cat(all_peptides)

    if cfg.debug.sample_peptides is not None:
        peptides = peptides[: cfg.debug.sample_peptides]
        spectra = spectra[: cfg.debug.sample_peptides]

    # Calculate correlation on full dataset
    correlation, pvalue, spec_dist_flat, pep_dist_flat = calculate_distance_correlation(spectra, peptides, alphabet)

    # Create visualization
    plot_distance_correlation(spec_dist_flat, pep_dist_flat, correlation, Path(cfg.logs.path))

    results = [
        {
            "n_samples": len(peptides),
            "correlation": correlation,
            "pvalue": pvalue,
        }
    ]

    logger.info(f"Full dataset - Correlation: {correlation:.4f} (p={pvalue:.4e})")

    # Save results
    results_df = pd.DataFrame(results)
    output_path = Path(cfg.logs.path) / "distance_correlations.csv"
    results_df.to_csv(output_path, index=False)
    logger.info(f"Results saved to: {output_path}")

    # Print overall statistics
    mean_corr = results_df["correlation"].mean()
    std_corr = results_df["correlation"].std()
    logger.info(f"\nOverall correlation: {mean_corr:.4f} ± {std_corr:.4f}")


if __name__ == "__main__":
    main()
