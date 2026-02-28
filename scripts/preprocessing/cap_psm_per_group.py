"""Cap the number of PSMs per (sequence + mods + charge) group using diverse selection strategies.

Given an HDF spectral library, groups spectra by ``mod_seq_charge_hash`` and retains
at most K spectra per group. The selection strategy determines *which* K spectra are
kept — from simple random/uniform sampling to diversity-maximising algorithms that
operate on pairwise spectral distances.
"""

import enum
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import typer
from alphabase.peptide.fragment import remove_unused_fragments
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from tqdm import tqdm

app = typer.Typer(help="Cap spectra per peptide group using configurable selection strategies.")


class DistanceMetric(str, enum.Enum):
    cosine = "cosine"
    sca = "sca"
    jaccard = "jaccard"
    metadata = "metadata"


def _get_intensities(fragment_df: pd.DataFrame, starts: np.ndarray, stops: np.ndarray) -> torch.Tensor:
    """Build a (N, max_peaks) intensity matrix from variable-length fragment slices.

    Parameters
    ----------
    fragment_df : pd.DataFrame
        Fragment dataframe with ``intensity`` column.
    starts : np.ndarray
        Start indices into fragment_df for each spectrum.
    stops : np.ndarray
        Stop indices into fragment_df for each spectrum.

    Returns
    -------
    torch.Tensor
        Zero-padded intensity matrix of shape ``(N, max_peaks)``.
    """
    all_intensities = fragment_df["intensity"].to_numpy()
    lengths = stops - starts
    max_len = int(lengths.max())
    n = len(starts)
    mat = torch.zeros(n, max_len)
    for i in range(n):
        sl = all_intensities[starts[i] : stops[i]]
        mat[i, : len(sl)] = torch.from_numpy(sl.astype(np.float32))
    return mat


def cosine_distance(intensities: torch.Tensor) -> torch.Tensor:
    """Pairwise cosine distance.

    Parameters
    ----------
    intensities : torch.Tensor
        Intensity matrix of shape ``(N, D)``.

    Returns
    -------
    torch.Tensor
        Distance matrix of shape ``(N, N)`` with values in ``[0, 2]``.
    """
    normed = torch.nn.functional.normalize(intensities, p=2, dim=1)
    return 1.0 - normed @ normed.T


def spectral_contrast_angle(intensities: torch.Tensor) -> torch.Tensor:
    """Pairwise spectral contrast angle (SCA).

    Parameters
    ----------
    intensities : torch.Tensor
        Intensity matrix of shape ``(N, D)``.

    Returns
    -------
    torch.Tensor
        Distance matrix of shape ``(N, N)`` with values in ``[0, pi/2]``.
    """
    normed = torch.nn.functional.normalize(intensities, p=2, dim=1)
    cos_sim = (normed @ normed.T).clamp(-1.0, 1.0)
    return torch.arccos(cos_sim)


def jaccard_distance(intensities: torch.Tensor) -> torch.Tensor:
    """Pairwise intensity-weighted Jaccard distance.

    Parameters
    ----------
    intensities : torch.Tensor
        Intensity matrix of shape ``(N, D)``.

    Returns
    -------
    torch.Tensor
        Distance matrix of shape ``(N, N)`` with values in ``[0, 1]``.
    """
    n = intensities.shape[0]
    dist = torch.zeros(n, n)
    for i in range(n):
        intersection = torch.min(intensities[i], intensities[i:]).sum(dim=1)
        union = torch.max(intensities[i], intensities[i:]).sum(dim=1)
        safe_union = union.clamp(min=1e-12)
        dist[i, i:] = 1.0 - intersection / safe_union
        dist[i:, i] = dist[i, i:]
    return dist


def metadata_distance(
    precursor_group: pd.DataFrame,
    w_raw: float = 1.0,
    w_act: float = 1.0,
    w_rt: float = 0.1,
) -> torch.Tensor:
    """Metadata-based proxy distance (no spectral data needed).

    Parameters
    ----------
    precursor_group : pd.DataFrame
        Precursor rows for a single group.
    w_raw : float
        Weight for raw file mismatch.
    w_act : float
        Weight for activation type mismatch.
    w_rt : float
        Weight for normalised RT difference.

    Returns
    -------
    torch.Tensor
        Distance matrix of shape ``(N, N)``.
    """
    n = len(precursor_group)
    dist = torch.zeros(n, n)

    raw_col = None
    for col in ("metadata_raw_name", "raw_name"):
        if col in precursor_group.columns:
            raw_col = col
            break
    raw_codes = precursor_group[raw_col].astype("category").cat.codes.to_numpy() if raw_col else np.zeros(n, dtype=int)

    act_codes = (
        precursor_group["activation"].astype("category").cat.codes.to_numpy()
        if "activation" in precursor_group.columns
        else np.zeros(n, dtype=int)
    )

    rt_vals = precursor_group["rt"].to_numpy() if "rt" in precursor_group.columns else np.zeros(n)
    rt_range = rt_vals.max() - rt_vals.min()
    if rt_range > 0:
        rt_norm = (rt_vals - rt_vals.min()) / rt_range
    else:
        rt_norm = np.zeros(n)

    for i in range(n):
        for j in range(i + 1, n):
            d = (
                w_raw * (raw_codes[i] != raw_codes[j])
                + w_act * (act_codes[i] != act_codes[j])
                + w_rt * abs(rt_norm[i] - rt_norm[j])
            )
            dist[i, j] = d
            dist[j, i] = d
    return dist


SPECTRAL_DISTANCE_FN = {
    DistanceMetric.cosine: cosine_distance,
    DistanceMetric.sca: spectral_contrast_angle,
    DistanceMetric.jaccard: jaccard_distance,
}


class SelectionStrategy(str, enum.Enum):
    uniform = "uniform"
    farthest_first = "farthest_first"
    kmedoids = "kmedoids"
    dpp = "dpp"
    score_gated_farthest_first = "score_gated_farthest_first"


def select_uniform(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform random selection.

    Parameters
    ----------
    n : int
        Total number of spectra in the group.
    k : int
        Number to select.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    numpy.ndarray
        Indices of selected spectra.
    """
    return rng.choice(n, size=min(k, n), replace=False)


def select_farthest_first(dist: torch.Tensor, k: int, seed_idx: int = 0) -> np.ndarray:
    """Greedy farthest-first traversal.

    Starts from ``seed_idx`` and iteratively adds the spectrum whose minimum
    distance to all already-selected spectra is largest.

    Parameters
    ----------
    dist : torch.Tensor
        Pairwise distance matrix of shape ``(N, N)``.
    k : int
        Number of spectra to select.
    seed_idx : int
        Index of the first spectrum to select.

    Returns
    -------
    numpy.ndarray
        Indices of selected spectra.
    """
    n = dist.shape[0]
    k = min(k, n)
    selected = [seed_idx]
    min_dists = dist[seed_idx].clone()
    for _ in range(k - 1):
        min_dists[selected[-1]] = -1.0
        next_idx = int(min_dists.argmax())
        selected.append(next_idx)
        min_dists = torch.minimum(min_dists, dist[next_idx])
    return np.array(selected)


def select_kmedoids(
    dist: torch.Tensor, k: int, max_iter: int = 100, rng: np.random.Generator | None = None
) -> np.ndarray:
    """K-medoids clustering (PAM-like) — returns the medoid of each cluster.

    Parameters
    ----------
    dist : torch.Tensor
        Pairwise distance matrix of shape ``(N, N)``.
    k : int
        Number of clusters / spectra to select.
    max_iter : int
        Maximum number of swap iterations.
    rng : numpy.random.Generator or None
        Random number generator for initial medoid selection.

    Returns
    -------
    numpy.ndarray
        Indices of medoid spectra.
    """
    n = dist.shape[0]
    k = min(k, n)
    if rng is None:
        rng = np.random.default_rng(42)

    dist_np = dist.numpy()
    medoids = np.sort(rng.choice(n, size=k, replace=False))

    for _ in range(max_iter):
        labels = np.argmin(dist_np[:, medoids], axis=1)
        new_medoids = np.empty(k, dtype=int)
        for c in range(k):
            members = np.where(labels == c)[0]
            if len(members) == 0:
                new_medoids[c] = medoids[c]
                continue
            intra_dists = dist_np[np.ix_(members, members)].sum(axis=1)
            new_medoids[c] = members[np.argmin(intra_dists)]
        new_medoids = np.sort(new_medoids)
        if np.array_equal(medoids, new_medoids):
            break
        medoids = new_medoids

    return medoids


def select_dpp(dist: torch.Tensor, k: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Greedy determinantal point process (DPP) selection.

    Uses a greedy MAP approximation: iteratively picks the item that maximises
    the log-determinant of the selected kernel sub-matrix.

    Parameters
    ----------
    dist : torch.Tensor
        Pairwise distance matrix of shape ``(N, N)``.
    k : int
        Number of spectra to select.
    rng : numpy.random.Generator or None
        Not used (kept for API consistency); selection is deterministic.

    Returns
    -------
    numpy.ndarray
        Indices of selected spectra.
    """
    n = dist.shape[0]
    k = min(k, n)
    sim = 1.0 - dist.clamp(0.0, 1.0)
    kernel = sim.clone()
    kernel.fill_diagonal_(1.0)

    selected: list[int] = []
    remaining = set(range(n))

    for _ in range(k):
        best_idx = -1
        best_gain = -float("inf")
        for idx in remaining:
            cand = [*selected, idx]
            sub = kernel[np.ix_(cand, cand)]
            sign, logdet = torch.linalg.slogdet(sub)
            gain = logdet if sign > 0 else -float("inf")
            if gain > best_gain:
                best_gain = gain
                best_idx = idx
        selected.append(best_idx)
        remaining.discard(best_idx)

    return np.array(selected)


def select_score_gated_farthest_first(
    dist: torch.Tensor,
    k: int,
    gate_factor: int = 3,
    quality_scores: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Score-gated farthest-first: pre-filter top candidates, then run farthest-first.

    Parameters
    ----------
    dist : torch.Tensor
        Pairwise distance matrix of shape ``(N, N)``.
    k : int
        Number of spectra to select.
    gate_factor : int
        Keep top ``gate_factor * k`` spectra by quality before diversity selection.
    quality_scores : numpy.ndarray or None
        Per-spectrum quality scores (higher is better). If None, no gating is applied.
    rng : numpy.random.Generator or None
        Not used; kept for API consistency.

    Returns
    -------
    numpy.ndarray
        Indices of selected spectra (in original indexing).
    """
    n = dist.shape[0]
    k = min(k, n)

    if quality_scores is not None and len(quality_scores) > gate_factor * k:
        top_n = gate_factor * k
        gate_indices = np.argsort(quality_scores)[::-1][:top_n]
        sub_dist = dist[np.ix_(gate_indices, gate_indices)]
        local_selected = select_farthest_first(sub_dist, k, seed_idx=0)
        return gate_indices[local_selected]

    return select_farthest_first(dist, k, seed_idx=0)


def compute_distance_matrix(
    metric: DistanceMetric,
    precursor_group: pd.DataFrame,
    fragment_df: pd.DataFrame,
) -> torch.Tensor:
    """Compute pairwise distance matrix for a single group.

    Parameters
    ----------
    metric : DistanceMetric
        Which distance metric to use.
    precursor_group : pd.DataFrame
        Precursor rows for one ``mod_seq_charge_hash`` group.
    fragment_df : pd.DataFrame
        Full fragment dataframe.

    Returns
    -------
    torch.Tensor
        Distance matrix of shape ``(N, N)``.
    """
    if metric == DistanceMetric.metadata:
        return metadata_distance(precursor_group)

    starts = precursor_group["flat_frag_start_idx"].to_numpy()
    stops = precursor_group["flat_frag_stop_idx"].to_numpy()
    intensities = _get_intensities(fragment_df, starts, stops)
    return SPECTRAL_DISTANCE_FN[metric](intensities)


def select_from_group(  # noqa: PLR0913
    strategy: SelectionStrategy,
    dist: torch.Tensor | None,
    k: int,
    n: int,
    rng: np.random.Generator,
    quality_scores: np.ndarray | None = None,
) -> np.ndarray:
    """Dispatch to the appropriate selection strategy.

    Parameters
    ----------
    strategy : SelectionStrategy
        Which selection algorithm to use.
    dist : torch.Tensor or None
        Pairwise distance matrix (None only valid for ``uniform``).
    k : int
        Number of spectra to select.
    n : int
        Total group size.
    rng : numpy.random.Generator
        Random number generator.
    quality_scores : numpy.ndarray or None
        Per-spectrum quality scores for score-gated strategies.

    Returns
    -------
    numpy.ndarray
        Indices of selected spectra within the group.
    """
    match strategy:
        case SelectionStrategy.uniform:
            return select_uniform(n, k, rng)
        case SelectionStrategy.farthest_first:
            return select_farthest_first(dist, k)
        case SelectionStrategy.kmedoids:
            return select_kmedoids(dist, k, rng=rng)
        case SelectionStrategy.dpp:
            return select_dpp(dist, k)
        case SelectionStrategy.score_gated_farthest_first:
            return select_score_gated_farthest_first(dist, k, quality_scores=quality_scores)


@app.command()
def main(  # noqa: PLR0913
    input_file: Path = typer.Argument(..., help="Input HDF spectral library file."),
    output_file: Path = typer.Argument(..., help="Output HDF file path."),
    k: int = typer.Option(20, "--k", "-k", help="Maximum spectra to keep per group."),
    strategy: SelectionStrategy = typer.Option(
        SelectionStrategy.farthest_first,
        "--strategy",
        "-s",
        help="Selection strategy.",
    ),
    distance: DistanceMetric = typer.Option(
        DistanceMetric.cosine,
        "--distance",
        "-d",
        help="Distance metric (ignored for 'uniform' strategy).",
    ),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
    gate_factor: int = typer.Option(3, "--gate-factor", help="Pre-filter factor for score-gated strategy."),
) -> None:
    """Cap spectra per (sequence + mods + charge) group in an HDF spectral library."""
    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    )

    logger.info(f"Strategy: {strategy.value} | Distance: {distance.value} | K: {k} | Seed: {seed}")

    if not input_file.exists():
        logger.error(f"Input file not found: {input_file}")
        raise typer.Exit(code=1)

    output_file.parent.mkdir(parents=True, exist_ok=True)

    lib = SpecLibFlat()
    lib.load_hdf(str(input_file), load_mod_seq=False)
    precursor_df = lib.precursor_df
    fragment_df = lib._fragment_df

    if "mod_seq_charge_hash" not in precursor_df.columns:
        logger.error("Column 'mod_seq_charge_hash' not found. Cannot group spectra.")
        raise typer.Exit(code=1)

    initial_count = len(precursor_df)
    logger.info(f"Loaded {initial_count} precursors.")

    groups = precursor_df.groupby("mod_seq_charge_hash")
    n_groups = groups.ngroups
    logger.info(f"Found {n_groups} unique peptide groups.")

    rng = np.random.default_rng(seed)
    needs_distance = strategy != SelectionStrategy.uniform
    selected_indices: list[np.ndarray] = []

    quality_col = "sequence_coverage" if "sequence_coverage" in precursor_df.columns else None
    if strategy == SelectionStrategy.score_gated_farthest_first and quality_col is None:
        logger.warning("No quality column found; score-gated strategy will fall back to ungated farthest-first.")

    for _hash_val, group_df in tqdm(groups, total=n_groups, desc="Selecting spectra"):
        n = len(group_df)
        if n <= k:
            selected_indices.append(group_df.index.to_numpy())
            continue

        group_idx = group_df.index.to_numpy()

        if needs_distance:
            dist = compute_distance_matrix(distance, group_df, fragment_df)
        else:
            dist = None

        quality_scores = group_df[quality_col].to_numpy() if quality_col else None
        local_sel = select_from_group(strategy, dist, k, n, rng, quality_scores=quality_scores)
        selected_indices.append(group_idx[local_sel])

    all_selected = np.concatenate(selected_indices)
    all_selected.sort()

    lib._precursor_df = precursor_df.loc[all_selected].reset_index(drop=True)
    lib._protein_df = pd.DataFrame()
    lib._precursor_df, (lib._fragment_df,) = remove_unused_fragments(
        lib._precursor_df,
        (fragment_df,),
        frag_start_col="flat_frag_start_idx",
        frag_stop_col="flat_frag_stop_idx",
    )

    final_count = len(lib.precursor_df)
    logger.info(f"Selected {final_count} / {initial_count} precursors ({final_count / initial_count:.1%}).")
    logger.info(f"Saving to {output_file}")
    lib.save_hdf(str(output_file))
    logger.success("Done.")


if __name__ == "__main__":
    app()
