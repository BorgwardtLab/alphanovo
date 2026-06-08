"""Analytical composition null for the BCR repertoire-matching step.

A composition-preserving shuffle of a repertoire pool is, statistically, a sequence
drawn from that pool's amino-acid composition, so the probability that an
I/L-collapsed peptide ``P`` of length ``L`` occurs at least once in the shuffled
pool is

    p_appear = 1 - exp(-N_L * prod_i f[P_i])

where ``f`` is the pool's residue frequency and ``N_L`` the number of in-record
start positions for length ``L`` (``sum_records max(0, rec_len - L + 1)``). This
reproduces the slow shuffle-and-scan permutation null -- validated at full depth as
analytical mean **99.4** vs permutation **96.29** on the full candidate set -- without
shuffling billions of residues or scanning gigabytes per draw.

The null mean is therefore closed-form (no draws), and the null *distribution* is a
fully-vectorised Bernoulli sample over the ``(n_individuals, n_peptides)`` appearance
matrix: millions of draws (p < 1e-6) in seconds, instead of hours of shuffling.

A pair ``(owner, peptide)`` is *individual-specific* in a draw when the peptide
appears in the owner's pool and in no other, i.e. its appearance column sums to one
and that single appearance is the owner's.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SEP = ord("*")


def appearance_matrix(peptides_il: list[str], pool_dir: Path, n_ind: int = 18) -> np.ndarray:
    """Per-pool appearance probability ``P[ind-1, k]`` for each peptide under the null.

    Parameters
    ----------
    peptides_il : list[str]
        I/L-collapsed peptides (same alphabet as the pools).
    pool_dir : Path
        Directory holding ``pool_S{ind:02d}.seq.npy`` (uint8 I/L pool) and
        ``pool_S{ind:02d}.off.npy`` (``(start, length)`` per record).
    n_ind : int
        Number of individuals / pools.

    Returns
    -------
    np.ndarray
        ``(n_ind, len(peptides_il))`` matrix of appearance probabilities.
    """
    lengths = np.array([len(p) for p in peptides_il], dtype=np.int64)
    max_l = int(lengths.max()) if lengths.size else 1
    uniq_l = sorted({int(x) for x in lengths})
    # Residue code matrix padded with a sentinel (255) whose log-frequency is 0, so a
    # single vectorised gather-and-sum replaces the per-peptide Python loop.
    code_mat = np.full((len(peptides_il), max_l), 255, dtype=np.uint8)
    for k, p in enumerate(peptides_il):
        c = np.frombuffer(p.encode("ascii"), dtype=np.uint8)
        code_mat[k, : c.size] = c
    prob = np.zeros((n_ind, len(peptides_il)), dtype=np.float64)
    for ind in range(1, n_ind + 1):
        seq = np.load(pool_dir / f"pool_S{ind:02d}.seq.npy")
        cnt = np.bincount(seq, minlength=256).astype(np.float64)
        cnt[SEP] = 0.0
        f = cnt / cnt.sum()
        rec_len = np.load(pool_dir / f"pool_S{ind:02d}.off.npy")[:, 1].astype(np.int64)
        n_starts = {L: float(np.maximum(rec_len - L + 1, 0).sum()) for L in uniq_l}
        logf = np.full(256, -np.inf)
        logf[f > 0] = np.log(f[f > 0])
        logf[255] = 0.0  # sentinel padding contributes nothing to the product
        sum_logf = logf[code_mat].sum(axis=1)  # log prod_i f[residue], -inf if any f==0
        log_n = np.log(np.array([n_starts[int(L)] for L in lengths]))
        loglam = np.clip(log_n + sum_logf, -np.inf, 700.0)  # clip only the +inf overflow side
        prob[ind - 1] = -np.expm1(-np.exp(loglam))
        del seq
    return prob


def owner_mask(owners: list[list[int]], n_ind: int, n_pep: int) -> np.ndarray:
    """Boolean ``(n_ind, n_pep)`` mask, True where an individual owns a peptide."""
    mask = np.zeros((n_ind, n_pep), dtype=bool)
    for k, inds in enumerate(owners):
        for ind in inds:
            mask[ind - 1, k] = True
    return mask


def analytical_mean(prob: np.ndarray, mask: np.ndarray) -> float:
    """Closed-form expected number of owner-specific pairs under the null.

    For owner ``i`` of peptide ``k``: ``prob[i,k] * prod_{j!=i} (1 - prob[j,k])``.
    """
    comp = 1.0 - prob
    # prod over all pools, divided back out for the owner -> prod over j != i
    full = comp.prod(axis=0, keepdims=True)
    others = np.divide(full, comp, out=np.zeros_like(prob), where=comp > 0)
    return float((mask * prob * others).sum())


def simulate_specific(
    prob: np.ndarray,
    mask: np.ndarray,
    n_draws: int,
    seed: int,
    active_thresh: float = 1e-9,
    max_cells: int = 60_000_000,
) -> np.ndarray:
    """Vectorised Bernoulli draws of the owner-specific count under the null.

    Only peptides that can plausibly appear (``P`` above ``active_thresh`` in some
    pool) are simulated; the rest never contribute. The batch size is chosen so each
    draw-batch allocates at most ``max_cells`` floats, bounding peak memory regardless
    of how many peptides are active.

    Returns
    -------
    np.ndarray
        ``n_draws`` integer specific counts.
    """
    # Only peptides that (a) can appear and (b) have an owner can ever be counted, so
    # the simulation is restricted to those columns (all 18 pool rows are kept). For a
    # per-stratum mask this collapses 40k+ candidate columns to the stratum's handful.
    active = np.flatnonzero((prob.max(axis=0) > active_thresh) & mask.any(axis=0))
    pa, ma = prob[:, active], mask[:, active]
    if active.size == 0:
        return np.zeros(n_draws, dtype=np.int32)
    cells_per_draw = max(1, pa.size)
    batch = max(1, min(n_draws, max_cells // cells_per_draw))
    rng = np.random.default_rng(seed)
    out = np.empty(n_draws, dtype=np.int32)
    done = 0
    while done < n_draws:
        b = min(batch, n_draws - done)
        appear = rng.random((b, *pa.shape)) < pa  # (b, n_ind, n_active)
        unique = appear.sum(axis=1) == 1  # (b, n_active) exactly one pool hit
        out[done : done + b] = (ma[None] & appear & unique[:, None, :]).sum(axis=(1, 2))
        done += b
    return out


def poisson_sf(observed: int, mean: float) -> float:
    """``P(X >= observed)`` for ``X ~ Poisson(mean)``: the analytic null tail p-value.

    The specific count is a sum of many rare near-independent Bernoullis, so its null is
    well-approximated by ``Poisson(mean)``; this gives an exact tiny tail without an
    enormous simulation. Falls back to a normal approximation if SciPy is unavailable.
    """
    if mean <= 0:
        return 0.0 if observed > 0 else 1.0
    try:
        from scipy.stats import poisson

        return float(poisson.sf(observed - 1, mean))
    except ImportError:
        from math import erfc, sqrt

        return 0.5 * erfc((observed - 0.5 - mean) / sqrt(2.0 * mean))


def summarize(name: str, observed: int, mean: float, draws: np.ndarray, n_owner_pairs: int) -> dict:
    """Observed vs analytical null: enrichment, FDR, empirical + analytic p, spread."""
    ge = int((draws >= observed).sum())
    return {
        "stratum": name,
        "n_pairs": n_owner_pairs,
        "observed_specific": observed,
        "null_mean": round(mean, 3),
        "null_mean_sim": round(float(draws.mean()), 3) if draws.size else 0.0,
        "null_sd": round(float(draws.std(ddof=1)), 3) if draws.size > 1 else 0.0,
        "null_max": int(draws.max()) if draws.size else 0,
        "enrichment": round(observed / mean, 2) if mean > 0 else float("inf"),
        "empirical_fdr": round(mean / observed, 4) if observed else float("nan"),
        "p_empirical": (ge + 1) / (draws.size + 1) if draws.size else float("nan"),
        "p_poisson": poisson_sf(observed, mean),
        "n_draws": int(draws.size),
    }
