"""CDS-anchored ECDF mixture-model FDR.

Faithful Python port of ``ecdf_fdr.R`` (GEDI tree). Grouping is
``(UniqueGenome, Len)`` with no separate ``track`` axis; the table is expected
at PSM level (one row per spectrum match).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


def _ecdf(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Empirical CDF of ``values`` evaluated on ``grid`` (R's ``ecdf(v)(grid)``)."""
    if len(values) == 0:
        return np.zeros_like(grid)
    v = np.sort(values)
    return np.searchsorted(v, grid, side="right") / len(v)


def _tail_and_local_mass(values: np.ndarray, queries: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Return inclusive upper-tail and ``±eps`` masses at each query score."""
    if len(values) == 0:
        zeros = np.zeros_like(queries, dtype=float)
        return zeros, zeros.copy()

    sorted_values = np.sort(values[~np.isnan(values)])
    denominator = len(values)
    tail = np.zeros_like(queries, dtype=float)
    not_nan = ~np.isnan(queries)
    tail[not_nan] = (len(sorted_values) - np.searchsorted(sorted_values, queries[not_nan], side="left")) / denominator

    mass = np.zeros_like(queries, dtype=float)
    finite = np.isfinite(queries)
    lower = np.searchsorted(sorted_values, queries[finite] - eps, side="left")
    upper = np.searchsorted(sorted_values, queries[finite] + eps, side="right")
    mass[finite] = (upper - lower) / denominator
    return tail, mass


def _subtracted_target_ecdf(s_t: np.ndarray, s_d_cds: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """R ``get_F_T_adj``: CDS-decoy-subtracted target ECDF, cummax then clamp then normalize."""
    if len(s_d_cds) == 0 or len(s_t) <= len(s_d_cds):
        return _ecdf(s_t, grid)
    n_t, n_d = len(s_t), len(s_d_cds)
    raw = (n_t * _ecdf(s_t, grid) - n_d * _ecdf(s_d_cds, grid)) / (n_t - n_d)
    # R order: F_mono <- pmin(1, pmax(0, cummax(F_raw))); then divide by last value.
    mono = np.minimum(1.0, np.maximum(0.0, np.maximum.accumulate(raw)))
    mono = mono / max(mono[-1], 1e-12)
    return np.minimum(1.0, mono)


@dataclass(frozen=True)
class _GroupStat:
    genome: str
    length: int
    n_total: int
    n_t: int
    n_d: int

    @property
    def valid(self) -> bool:
        return self.n_t >= 100 and self.n_d >= 100


def ecdf_fdr(
    df: pd.DataFrame, *, grid: int = 100, eps: float = 0.05, seq_col: str = "Sequence", out_col: str = "Q"
) -> pd.DataFrame:
    # kept long to stay line-aligned with the faithful ecdf_fdr.R port.
    """Compute CDS-anchored ECDF mixture-model FDR columns ``pi``, ``PEP``, and output column.

    Parameters
    ----------
    df : pd.DataFrame
        PSM-level table with ``Sequence``, Score, Annotation, Decoy and optional
        ``UniqueGenome`` (defaults to ``"All"``).
    grid : int, optional
        Number of ECDF grid points on [0, 1], by default 100.
    eps : float, optional
        Half-width for the local PEP mass window, by default 0.05.
    seq_col : str, optional
        Name of the sequence column, by default "Sequence".
    out_col : str, optional
        Name of the output FDR column, by default "Q".

    Returns
    -------
    pd.DataFrame
        ``df`` with added ``pi``, ``PEP``, and the column named by ``out_col``.

    Raises
    ------
    ValueError
        If no group has >= 100 targets and >= 100 decoys (R's ``stop()``).
    """
    df = df.copy().reset_index(drop=True)
    if "UniqueGenome" not in df.columns:
        df["UniqueGenome"] = "All"
    df["Len"] = df[seq_col].str.len()
    df["Group"] = df["UniqueGenome"].astype(str) + "_" + df["Len"].astype(str)
    g = np.linspace(0, 1, grid)

    is_t = (df["Annotation"] == "CDS") & (df["Decoy"] != "D")
    is_d_cds = (df["Annotation"] == "CDS") & (df["Decoy"] == "D")
    is_d = df["Decoy"] == "D"

    stats: dict[str, _GroupStat] = {}
    for grp, sub in df.groupby("Group"):
        stats[str(grp)] = _GroupStat(
            genome=str(sub["UniqueGenome"].iloc[0]),
            length=int(sub["Len"].iloc[0]),
            n_total=len(sub),
            n_t=int(is_t[sub.index].sum()),
            n_d=int(is_d[sub.index].sum()),
        )
    valid = [s for s in stats.values() if s.valid]
    if not valid:
        raise ValueError("No valid groups (>= 100 targets and >= 100 decoys).")

    def fallback(grp: str) -> str:
        st = stats[grp]
        if st.valid:
            return grp
        cands = [v for v in valid if v.genome == st.genome] or valid
        min_dist = min(abs(v.length - st.length) for v in cands)
        nearest = [v for v in cands if abs(v.length - st.length) == min_dist]
        best = max(nearest, key=lambda v: v.n_total)
        return f"{best.genome}_{best.length}"

    fallback_map = {grp: fallback(grp) for grp in stats}

    s_t_by = {grp: df.loc[sub.index[is_t[sub.index]], "Score"].to_numpy() for grp, sub in df.groupby("Group")}
    s_dcds_by = {grp: df.loc[sub.index[is_d_cds[sub.index]], "Score"].to_numpy() for grp, sub in df.groupby("Group")}
    s_d_by = {grp: df.loc[sub.index[is_d[sub.index]], "Score"].to_numpy() for grp, sub in df.groupby("Group")}

    df["pi"] = np.nan
    df["PEP"] = np.nan
    df[out_col] = np.nan

    for (grp, _ann), idx_df in df.groupby(["Group", "Annotation"]):
        mapped = fallback_map[grp]
        f_t = _subtracted_target_ecdf(s_t_by[mapped], s_dcds_by[mapped], g)
        f_d = _ecdf(s_d_by[mapped], g)
        s_d = s_d_by[mapped]
        s_m = idx_df["Score"].to_numpy()
        if len(s_m) == 0:
            continue
        f_m = _ecdf(s_m, g)
        res = minimize_scalar(
            lambda p: float(np.sum((f_m - (p * f_t + (1 - p) * f_d)) ** 2)),
            bounds=(0, 1),
            method="bounded",
        )
        pi = float(res.x)
        tail_m, mass_m = _tail_and_local_mass(s_m, s_m, eps)
        tail_d, mass_d = _tail_and_local_mass(s_d, s_m, eps)
        fdr = np.minimum(1.0, (1 - pi) * tail_d / np.maximum(tail_m, 1e-12))
        order = np.argsort(s_m, kind="stable")
        q = np.empty_like(fdr)
        q[order] = np.minimum.accumulate(fdr[order])
        pep = np.minimum(1.0, (1 - pi) * mass_d / np.maximum(mass_m, 1e-12))
        df.loc[idx_df.index, "pi"] = pi
        df.loc[idx_df.index, out_col] = q
        df.loc[idx_df.index, "PEP"] = pep

    return df.drop(columns=["Len", "Group"])
