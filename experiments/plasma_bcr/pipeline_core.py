"""Shared pool artifacts and matching cores for the Plasma BCR caveat analyses.

The expensive part of every downstream analysis (matching, rarefaction, nulls,
region overlap) is reading each individual's multi-GB AIRR table and building its
amino-acid pool. This module builds a compact, memory-mappable **pool artifact**
once per individual (so the build can be distributed across a SLURM array) and lets
the analysis steps share the pools by mmap instead of rebuilding them.

Artifact per individual (under ``PLASMA_BCR_POOL_DIR``):

- ``pool_S{ind:02d}.seq.npy``   uint8 of the I/L-collapsed pool ("*"-separated)
- ``pool_S{ind:02d}.off.npy``   int64 (n, 2) of (start, length) per record
- ``pool_S{ind:02d}.meta.parquet`` per-record metadata + FR/CDR columns (for 08)

Because records are ``*``-separated and peptides contain no ``*``, every
Aho-Corasick hit lies within a single record, so membership/specificity need only
the pool string; offsets and metadata are needed only to map hits back to records
(step 05) and to classify regions (step 08).
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import ahocorasick
import numpy as np
import pandas as pd
from bcr import REGIONS, il
from plasma_bcr_data import OUTPUT_DIR, load_productive_airr

POOL_DIR = Path(os.environ.get("PLASMA_BCR_POOL_DIR", str(OUTPUT_DIR / "pools")))
META_COLS = ["sequence_id", "locus", "v_call", "j_call", "cdr3_aa"]
REGION_COLS = ["sequence_alignment_aa", *[f"{r}_aa" for r in REGIONS]]
# cdr3_aa appears in both lists (REGIONS includes "cdr3"); keep one column each.
ALL_COLS = list(dict.fromkeys([*META_COLS, *REGION_COLS]))


def _seq_path(ind: int, pool_dir: Path) -> Path:
    return pool_dir / f"pool_S{ind:02d}.seq.npy"


def _build(ind: int) -> tuple[str, np.ndarray, np.ndarray, pd.DataFrame]:
    """Read one individual's productive AIRR and build its pool (vectorised).

    Returns ``(il_seq, starts, lens, meta_df)`` where ``meta_df`` is row-aligned with
    the offsets and carries the FR/CDR columns step 08 needs.
    """
    df = load_productive_airr(ind, usecols=ALL_COLS)
    aa = df["sequence_alignment_aa"]
    sub = df[aa.notna() & (aa.str.len() >= 5)].reset_index(drop=True)
    aas = sub["sequence_alignment_aa"].tolist()
    lens = np.fromiter((len(a) for a in aas), dtype=np.int64, count=len(aas))
    starts = np.zeros(len(aas), dtype=np.int64)
    if len(aas) > 1:
        np.cumsum(lens[:-1] + 1, out=starts[1:])
    return il("*".join(aas)), starts, lens, sub[ALL_COLS]


def write_pool(ind: int, pool_dir: Path = POOL_DIR) -> int:
    """Build and persist one individual's pool artifact. Returns record count."""
    pool_dir.mkdir(parents=True, exist_ok=True)
    il_seq, starts, lens, meta = _build(ind)
    np.save(_seq_path(ind, pool_dir), np.frombuffer(il_seq.encode("ascii"), dtype=np.uint8))
    np.save(pool_dir / f"pool_S{ind:02d}.off.npy", np.stack([starts, lens], axis=1))
    meta.to_parquet(pool_dir / f"pool_S{ind:02d}.meta.parquet", index=False)
    return len(starts)


@dataclass
class Pool:
    """A pool, either mmap-loaded from an artifact or built in memory.

    ``il_seq`` is a decoded string (shared across forks via copy-on-write).
    """

    ind: int
    il_seq: str
    starts: np.ndarray
    lens: np.ndarray
    meta_path: Path | None = None
    _meta_df: pd.DataFrame | None = None

    @property
    def n_records(self) -> int:
        return len(self.starts)

    def prefix_seq(self, depth: int) -> str:
        """Pool restricted to the first ``depth`` records (read-order rarefaction)."""
        if depth >= len(self.starts):
            return self.il_seq
        cut = int(self.starts[depth])
        return self.il_seq[: max(cut - 1, 0)]

    def load_meta(self) -> pd.DataFrame:
        return self._meta_df if self._meta_df is not None else pd.read_parquet(self.meta_path)


def load_pool(ind: int, pool_dir: Path = POOL_DIR) -> Pool:
    """Load a persisted pool artifact (mmap offsets, decode the pool string once)."""
    seq_u8 = np.load(_seq_path(ind, pool_dir), mmap_mode="r")
    off = np.load(pool_dir / f"pool_S{ind:02d}.off.npy", mmap_mode="r")
    return Pool(
        ind=ind,
        il_seq=seq_u8.tobytes().decode("ascii"),
        starts=np.asarray(off[:, 0]),
        lens=np.asarray(off[:, 1]),
        meta_path=pool_dir / f"pool_S{ind:02d}.meta.parquet",
    )


def get_pool(ind: int, pool_dir: Path = POOL_DIR) -> Pool:
    """Load the artifact if present, otherwise build the pool in memory."""
    if _seq_path(ind, pool_dir).exists():
        return load_pool(ind, pool_dir)
    il_seq, starts, lens, meta = _build(ind)
    return Pool(ind=ind, il_seq=il_seq, starts=starts, lens=lens, _meta_df=meta)


def artifacts_exist(pool_dir: Path = POOL_DIR, n: int = 18) -> bool:
    """True if all ``n`` pool artifacts are present in ``pool_dir``."""
    return all(_seq_path(i, pool_dir).exists() for i in range(1, n + 1))


def build_automaton(peptides_il: Iterable[str]) -> ahocorasick.Automaton:
    """Aho-Corasick automaton with ``(peptide_il, len)`` payloads."""
    a = ahocorasick.Automaton()
    for p in set(peptides_il):
        a.add_word(p, (p, len(p)))
    a.make_automaton()
    return a


def membership(automaton: ahocorasick.Automaton, seqs: list[str], inds: list[int] | None = None) -> dict[str, set[int]]:
    """``{peptide_il: set of individuals whose pool contains it}``.

    Every hit is intra-record (peptides hold no ``*`` separator), so a plain scan of
    each pool string suffices -- no record mapping needed.
    """
    inds = inds or list(range(1, len(seqs) + 1))
    hits: dict[str, set[int]] = {}
    for ind, seq in zip(inds, seqs):
        for _end, (pep, _plen) in automaton.iter(seq):
            hits.setdefault(pep, set()).add(ind)
    return hits


def specific_total(owners: dict[str, set[int]], hits: dict[str, set[int]]) -> int:
    """Count (individual, peptide) pairs present in the owner's pool and no other."""
    total = 0
    for p, who in owners.items():
        h = hits.get(p)
        if not h:
            continue
        total += sum(1 for ind in who if ind in h and not (h - {ind}))
    return total
