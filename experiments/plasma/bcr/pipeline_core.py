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

from alphanovo.utils.anchor_bag_matcher import anchor_bag_search, is_searchable_pattern
from alphanovo.utils.mass_equivalent import build_variant_index, carbamidomethyl_modified_map

POOL_DIR = Path(os.environ.get("PLASMA_BCR_POOL_DIR", str(OUTPUT_DIR / "pools")))
META_COLS = ["sequence_id", "locus", "v_call", "j_call", "cdr3_aa"]
REGION_COLS = ["sequence_alignment_aa", *[f"{r}_aa" for r in REGIONS]]
# cdr3_aa appears in both lists (REGIONS includes "cdr3"); keep one column each.
ALL_COLS = list(dict.fromkeys([*META_COLS, *REGION_COLS]))
# Columns the matching relation needs on top of the peptide itself: the modified spelling feeds
# the carbamidomethyl layer and the bag pattern feeds the anchor-bag layer. Both are written by
# 01_aggregate_alphanovo and carried through 03 into peptides_classified.parquet.
QUERY_COLUMNS = ("peptide_il", "peptide_mod", "sequence_with_bags")
# Ceiling on the bag patterns one I/L-collapsed peptide may carry. Predictions hold one
# ``sequence_with_bags`` per (individual, peptide) row, so a peptide accumulates at most one
# pattern per individual times its I/L spellings; far past that means a malformed candidate
# table. Each extra pattern is another whole-repertoire search, so the ceiling bounds the work
# rather than the measurement.
BAG_PATTERNS_PER_PEPTIDE_MAX = 64
# Identifier for a whole pool searched as a single reference entry, for the layers that only ask
# whether an individual's repertoire explains a peptide and not which record does.
POOL_ENTRY = "pool"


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


def build_search_index(
    peptides_il: Iterable[str],
    *,
    mass_equiv: bool = False,
    swap_table: dict[str, tuple[str, ...]] | None = None,
    modified: dict[str, set[str]] | None = None,
) -> tuple[ahocorasick.Automaton, dict[str, set[str]]]:
    """Return the automaton to scan pools with and the map from matched string to peptides.

    Under exact matching (the default) each peptide searches only for itself and the map is the
    identity. Under mass equivalence (see :mod:`alphanovo.utils.mass_equivalent`) each peptide
    also searches for every string one mass-preserving amino-acid substitution away, because a
    repertoire entry spelled with a different, same-mass combination (e.g. ``N`` vs ``GG``)
    explains an AlphaNovo call just as well -- the mass spectrometer cannot tell them apart.
    Passing ``modified`` adds the carbamidomethyl-to-``CG``/``GC`` spellings, which is the layer
    that makes this the same relation the FASTA extension used when it decided these peptides
    were novel; without it the relation is narrower than the one that admitted them, so a
    repertoire that spells the peptide is reported as not spelling it. Expansion is on the query
    side, so the pools stay untouched and one scan serves every downstream use.

    Parameters
    ----------
    peptides_il : Iterable[str]
        I/L-collapsed query peptides.
    mass_equiv : bool
        Expand each peptide into its mass-equivalent variants before building the automaton.
    swap_table : dict[str, tuple[str, ...]] | None
        Pre-built swap table (:func:`alphanovo.utils.mass_equivalent.build_swap_table`), reused
        across repeated calls (e.g. shuffle nulls) instead of rebuilt on every call.
    modified : dict[str, set[str]] | None
        Peptide to its modified prediction strings carrying a carbamidomethyl site, from
        :func:`query_side_inputs`. Keyed in the same alphabet as ``peptides_il``.

    Returns
    -------
    tuple[ahocorasick.Automaton, dict[str, set[str]]]
        The automaton over every search string, and the map from each search string back to the
        peptide_il(s) it stands for. Pass the map to :func:`membership` as ``variant_index`` so
        hits translate back to the original queried peptides.
    """
    peptides_il = list(peptides_il)
    assert peptides_il, "no query peptides to build a search index over"
    assert mass_equiv or modified is None, "carbamidomethyl spellings only enter under mass equivalence"
    index = (
        build_variant_index(peptides_il, swap_table, normalize=il, modified=modified)
        if mass_equiv
        else {p: {p} for p in peptides_il}
    )
    assert index.keys() >= set(peptides_il), "a query peptide is missing from its own search index"
    return build_automaton(index.keys()), index


def _as_strings(column: pd.Series) -> pd.Series:
    """A text column with its missing values as the empty string, whatever spells them."""
    return column.where(column.notna(), "").astype(str)


def query_side_inputs(candidates: pd.DataFrame) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Read the two side inputs the bag and carbamidomethyl layers need off a candidate table.

    Both are properties of the prediction, not of the peptide string, so a stage that reads only
    the sequence can ask no more than the swap layer -- a narrower relation than the one that
    admitted these peptides. Keys are ``peptide_il`` so they line up with the queries every
    matching stage here builds.

    Parameters
    ----------
    candidates : pandas.DataFrame
        Candidate rows from :func:`plasma_bcr_data.load_candidates`.

    Returns
    -------
    tuple[dict[str, set[str]], dict[str, set[str]]]
        Peptide to its ``sequence_with_bags`` patterns, and peptide to its carbamidomethyl-bearing
        modified spellings (ready for ``modified`` of :func:`build_search_index`).

    Raises
    ------
    KeyError
        If the table lacks a prediction column, which means it was aggregated before the matching
        relation needed it rather than that the peptides carry no pattern.
    """
    missing = [column for column in QUERY_COLUMNS if column not in candidates.columns]
    if missing:
        raise KeyError(
            f"candidate table lacks {missing}; re-run 01_aggregate_alphanovo.py and "
            "03_per_individual_report.py so every prediction column reaches the matching stages"
        )
    assert not candidates.empty, "no candidate rows to read side inputs from"

    bags: dict[str, set[str]] = {}
    for peptide, bag in zip(candidates["peptide_il"], _as_strings(candidates["sequence_with_bags"])):
        # extend_fasta's own gate on the aggregated column: a row whose prediction resolved the
        # whole sequence carries no pattern, and a parquet round-trip can spell that absence
        # "nan" rather than as a null.
        if bag and bag != "nan":
            bags.setdefault(peptide, set()).add(bag)
    modified = carbamidomethyl_modified_map(candidates["peptide_il"], _as_strings(candidates["peptide_mod"]))

    peptides = set(candidates["peptide_il"])
    assert bags.keys() <= peptides, "a bag pattern was keyed to a peptide outside the candidate table"
    assert modified.keys() <= peptides, "a modified spelling was keyed to a peptide outside the candidate table"
    return bags, modified


def bag_patterns(bags: dict[str, set[str]]) -> tuple[dict[str, set[str]], set[str]]:
    """Group the searchable bag patterns by pattern string, applying the FASTA extension's gate.

    A pattern with no bracket resolves the whole peptide and is already covered by the exact
    layer; a pattern whose anchors are too short to seed a search is reported separately rather
    than counted as absent, because nothing was asked about it.

    Parameters
    ----------
    bags : dict[str, set[str]]
        Peptide to its bag patterns, from :func:`query_side_inputs`.

    Returns
    -------
    tuple[dict[str, set[str]], set[str]]
        Pattern to the peptides it stands for, and the peptides whose every pattern lacks a
        searchable anchor.
    """
    patterns: dict[str, set[str]] = {}
    unsearchable: set[str] = set()
    for peptide, spellings in bags.items():
        assert peptide, "an empty peptide has no bag pattern"
        assert len(spellings) <= BAG_PATTERNS_PER_PEPTIDE_MAX, (
            f"{peptide} carries {len(spellings):,} bag patterns, over the {BAG_PATTERNS_PER_PEPTIDE_MAX:,} cap"
        )
        partial = [spelling for spelling in spellings if "[" in spelling]
        searchable = [spelling for spelling in partial if is_searchable_pattern(spelling)]
        for spelling in searchable:
            patterns.setdefault(spelling, set()).add(peptide)
        if partial and not searchable:
            unsearchable.add(peptide)
    return patterns, unsearchable


def bag_hits(
    patterns: dict[str, set[str]], reference: dict[str, str], *, find_any: bool = True
) -> dict[str, set[tuple[str, str]]]:
    """Ask a reference which peptides' unresolved regions it can fill.

    Parameters
    ----------
    patterns : dict[str, set[str]]
        Pattern to the peptides it stands for, from :func:`bag_patterns`.
    reference : dict[str, str]
        Reference as ``{identifier: sequence}``. A single entry holding separator-joined records
        answers presence per individual; one entry per record also answers which record, at the
        cost of flattening the records individually.
    find_any : bool
        Stop at the first entry a pattern matches, which is what the FASTA extension resolves:
        the layer establishes that the reference can spell the peptide, not how many ways it can.
        Pass ``False`` where the caller has to test every entry it matched.

    Returns
    -------
    dict[str, set[tuple[str, str]]]
        Peptide to the ``(pattern, identifier)`` witnesses that explain it.
    """
    assert patterns, "no searchable bag pattern to look for"
    assert reference, "no reference entry to search"
    _, pattern_to_entries, _ = anchor_bag_search(list(patterns), reference, find_any=find_any)
    assert pattern_to_entries.keys() <= patterns.keys(), "the bag search reported a pattern that was not queried"

    hits: dict[str, set[tuple[str, str]]] = {}
    for pattern, entries in pattern_to_entries.items():
        witnesses = [(pattern, entry) for entry in entries]
        for peptide in patterns[pattern]:
            hits.setdefault(peptide, set()).update(witnesses)
    assert all(hits.values()), "a peptide was reported as bag-matched with no witness"
    return hits


def record_reference(pool: Pool) -> dict[str, str]:
    """One reference entry per pool record, for the layer that has to name the record it matched.

    Keyed by record row so a witness maps back through the same metadata row the automaton path
    resolves by offset, instead of through a read id whose uniqueness the pool does not guarantee.

    Parameters
    ----------
    pool : Pool
        Pool whose records become the reference entries.

    Returns
    -------
    dict[str, str]
        Record row (as a string) to that record's I/L-collapsed sequence.
    """
    starts = pool.starts.tolist()
    lens = pool.lens.tolist()
    assert len(starts) == len(lens), "pool offsets and lengths disagree on the record count"
    reference = {str(row): pool.il_seq[start : start + n] for row, (start, n) in enumerate(zip(starts, lens))}
    assert len(reference) == pool.n_records, "a pool record was lost building its reference"
    return reference


def membership(
    automaton: ahocorasick.Automaton,
    seqs: list[str],
    inds: list[int] | None = None,
    variant_index: dict[str, set[str]] | None = None,
) -> dict[str, set[int]]:
    """``{peptide_il: set of individuals whose pool contains it}``.

    Every hit is intra-record (peptides hold no ``*`` separator), so a plain scan of each pool
    string suffices -- no record mapping needed. ``variant_index`` (from
    :func:`build_search_index`) translates a matched mass-equivalent variant string back to the
    peptide_il(s) it stands for; omit it for a plain automaton where the matched word already is
    the peptide.
    """
    inds = inds or list(range(1, len(seqs) + 1))
    hits: dict[str, set[int]] = {}
    for ind, seq in zip(inds, seqs):
        for _end, (pep, _plen) in automaton.iter(seq):
            for orig in variant_index[pep] if variant_index is not None else (pep,):
                hits.setdefault(orig, set()).add(ind)
    return hits


def relation_hits(
    automaton: ahocorasick.Automaton,
    seqs: list[str],
    inds: list[int] | None = None,
    *,
    variant_index: dict[str, set[str]] | None = None,
    patterns: dict[str, set[str]] | None = None,
) -> dict[str, set[int]]:
    """``{peptide_il: set of individuals whose pool explains it}`` under the whole relation.

    :func:`membership` answers the layers one automaton scan can answer -- the peptide's own
    spelling and its mass-equivalent variants. The anchor-bag layer cannot ride that scan: a
    pattern is not a string, so it is searched per pool here and unioned in. Each pool is searched
    on its own, so a witness in one individual's repertoire stays evidence about that individual
    and never leaks into another's ownership.

    Parameters
    ----------
    automaton : ahocorasick.Automaton
        Automaton over the search strings, from :func:`build_search_index`.
    seqs : list[str]
        One pool string per individual.
    inds : list[int] | None
        Individual numbers, row-aligned with ``seqs``. Defaults to ``1..len(seqs)``.
    variant_index : dict[str, set[str]] | None
        Search string to peptides, from :func:`build_search_index`.
    patterns : dict[str, set[str]] | None
        Pattern to peptides, from :func:`bag_patterns`. Omitting it drops the anchor-bag layer,
        which is the narrower relation the exact comparison asks for.

    Returns
    -------
    dict[str, set[int]]
        Peptide to the individuals whose pool explains it through any layer.
    """
    assert seqs, "no pool to search"
    inds = inds or list(range(1, len(seqs) + 1))
    assert len(inds) == len(seqs), "individual numbers and pool strings disagree in length"
    hits = membership(automaton, seqs, inds, variant_index)
    if patterns:
        for ind, seq in zip(inds, seqs):
            for peptide in bag_hits(patterns, {POOL_ENTRY: seq}):
                hits.setdefault(peptide, set()).add(ind)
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
