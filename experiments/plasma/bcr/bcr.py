"""B-cell receptor sequence helpers shared across the Plasma BCR pipeline.

All peptide/repertoire matching collapses leucine onto isoleucine because mass
spectrometry cannot distinguish the two isobaric residues.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Mapping

import ahocorasick
import numpy as np
import pandas as pd

REGIONS = ("fwr1", "cdr1", "fwr2", "cdr2", "fwr3", "cdr3", "fwr4")

RecordOffset = tuple[int, int, str, str, str, str, str, str]


def il(seq: str) -> str:
    """Collapse leucine onto isoleucine (mass spec cannot distinguish I from L)."""
    return seq.replace("L", "I")


def build_pool(df: pd.DataFrame) -> tuple[str, list[RecordOffset]]:
    """Concatenate ``sequence_alignment_aa`` of productive records into one pool.

    Records are joined with ``*`` so that substring scans cannot span record
    boundaries.

    Parameters
    ----------
    df : pd.DataFrame
        Productive AIRR records with at least ``sequence_alignment_aa`` and the
        ``sequence_id``/``locus``/``v_call``/``j_call``/``cdr3_aa`` columns.

    Returns
    -------
    tuple[str, list]
        The joined amino-acid pool and a list of per-record offsets
        ``(start, length, sequence_id, locus, v_call, j_call, cdr3_aa, aa)``.
    """
    aa_col = df["sequence_alignment_aa"]
    mask = aa_col.notna() & (aa_col.str.len() >= 5)
    sub = df[mask]
    aas = sub["sequence_alignment_aa"].tolist()
    if not aas:
        return "", []

    # Record i starts after all earlier records and their "*" separators:
    # start_i = sum_{j<i}(len_j + 1). cumsum gives this without a Python loop.
    lens = np.fromiter((len(a) for a in aas), dtype=np.int64, count=len(aas))
    starts = np.empty(len(aas), dtype=np.int64)
    starts[0] = 0
    np.cumsum(lens[:-1] + 1, out=starts[1:])

    def col(name: str) -> list:
        return sub[name].tolist() if name in sub.columns else [""] * len(aas)

    offsets: list[RecordOffset] = [
        (int(s), int(length), sid, locus, v_call, j_call, cdr3, aa)
        for s, length, sid, locus, v_call, j_call, cdr3, aa in zip(
            starts.tolist(),
            lens.tolist(),
            col("sequence_id"),
            col("locus"),
            col("v_call"),
            col("j_call"),
            col("cdr3_aa"),
            aas,
        )
    ]
    # "*".join places one separator between adjacent records, matching the offsets
    # above so no scanned substring can span a record boundary.
    return "*".join(aas), offsets


def scan_pool(
    seq_il: str,
    offsets: list[RecordOffset],
    automaton: ahocorasick.Automaton,
    hit_callback: Callable[[str, int, RecordOffset], None],
) -> None:
    """Scan an I=L pool with an Aho-Corasick automaton, mapping hits to records.

    Parameters
    ----------
    seq_il : str
        The I=L-collapsed pool string from :func:`build_pool`.
    offsets : list
        The per-record offsets from :func:`build_pool`.
    automaton : ahocorasick.Automaton
        Automaton whose payloads are ``(peptide_il, peptide_len)`` tuples.
    hit_callback : Callable
        Called as ``hit_callback(peptide_il, local_offset, record)`` for every
        hit fully contained within a single record.
    """
    starts = [t[0] for t in offsets]
    for end_idx, payload in automaton.iter(seq_il):
        pep_il, pep_len = payload
        start = end_idx - pep_len + 1
        j = bisect.bisect_right(starts, start) - 1
        if j < 0:
            continue
        off, lng = offsets[j][0], offsets[j][1]
        if start < off or start + pep_len > off + lng:
            continue
        hit_callback(pep_il, start - off, offsets[j])


def region_spans(rec: Mapping[str, object]) -> list[tuple[int, int, str]]:
    """Locate FR/CDR regions within a record's ``sequence_alignment_aa``.

    Parameters
    ----------
    rec : Mapping
        AIRR record (dict or pandas Series) with ``sequence_alignment_aa`` and
        ``fwr1_aa`` ... ``fwr4_aa`` / ``cdr1_aa`` ... ``cdr3_aa`` fields.

    Returns
    -------
    list[tuple[int, int, str]]
        Ordered ``(start, end, region)`` spans found in the aligned sequence.
    """
    seq = rec.get("sequence_alignment_aa")
    if not isinstance(seq, str) or not seq:
        return []
    seq_il = il(seq)
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for region in REGIONS:
        s = rec.get(f"{region}_aa")
        if not isinstance(s, str) or not s:
            continue
        idx = seq_il.find(il(s), pos)
        if idx < 0:
            continue
        spans.append((idx, idx + len(s), region))
        pos = idx + len(s)
    return spans


def region_labels(rec: Mapping[str, object]) -> tuple[str, list[str]]:
    """Return ``(sequence_alignment_aa, per-position region labels)`` for a record.

    Positions not covered by any FR/CDR region are labelled ``"?"``.
    """
    seq = rec.get("sequence_alignment_aa")
    if not isinstance(seq, str):
        return "", []
    labels = ["?"] * len(seq)
    for start, end, region in region_spans(rec):
        for i in range(start, min(end, len(labels))):
            labels[i] = region
    return seq, labels


def locate_peptide(peptide: str, seq: str) -> tuple[int, int] | None:
    """Return the I=L ``(start, end)`` of ``peptide`` in ``seq`` or ``None``."""
    pep_il = il(peptide)
    idx = il(seq).find(pep_il)
    if idx < 0:
        return None
    return idx, idx + len(pep_il)


def peptide_region_class(peptide: str, seq: str, labels: list[str]) -> dict | None:
    """Classify which FR/CDR region(s) a peptide spans within a labelled record.

    Parameters
    ----------
    peptide : str
        Peptide sequence.
    seq : str
        The record's ``sequence_alignment_aa``.
    labels : list[str]
        Per-position region labels from :func:`region_labels`.

    Returns
    -------
    dict | None
        Region membership flags, or ``None`` if the peptide is not found.
    """
    loc = locate_peptide(peptide, seq)
    if loc is None:
        return None
    start, end = loc
    seen: list[str] = []
    for region in labels[start:end]:
        if not seen or seen[-1] != region:
            seen.append(region)
    mapped = [r for r in seen if r != "?"]
    return {
        "start": start,
        "end": end,
        "regions": "+".join(seen),
        "in_cdr1": "cdr1" in seen,
        "in_cdr2": "cdr2" in seen,
        "in_cdr3": "cdr3" in seen,
        "in_any_cdr": any(r in {"cdr1", "cdr2", "cdr3"} for r in seen),
        # A peptide with no mapped region is not "framework only" (it is uncertain).
        "framework_only": bool(mapped) and all(r.startswith("fwr") for r in mapped),
    }
