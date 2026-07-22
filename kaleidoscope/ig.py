"""Personalized immunoglobulin-repertoire mapping with a separate empirical null."""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from kaleidoscope.search import ExactPeptideSearcher, isobaric_variant_upper_bound, normalize_il

_AMINO_ACIDS = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
_REQUIRED_AIRR_COLUMNS = {"sequence_id", "sequence_alignment_aa", "productive", "locus"}
_AIRR_COLUMNS = [
    "sequence_id",
    "sequence_alignment_aa",
    "productive",
    "locus",
    "v_call",
    "j_call",
    "cdr3_aa",
]
_MATCH_COLUMNS = [
    "peptide",
    "matched_sequence",
    "match_type",
    "sequence_id",
    "locus",
    "v_call",
    "j_call",
    "cdr3_aa",
    "aa_start",
    "aa_end",
]
_IG_LOCI = {"IGH", "IGK", "IGL"}
_MAX_NULL_VARIANTS = 100_000


def load_peptides(path: str | Path) -> list[str]:
    """Load unique unmodified peptide sequences from a text, CSV, or TSV file.

    Parameters
    ----------
    path : str | pathlib.Path
        Plain text with one peptide per line, or a CSV/TSV containing a
        ``peptide`` column.

    Returns
    -------
    list[str]
        Uppercase sequences, deduplicated in input order.

    Raises
    ------
    ValueError
        If the input is empty, lacks the required column, or contains a
        non-standard amino-acid sequence.
    """
    peptide_path = Path(path)
    suffix = peptide_path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        table = pd.read_csv(peptide_path, sep="\t" if suffix == ".tsv" else ",")
        if "peptide" not in table.columns:
            raise ValueError(f"{peptide_path} must contain a 'peptide' column")
        values = table["peptide"].dropna().astype(str).tolist()
    else:
        values = peptide_path.read_text(encoding="utf-8").splitlines()

    peptides = list(dict.fromkeys(value.strip().upper() for value in values if value.strip()))
    invalid = [peptide for peptide in peptides if _AMINO_ACIDS.fullmatch(peptide) is None]
    if invalid:
        shown = ", ".join(invalid[:3])
        raise ValueError(f"peptides must use the 20 standard unmodified amino acids; invalid: {shown}")
    if not peptides:
        raise ValueError(f"no peptides found in {peptide_path}")
    return peptides


def _read_productive_airr(path: str | Path, columns: list[str]) -> pd.DataFrame:
    airr_path = Path(path)
    available = set(pd.read_csv(airr_path, sep="\t", nrows=0).columns)
    missing = sorted(_REQUIRED_AIRR_COLUMNS - available)
    if missing:
        raise ValueError(f"{airr_path} is missing AIRR columns: {', '.join(missing)}")

    usecols = list(dict.fromkeys([*columns, *_REQUIRED_AIRR_COLUMNS]))
    table = pd.read_csv(
        airr_path,
        sep="\t",
        usecols=[column for column in usecols if column in available],
        low_memory=False,
    )
    productive = table["productive"].astype("string").str.upper().isin({"T", "TRUE", "1"})
    sequences = table["sequence_alignment_aa"].astype("string").str.strip().str.upper()
    loci = table["locus"].astype("string").str.strip().str.upper()
    table = table.loc[productive & sequences.notna() & sequences.str.len().gt(0) & loci.isin(_IG_LOCI)].copy()
    table["sequence_alignment_aa"] = sequences.loc[table.index]
    table["locus"] = loci.loc[table.index]
    if table.empty:
        raise ValueError(f"no productive immunoglobulin amino-acid records found in {airr_path}")
    return table.reset_index(drop=True)


def load_productive_airr(path: str | Path) -> pd.DataFrame:
    """Load productive immunoglobulin amino-acid records from an AIRR TSV.

    Parameters
    ----------
    path : str | pathlib.Path
        IgBLAST-compatible AIRR rearrangement TSV.

    Returns
    -------
    pandas.DataFrame
        Productive IGH/IGK/IGL rows with a non-empty
        ``sequence_alignment_aa`` value.

    Raises
    ------
    ValueError
        If required AIRR columns are absent or no productive
        immunoglobulin sequences remain.
    """
    table = _read_productive_airr(path, _AIRR_COLUMNS)
    for column in _AIRR_COLUMNS:
        if column not in table:
            table[column] = ""
    return table[_AIRR_COLUMNS].fillna("")


def _pool(table: pd.DataFrame) -> str:
    return "*".join(table["sequence_alignment_aa"].astype(str))


def _load_pool(path: str | Path) -> str:
    return _pool(_read_productive_airr(path, ["sequence_alignment_aa"]))


def _match_type(peptide: str, resolved: str) -> str:
    if peptide == resolved:
        return "exact"
    if normalize_il(peptide) == normalize_il(resolved):
        return "I/L-equivalent"
    return "mass-equivalent"


def _write_record_matches(
    searcher: ExactPeptideSearcher,
    table: pd.DataFrame,
    path: Path,
    control_hits: dict[str, list[str]],
    *,
    has_controls: bool,
) -> tuple[Counter, Counter]:
    record_counts: Counter = Counter()
    occurrence_counts: Counter = Counter()
    columns = [*_MATCH_COLUMNS, "n_control_repertoires", "target_specific"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for record in table.itertuples(index=False):
            record_peptides: set[str] = set()
            for match in searcher.search(record.sequence_alignment_aa):
                writer.writerow(
                    {
                        "peptide": match.peptide,
                        "matched_sequence": match.resolved_seq,
                        "match_type": _match_type(match.peptide, match.resolved_seq),
                        "sequence_id": record.sequence_id,
                        "locus": record.locus,
                        "v_call": record.v_call,
                        "j_call": record.j_call,
                        "cdr3_aa": record.cdr3_aa,
                        "aa_start": match.start,
                        "aa_end": match.start + match.match_len,
                        "n_control_repertoires": len(control_hits[match.peptide]),
                        "target_specific": not control_hits[match.peptide] if has_controls else "",
                    }
                )
                occurrence_counts[match.peptide] += 1
                record_peptides.add(match.peptide)
            record_counts.update(record_peptides)
    return record_counts, occurrence_counts


def _shuffle_peptides(peptides: list[str], rng: np.random.Generator) -> dict[str, str]:
    return {peptide: "".join(rng.permutation(list(peptide))) for peptide in peptides}


def _count_null_batch(
    decoys: dict[str, str],
    draw_by_label: dict[str, int],
    target_pool: str,
    control_pools: list[str],
    counts: list[int],
) -> None:
    searcher = ExactPeptideSearcher(decoys)
    matched = searcher.matched_peptides(target_pool)
    if control_pools:
        matched -= set().union(*(searcher.matched_peptides(pool) for pool in control_pools))
    for label in matched:
        counts[draw_by_label[label]] += 1


def _null_counts(
    peptides: list[str],
    target_pool: str,
    control_pools: list[str],
    n_shuffles: int,
    rng: np.random.Generator,
) -> list[int]:
    counts = [0] * n_shuffles
    decoys: dict[str, str] = {}
    draw_by_label: dict[str, int] = {}
    variant_count = 0
    for draw in range(n_shuffles):
        for index, shuffled in enumerate(_shuffle_peptides(peptides, rng).values()):
            label = f"{draw}:{index}"
            query_variants = isobaric_variant_upper_bound(shuffled)
            if decoys and variant_count + query_variants > _MAX_NULL_VARIANTS:
                _count_null_batch(decoys, draw_by_label, target_pool, control_pools, counts)
                decoys.clear()
                draw_by_label.clear()
                variant_count = 0
            decoys[label] = shuffled
            draw_by_label[label] = draw
            variant_count += query_variants
    if decoys:
        _count_null_batch(decoys, draw_by_label, target_pool, control_pools, counts)
    return counts


def run_ig_control(  # noqa: PLR0913
    peptides: list[str],
    target_airr: str | Path,
    control_airrs: list[str | Path],
    out_dir: str | Path,
    *,
    n_shuffles: int = 200,
    seed: int = 12345,
) -> Path:
    """Map peptides to a target repertoire and estimate a shuffle-null control.

    The target and controls are searched with the same full mass-equivalence
    table as genomic Kaleidoscope matching. When controls are supplied, the
    observed statistic is the number of peptides found in the target repertoire
    and absent from every control repertoire. Without controls, it is the number
    found in the target. The empirical FDR is a run-level diagnostic rather than
    a per-peptide acceptance threshold.

    Parameters
    ----------
    peptides : list[str]
        Unique unmodified peptide sequences.
    target_airr : str | pathlib.Path
        AIRR TSV for the sample that produced the peptides.
    control_airrs : list[str | pathlib.Path]
        AIRR TSVs from other samples. An empty list disables sample-specificity
        classification but still runs the peptide-shuffle null.
    out_dir : str | pathlib.Path
        Directory for target matches, peptide summaries, and null tables.
    n_shuffles : int, optional
        Number of residue-composition-preserving peptide permutations.
    seed : int, optional
        Random seed for the null draws.

    Returns
    -------
    pathlib.Path
        The output directory.

    Raises
    ------
    ValueError
        If ``peptides`` is empty or ``n_shuffles`` is less than two.
    """
    if not peptides:
        raise ValueError("peptides must not be empty")
    if n_shuffles < 2:
        raise ValueError("n_shuffles must be at least 2")

    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = load_productive_airr(target_airr)
    target_pool = _pool(target)
    control_paths = list(dict.fromkeys(Path(path) for path in control_airrs))
    control_pools = [(path, _load_pool(path)) for path in control_paths]

    searcher = ExactPeptideSearcher(peptides)
    control_hits: dict[str, list[str]] = {peptide: [] for peptide in peptides}
    for path, pool in control_pools:
        for peptide in searcher.matched_peptides(pool):
            control_hits[peptide].append(str(path))
    record_counts, occurrence_counts = _write_record_matches(
        searcher,
        target,
        output / "ig_matches.tsv",
        control_hits,
        has_controls=bool(control_pools),
    )
    del target
    target_hits = set(occurrence_counts)

    summary = pd.DataFrame(
        [
            {
                "peptide": peptide,
                "target_match": peptide in target_hits,
                "n_target_records": record_counts[peptide],
                "n_target_occurrences": occurrence_counts[peptide],
                "n_control_repertoires": len(control_hits[peptide]),
                "target_specific": (peptide in target_hits and not control_hits[peptide]) if control_pools else pd.NA,
            }
            for peptide in peptides
        ]
    )
    control_rows = [
        {"peptide": peptide, "control_airr": path} for peptide, paths in control_hits.items() for path in paths
    ]

    observed = int(summary["target_specific"].fillna(value=False).sum()) if control_pools else len(target_hits)
    null_counts = np.asarray(
        _null_counts(
            peptides,
            target_pool,
            [pool for _path, pool in control_pools],
            n_shuffles,
            np.random.default_rng(seed),
        ),
        dtype=float,
    )
    draws = [{"draw": draw, "count": int(count)} for draw, count in enumerate(null_counts)]

    null_mean = float(null_counts.mean())
    null_summary = pd.DataFrame(
        [
            {
                "metric": "target_specific_peptides" if control_pools else "target_matched_peptides",
                "n_shuffles": n_shuffles,
                "observed": observed,
                "null_mean": null_mean,
                "null_sd": float(null_counts.std(ddof=1)),
                "null_min": int(null_counts.min()),
                "null_max": int(null_counts.max()),
                "empirical_fdr": min(1.0, null_mean / observed) if observed else float("nan"),
                "p_value": (int((null_counts >= observed).sum()) + 1) / (n_shuffles + 1),
            }
        ]
    )

    summary.to_csv(output / "ig_peptides.tsv", sep="\t", index=False)
    pd.DataFrame(control_rows, columns=["peptide", "control_airr"]).to_csv(
        output / "ig_control_hits.tsv", sep="\t", index=False
    )
    pd.DataFrame(draws).to_csv(output / "ig_null_draws.tsv", sep="\t", index=False)
    null_summary.to_csv(output / "ig_null_summary.tsv", sep="\t", index=False)
    logger.info(
        "IG control: {} target-matched peptides, {} observed {}, {} shuffle draws",
        len(target_hits),
        observed,
        null_summary.loc[0, "metric"],
        n_shuffles,
    )
    return output
