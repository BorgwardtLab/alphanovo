#!/usr/bin/env python
# ruff: noqa: E402
from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from glob import glob
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import alphanovo

LOCAL_ALPHANOVO_PATH = PROJECT_ROOT / "alphanovo"
if str(LOCAL_ALPHANOVO_PATH) not in alphanovo.__path__:
    alphanovo.__path__.insert(0, str(LOCAL_ALPHANOVO_PATH))

from alphanovo.utils.collapse_substring_peptides import map_substrings_to_superstrings
from alphanovo.utils.fasta_mapping import peptide_search

PREDICTION_COLUMNS = ["peptide_prediction_detokenized_unmodified", "score"]


def normalize_il_agnostic(sequence: str) -> str:
    return sequence.strip().upper().replace("L", "I")


def _resolve_prediction_paths(patterns: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        if any(ch in pattern for ch in "*?[]"):
            expanded_iter = glob(pattern)
        else:
            expanded_iter = [pattern]
        expanded = [Path(p) for p in expanded_iter]
        if not expanded:
            print(f"[warn] Pattern produced no files: {pattern}", file=sys.stderr)
        for path in expanded:
            if path.is_file():
                resolved = path.resolve()
                if resolved not in seen:
                    paths.append(resolved)
                    seen.add(resolved)
            else:
                print(f"[warn] Ignoring non-file path: {path}", file=sys.stderr)
    return paths


def _load_filtered_peptides(path: Path, min_score: float) -> tuple[list[str], int, int]:
    df = pd.read_csv(path, usecols=PREDICTION_COLUMNS)
    df = df.dropna(subset=PREDICTION_COLUMNS)

    total = len(df)
    df = df[df["score"] >= min_score]
    passed = len(df)

    peptides = df["peptide_prediction_detokenized_unmodified"].astype(str).str.strip().str.upper().tolist()
    return peptides, total, passed


def _append_to_fasta(input_fasta: Path, output_fasta: Path, peptides: list[str]) -> None:
    input_text = input_fasta.read_text(encoding="utf-8")
    if peptides and not input_text.endswith("\n"):
        input_text += "\n"

    with output_fasta.open("w", encoding="utf-8") as handle:
        handle.write(input_text)
        for idx, peptide in enumerate(peptides, start=1):
            handle.write(f">alphanovo_peptide_{idx}\n{peptide}\n")


def build_summary_line(label: str, total: int, passed: int) -> str:
    return f"- {label}: total={total:,} | score_pass={passed:,}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Filter high-confidence peptides, collapse substrings, and append novel sequences to a FASTA."
    )
    parser.add_argument(
        "--predictions",
        nargs="+",
        required=True,
        help="Paths or glob patterns to predictions.csv files.",
    )
    parser.add_argument(
        "--fasta",
        required=True,
        help="Reference FASTA file to extend.",
    )
    parser.add_argument(
        "--output-fasta",
        required=True,
        help="Destination FASTA file with appended peptides.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        required=True,
        help="Minimum prediction score to consider.",
    )

    args = parser.parse_args(argv)

    prediction_paths = _resolve_prediction_paths(args.predictions)
    if not prediction_paths:
        print("No prediction files found. Aborting.", file=sys.stderr)
        return 1

    fasta_path = Path(args.fasta).resolve()
    if not fasta_path.is_file():
        print(f"FASTA file not found: {fasta_path}", file=sys.stderr)
        return 1

    output_fasta = Path(args.output_fasta).resolve()

    aggregated_peptides: list[str] = []
    summary_entries: list[str] = []
    total_rows = 0
    total_passed = 0

    for path in prediction_paths:
        peptides, rows, passed = _load_filtered_peptides(path, args.min_score)
        aggregated_peptides.extend(peptides)
        summary_entries.append(build_summary_line(path.name, rows, passed))
        total_rows += rows
        total_passed += passed

    aggregated_peptides = [pep for pep in aggregated_peptides if pep]

    if not aggregated_peptides:
        print("No peptides passed the score filter; FASTA remains unchanged.", file=sys.stderr)
        _append_to_fasta(fasta_path, output_fasta, [])
        print("Summary:")
        print("\n".join(summary_entries))
        print(
            f"Overall: total={total_rows:,} | score_pass={total_passed:,} | unique_after_score=0 | "
            "collapsed=0 | existing_in_fasta=0 | appended=0"
        )
        return 0

    representative_map = map_substrings_to_superstrings(aggregated_peptides)
    collapsed_peptides: list[str] = []
    seen_representatives: set[str] = set()
    for peptide in aggregated_peptides:
        key = peptide.strip().upper()
        representative = representative_map.get(key, key)
        if representative not in seen_representatives:
            collapsed_peptides.append(representative)
            seen_representatives.add(representative)

    not_found, _, _ = peptide_search(collapsed_peptides, fasta_path, normalizer=normalize_il_agnostic)
    novel_peptides = [peptide for peptide in collapsed_peptides if peptide in not_found]

    _append_to_fasta(fasta_path, output_fasta, novel_peptides)

    collapsed_count = len(collapsed_peptides)
    appended_count = len(novel_peptides)
    existing_count = collapsed_count - appended_count
    unique_input_peptides = len({normalize_il_agnostic(pep) for pep in aggregated_peptides})

    print("Summary:")
    for line in summary_entries:
        print(line)
    print(
        f"Overall: total={total_rows:,} | score_pass={total_passed:,} | unique_after_score={unique_input_peptides:,} | "
        f"collapsed={collapsed_count:,} | "
        f"existing_in_fasta={existing_count:,} | appended={appended_count:,}"
    )
    print(f"Wrote augmented FASTA to {output_fasta}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
