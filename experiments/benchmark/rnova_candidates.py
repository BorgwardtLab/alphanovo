"""Retain RNoVA's recognized named residues at the discovery/decoder boundary."""

import csv
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import typer

from experiments.benchmark.rnova_cache import _sha256, _write_json_atomic

app = typer.Typer(add_completion=False)
_NAMED_RESIDUE = re.compile(r"[A-Z](?:\|(?:UniMod:\d+)?){1,3}")


def _observed_named_residues(sequences: Iterable[str]) -> Counter[str]:
    return Counter(
        match.group()
        for sequence in sequences
        for match in _NAMED_RESIDUE.finditer(sequence)
        if "UniMod:" in match.group()
    )


def build_candidates(
    existing_candidates: list[str],
    filled_sequences: Iterable[str],
    supported_named_residues: set[str],
) -> list[str]:
    """Append supported named residues observed during discovery.

    Parameters
    ----------
    existing_candidates : list[str]
        The unchanged author-defined base vocabulary and numeric top-k tokens.
    filled_sequences : iterable of str
        Stage-four filled sequences, never benchmark reference annotations.
    supported_named_residues : set[str]
        Exact residue keys from the pinned SeqFiller formula table.

    Returns
    -------
    list[str]
        Existing tokens followed by sorted, previously absent named residues.

    Raises
    ------
    ValueError
        If a discovered named token is unsupported, the input has duplicate or
        empty tokens, or the vocabulary exceeds SeqFiller's knapsack capacity.
    """
    if not existing_candidates or any(not token for token in existing_candidates):
        raise ValueError("existing candidates must contain nonempty tokens")
    if len(set(existing_candidates)) != len(existing_candidates):
        raise ValueError("existing candidates contain duplicate tokens")
    observed = _observed_named_residues(filled_sequences)
    unsupported = set(observed) - supported_named_residues
    if unsupported:
        raise ValueError(f"unsupported named residues: {sorted(unsupported)}")
    candidates = [*existing_candidates, *sorted(set(observed) - set(existing_candidates))]
    if len(candidates) > 64:
        raise ValueError("candidate vocabulary exceeds SeqFiller's capacity of 64")
    return candidates


@app.command()
def assemble(
    existing: str,
    filled: Path,
    formula: Path,
    output: Path,
    evidence: Path,
) -> None:
    """Write the retained candidate vocabulary and its discovery evidence."""
    with filled.open(newline="") as handle:
        rows = csv.DictReader(handle)
        if rows.fieldnames is None or "filled_sequence" not in rows.fieldnames:
            raise ValueError("discovery CSV is missing filled_sequence")
        observed: Counter[str] = Counter()
        discovery_rows = 0
        for row in rows:
            discovery_rows += 1
            observed.update(_observed_named_residues([row["filled_sequence"]]))
    with formula.open(newline="") as handle:
        supported = {row["PTM_AA"] for row in csv.DictReader(handle)}
    base = existing.rstrip(";").split(";")
    candidates = build_candidates(base, observed, supported)
    output.write_text(";".join(candidates) + "\n")
    _write_json_atomic(
        evidence,
        {
            "policy": "retain_observed_named_residues",
            "existing_candidates": base,
            "added_candidates": candidates[len(base) :],
            "observed_named_residue_counts": dict(sorted(observed.items())),
            "discovery_rows": discovery_rows,
            "filled_sha256": _sha256(filled),
            "formula_sha256": _sha256(formula),
            "candidate_sha256": _sha256(output),
        },
    )
    typer.echo(f"retained named candidates: {candidates[len(base) :]}")


if __name__ == "__main__":
    app()
