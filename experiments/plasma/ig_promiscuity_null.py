"""Measure how often a repertoire explains a peptide by chance, per resolved length.

The IG origin says a peptide is antibody protein because some donor's repertoire spells it. A
repertoire is a few million variations on a few dozen V and J frameworks, so that statement is only
worth something if a peptide of the same length and composition does *not* land in a repertoire
routinely. This measures the background directly. Every observed peptide is redrawn as
composition-preserving randomized peptides, and both groups are tested against the same 18
repertoires.

Two rates are reported per resolved length:

``match_rate``
    Fraction found in at least one repertoire.
``promiscuity_rate``
    Among matches, the fraction found in more than one repertoire.

Both groups use exact match on the I/L-collapsed repertoire. Randomized peptides carry no
``sequence_with_bags`` pattern or modified spelling, so applying the unresolved-region and
mass-equivalent matches only to observed peptides would compare different relations.

Resolved length is reported explicitly because shorter peptides have more places to land. The
configured minimum resolved residues is read from this curve.

Usage
-----
```bash
uv run --frozen python -m experiments.plasma.ig_promiscuity_null run \\
  --search-dir $COHORT/combined_search_diann \\
  --ig-manifest $DATA/plasma_ig_fasta/ig_fasta_manifest.tsv \\
  --predictions-dir $PREDICTIONS \\
  --out-dir $COHORT/ig_promiscuity_null
```
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger

from experiments.plasma.fasta_match import anchored_positions, queries_for
from experiments.plasma.personal_origins import (
    MIN_SCORE,
    Q_VALUE_MAX,
    SEPARATOR,
    build_automaton,
    read_identifications,
    read_protein_fasta,
)
from experiments.plasma.plasma_config import MIN_RESOLVED_RESIDUES, N_DONORS

app = typer.Typer(add_completion=False)


@app.callback()
def _main() -> None:
    """Repertoire match rates for observed peptides and randomized peptides."""


# The curve starts below the configured minimum so the randomized-peptide rate shows the boundary.
LENGTH_MIN = 7
# Lengths above this are pooled into one bucket: each is thinly populated and they all sit at the
# same near-zero null rate, so splitting them reports noise rather than a trend.
LENGTH_MAX = 14
REPLICATES = 10
SEED = 12_345


def scramble(peptide: str, rng: np.random.Generator) -> str:
    """Randomize the peptide's residue order while preserving its composition.

    The randomized peptide differs only in residue order, which is what an exact match reads.

    Parameters
    ----------
    peptide : str
        The peptide to redraw.
    rng : numpy.random.Generator
        Source of the permutation.

    Returns
    -------
    str
        A permutation of ``peptide``. Equal to it only when no other permutation exists, which is
        the case for a single-residue run such as ``AAAA``.
    """
    assert peptide, "an empty peptide has nothing to scramble"
    residues = np.frombuffer(peptide.encode("ascii"), dtype=np.uint8)
    if len(set(peptide)) == 1:
        return peptide
    for _ in range(16):
        drawn = rng.permutation(residues).tobytes().decode("ascii")
        if drawn != peptide:
            return drawn
    return peptide


def draw_decoys(peptides: dict[str, int], replicates: int, rng: np.random.Generator) -> dict[str, int]:
    """Return randomized peptides keyed by the observed peptide's resolved length.

    A randomized peptide that spells an observed peptide is dropped because it belongs to the
    observed group.

    Parameters
    ----------
    peptides : dict[str, int]
        Queried peptide to its resolved length.
    replicates : int
        Randomized peptides drawn per observed peptide.
    rng : numpy.random.Generator
        Source of the permutations.

    Returns
    -------
    dict[str, int]
        Randomized peptide to the resolved length of its observed peptide.
    """
    assert replicates > 0, "at least one randomized peptide is required"
    decoys: dict[str, int] = {}
    for peptide, length in peptides.items():
        for _ in range(replicates):
            drawn = scramble(peptide, rng)
            if drawn in peptides or drawn == peptide:
                continue
            decoys[drawn] = length
    logger.info("drew {:,} distinct randomized peptides for {:,} observed peptides", len(decoys), len(peptides))
    return decoys


def donors_per_string(strings: list[str], repertoire_paths: dict[str, Path]) -> Counter:
    """Count, for every string, how many donor repertoires contain it.

    One automaton over both randomized and observed peptides scans one repertoire at a time, so
    memory holds only the current donor's joined protein sequences.

    Parameters
    ----------
    strings : list[str]
        Every string to look for.
    repertoire_paths : dict[str, pathlib.Path]
        Donor to repertoire FASTA.

    Returns
    -------
    collections.Counter
        String to the number of donors whose repertoire contains it. Strings found in no repertoire
        are absent rather than zero.
    """
    assert strings, "an automaton over no string would find nothing"
    assert repertoire_paths, "a match count over no repertoire is undefined"
    automaton = build_automaton(strings)
    counts: Counter = Counter()
    for donor, path in repertoire_paths.items():
        text = SEPARATOR.join(read_protein_fasta(path))
        found = {hit for _, hit in automaton.iter(text)}
        counts.update(found)
        logger.info("{}: {:,} of {:,} strings present", donor, len(found), len(strings))
    return counts


def bucket(length: int) -> int:
    """Return the length bucket a peptide of ``length`` resolved residues belongs to."""
    return min(length, LENGTH_MAX)


def arm_rates(lengths: dict[str, int], counts: Counter, label: str) -> pd.DataFrame:
    """Summarise one condition: how often a string matched, and how widely.

    Parameters
    ----------
    lengths : dict[str, int]
        String to the resolved length it stands for.
    counts : collections.Counter
        String to the number of donor repertoires containing it.
    label : str
        ``observed`` or ``null``, carried into the frame.

    Returns
    -------
    pandas.DataFrame
        One row per length bucket with the counted strings, the match rate, the promiscuity rate
        among matched strings, and the mean donor count of the matched ones.
    """
    rows = []
    for length in sorted({bucket(value) for value in lengths.values()}):
        members = [string for string, value in lengths.items() if bucket(value) == length]
        donors = np.array([counts.get(string, 0) for string in members])
        matched = donors > 0
        rows.append(
            {
                "arm": label,
                "anchored_positions": length,
                "strings": len(members),
                "matched": int(matched.sum()),
                "match_rate": float(matched.mean()),
                "promiscuous": int((donors > 1).sum()),
                "promiscuity_rate": float((donors[matched] > 1).mean()) if matched.any() else float("nan"),
                "mean_donors_when_matched": float(donors[matched].mean()) if matched.any() else float("nan"),
            }
        )
    return pd.DataFrame(rows)


@app.command("run")
def run_cmd(  # noqa: PLR0913 - one option per input path and threshold; a bundle would hide them
    search_dir: Path = typer.Option(..., help="DIA-NN output directory with per-run Parquet."),
    ig_manifest: Path = typer.Option(..., help="ig_fasta_manifest.tsv from airr_to_fasta."),
    predictions_dir: Path = typer.Option(..., help="Directory of the *_predictions.csv the FASTA was built from."),
    out_dir: Path = typer.Option(..., help="Destination directory."),
    q_max: float = typer.Option(Q_VALUE_MAX, help="Run-level q-value cutoff."),
    min_score: float = typer.Option(MIN_SCORE, help="Minimum prediction score."),
    replicates: int = typer.Option(REPLICATES, min=1, help="Randomized peptides drawn per observed peptide."),
    seed: int = typer.Option(SEED, help="RNG seed for randomized peptides."),
) -> None:
    """Measure repertoire match rates for observed peptides and randomized peptides."""
    identifications = read_identifications(search_dir, q_max)
    accepted = set(identifications["peptide"])
    # Include lengths below the analysis minimum so the curve shows the excluded observations.
    queries = queries_for(accepted, predictions_dir, min_score, minimum_resolved_residues=LENGTH_MIN)
    lengths = {
        peptide: anchored_positions(peptide, queries.bags.get(peptide))
        for peptide in queries.peptides
        if anchored_positions(peptide, queries.bags.get(peptide)) >= LENGTH_MIN
    }
    logger.info("{:,} queried peptides resolve at least {} residues", len(lengths), LENGTH_MIN)

    rng = np.random.default_rng(seed)
    decoys = draw_decoys(lengths, replicates, rng)

    manifest = pd.read_csv(ig_manifest, sep="\t")
    assert len(manifest) == N_DONORS, f"{ig_manifest} lists {len(manifest)} donors"
    repertoire_paths = {row.donor: Path(row.ig_fasta) for row in manifest.itertuples()}

    counts = donors_per_string([*lengths, *decoys], repertoire_paths)
    observed = arm_rates(lengths, counts, "observed")
    randomized = arm_rates(decoys, counts, "randomized")
    table = pd.concat([observed, randomized], ignore_index=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "promiscuity_by_length.tsv", sep="\t", index=False)

    at_minimum = {
        group: frame.loc[frame["anchored_positions"] >= MIN_RESOLVED_RESIDUES]
        for group, frame in (("observed", observed), ("randomized", randomized))
    }
    summary = {
        "search_dir": str(search_dir),
        "predictions_dir": str(predictions_dir),
        "q_max": q_max,
        "min_score": min_score,
        "minimum_resolved_residues": MIN_RESOLVED_RESIDUES,
        "length_min_reported": LENGTH_MIN,
        "replicates": replicates,
        "seed": seed,
        "layers": ["exact"],
        "peptides": len(lengths),
        "randomized_peptides": len(decoys),
        "at_minimum": {
            group: {
                "strings": int(frame["strings"].sum()),
                "matched": int(frame["matched"].sum()),
                "match_rate": float(frame["matched"].sum() / frame["strings"].sum()),
                "promiscuity_rate": float(frame["promiscuous"].sum() / frame["matched"].sum())
                if frame["matched"].sum()
                else float("nan"),
            }
            for group, frame in at_minimum.items()
        },
    }
    (out_dir / "promiscuity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("promiscuity by length:\n{}", table.to_string(index=False))
    logger.info(
        "at the minimum of {} resolved residues: observed-peptide match {:.3%} promiscuity {:.3%}; "
        "randomized-peptide match {:.3%} promiscuity {:.3%}",
        MIN_RESOLVED_RESIDUES,
        summary["at_minimum"]["observed"]["match_rate"],
        summary["at_minimum"]["observed"]["promiscuity_rate"],
        summary["at_minimum"]["randomized"]["match_rate"],
        summary["at_minimum"]["randomized"]["promiscuity_rate"],
    )


if __name__ == "__main__":
    app()
