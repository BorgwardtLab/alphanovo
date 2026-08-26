"""Measure how often a repertoire explains a peptide by chance, per resolved length.

The IG origin says a peptide is antibody protein because some donor's repertoire spells it. A
repertoire is a few million variations on a few dozen V and J frameworks, so that statement is only
worth something if a peptide of the same length and composition does *not* land in a repertoire
routinely. This measures that background rate directly: every queried peptide is redrawn as a
composition-preserving scramble, and both arms are asked the same question against the same 18
repertoires.

Two numbers come out of it, per resolved length:

- the **match rate**, how often a peptide lands in at least one repertoire, and
- the **promiscuity rate**, how often a peptide that landed anywhere landed in more than one donor.

Both matter and they fail in opposite directions. A high null match rate says the origin itself is
chance. A high null promiscuity rate says the origin may hold while *donor-specific* does not, which
is what the private-IG claim rests on.

The null is drawn per length, and the arms are compared within a length, because both rates rise
steeply as peptides get shorter: a shorter string has more places to land. Reporting one pooled
number would hide exactly the effect the resolved-residue floor exists to control, and the floor is
chosen off this curve rather than assumed.

Both arms are matched by exact substring on the I/L-collapsed repertoire, not by the full relation.
A scramble carries no bag pattern and no modified spelling, so the anchor-bag and mass-equivalent
layers have nothing to ask of it; running them on the observed arm alone would compare a wide
relation against a narrow one. The measured rate is therefore the exact layer's, and the two wider
layers can only raise both arms.

Usage
-----
```bash
uv run --frozen python experiments/plasma/ig_promiscuity_null.py run \\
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
from fasta_match import MIN_RESOLVED_LENGTH, queries_for, resolved_length
from loguru import logger
from personal_origins import (
    MIN_SCORE,
    Q_VALUE_MAX,
    SEPARATOR,
    build_automaton,
    read_identifications,
    read_protein_fasta,
)

app = typer.Typer(add_completion=False)


@app.callback()
def _main() -> None:
    """Repertoire match and promiscuity rates against a composition-preserving null."""


# The curve is reported from here up. Below seven residues a scramble matches so often that the
# rate stops discriminating, and the arms are indistinguishable rather than merely close.
LENGTH_MIN = 7
# Lengths above this are pooled into one bucket: each is thinly populated and they all sit at the
# same near-zero null rate, so splitting them reports noise rather than a trend.
LENGTH_MAX = 14
REPLICATES = 10
SEED = 12_345
DONORS_EXPECTED = 18


def scramble(peptide: str, rng: np.random.Generator) -> str:
    """Return the peptide's residues in a new order.

    Length and composition are preserved, so the scramble is drawn from the same residue pool the
    real peptide is: what changes is only the order, which is the part a repertoire match reads.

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
    """Return scrambled counterparts of every peptide, keyed by their resolved length.

    A scramble that spells a real queried peptide is dropped: it would be scored as a decoy while
    being an observation, which is the one way this null can flatter itself.

    Parameters
    ----------
    peptides : dict[str, int]
        Queried peptide to its resolved length.
    replicates : int
        Scrambles drawn per peptide.
    rng : numpy.random.Generator
        Source of the permutations.

    Returns
    -------
    dict[str, int]
        Decoy string to the resolved length of the peptide it was drawn from.
    """
    assert replicates > 0, "a null with no replicate measures nothing"
    decoys: dict[str, int] = {}
    for peptide, length in peptides.items():
        for _ in range(replicates):
            drawn = scramble(peptide, rng)
            if drawn in peptides or drawn == peptide:
                continue
            decoys[drawn] = length
    logger.info("drew {:,} distinct decoys for {:,} peptides", len(decoys), len(peptides))
    return decoys


def donors_per_string(strings: list[str], repertoires: dict[str, str]) -> Counter:
    """Count, for every string, how many donor repertoires contain it.

    One automaton over both arms and one scan per repertoire: the repertoires are the expensive
    side, so a replicate costs another string rather than another pass over a gigabyte of protein.

    Parameters
    ----------
    strings : list[str]
        Every string to look for, both arms together.
    repertoires : dict[str, str]
        Donor to their repertoire as one separator-joined, I/L-collapsed text.

    Returns
    -------
    collections.Counter
        String to the number of donors whose repertoire contains it. Strings found in no repertoire
        are absent rather than zero.
    """
    assert strings, "an automaton over no string would find nothing"
    assert repertoires, "a match count over no repertoire is undefined"
    automaton = build_automaton(strings)
    counts: Counter = Counter()
    for donor, text in repertoires.items():
        found = {hit for _, hit in automaton.iter(text)}
        counts.update(found)
        logger.info("{}: {:,} of {:,} strings present", donor, len(found), len(strings))
    return counts


def bucket(length: int) -> int:
    """Return the length bucket a peptide of ``length`` resolved residues belongs to."""
    return min(length, LENGTH_MAX)


def arm_rates(lengths: dict[str, int], counts: Counter, label: str) -> pd.DataFrame:
    """Summarise one arm: how often a string matched, and how widely.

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
                "resolved_length": length,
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
    min_score: float = typer.Option(MIN_SCORE, help="Prediction score floor."),
    replicates: int = typer.Option(REPLICATES, min=1, help="Scrambles drawn per peptide."),
    seed: int = typer.Option(SEED, help="RNG seed for the scrambles."),
) -> None:
    """Measure the repertoire match and promiscuity rates against a composition-preserving null."""
    identifications = read_identifications(search_dir, q_max)
    accepted = set(identifications["peptide"])
    # Below the analysis floor as well, because the curve the floor is chosen from has to show the
    # lengths the floor excludes.
    queries = queries_for(accepted, predictions_dir, min_score, min_resolved=LENGTH_MIN)
    lengths = {
        peptide: resolved_length(peptide, queries.bags.get(peptide))
        for peptide in queries.peptides
        if resolved_length(peptide, queries.bags.get(peptide)) >= LENGTH_MIN
    }
    logger.info("{:,} queried peptides resolve at least {} residues", len(lengths), LENGTH_MIN)

    rng = np.random.default_rng(seed)
    decoys = draw_decoys(lengths, replicates, rng)

    manifest = pd.read_csv(ig_manifest, sep="\t")
    assert len(manifest) == DONORS_EXPECTED, f"{ig_manifest} lists {len(manifest)} donors"
    repertoires = {row.donor: SEPARATOR.join(read_protein_fasta(Path(row.ig_fasta))) for row in manifest.itertuples()}

    counts = donors_per_string([*lengths, *decoys], repertoires)
    observed = arm_rates(lengths, counts, "observed")
    null = arm_rates(decoys, counts, "null")
    table = pd.concat([observed, null], ignore_index=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "promiscuity_by_length.tsv", sep="\t", index=False)

    at_floor = {
        arm: frame.loc[frame["resolved_length"] >= MIN_RESOLVED_LENGTH]
        for arm, frame in (("observed", observed), ("null", null))
    }
    summary = {
        "search_dir": str(search_dir),
        "predictions_dir": str(predictions_dir),
        "q_max": q_max,
        "min_score": min_score,
        "min_resolved_length": MIN_RESOLVED_LENGTH,
        "length_min_reported": LENGTH_MIN,
        "replicates": replicates,
        "seed": seed,
        "layers": ["exact"],
        "peptides": len(lengths),
        "decoys": len(decoys),
        "at_floor": {
            arm: {
                "strings": int(frame["strings"].sum()),
                "matched": int(frame["matched"].sum()),
                "match_rate": float(frame["matched"].sum() / frame["strings"].sum()),
                "promiscuity_rate": float(frame["promiscuous"].sum() / frame["matched"].sum())
                if frame["matched"].sum()
                else float("nan"),
            }
            for arm, frame in at_floor.items()
        },
    }
    (out_dir / "promiscuity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("promiscuity by length:\n{}", table.to_string(index=False))
    logger.info(
        "at the {}-residue floor: observed match {:.3%} promiscuity {:.3%}; null match {:.3%} promiscuity {:.3%}",
        MIN_RESOLVED_LENGTH,
        summary["at_floor"]["observed"]["match_rate"],
        summary["at_floor"]["observed"]["promiscuity_rate"],
        summary["at_floor"]["null"]["match_rate"],
        summary["at_floor"]["null"]["promiscuity_rate"],
    )


if __name__ == "__main__":
    app()
