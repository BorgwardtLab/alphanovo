"""Describe preparation regimes from the retained reference PSMs."""

import random
from collections import Counter
from pathlib import Path

import pandas as pd
import typer

from alphanovo.peptides import reference_residue_masses
from alphanovo.utils.logging import configure_logging
from experiments.benchmark.evaluation import ENTRY_KEYS

# Adapted from alphanovo_baselines.digest_profile.analyse_digest_profile; use
# complete prepared labels instead of reading reference MGFs:
# https://github.com/BorgwardtLab/alphanovo_baselines/blob/014bbe927ad166b822b160fde9767f8013d5f776/integration/experiments/benchmark/digest_profile.py
MOD_DELTAS = (
    ("Phospho", 79.96633),
    ("Carbamidomethyl", 57.02146),
    ("Oxidation", 15.99491),
    ("Acetyl", 42.01057),
    ("Deamidation", 0.98402),
    ("Pyro-Glu (E)", -18.01056),
    ("Pyro-Glu (Q)", -17.02655),
)
MOD_TOL = 0.01


def _modification(delta: float) -> str | None:
    if abs(delta) < MOD_TOL:
        return None
    return next((name for name, mass in MOD_DELTAS if abs(delta - mass) <= MOD_TOL), "Other")


def build_digest_profile(reference: pd.DataFrame, *, sample: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Summarize PTMs and terminal residues for sampled prepared PSMs.

    Parameters
    ----------
    reference : pandas.DataFrame
        Prepared references for one benchmark, with complete peptide labels.
    sample : int, optional
        Maximum PSMs reservoir-sampled per species, in prepared input order.
    seed : int, optional
        Independent reservoir seed used for every species.

    Returns
    -------
    pandas.DataFrame
        Per-species category counts, fractions and sampled PSM denominators.
        A PSM with several modification classes contributes to each class.
    """
    assert sample > 0
    assert not reference.empty
    assert reference.dataset.eq(reference.dataset.iloc[0]).all()
    assert not reference.duplicated(ENTRY_KEYS).any()
    records = []
    for species, entries in reference.groupby("species", sort=False):
        rng = random.Random(seed)  # noqa: S311 - reproduce the scientific reservoir sample
        reservoir = []
        for index, label in enumerate(entries[["sequence", "mods", "mod_sites"]].itertuples(index=False, name=None)):
            if len(reservoir) < sample:
                reservoir.append(label)
            elif (slot := rng.randint(0, index)) < sample:
                reservoir[slot] = label
        modifications, terminals = Counter(), Counter()
        for sequence, mods, sites in reservoir:
            masses = reference_residue_masses(sequence, mods, sites)
            deltas = masses - reference_residue_masses(sequence)
            categories = {name for delta in deltas if (name := _modification(float(delta))) is not None}
            modifications.update(sorted(categories) or ["Unmodified"])
            terminals[sequence[-1]] += 1
        count = len(reservoir)
        assert sum(terminals.values()) == min(sample, len(entries))
        for kind, categories in [("ptm", modifications), ("cterm", terminals)]:
            records.extend(
                {
                    "species": species,
                    "kind": kind,
                    "label": label,
                    "fraction": value / count,
                    "count": value,
                    "n_psms": count,
                }
                for label, value in categories.most_common()
            )
    return pd.DataFrame(records)


def main(references: Path, output: Path, sample: int = 5000, seed: int = 0) -> None:
    """Save the digest profile consumed by the species figure.

    Parameters
    ----------
    references : pathlib.Path
        Prepared reference Parquet for the selected benchmark.
    output : pathlib.Path
        Destination CSV.
    sample : int, optional
        Maximum sampled PSM count per species.
    seed : int, optional
        Reservoir-sampling seed.
    """
    configure_logging(output.with_suffix(".log"))
    profile = build_digest_profile(pd.read_parquet(references), sample=sample, seed=seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    profile.to_csv(output, index=False)


if __name__ == "__main__":
    typer.run(main)
