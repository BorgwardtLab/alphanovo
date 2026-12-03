"""Count accepted DDA scan transitions between reference and AlphaNovo-extended searches."""

from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from pyprojroot import here

from experiments.dda_reassignment.inputs import RunInputs, iter_runs
from experiments.dda_reassignment.switch_categories import CATEGORIES, classify_pair

app = typer.Typer()
# `primary` requires Probability >= 0.99; the Figure 5 observations contain only that set.
ACCEPTANCES = {
    "plasma": ("primary", "philosopher_only"),
    "gut": ("primary",),
    "mpnst": ("primary", "philosopher_only"),
}
TRANSITIONS = (
    "claimed_unassigned_an_only",
    "reassigned_to_an_only",
    "reassigned_to_ref",
    "retained_same_seq",
    "gained_ref",
    "lost_ref",
    "unassigned_both",
)
RATES = {
    "pct_an_only_from_unassigned": ("claimed_unassigned_an_only", "ext_an_only"),
    "pct_all_ms2_reassigned_total": ("reassigned_total", "native_ms2"),
    "pct_ref_reassigned_total": ("reassigned_total", "ref_accepted"),
    "pct_ref_lost": ("lost_ref", "ref_accepted"),
}


def classify_run(data: RunInputs) -> dict[str, int]:
    """Partition the union of accepted scans and its native complement into exclusive transitions.

    Switches to AlphaNovo-only peptides are also counted by their simplest chemical explanation.
    """
    ref, ext = data.reference, data.extended
    if ref["an_only"].any():
        raise ValueError(f"Reference search contains appended-only matches in {data.run}")
    paired = ref.merge(ext, on="scan", how="outer", validate="one_to_one", suffixes=("_ref", "_ext"), indicator=True)
    both = paired["_merge"].eq("both")
    gained = paired["_merge"].eq("right_only")
    appended = paired["an_only_ext"].isin([True])
    retained = both & paired["normalized_sequence_ref"].eq(paired["normalized_sequence_ext"])
    changed = both & ~retained
    switches = paired.loc[
        changed & appended,
        ["sequence_ref", "sequence_ext", "assigned_modifications_ref", "assigned_modifications_ext"],
    ]
    categories = Counter(
        classify_pair(sequence_ref, sequence_ext, mods_ref, mods_ext)
        for sequence_ref, sequence_ext, mods_ref, mods_ext in switches.itertuples(index=False, name=None)
    )
    counts = {
        "runs": 1,
        "native_ms2": data.native_ms2,
        "ref_accepted": len(ref),
        "ext_accepted": len(ext),
        "ext_an_only": int(ext["an_only"].sum()),
        "union_accepted": len(paired),
        "claimed_unassigned_an_only": int((gained & appended).sum()),
        "reassigned_to_an_only": len(switches),
        "reassigned_to_ref": int((changed & ~appended).sum()),
        "retained_same_seq": int(retained.sum()),
        "gained_ref": int((gained & ~appended).sum()),
        "lost_ref": int(paired["_merge"].eq("left_only").sum()),
        "unassigned_both": data.native_ms2 - len(paired),
        "retained_same_seq_an_only": int((retained & appended).sum()),
        "reassigned_total": int(changed.sum()),
    }
    for category in CATEGORIES:
        counts[f"reassigned_to_an_only_{category}"] = categories[category]
    verify_counts(counts, data.run)
    return counts


def verify_counts(counts: dict[str, int], population: str) -> None:
    """Check mutually exclusive transitions against independently counted margins."""
    margins = {
        "reassigned_total": ("reassigned_to_ref", "reassigned_to_an_only"),
        "ref_accepted": ("reassigned_total", "retained_same_seq", "lost_ref"),
        "ext_accepted": ("reassigned_total", "retained_same_seq", "claimed_unassigned_an_only", "gained_ref"),
        "ext_an_only": ("claimed_unassigned_an_only", "reassigned_to_an_only", "retained_same_seq_an_only"),
        "union_accepted": TRANSITIONS[:-1],
        "native_ms2": TRANSITIONS,
    }
    for margin, components in margins.items():
        values = {key: counts[key] for key in components}
        if min(values.values()) < 0 or sum(values.values()) != counts[margin]:
            raise ValueError(f"{population}: {margin}={counts[margin]} is inconsistent with {values}")


def summarize(runs: Iterable[RunInputs], population: str) -> dict[str, int | float]:
    """Pool acquisition counts by addition and derive the cohort rates."""
    total: Counter[str] = Counter()
    for run in runs:
        total.update(classify_run(run))
    verify_counts(total, population)
    rates = {label: 100 * total[numerator] / total[denominator] for label, (numerator, denominator) in RATES.items()}
    return {**total, **rates}


@app.command()
def analyze(
    config: Path = here() / "experiments/dda_reassignment/config.yaml",
    output: Path = here() / "output/dda_reassignment/summary.tsv",
) -> None:
    """Write cohort transition counts and rates for each application and acceptance rule."""
    rows = []
    for application, acceptances in ACCEPTANCES.items():
        for acceptance in acceptances:
            logger.info("Comparing {} scans ({})", application, acceptance)
            runs = iter_runs(application, config, probability_cutoff=acceptance == "primary")
            rows.append({"application": application, "acceptance": acceptance, **summarize(runs, application)})
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, sep="\t", index=False)


if __name__ == "__main__":
    app()
