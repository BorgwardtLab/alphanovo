"""Describe no-floor bag-search outcomes by spectrum-resolved peptide positions.

This experiment consumes the deterministic no-floor pattern table and the completed real and
shuffled microbial catalogue searches. It reports distinct-pattern hit rates. It is not an
FDR estimate, threshold optimization, or held-out validation.
"""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger

from experiments.metaproteomics_explorations.cli import (
    DEFAULT_OUTPUT_ROOT,
    _bag_dir,
    _bag_pattern_genomes,
    _pattern_digest,
)

plt.switch_backend("Agg")
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["svg.fonttype"] = "none"

app = typer.Typer(add_completion=False, help=__doc__)

OPERATING_POINT = "#4c78a8"
OTHER_BIN = "#b9c2cc"
REAL_CATALOGUE = "#4c78a8"
SHUFFLED_CATALOGUE = "#e45756"
BAG_LOCATIONS = ("n_terminal", "c_terminal", "internal", "whole_peptide")
BAG_LABELS = ("N-terminal", "C-terminal", "Internal", "Whole peptide")


def _load_pattern_table(output_root: Path) -> pd.DataFrame:
    """Load the manifest-backed no-floor population, rejecting stale table metadata."""
    _pattern_digest(output_root)
    path = _bag_dir(output_root) / "pattern_manifest.csv"
    table = pd.read_csv(path)
    required = {
        "pattern",
        "normalized_peptides",
        "normalized_peptide_count",
        "resolved_position_count",
        "run_occurrence_count",
        "bag_count",
        "bag_location_categories",
    }
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if table["pattern"].duplicated().any():
        raise ValueError(f"{path}: pattern rows must be unique")
    return table


def _evidence_table(
    patterns: pd.DataFrame,
    target: set[str],
    decoy: set[str],
    report_through: int = 0,
) -> pd.DataFrame:
    """Count distinct offered and hit patterns in every resolved-position bin."""
    pattern = patterns["pattern"].astype(str)
    offered = set(pattern)
    unknown_target = target - offered
    unknown_decoy = decoy - offered
    if unknown_target or unknown_decoy:
        raise ValueError(
            "catalogue hit outputs contain patterns absent from the no-floor manifest: "
            f"target={sorted(unknown_target)[:3]}, decoy={sorted(unknown_decoy)[:3]}"
        )
    maximum_observed = int(patterns["resolved_position_count"].max()) if len(patterns) else 0
    bins = pd.RangeIndex(max(maximum_observed, report_through) + 1)
    # Every count below is over distinct patterns, so a pattern repeated inside its bin must
    # not inflate that bin: one row per (bin, pattern) pair, then one sum per bin.
    distinct = pd.DataFrame(
        {
            "resolved_position_count": patterns["resolved_position_count"].astype(int),
            "pattern": pattern,
        }
    ).drop_duplicates()
    distinct["offered_patterns"] = 1
    distinct["real_catalogue_hit_patterns"] = distinct["pattern"].isin(target).astype(int)
    distinct["shuffled_catalogue_hit_patterns"] = distinct["pattern"].isin(decoy).astype(int)
    counts = (
        distinct.drop(columns="pattern").groupby("resolved_position_count", sort=True).sum().reindex(bins, fill_value=0)
    )
    denominator = counts["offered_patterns"]
    real_hits = counts["real_catalogue_hit_patterns"]
    shuffled_hits = counts["shuffled_catalogue_hit_patterns"]
    return pd.DataFrame(
        {
            "resolved_position_count": bins,
            "offered_patterns": denominator.to_numpy(),
            "real_catalogue_hit_patterns": real_hits.to_numpy(),
            "real_catalogue_hit_rate": (real_hits / denominator).where(denominator.gt(0)).to_numpy(),
            "shuffled_catalogue_hit_patterns": shuffled_hits.to_numpy(),
            "shuffled_catalogue_hit_rate": (shuffled_hits / denominator).where(denominator.gt(0)).to_numpy(),
            "descriptive_decoy_to_target_ratio": (shuffled_hits / real_hits).where(real_hits.gt(0)).to_numpy(),
            "denominator": "distinct patterns",
        }
    )


def _threshold_table(evidence: pd.DataFrame) -> pd.DataFrame:
    """Aggregate each row over patterns at or above the candidate minimum."""
    counts = evidence[
        [
            "offered_patterns",
            "real_catalogue_hit_patterns",
            "shuffled_catalogue_hit_patterns",
        ]
    ]
    cumulative = counts.iloc[::-1].cumsum().iloc[::-1]
    offered = cumulative["offered_patterns"]
    real_hits = cumulative["real_catalogue_hit_patterns"]
    shuffled_hits = cumulative["shuffled_catalogue_hit_patterns"]
    return pd.DataFrame(
        {
            "minimum_resolved_positions": evidence["resolved_position_count"],
            **{column: cumulative[column].to_numpy() for column in cumulative},
            "real_catalogue_hit_rate": (real_hits / offered).where(offered.gt(0)).to_numpy(),
            "shuffled_catalogue_hit_rate": (shuffled_hits / offered).where(offered.gt(0)).to_numpy(),
            "descriptive_decoy_to_target_ratio": (shuffled_hits / real_hits).where(real_hits.gt(0)).to_numpy(),
            "denominator": "distinct patterns at or above the minimum",
        }
    )


def _bag_position_table(patterns: pd.DataFrame) -> pd.DataFrame:
    """Count bag occurrences; a pattern can contribute more than one observation."""
    counts = dict.fromkeys(BAG_LOCATIONS, 0)
    for row in patterns.itertuples(index=False):
        locations = json.loads(row.bag_location_categories)
        if len(locations) != int(row.bag_count):
            raise ValueError(f"bag_count disagrees with bag_location_categories for {row.pattern}")
        for location in locations:
            if location not in counts:
                raise ValueError(f"unknown bag location {location!r} for {row.pattern}")
            counts[location] += 1
    total = sum(counts.values())
    return pd.DataFrame(
        {
            "location": BAG_LOCATIONS,
            "bag_occurrences": [counts[location] for location in BAG_LOCATIONS],
            "share": [counts[location] / total if total else float("nan") for location in BAG_LOCATIONS],
            "denominator_bag_occurrences": total,
            "counting_unit": ("ambiguity bag occurrences across distinct offered patterns"),
            "note": "one peptide can contribute multiple bags",
        }
    )


def _draw_floor_panel(table: pd.DataFrame, floor: int, path: Path) -> None:
    """Draw cumulative distinct-pattern hit rates for each candidate minimum."""
    changes = table["offered_patterns"].ne(table["offered_patterns"].shift(-1, fill_value=0))
    minimum_observed = int(table.loc[changes, "minimum_resolved_positions"].iloc[0])
    drawn = table.loc[table["minimum_resolved_positions"].between(minimum_observed, floor + 6)]
    x = drawn["minimum_resolved_positions"].to_numpy(dtype=float)
    target_rate = 100.0 * drawn["real_catalogue_hit_rate"].to_numpy()
    decoy_rate = 100.0 * drawn["shuffled_catalogue_hit_rate"].to_numpy()
    figure, axis = plt.subplots(figsize=(6.5, 3.6))
    axis.plot(x, target_rate, color=REAL_CATALOGUE, marker="o", label="Real catalogue")
    axis.plot(x, decoy_rate, color=SHUFFLED_CATALOGUE, marker="o", label="Shuffled catalogue")
    selected = drawn.loc[drawn["minimum_resolved_positions"].eq(floor)]
    if len(selected) != 1:
        raise ValueError(f"operating point {floor} is absent from the no-floor evidence")
    row = selected.iloc[0]
    axis.axvline(floor, color="#222222", linewidth=1, linestyle="--")
    axis.text(
        floor + 0.2,
        max(target_rate.max(), decoy_rate.max()) * 0.92,
        (
            f"current minimum {floor}\n"
            f"real {row['real_catalogue_hit_rate']:.2%}\n"
            f"shuffled {row['shuffled_catalogue_hit_rate']:.3%}\n"
            f"n={int(row['offered_patterns']):,}"
        ),
        ha="left",
        va="top",
        fontsize=7,
    )
    axis.set_xlabel("Minimum spectrum-resolved positions")
    axis.set_ylabel("Hit patterns / offered patterns (%)")
    axis.set_title("No-floor residual bag-pattern search")
    axis.set_xticks(x)
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def _draw_bag_panel(table: pd.DataFrame, path: Path) -> None:
    """Draw shares over bag occurrences, including zero-count location categories."""
    figure, axis = plt.subplots(figsize=(4.6, 3.4))
    shares = 100.0 * table["share"].fillna(0).to_numpy()
    bars = axis.bar(
        BAG_LABELS,
        shares,
        color=[OPERATING_POINT, "#72b7b2", "#f2cf5b", OTHER_BIN],
    )
    for bar, count in zip(bars, table["bag_occurrences"], strict=True):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axis.set_ylabel("Share of ambiguity bags (%)")
    axis.set_title("Ambiguity-bag positions\nOne peptide can contribute multiple bags")
    axis.tick_params(axis="x", rotation=20)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


@app.command()
def main(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    floor: int = 9,
    tag: str = "bag",
    decoy_tag: str = "bag_decoy",
) -> None:
    """Write descriptive distinct-pattern and bag-occurrence tables and panels."""
    patterns = _load_pattern_table(output_root)
    target = _bag_pattern_genomes(output_root, tag)
    decoy = _bag_pattern_genomes(output_root, decoy_tag)
    if target.attrs["input_pattern_digest"] != decoy.attrs["input_pattern_digest"]:
        raise ValueError("target and decoy arms consumed different no-floor pattern digests")

    evidence = _evidence_table(
        patterns,
        set(target["pattern"]),
        set(decoy["pattern"]),
        report_through=floor,
    )
    bag_positions = _bag_position_table(patterns)
    thresholds = _threshold_table(evidence)
    summary = output_root / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    evidence.to_csv(summary / "resolved_floor_evidence.csv", index=False)
    thresholds.to_csv(summary / "resolved_floor_thresholds.csv", index=False)
    bag_positions.to_csv(summary / "bag_position_distribution.csv", index=False)
    _draw_floor_panel(thresholds, floor, summary / "resolved_floor_evidence.png")
    _draw_bag_panel(bag_positions, summary / "bag_position_distribution.png")
    for name in (
        "resolved_floor_evidence.csv",
        "resolved_floor_thresholds.csv",
        "resolved_floor_evidence.png",
        "bag_position_distribution.csv",
        "bag_position_distribution.png",
    ):
        logger.info(f"Wrote {summary / name}")


if __name__ == "__main__":
    app()
