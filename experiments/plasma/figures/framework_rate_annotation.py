"""Typeset the two rate tables above the plasma framework-null figure.

The source is the framework match rates table from Supplementary Data 1. The first
table assigns each peptide-donor pair to its maximum support tier. The second shows
cumulative minima and groups adjacent thresholds with identical counts.
"""

from decimal import Decimal
from itertools import groupby
from pathlib import Path

import pandas as pd

MATCH_TYPES = ("overall", "bridge", "single_flank_only")


def write_framework_annotation(rates_path: Path, output_path: Path) -> None:
    """Write the LaTeX annotation for the framework-null figure.

    Parameters
    ----------
    rates_path : Path
        Published framework match rates TSV.
    output_path : Path
        Destination for the figure's LaTeX fragment.
    """
    rates = pd.read_csv(rates_path, sep="\t").sort_values("support_min")
    maximum = rates.loc[rates["support_measure"] == "maximum"]
    maximum_rows = []
    for row in maximum.itertuples():
        label = f"Exactly {row.support_min}" if pd.notna(row.support_max) else f"{row.support_min} or more"
        maximum_rows.append(
            _table_row([label, _matches(row.observed_pairs, row.observed_percent), _percent(row.shuffled_mean_percent)])
        )

    minimum = rates.loc[rates["support_measure"] == "minimum"]
    minimum_rows = []
    for threshold, group in minimum.groupby("support_min", sort=True):
        rows = group.set_index("match_type").loc[list(MATCH_TYPES)]
        counts = (*rows["observed_pairs"], *rows["shuffled_matches_total"])
        cells = [
            _matches(count, rate) for count, rate in zip(rows["observed_pairs"], rows["observed_percent"], strict=True)
        ]
        cells.extend(_percent(rate) for rate in rows["shuffled_mean_percent"])
        minimum_rows.append((int(threshold), counts, cells))

    grouped_rows = []
    for _, rows_same_counts in groupby(minimum_rows, key=lambda row: row[1]):
        group = list(rows_same_counts)
        first, last = group[0][0], group[-1][0]
        label = str(first) if first == last else f"{first}--{last}"
        grouped_rows.append(_table_row([label, *group[0][2]]))

    template = Path(__file__).with_name("framework_match_rates.tex").read_text()
    output_path.write_text(
        template.replace("% maximum support rows", "\n".join(maximum_rows)).replace(
            "% minimum support rows", "\n".join(grouped_rows)
        )
    )


def _matches(count: int, rate: float) -> str:
    return f"{count:,} ({_percent(rate)})"


def _percent(value: float) -> str:
    if value == 0:
        return r"0\%"
    return f"{Decimal(f'{value:#.3g}'):f}" + r"\%"


def _table_row(cells: list[str]) -> str:
    return " & ".join(cells) + r"\\"
