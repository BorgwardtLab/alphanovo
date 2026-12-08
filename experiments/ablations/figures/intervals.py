"""Validate interval rows and measure shared ablation-panel geometry."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from matplotlib.ticker import MaxNLocator


@dataclass(frozen=True)
class IntervalRow:
    """One recall estimate and its supplied confidence interval, as fractions."""

    variant: str
    label: str
    panel: str
    estimate: float
    lower: float
    upper: float
    status: str
    n_spectra: int
    n_groups: int
    is_reference: bool

    @property
    def ci_available(self) -> bool:
        """Whether the supplied row reports an estimable confidence interval."""
        return self.status == "estimable"


def _interval_values(record: Mapping) -> tuple[list[float], str, bool]:
    keys = ("recall_percent", "lower_percent", "upper_percent")
    values = [float(record[key]) for key in keys]
    status = str(record["status"])
    if not math.isfinite(values[0]):
        raise ValueError("Supply finite observed point estimates.")
    if status == "estimable" and (not all(math.isfinite(value) for value in values[1:]) or values[1] > values[2]):
        raise ValueError("An available confidence interval needs finite ordered endpoints.")
    is_reference = record["is_reference"]
    if any(not 0 <= value <= 100 for value in values if math.isfinite(value)):
        raise ValueError("Absolute recall requires empirical intervals and values between zero and 100 percent.")
    return [value / 100 for value in values], status, is_reference


def _rows(records: Sequence[Mapping]) -> list[IntervalRow]:
    rows = []
    for record in records:
        variant, panel = str(record["variant"]), str(record["panel"])
        values, status, is_reference = _interval_values(record)
        counts = [record[key] for key in ("n_spectra", "n_groups")]
        label = record["label"]
        estimate, lower, upper = values
        n_spectra, n_groups = map(int, counts)
        rows.append(
            IntervalRow(variant, label, panel, estimate, lower, upper, status, n_spectra, n_groups, is_reference)
        )
    return rows


def _ticks(rows: Sequence[IntervalRow]) -> tuple[np.ndarray, tuple[str, ...]]:
    lower = min(min(row.lower, row.estimate) if row.ci_available else row.estimate for row in rows)
    upper = max(max(row.upper, row.estimate) if row.ci_available else row.estimate for row in rows)
    span = upper - lower or 1.0
    ticks = MaxNLocator(nbins=4, min_n_ticks=3).tick_values(lower - span * 0.05, upper + span * 0.05)
    ticks = np.unique(np.clip(ticks, 0.0, 1.0))
    labels = tuple(f"{value:g}" for value in ticks)
    return ticks, labels
