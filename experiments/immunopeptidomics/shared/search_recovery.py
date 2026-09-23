"""PXD006939 reference-backbone recovery through same-spectrum PTM-aware matching."""

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import StrMethodFormatter

from alphanovo.utils.figures.defaults import plot_settings
from experiments.immunopeptidomics.shared.panel_style import (
    COL_W,
    MODEL_DISPLAY,
    model_color,
    save_tile,
)


def _peptide_set(values: pd.Series) -> set[str]:
    peptides = set(values.dropna().astype(str))
    peptides.discard("")
    return peptides


def recovery_counts(
    spectra_by_model: Mapping[str, pd.DataFrame] | Iterable[tuple[str, pd.DataFrame]],
) -> pd.DataFrame:
    """Count reference backbones recovered by PTM-aware matches on their labelled spectra."""
    items = (
        cast("Mapping[str, pd.DataFrame]", spectra_by_model).items()
        if isinstance(spectra_by_model, Mapping)
        else spectra_by_model
    )
    reference_model: str | None = None
    reference: set[str] | None = None
    mismatched = []
    rows = []
    for model, frame in items:
        if reference_model is None:
            reference_model = model
        missing = {"pep_gt", "novor_match"} - set(frame.columns)
        if missing:
            raise ValueError(f"spectrum table lacks required columns: {sorted(missing)}")
        search_peptides = _peptide_set(frame["pep_gt"])
        if reference is None:
            reference = search_peptides
        elif search_peptides != reference:
            mismatched.append(model)
        correctly_assigned = _peptide_set(frame.loc[frame["novor_match"], "pep_gt"])
        rows.append(
            {
                "model": model,
                "gt_peptides": len(search_peptides),
                "correctly_assigned_unique_peptides": len(correctly_assigned),
                "reference_backbone_recall": len(correctly_assigned) / len(search_peptides)
                if search_peptides
                else np.nan,
                "metric_endpoint": "ptm_aware_novor",
            }
        )
    if reference_model is None:
        raise ValueError("at least one model spectrum table is required")
    if mismatched:
        raise ValueError(
            f"models do not share one search-peptide denominator: {reference_model} differs from {mismatched}"
        )
    return pd.DataFrame(rows).set_index("model").sort_values("correctly_assigned_unique_peptides")


def draw_recovery_counts(ax: plt.Axes, recovery: pd.DataFrame, title: str = "De novo vs search") -> None:
    """Draw reference backbones recovered through same-spectrum PTM-aware matching."""
    denominator_values = set(recovery["gt_peptides"])
    if len(denominator_values) != 1:
        raise ValueError(f"recovery table has multiple search denominators: {sorted(denominator_values)}")
    denominator = int(next(iter(denominator_values)))
    if denominator <= 0:
        raise ValueError(f"search-peptide denominator must be positive, got {denominator}")

    counts = recovery["correctly_assigned_unique_peptides"]
    ys = list(range(len(counts)))
    ax.barh(ys, counts.to_numpy(), color=[model_color(k) for k in counts.index], height=0.68, zorder=3)
    label_offset = denominator * 0.018
    for y, count in zip(ys, counts.to_numpy(), strict=True):
        ax.text(
            count + label_offset,
            y,
            f"{count:,} ({count / denominator:.1%})",
            va="center",
            fontsize=plot_settings.axes["tick_size"],
        )
    ax.set_yticks(ys)
    ax.set_yticklabels([MODEL_DISPLAY[k] for k in counts.index])
    ax.set_xlim(0, denominator * 1.22)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel(f"PTM-aware recovered backbones (of {denominator:,})")
    ax.set_title(title)
    ax.grid(axis="x", color="#dddddd", linewidth=plot_settings.linewidths["small"], zorder=0)


def save_recovery_panel(recovery: pd.DataFrame, name: str, suffix: str) -> Path:
    """Save a variant-specific reference-backbone recovery panel.

    Parameters
    ----------
    recovery : pd.DataFrame
        Model-indexed counts returned by :func:`recovery_counts`.
    name : str
        Dataset basename used for the output files.
    suffix : str
        Variant suffix, such as ``"_deleaked"``.

    Returns
    -------
    Path
        Written PNG path, with a vector PDF beside it.
    """
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.82))
    draw_recovery_counts(ax, recovery)
    fig.tight_layout()
    path = save_tile(fig, f"{name}_denovo_vs_search{suffix}")
    plt.close(fig)
    return path
