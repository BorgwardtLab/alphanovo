"""PXD006939 reference-backbone recovery through same-spectrum PTM-aware matching."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import StrMethodFormatter

from alphanovo.utils.figures.defaults import plot_settings
from experiments.immunopeptidomics.shared.panel_style import MODEL_DISPLAY, model_color


def _peptide_set(values: pd.Series) -> set[str]:
    peptides = set(values.dropna().astype(str))
    peptides.discard("")
    return peptides


def recovery_counts(spectra_by_model: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Count reference backbones recovered by PTM-aware matches on their labelled spectra.

    Parameters
    ----------
    spectra_by_model : dict[str, pd.DataFrame]
        Scored PSMs from the shared reference population, keyed by model.

    Returns
    -------
    pd.DataFrame
        Unique reference and recovered backbone counts and recovery rates per model.
    """
    if not spectra_by_model:
        raise ValueError("at least one model spectrum table is required")
    rows = []
    for model, frame in spectra_by_model.items():
        missing = {"pep_gt", "is_correct"} - set(frame.columns)
        if missing:
            raise ValueError(f"spectrum table lacks required columns: {sorted(missing)}")
        search_peptides = _peptide_set(frame["pep_gt"])
        correctly_assigned = _peptide_set(frame.loc[frame["is_correct"], "pep_gt"])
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
    return pd.DataFrame(rows).set_index("model").sort_values("correctly_assigned_unique_peptides")


def draw_recovery_counts(ax: plt.Axes, recovery: pd.DataFrame) -> None:
    """Draw reference backbones recovered through same-spectrum PTM-aware matching."""
    denominator = int(recovery["gt_peptides"].iloc[0])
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
    ax.set_title("De novo vs search")
    ax.grid(axis="x", color="#dddddd", linewidth=plot_settings.linewidths["small"], zorder=0)
