"""Compare explicit beam budgets with paired backbone-bootstrap recall intervals."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.path import Path as MarkerPath
from matplotlib.ticker import MaxNLocator, NullLocator, ScalarFormatter

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure
from alphanovo.utils.figures.panels import save_tile
from experiments.ablations.figures.inference_results import (
    InferenceSelection,
    load_aligned_panel,
)
from experiments.ablations.figures.peptide_recall import BootstrapResult, absolute_bootstrap
from experiments.ablations.figures.shared import panel_style
from experiments.ablations.figures.statistics import write_statistics
from experiments.ablations.species import SPECIES, SPECIES_COHORTS, Species


def select_sources(sources: list[dict], split: str) -> tuple[dict[str, InferenceSelection], dict[str, int]]:
    """Construct each beam selection alongside its declared budget.

    Parameters
    ----------
    sources : list of dict
        Declared beam widths, profiles and split manifests.
    split : str
        Validation or test split.

    Returns
    -------
    tuple of dict
        Selections and beam widths indexed by the same budget aliases.
    """
    selections, beams = {}, {}
    for source in sources:
        width = source["beams_per_decoder"]
        alias = f"beams_{width}"
        selections[alias] = InferenceSelection(Path(source[f"{split}_manifest"]), "baseline", source["profile"])
        beams[alias] = width
    return selections, beams


def _cohort_recall(sources: list[dict], species: Species, bootstrap: dict) -> BootstrapResult:
    selections, beams = select_sources(sources, species.split)
    panel = load_aligned_panel(
        selections,
        name=species.cohort,
        datasets=[species.name],
        reference=next(iter(selections)),
    )
    result = absolute_bootstrap(panel, **bootstrap)
    for row in result.rows:
        width = beams[row["variant"]]
        row.update(beams_per_decoder=width, total_beams=2 * width)
    return result


def compute_peptide_recall_by_beam_width(spec_path: Path, output_root: Path) -> dict:
    """Compute and save per-species peptide recall and bootstrap intervals by beam width.

    Parameters
    ----------
    spec_path : pathlib.Path
        Beam-budget sources and the study supplying bootstrap settings.
    output_root : pathlib.Path
        Destination for interval rows, paired bootstrap draws and source settings.

    Returns
    -------
    dict
        Recall intervals and metadata for validation and individual test species.
    """
    spec = json.loads(spec_path.read_text())
    spec["sources"].sort(key=lambda source: source["beams_per_decoder"])
    study = json.loads(Path(spec["study"]).read_text())
    results = [_cohort_recall(spec["sources"], species, study["bootstrap"]) for species in SPECIES]
    report = {
        "spec": spec,
        "bootstrap": study["bootstrap"],
        "rows": [row for result in results for row in result.rows],
        "sources": [
            {"panel": species.cohort, **result.metadata} for species, result in zip(SPECIES, results, strict=True)
        ],
        "training_seed_uncertainty": "not_estimated_one_checkpoint",
    }
    draws = {f"panel_{index}": result.draws for index, result in enumerate(results)}
    write_statistics(report, draws, output_root)
    return report


def _compact_axes(fig: Figure) -> None:
    for _ in range(4):
        fig.canvas.draw()
        bounds = fig.get_tightbbox(fig.canvas.get_renderer())
        width, height = fig.get_size_inches()
        pad = 1 / 72
        positions = [ax.get_position() for ax in fig.axes]
        fig.subplots_adjust(
            left=min(position.x0 for position in positions) + (pad - bounds.x0) / width,
            right=max(position.x1 for position in positions) + (width - pad - bounds.x1) / width,
            bottom=min(position.y0 for position in positions) + (pad - bounds.y0) / height,
            top=max(position.y1 for position in positions) + (height - pad - bounds.y1) / height,
        )


def _species_rows(report: dict) -> dict[str, list[dict]]:
    return {
        panel: sorted(
            (row for row in report["rows"] if row["panel"] == panel), key=lambda row: row["beams_per_decoder"]
        )
        for panel, _ in SPECIES_COHORTS
    }


def _draw_species(ax: Axes, panel: str, rows: list[dict]) -> None:
    color, marker = panel_style.SPECIES_COLORS[panel], panel_style.SPECIES_MARKERS[panel]
    (line,) = ax.plot(
        [row["beams_per_decoder"] for row in rows],
        [row["recall_percent"] for row in rows],
        marker=marker,
        color=color,
        markersize=np.sqrt(plot_settings.marker_areas["small"]),
    )
    line.set_gid(f"curve-{panel}")
    for row in rows:
        if row["status"] == "estimable":
            interval = ax.vlines(
                row["beams_per_decoder"],
                row["lower_percent"],
                row["upper_percent"],
                color=color,
                linewidth=plot_settings.linewidths["medium"],
            )
            interval.set_gid(f"ci-{panel}-{row['beams_per_decoder']}")
            ax.plot(
                [row["beams_per_decoder"]] * 2,
                [row["lower_percent"], row["upper_percent"]],
                linestyle="none",
                marker="_",
                color=color,
                markersize=np.sqrt(plot_settings.marker_areas["small"]),
            )


def _break_axis(upper: Axes, lower: Axes, budgets: list[int]) -> None:
    upper.spines["bottom"].set_visible(False)
    upper.tick_params(axis="x", bottom=False, labelbottom=False)
    lower.spines["top"].set_visible(False)
    lower.set_ylim(0, 1)
    lower.set_yticks([0])
    lower.set_xlim(0, max(budgets) * 1.05)
    lower.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, steps=[1, 2, 5, 10]))
    lower.xaxis.set_major_formatter(ScalarFormatter())
    lower.xaxis.set_minor_locator(NullLocator())
    lower.set_xlabel("Beams per decoder", fontsize=plot_settings.axes["label_size"])
    lower.tick_params(labelsize=plot_settings.axes["tick_size"])
    marker = MarkerPath([(-1, -0.5), (1, 0.5)])
    for ax, y in ((upper, 0), (lower, 1)):
        (line,) = ax.plot(
            [0],
            [y],
            transform=ax.transAxes,
            clip_on=False,
            linestyle="none",
            marker=marker,
            markersize=np.sqrt(plot_settings.marker_areas["large"]),
            color="black",
            markeredgewidth=plot_settings.linewidths["medium"],
        )
        line.set_gid("axis-break")


def render_beam_curve(report: dict, output_root: Path) -> dict:
    """Render a full-width species breakdown with regimes and unchanged intervals.

    Parameters
    ----------
    report : dict
        Absolute estimates and intervals for validation and each test species.
    output_root : pathlib.Path
        Fresh figure destination.

    Returns
    -------
    dict
        Composite plot with measured export geometry.
    """
    rows = _species_rows(report)
    budgets = [source["beams_per_decoder"] for source in report["spec"]["sources"]]
    with plt.rc_context():
        width = plot_settings.preset_sizes["double"] / 25.4
        fig, manager = create_figure(
            2,
            len(SPECIES_COHORTS),
            figsize=(width, width / 3),
            height_ratios=[1, 0.06],
            subplots_kwargs={"sharey": "row", "sharex": "col", "constrained_layout": False},
        )
        axes = manager.axs
        for index, (ax, species) in enumerate(zip(axes[0], SPECIES, strict=True)):
            panel = species.cohort
            _draw_species(ax, panel, rows[panel])
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_locator(NullLocator())
            title = (
                f"{species.display_name}\n{species.split.title()} · {species.regime}"
                f"\nn = {rows[panel][0]['n_spectra']:,}"
            )
            ax.set_title(title, fontsize=plot_settings.axes["title_size"])
            _break_axis(ax, axes[1, index], budgets)
            ax.tick_params(labelsize=plot_settings.axes["tick_size"])
        axes[0, 0].set_ylabel("Peptide recall (% of spectra)", fontsize=plot_settings.axes["label_size"])
        fig.tight_layout(pad=plot_settings.linewidths["large"], w_pad=plot_settings.linewidths["large"])
        fig.canvas.draw()
        break_height = axes[0, 0].lines[-1].get_window_extent(fig.canvas.get_renderer()).height
        mean_height = np.mean([ax.get_window_extent().height for ax in fig.axes])
        fig.subplots_adjust(hspace=break_height / mean_height)
        _compact_axes(fig)
        artifacts = {"composite": save_tile(fig, output_root, "beam_curves")}
        plt.close(fig)
    (output_root / "layout.json").write_text(json.dumps(artifacts, indent=2) + "\n")
    return artifacts
