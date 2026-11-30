"""DDA entrapment of the FragPipe workflow on the cross-species panels.

The DIA entrapment searches behind the manuscript's error assessment append candidates and
entrapment sequences to nine species references and search them with DIA-NN. This module
searches the same panels with MSFragger, Percolator and Philosopher on the DDA run the
candidates were predicted from. Philosopher's filter is rerun at several FDR levels, and the
Wen et al. estimators are read out per level the way the DIA sweep reads them out per q-value
cutoff. The supplementary curves show the mean estimated FDP across target species, and the
bands are within-search bootstrap intervals of that mean (:mod:`alphanovo.entrapment.intervals`).

The DIA entrapment generates its own spectral library and adds the appended entries to it
intact, in their predicted forms. This search digests them like proteins and applies the
workflow's variable modifications to them, as the Figure 5 metaproteome search does: MSFragger
derives the peptides by digesting every FASTA entry with one enzyme rule, and keeping selected
entries intact would need substantial changes to the search engine or to the workflow as a whole.

Commands
--------
analyze   evaluate lower, combined and paired estimates per run, level and evidence filter,
          and the within-search intervals of their means
panels    render the four calibration tiles as one lettered supplementary figure

``intact.py prepare-dda`` creates one run directory per panel under
``<output-root>/<target>/dda_<prefix>_<donor>`` with the panel's receipt and submits
``search_panel`` there. The search uses ``config/dda_search.yaml`` through ``run_dda_search``:
its inputs go to ``search_inputs/``, FragPipe writes ``search/``, and the filter sweep writes
``sweep/``, which ``analyze`` reads. ``analyze`` writes its tables to ``--out-dir``, where
``panels`` reads them and writes the figure.
"""

import json
import subprocess
from collections.abc import Sequence
from itertools import chain
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger
from omegaconf import DictConfig

from alphanovo.cli.dda_search import prepare_search_inputs, run_dda_search
from alphanovo.constants.search import ACCEPT_PROBABILITY, DECOY_PREFIX
from alphanovo.entrapment.accepted_psms import passes_percolator_probability, read_target_rows
from alphanovo.entrapment.estimators import (
    PanelDiscoveries,
    flag_entrapment_hits,
    panel_discoveries,
    panel_estimates,
    panel_pairs,
    panel_sides,
)
from alphanovo.entrapment.intervals import mean_fdp_intervals
from alphanovo.entrapment.panels import SEARCHABLE_MAX_LENGTH
from alphanovo.utils.bootstrap import BootstrapSettings
from alphanovo.utils.figures import layout
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style
from alphanovo.utils.figures.units import PT_PER_INCH, PT_PER_MM
from alphanovo.utils.logging import configure_logging
from experiments.entrapment.build import INTACT_PANEL_PREFIX, PATHS
from experiments.entrapment.calibration import (
    CALIBRATION_TILES,
    INTERVAL_REPLICATES,
    WORKING_LEVEL,
    calibration_grid,
    calibration_tile,
    estimator_legend,
    place_grid,
    tile_title,
)
from experiments.entrapment.dia import REPOSITORY_ROOT

PHILOSOPHER_TOOL = Path("Philosopher") / "philosopher-v5.1.1"
DDA_OUTPUT_ROOT = PATHS["dda_output_root"]
FDR_LEVELS = (0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02, 0.03, 0.05)
MIN_LENGTH = 9
DEFAULT_PANEL_DIR = REPOSITORY_ROOT / "results" / "entrapment_dda"
PAGE_W_PT = plot_settings.preset_sizes["single"] * PT_PER_MM

app = typer.Typer(add_completion=False, help=__doc__)


def _philosopher(arguments: list[str], cwd: Path, executable: Path) -> None:
    subprocess.run([str(executable), *arguments], cwd=cwd, check=True)  # noqa: S603


def filter_level(run_dir: Path, pepxml_dir: Path, target_decoy_fasta: Path, level: float, executable: Path) -> None:
    """Rerun Philosopher's filter and report at one FDR level in its own workspace under ``run_dir``."""
    level_dir = run_dir / "sweep" / f"fdr_{level:g}"
    level_dir.mkdir(parents=True)
    _philosopher(["workspace", "--init", "--nocheck"], level_dir, executable)
    _philosopher(["database", "--annotate", str(target_decoy_fasta), "--prefix", DECOY_PREFIX], level_dir, executable)
    thresholds = ["--psm", f"{level:g}", "--pep", f"{level:g}", "--ion", f"{level:g}"]
    _philosopher(["filter", *thresholds, "--tag", DECOY_PREFIX, "--pepxml", str(pepxml_dir)], level_dir, executable)
    _philosopher(["report"], level_dir, executable)
    _philosopher(["workspace", "--clean", "--nocheck"], level_dir, executable)
    if not (level_dir / "psm.tsv").is_file():
        raise RuntimeError(f"philosopher wrote no psm.tsv in {level_dir}")


def search_panel(config: DictConfig, targets: Path, acquisitions: list[Path]) -> None:
    """Search one panel with the shared DDA workflow, then rerun Philosopher's filter at every FDR level.

    Parameters
    ----------
    config : omegaconf.DictConfig
        ``config/dda_search.yaml`` whose ``paths.output_dir`` is the panel's run directory.
    targets : pathlib.Path
        The panel's protein FASTA.
    acquisitions : list of pathlib.Path
        The DDA run the target's candidates were predicted from.
    """
    prepared = prepare_search_inputs(config, acquisitions, targets)
    run_dda_search(prepared)
    pepxml_dir = Path(prepared.paths.output_dir) / prepared.msfragger.experiment
    executable = Path(prepared.tools.tools_folder) / PHILOSOPHER_TOOL
    for level in FDR_LEVELS:
        filter_level(
            Path(config.paths.output_dir), pepxml_dir, Path(prepared.paths.target_decoy_fasta), level, executable
        )


def sweep_psm(run_dir: Path, level: float) -> Path:
    return run_dir / "sweep" / f"fdr_{level:g}" / "psm.tsv"


def load_accepted(psm_path: Path, runs: set[str] | None = None) -> pd.DataFrame:
    """Read appended/control PSMs, excluding search decoys and reference assignments.

    Parameters
    ----------
    psm_path : pathlib.Path
        Philosopher PSM report after threshold filtering.
    runs : set of str, optional
        Expected acquisition names. When supplied, extract and validate them
        from Spectrum identifiers for per-acquisition counts.

    Returns
    -------
    pandas.DataFrame
        Accepted rows with normalized peptides and optional acquisition names.
    """
    frame = read_target_rows(psm_path, ["Peptide", "Probability", *(["Spectrum"] if runs is not None else [])])
    if runs is not None:
        frame["run"] = frame["Spectrum"].str.rsplit(".", n=3).str[0]
        if set(frame["run"]) - runs:
            raise ValueError(f"Unexpected acquisitions in {psm_path}")
    return flag_entrapment_hits(frame, frame["targets"].map(";".join), frame["Peptide"], MIN_LENGTH)


def sweep_rows(
    receipt: dict,
    accepted_by_level: dict[float, pd.DataFrame],
    max_length: int | None,
) -> tuple[list[dict], PanelDiscoveries]:
    """Evaluate every estimator at every FDR level and evidence filter for one panel.

    Panel members longer than ``max_length``, the search's digest bound, cannot be identified
    whole and are not counted. The paired estimator ranks by the best Percolator
    probability of each peptide, the DDA counterpart of ranking by PEP.

    Returns the table rows and the discoveries behind them, one column per row.
    """
    target_panel, entrap_panel = panel_sides(receipt, MIN_LENGTH, max_length)
    pairs = panel_pairs(receipt, MIN_LENGTH, max_length)
    conditions, accepted_sets = [], []
    for level, accepted in sorted(accepted_by_level.items()):
        for evidence_filter, subset in (
            ("none", accepted),
            ("accept_list", accepted[accepted["Probability"].map(passes_percolator_probability).astype(bool)]),
        ):
            conditions.append({"evidence_filter": evidence_filter, "fdr_level": level})
            accepted_sets.append(subset)
    discoveries = panel_discoveries(
        accepted_sets, target_panel, entrap_panel, pairs, "Probability", higher_is_better=True
    )
    rows = [
        {
            "target": receipt["target"],
            "donor": receipt["entrap"],
            "arm": "shuffled" if pairs is not None else "foreign",
            **condition,
            **estimate,
        }
        for condition, estimate in zip(conditions, panel_estimates(discoveries), strict=True)
    ]
    return rows, discoveries


@app.command()
def analyze(
    output_root: Path = typer.Option(DDA_OUTPUT_ROOT, help="Root holding the DDA search runs."),
    panel_prefix: str = typer.Option(INTACT_PANEL_PREFIX),
    out_dir: Path = typer.Option(DEFAULT_PANEL_DIR, help="Destination of the estimator and interval tables."),
    confidence_level: float = typer.Option(0.95, help="Coverage of the within-search bootstrap intervals."),
) -> None:
    """Sweep every completed DDA search of one generation and write the estimator and interval tables."""
    configure_logging()
    rows, discoveries = [], []
    for run_dir in sorted(output_root.glob(f"*/dda_{panel_prefix}_*")):
        if not all(sweep_psm(run_dir, level).is_file() for level in FDR_LEVELS):
            logger.warning("{}: sweep incomplete, skipped", run_dir)
            continue
        receipt = json.loads((run_dir / "entrapment_sets.json").read_text(encoding="utf-8"))
        panel_rows, panel = sweep_rows(
            receipt,
            {level: load_accepted(sweep_psm(run_dir, level)) for level in FDR_LEVELS},
            SEARCHABLE_MAX_LENGTH,
        )
        rows.extend(panel_rows)
        discoveries.append((panel_rows[0]["arm"], panel))
        logger.info("swept {}", run_dir)
    if not rows:
        raise RuntimeError(f"no completed DDA searches under {output_root}")
    sweep = pd.DataFrame(rows)
    conditions = sweep[["evidence_filter", "fdr_level"]].drop_duplicates()
    settings = BootstrapSettings(replicates=INTERVAL_REPLICATES, confidence_level=confidence_level)
    intervals = pd.concat(
        [
            mean_fdp_intervals(
                [panel for panel_arm, panel in discoveries if panel_arm == arm], conditions, settings
            ).assign(arm=arm)
            for arm in sorted(sweep.arm.unique())
        ],
        ignore_index=True,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    table_path, intervals_path = out_dir / "dda_qsweep.csv", out_dir / "dda_intervals.csv"
    sweep.to_csv(table_path, index=False)
    intervals.to_csv(intervals_path, index=False)
    working = sweep[sweep.fdr_level == WORKING_LEVEL]
    retained = (
        working[working.evidence_filter == "accept_list"].N_T.sum()
        / working[working.evidence_filter == "none"].N_T.sum()
    )
    logger.info(
        "wrote {} ({} rows) and {}; at {:g} FDR, retention {:.1%}:\n{}",
        table_path,
        len(sweep),
        intervals_path,
        WORKING_LEVEL,
        retained,
        working.groupby(["arm", "evidence_filter"])[["lower_bound", "combined", "paired"]].mean().round(3).to_string(),
    )


def render_calibration(  # noqa: PLR0913
    sweep: pd.DataFrame,
    tiles: Sequence[tuple[str, Sequence[str], str]],
    pdf_path: Path,
    note: str | None = None,
    annotation_format: str = ".2f",
    intervals: pd.DataFrame | None = None,
) -> None:
    """Draw calibration tiles of a DDA sweep as one lettered figure one column wide.

    The page is laid out in points like Figure 3: the tiles are drawn, the room their ticks,
    labels and titles take is measured, and the tiles are resized until those decorations fill
    the width. The page is as tall as what it holds, including the note centred under the legend.

    Parameters
    ----------
    sweep : pandas.DataFrame
        Estimator rows from :func:`sweep_rows`.
    tiles : sequence of tuple
        Construction, estimators and evidence filter of each tile, in reading order.
    pdf_path : Path
        Destination of the PDF, written with its PNG preview.
    note : str, optional
        One line of small text under the legend.
    annotation_format : str, optional
        Format of the annotated estimates at the working FDR level.
    intervals : pandas.DataFrame, optional
        Within-search intervals written by :func:`analyze`, shaded around each curve.
    """
    apply_panel_style()
    fig = plt.figure(figsize=(PAGE_W_PT / PT_PER_INCH, PAGE_W_PT / PT_PER_INCH), dpi=plot_settings.export["dpi"])
    axes = [fig.add_axes([0, 0, 0.1, 0.1]) for _ in tiles]
    for ax, (arm, estimators, evidence_filter) in zip(axes, tiles, strict=True):
        calibration_tile(ax, sweep, arm, list(estimators), evidence_filter, "fdr_level", annotation_format, intervals)
        ax.set_title(tile_title(arm, evidence_filter, f"PSM probability ≥ {ACCEPT_PROBABILITY}", wrap=True))
    legend = estimator_legend(fig)
    small = plot_settings.font_sizes["small"]
    notes = [] if note is None else [fig.text(0, 0, note, ha="center", va="top", fontsize=small)]

    def place() -> list[float]:
        grid = calibration_grid(fig, axes, legend, 0.0, 0.0, PAGE_W_PT)
        note_top = grid.bottom + layout.LEGEND_GAP_PT
        height = grid.bottom
        if notes:
            _, ink_top, _, ink_bottom = layout.extent_pt(fig, notes)
            height = note_top + ink_bottom - ink_top
        fig.set_size_inches(PAGE_W_PT / PT_PER_INCH, height / PT_PER_INCH)
        place_grid(fig, axes, legend, grid)
        for text in notes:
            text.set_position(layout.page_point(fig, PAGE_W_PT / 2, note_top))
        return [height, *chain.from_iterable(grid.boxes)]

    layout.settle_layout(fig, place)
    grid = calibration_grid(fig, axes, legend, 0.0, 0.0, PAGE_W_PT)
    for ax, letter, left in zip(axes, "abcd"[: len(axes)], grid.letters, strict=True):
        layout.panel_letter(fig, left, layout.title_baseline_pt(ax), letter)
    layout.save_artwork(fig, pdf_path)
    logger.info("wrote {} ({:.1f} x {:.1f} pt)", pdf_path, *layout.page_size_pt(fig))
    plt.close(fig)


@app.command()
def panels(
    out_dir: Path = typer.Option(DEFAULT_PANEL_DIR, help="Directory holding the analyze tables; receives the figure."),
    intervals: bool = typer.Option(  # noqa: FBT001
        default=False, help="Shade the within-search bootstrap intervals."
    ),
) -> None:
    """Render the four calibration tiles of the DDA sweep as one lettered supplementary figure.

    With ``--intervals`` the figure is written as ``entrapment_dda_ci<percent>.pdf``.
    """
    configure_logging()
    name, interval_table = "entrapment_dda", None
    if intervals:
        interval_table = pd.read_csv(out_dir / "dda_intervals.csv")
        (confidence_level,) = interval_table.confidence_level.unique()
        name = f"entrapment_dda_ci{round(confidence_level * 100)}"
    render_calibration(
        pd.read_csv(out_dir / "dda_qsweep.csv"),
        CALIBRATION_TILES,
        out_dir / f"{name}.pdf",
        intervals=interval_table,
    )


if __name__ == "__main__":
    app()
