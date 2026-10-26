"""DDA entrapment of the FragPipe workflow on the cross-species panels.

The DIA entrapment searches behind the manuscript's error assessment append candidates and
entrapment sequences to nine species references and search them with DIA-NN. This module
searches the same panels with MSFragger, Percolator and Philosopher on the DDA run the
candidates were predicted from, using the workflow the metaproteome searches used.
Philosopher's filter is rerun at several FDR levels, and the Wen et al. estimators are read
out per level the way the DIA sweep reads them out per q-value cutoff.

Commands
--------
prepare   copy each panel into ``<output-root>/<target>/dda_<prefix>_<donor>``, build the
          target+decoy database, write the FragPipe manifest, workflow and sbatch script,
          and submit the searches
search    run inside the job: FragPipe headless, then the Philosopher filter sweep
analyze   evaluate lower, combined and paired estimates per run, level and evidence filter
panels    render the four calibration tiles as one lettered supplementary figure

A run directory is self-contained: it carries the panel FASTA and receipt, the mzML
symlink, the exact FragPipe workflow and manifest, the sbatch script and the logs, so the
search reproduces from the directory alone.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger
from matplotlib.lines import Line2D

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.logging import configure_logging
from experiments.entrapment.build import DEFAULT_OUTPUT_ROOT, DEFAULT_PREDICTION_ROOT
from experiments.entrapment.calibration import (
    ESTIMATOR_STYLE,
    FIGURE3_RCPARAMS,
    INK,
    WORKING_LEVEL,
    calibration_tile,
)
from experiments.entrapment.estimators import estimate_panel, flag_entrapment_hits, panel_pairs, panel_sides
from experiments.entrapment.workflow import REPOSITORY_ROOT

FRAGPIPE_ROOT = Path("/fs/pool/pool-mann-projects/Peter/FragPipe-22.0-new/fragpipe")
FRAGPIPE_BIN = FRAGPIPE_ROOT / "bin" / "fragpipe"
PHILOSOPHER_BIN = FRAGPIPE_ROOT / "tools" / "Philosopher" / "philosopher-v5.1.1"
WORKFLOW_TEMPLATE = FRAGPIPE_ROOT / "workflows" / "Default.workflow"
# The compute nodes carry no system Java; this shared JDK is reachable from every node.
JAVA_HOME = Path("/fs/pool/pool-mann-projects/Peter/jdk-17.0.2")
CLUSTERS = {"hpcl10": {"partition": "p.hpcl10", "qos": "normal_mann", "login_host": "hpcl11"}}
CPUS = 32
JOB_MEM_GB = 64
HEAP_GB = 48
TIME_LIMIT = "04:00:00"
DECOY_PREFIX = "rev_"
EXPERIMENT_NAME = "dda"
DEFAULT_PANEL_PREFIX = "screened"
FDR_LEVELS = (0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02, 0.03, 0.05)
MIN_LENGTH = 9
ACCEPT_PROBABILITY = 0.99
PSM_COLUMNS = ["Peptide", "Probability", "Protein", "Mapped Proteins"]
DEFAULT_PANEL_DIR = REPOSITORY_ROOT / "manuscripts" / "nature_biotech" / "figures" / "fig_supp" / "entrapment_dda"
PANEL_TILES = (
    ("foreign", ("lower_bound", "combined"), "none"),
    ("shuffled", ("lower_bound", "combined", "paired"), "none"),
    ("foreign", ("lower_bound", "combined"), "accept_list"),
    ("shuffled", ("lower_bound", "combined", "paired"), "accept_list"),
)
# Page geometry shared with Figure 3b-e, in points: the width left of a spine holds the panel
# letter, the y-axis label and the tick labels; the overhang is the half of the right-most x tick
# label past the spine; the letter sits above the spine top by the rise.
PAGE_W_PT = plot_settings.preset_sizes["single"] / 25.4 * 72
MARGIN_PT = 2.0
LABEL_W_PT = 23.79
TICK_OVERHANG_PT = 4.2
COLUMN_GAP_PT = 20.0
LETTER_DX_PT = 21.79
LETTER_RISE_PT = 5.78
BAND_PAD_PT = 4.0

app = typer.Typer(add_completion=False, help=__doc__)


def _philosopher(arguments: list[str], cwd: Path) -> None:
    subprocess.run([str(PHILOSOPHER_BIN), *arguments], cwd=cwd, check=True)  # noqa: S603


def _filter_arguments(level: float) -> list[str]:
    return ["--psm", f"{level:g}", "--pep", f"{level:g}", "--ion", f"{level:g}"]


def _write_workflow(target_decoy_fasta: Path, destination: Path) -> None:
    """Default FragPipe workflow with the overrides the metaproteome searches used.

    ProteinProphet is off and the report filters at PSM, ion and peptide level, so the
    appended and entrapment entries, each a one-peptide protein, are judged by the same
    FDR method as the metaproteome searches.
    """
    overrides = {
        "database.db-path": str(target_decoy_fasta),
        "msfragger.misc.slice-db": "1",
        "msfragger.calibrate_mass": "0",
        "protein-prophet.run-protein-prophet": "false",
        "phi-report.dont-use-prot-proph-file": "true",
        "phi-report.filter": " ".join(_filter_arguments(WORKING_LEVEL)),
    }
    lines = [
        line
        for line in WORKFLOW_TEMPLATE.read_text(encoding="utf-8").splitlines()
        if line.split("=", 1)[0] not in overrides
    ]
    lines.extend(f"{key}={value}" for key, value in overrides.items())
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sbatch_script(run_dir: Path, cluster: dict[str, str]) -> str:
    return "\n".join(
        [
            "#!/bin/bash",
            f"#SBATCH --job-name=dda_entrap_{run_dir.parent.name}_{run_dir.name}",
            f"#SBATCH --partition={cluster['partition']}",
            f"#SBATCH --qos={cluster['qos']}",
            f"#SBATCH --cpus-per-task={CPUS}",
            f"#SBATCH --mem={JOB_MEM_GB}G",
            f"#SBATCH --time={TIME_LIMIT}",
            f"#SBATCH --output={run_dir}/slurm_%j.log",
            "set -euo pipefail",
            f"export JAVA_HOME={JAVA_HOME}",
            'export PATH="$JAVA_HOME/bin:$PATH"',
            f"cd {REPOSITORY_ROOT}",
            f".venv/bin/python -m experiments.entrapment.dda search --run-dir {run_dir}",
            "",
        ]
    )


def _philosopher_target_decoy_fasta(run_dir: Path) -> Path:
    matches = sorted(run_dir.glob("*decoys*extended*.fas"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one target+decoy FASTA in {run_dir}, found {matches}")
    return matches[0]


def _target_decoy_fasta(run_dir: Path) -> Path:
    (db_path,) = [
        line.split("=", 1)[1]
        for line in (run_dir / "search.workflow").read_text(encoding="utf-8").splitlines()
        if line.startswith("database.db-path=")
    ]
    return Path(db_path)


def prepare_run(panel_dir: Path, run_dir: Path, mzml: Path, cluster: dict[str, str]) -> Path:
    """Materialize one search directory and return its sbatch script."""
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} exists; remove it to rebuild the search")
    run_dir.mkdir(parents=True)
    shutil.copyfile(panel_dir / "extended.fasta", run_dir / "extended.fasta")
    shutil.copyfile(panel_dir / "entrapment_sets.json", run_dir / "entrapment_sets.json")
    (run_dir / mzml.name).symlink_to(mzml)
    _philosopher(["workspace", "--init", "--nocheck"], run_dir)
    _philosopher(["database", "--custom", str(run_dir / "extended.fasta"), "--prefix", DECOY_PREFIX], run_dir)
    _philosopher(["workspace", "--clean", "--nocheck"], run_dir)
    (run_dir / "search.fp-manifest").write_text(f"{run_dir / mzml.name}\t{EXPERIMENT_NAME}\t\tDDA\n", encoding="utf-8")
    _write_workflow(_philosopher_target_decoy_fasta(run_dir), run_dir / "search.workflow")
    script = run_dir / "run.sbatch"
    script.write_text(_sbatch_script(run_dir, cluster), encoding="utf-8")
    return script


@app.command()
def prepare(
    cluster: str = typer.Option("hpcl10", help=f"One of {sorted(CLUSTERS)}."),
    panel_root: Path = typer.Option(DEFAULT_PREDICTION_ROOT, help="Root holding <target>/<prefix>_<donor>/ panels."),
    output_root: Path = typer.Option(DEFAULT_OUTPUT_ROOT),
    panel_prefix: str = typer.Option(DEFAULT_PANEL_PREFIX),
) -> None:
    """Build the DDA search directory for every panel of one generation and submit the searches."""
    configure_logging()
    slurm = CLUSTERS[cluster]
    for receipt_path in sorted(panel_root.glob(f"*/{panel_prefix}_*/entrapment_sets.json")):
        panel_dir = receipt_path.parent
        target = panel_dir.parent.name
        mzmls = sorted((DEFAULT_PREDICTION_ROOT / target / "mzML").glob("*_DDA.mzML"))
        if len(mzmls) != 1:
            raise FileNotFoundError(f"expected one DDA mzML for {target}, found {mzmls}")
        script = prepare_run(panel_dir, output_root / target / f"dda_{panel_dir.name}", mzmls[0], slurm)
        command = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", slurm["login_host"], f"sbatch --parsable {script}"]
        submitted = subprocess.run(command, check=True, capture_output=True, text=True)  # noqa: S603
        job_id = submitted.stdout.strip().split(";")[0]
        logger.info("{} -> job {}", script.parent, job_id)


def _filter_level(run_dir: Path, target_decoy_fasta: Path, level: float) -> None:
    """Rerun Philosopher's filter and report at one FDR level in its own workspace."""
    level_dir = run_dir / "sweep" / f"fdr_{level:g}"
    level_dir.mkdir(parents=True)
    _philosopher(["workspace", "--init", "--nocheck"], level_dir)
    _philosopher(["database", "--annotate", str(target_decoy_fasta), "--prefix", DECOY_PREFIX], level_dir)
    _philosopher(
        ["filter", *_filter_arguments(level), "--tag", DECOY_PREFIX, "--pepxml", str(run_dir / EXPERIMENT_NAME)],
        level_dir,
    )
    _philosopher(["report"], level_dir)
    _philosopher(["workspace", "--clean", "--nocheck"], level_dir)
    if not (level_dir / "psm.tsv").is_file():
        raise RuntimeError(f"philosopher wrote no psm.tsv in {level_dir}")


@app.command()
def search(run_dir: Path = typer.Option(..., help="A directory written by prepare.")) -> None:
    """Run FragPipe on one prepared panel, then the Philosopher filter sweep."""
    configure_logging(run_dir / "dda.log")
    fragpipe_home = run_dir / "fragpipe_home"
    fragpipe_home.mkdir(exist_ok=True)
    environment = {**os.environ, "JAVA_OPTS": f"{os.environ.get('JAVA_OPTS', '')} -Duser.home={fragpipe_home}".strip()}
    command = [
        str(FRAGPIPE_BIN),
        "--headless",
        *("--workflow", str(run_dir / "search.workflow")),
        *("--manifest", str(run_dir / "search.fp-manifest")),
        *("--workdir", str(run_dir)),
        *("--config-tools-folder", str(FRAGPIPE_ROOT / "tools")),
        *("--ram", str(HEAP_GB)),
        *("--threads", str(CPUS)),
    ]
    subprocess.run(command, cwd=run_dir, env=environment, check=True)  # noqa: S603
    if not (run_dir / EXPERIMENT_NAME / "psm.tsv").is_file():
        raise RuntimeError(f"FragPipe wrote no psm.tsv in {run_dir / EXPERIMENT_NAME}")
    target_decoy_fasta = _target_decoy_fasta(run_dir)
    for level in FDR_LEVELS:
        _filter_level(run_dir, target_decoy_fasta, level)


def _sweep_psm(run_dir: Path, level: float) -> Path:
    return run_dir / "sweep" / f"fdr_{level:g}" / "psm.tsv"


def load_accepted(psm_path: Path) -> pd.DataFrame:
    """Accepted PSM rows on appended or entrapment entries only, with normalized peptides.

    Razor and mapped proteins are joined the way the DIA reports list protein identifiers.
    """
    frame = pd.read_csv(psm_path, sep="\t", usecols=PSM_COLUMNS, dtype={"Mapped Proteins": str})
    mapped = frame["Mapped Proteins"].fillna("").str.replace(", ", ";", regex=False)
    protein_ids = frame["Protein"].str.cat(mapped, sep=";").str.strip(";")
    return flag_entrapment_hits(frame, protein_ids, frame["Peptide"], MIN_LENGTH)


def sweep_rows(receipt: dict, accepted_by_level: dict[float, pd.DataFrame], max_length: int | None) -> list[dict]:
    """Evaluate every estimator at every FDR level, evidence filter and counting rule for one panel.

    ``counted`` is ``panel`` for whole panel members only and ``appended`` for every peptide
    on the appended or entrapment side, including digestion products of appended entries.

    The paired estimator ranks by the best Percolator probability of each peptide, the
    DDA counterpart of ranking by PEP.
    """
    target_panel, entrap_panel = panel_sides(receipt, MIN_LENGTH, max_length)
    pairs = panel_pairs(receipt, MIN_LENGTH, max_length)
    rows = []
    for level, accepted in sorted(accepted_by_level.items()):
        for evidence_filter, subset in (
            ("none", accepted),
            ("accept_list", accepted[accepted["Probability"] >= ACCEPT_PROBABILITY]),
        ):
            for counted, panel_only in (("panel", True), ("appended", False)):
                rows.append(
                    {
                        "target": receipt["target"],
                        "donor": receipt["entrap"],
                        "arm": "shuffled" if pairs is not None else "foreign",
                        "evidence_filter": evidence_filter,
                        "counted": counted,
                        "fdr_level": level,
                        **estimate_panel(
                            subset,
                            target_panel,
                            entrap_panel,
                            pairs,
                            "Probability",
                            higher_is_better=True,
                            panel_only=panel_only,
                        ),
                    }
                )
    return rows


@app.command()
def analyze(
    output_root: Path = typer.Option(DEFAULT_OUTPUT_ROOT),
    panel_prefix: str = typer.Option(DEFAULT_PANEL_PREFIX),
    max_length: int | None = typer.Option(
        None, help="Longest counted peptide when appended entries are searched intact; omit for digested panels."
    ),
) -> None:
    """Sweep every completed DDA search of one generation and write the estimator table."""
    configure_logging()
    rows = []
    for run_dir in sorted(output_root.glob(f"*/dda_{panel_prefix}_*")):
        if not all(_sweep_psm(run_dir, level).is_file() for level in FDR_LEVELS):
            logger.warning("{}: sweep incomplete, skipped", run_dir)
            continue
        receipt = json.loads((run_dir / "entrapment_sets.json").read_text(encoding="utf-8"))
        rows.extend(
            sweep_rows(receipt, {level: load_accepted(_sweep_psm(run_dir, level)) for level in FDR_LEVELS}, max_length)
        )
        logger.info("swept {}", run_dir)
    if not rows:
        raise RuntimeError(f"no completed DDA searches under {output_root}")
    sweep = pd.DataFrame(rows)
    table_path = output_root / "dda_qsweep.csv"
    sweep.to_csv(table_path, index=False)
    working = sweep[(sweep.fdr_level == WORKING_LEVEL) & (sweep.counted == "panel")]
    retained = (
        working[working.evidence_filter == "accept_list"].N_T.sum()
        / working[working.evidence_filter == "none"].N_T.sum()
    )
    logger.info(
        "wrote {} ({} rows); at {:g} FDR, retention {:.1%}:\n{}",
        table_path,
        len(sweep),
        WORKING_LEVEL,
        retained,
        sweep[sweep.fdr_level == WORKING_LEVEL]
        .groupby(["counted", "arm", "evidence_filter"])[["lower_bound", "combined", "paired"]]
        .mean()
        .round(3)
        .to_string(),
    )


def _draw_panels(sweep: pd.DataFrame, side: float, tops: tuple[float, float], height: float, legend_y: float) -> tuple:
    """Place the four tiles at page coordinates in points from the top left corner."""
    small = plot_settings.font_sizes["small"]
    fig = plt.figure(figsize=(PAGE_W_PT / 72, height / 72))
    spines = (MARGIN_PT + LABEL_W_PT, PAGE_W_PT - MARGIN_PT - TICK_OVERHANG_PT - side)
    axes, letters = [], []
    for (arm, estimators, evidence_filter), letter, x0, top in zip(
        PANEL_TILES, "abcd", spines * 2, (tops[0], tops[0], tops[1], tops[1]), strict=True
    ):
        ax = fig.add_axes([x0 / PAGE_W_PT, 1 - (top + side) / height, side / PAGE_W_PT, side / height])
        calibration_tile(ax, sweep, arm, list(estimators), evidence_filter, "fdr_level")
        title = f"{arm} entrapment"
        if evidence_filter == "accept_list":
            title += f"\nper-peptide filter (probability ≥ {ACCEPT_PROBABILITY})"
        ax.set_title(title, fontsize=small, color=INK)
        axes.append(ax)
        letters.append(
            fig.text(
                (x0 - LETTER_DX_PT) / PAGE_W_PT,
                1 - (top - LETTER_RISE_PT) / height,
                letter,
                fontsize=plot_settings.panel_label["size"],
                fontweight=plot_settings.panel_label["weight"],
                ha="left",
                va="bottom",
            )
        )
    legend = fig.legend(
        handles=[
            Line2D([], [], color=color, linestyle=linestyle, linewidth=1.2, label=label)
            for color, linestyle, label in ESTIMATOR_STYLE.values()
        ],
        ncol=3,
        loc="center",
        bbox_to_anchor=(0.5, 1 - legend_y / height),
        frameon=False,
        fontsize=small,
        handlelength=1.8,
        columnspacing=1.6,
    )
    return fig, axes, letters, legend


def _extent_pt(fig: plt.Figure, artists: list) -> tuple[float, float, float, float]:
    """Bounding box of the artists in points from the page's top left corner."""
    renderer = fig.canvas.get_renderer()
    boxes = [artist.get_tightbbox(renderer) for artist in artists]
    scale = 72 / fig.dpi
    height = fig.get_figheight() * 72
    return (
        min(box.x0 for box in boxes) * scale,
        height - max(box.y1 for box in boxes) * scale,
        max(box.x1 for box in boxes) * scale,
        height - min(box.y0 for box in boxes) * scale,
    )


@app.command()
def panels(
    output_root: Path = typer.Option(DEFAULT_OUTPUT_ROOT),
    out_dir: Path = typer.Option(DEFAULT_PANEL_DIR),
) -> None:
    """Render the four calibration tiles of the DDA sweep as one lettered supplementary figure.

    The tiles are drawn once at a provisional geometry to measure the bands their titles,
    letters, axis labels and the legend occupy, then redrawn with every band sized to its
    content, so the page holds exactly the ink it carries.
    """
    configure_logging()
    sweep = pd.read_csv(output_root / "dda_qsweep.csv").query("counted == 'panel'")
    plt.rcdefaults()
    plt.rcParams.update(FIGURE3_RCPARAMS)
    side = (PAGE_W_PT - 2 * MARGIN_PT - 2 * LABEL_W_PT - COLUMN_GAP_PT - TICK_OVERHANG_PT) / 2
    probe_top = 40.0
    probe_height = 3 * side + 3 * probe_top
    fig, axes, letters, legend = _draw_panels(
        sweep, side, (probe_top, 2 * probe_top + side), probe_height, probe_height - probe_top / 2
    )
    fig.canvas.draw()
    bands, right_overflow = [], 0.0
    for row, top in enumerate((probe_top, 2 * probe_top + side)):
        _, y0, x1, y1 = _extent_pt(fig, axes[2 * row : 2 * row + 2] + letters[2 * row : 2 * row + 2])
        bands.append((top - y0, y1 - (top + side)))
        right_overflow = max(right_overflow, x1 - (PAGE_W_PT - MARGIN_PT))
    _, legend_y0, _, legend_y1 = _extent_pt(fig, [legend])
    legend_height = legend_y1 - legend_y0
    plt.close(fig)
    # A title wider than its tile must stay on the page: the tiles give up the overflow.
    side -= right_overflow / 2
    top1 = MARGIN_PT + bands[0][0]
    top2 = top1 + side + bands[0][1] + BAND_PAD_PT + bands[1][0]
    legend_y = top2 + side + bands[1][1] + BAND_PAD_PT + legend_height / 2
    height = legend_y + legend_height / 2 + MARGIN_PT
    fig, _, _, _ = _draw_panels(sweep, side, (top1, top2), height, legend_y)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "entrapment_dda.pdf")
    fig.savefig(out_dir / "entrapment_dda.png", dpi=plot_settings.resolution["dpi"])
    plt.close(fig)
    logger.info("wrote {} ({:.1f} x {:.1f} pt)", out_dir / "entrapment_dda.pdf", PAGE_W_PT, height)


if __name__ == "__main__":
    app()
