"""DDA entrapment of the FragPipe workflow on the cross-species panels.

The DIA entrapment searches behind the manuscript's error assessment append candidates and
entrapment sequences to nine species references and search them with DIA-NN. This module
searches the same panels with MSFragger, Percolator and Philosopher on the DDA run the
candidates were predicted from. Philosopher's filter is rerun at several FDR levels, and the
Wen et al. estimators are read out per level the way the DIA sweep reads them out per q-value
cutoff.

The DIA entrapment generates its own spectral library and adds the appended entries to it
intact, in their predicted forms. This search digests them like proteins and applies the
workflow's variable modifications to them, as the Figure 5 metaproteome search does: MSFragger
derives the peptides by digesting every FASTA entry with one enzyme rule, and keeping selected
entries intact would need substantial changes to the search engine or to the workflow as a whole.

Commands
--------
search    run inside the job: FragPipe headless, then the Philosopher filter sweep
analyze   evaluate lower, combined and paired estimates per run, level and evidence filter
panels    render the four calibration tiles as one lettered supplementary figure

``intact.py prepare-dda`` writes the run directories, one per panel under
``<output-root>/<target>/dda_<prefix>_<donor>``, and submits the searches. A run directory
contains the panel FASTA, target+decoy database and receipt, the mzML symlink, the FragPipe
workflow and manifest, the sbatch script and the logs, so the search reruns from the directory.
"""

import json
import os
import subprocess
from itertools import chain
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger

from alphanovo.constants.search import ACCEPT_PROBABILITY, DECOY_PREFIX
from alphanovo.entrapment.accepted_psms import passes_percolator_probability, target_proteins
from alphanovo.entrapment.estimators import estimate_panel, flag_entrapment_hits, panel_pairs, panel_sides
from alphanovo.entrapment.panels import SEARCHABLE_MAX_LENGTH
from alphanovo.utils.figures import layout
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style
from alphanovo.utils.figures.units import PT_PER_INCH, PT_PER_MM
from alphanovo.utils.logging import configure_logging
from experiments.entrapment.build import INTACT_PANEL_PREFIX, PATHS
from experiments.entrapment.calibration import (
    CALIBRATION_TILES,
    WORKING_LEVEL,
    calibration_grid,
    calibration_tile,
    estimator_legend,
    place_grid,
    tile_title,
)
from experiments.entrapment.dia import REPOSITORY_ROOT

FRAGPIPE_ROOT = PATHS["fragpipe_root"]
FRAGPIPE_BIN = FRAGPIPE_ROOT / "bin" / "fragpipe"
PHILOSOPHER_TOOL = Path("Philosopher") / "philosopher-v5.1.1"
PHILOSOPHER_BIN = FRAGPIPE_ROOT / "tools" / PHILOSOPHER_TOOL
WORKFLOW_TEMPLATE = FRAGPIPE_ROOT / "workflows" / "Default.workflow"
VARIABLE_MODS = (
    "15.9949,M,true,3; 42.0106,[^,false,1; 79.96633,STY,false,3; -17.0265,nQnC,false,1; -18.0106,nE,false,1; "
    "4.025107,K,false,2; 6.020129,R,false,2; 8.014199,K,false,2; 10.008269,R,false,2; 0.0,site_10,false,1; "
    "0.0,site_11,false,1; 0.0,site_12,false,1; 0.0,site_13,false,1; 0.0,site_14,false,1; 0.0,site_15,false,1; "
    "0.0,site_16,false,1"
)
# The compute nodes have no system Java; this shared JDK is reachable from every node.
JAVA_HOME = PATHS["java_home"]
CLUSTERS = {"hpcl10": {"partition": "p.hpcl10", "qos": "normal_mann", "login_host": "hpcl11"}}
CPUS = 32
JOB_MEM_GB = 64
HEAP_GB = 48
TIME_LIMIT = "04:00:00"
EXPERIMENT_NAME = "dda"
DDA_OUTPUT_ROOT = PATHS["dda_output_root"]
FDR_LEVELS = (0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02, 0.03, 0.05)
MIN_LENGTH = 9
PSM_COLUMNS = ["Peptide", "Probability", "Protein", "Mapped Proteins"]
DEFAULT_PANEL_DIR = REPOSITORY_ROOT / "results" / "entrapment_dda"
PAGE_W_PT = plot_settings.preset_sizes["single"] * PT_PER_MM

app = typer.Typer(add_completion=False, help=__doc__)


def _philosopher(arguments: list[str], cwd: Path, executable: Path = PHILOSOPHER_BIN) -> None:
    subprocess.run([str(executable), *arguments], cwd=cwd, check=True)  # noqa: S603


def _filter_arguments(level: float) -> list[str]:
    return ["--psm", f"{level:g}", "--pep", f"{level:g}", "--ion", f"{level:g}"]


def _write_workflow(target_decoy_fasta: Path, destination: Path) -> None:
    """Default FragPipe workflow with the settings of the metaproteome searches.

    Strict trypsin allows one missed cleavage and up to ``SEARCHABLE_MAX_LENGTH`` residues with
    at most one variable modification, methionine oxidation; protein N-terminal acetylation and
    N-terminal methionine clipping are off. ProteinProphet is off and the report filters at PSM,
    ion and peptide level, so the appended and entrapment entries, each a one-peptide protein,
    are judged by the same FDR method as the metaproteome searches.
    """
    overrides = {
        "database.db-path": str(target_decoy_fasta),
        "msfragger.misc.slice-db": "1",
        "msfragger.calibrate_mass": "0",
        "msfragger.allowed_missed_cleavage_1": "1",
        "msfragger.digest_max_length": str(SEARCHABLE_MAX_LENGTH),
        "msfragger.max_variable_mods_per_peptide": "1",
        "msfragger.clip_nTerm_M": "false",
        "msfragger.table.var-mods": VARIABLE_MODS,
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


def _target_decoy_fasta(run_dir: Path) -> Path:
    (db_path,) = [
        line.split("=", 1)[1]
        for line in (run_dir / "search.workflow").read_text(encoding="utf-8").splitlines()
        if line.startswith("database.db-path=")
    ]
    return Path(db_path)


def filter_level(
    run_dir: Path,
    target_decoy_fasta: Path,
    level: float,
    experiment_name: str = EXPERIMENT_NAME,
    executable: Path = PHILOSOPHER_BIN,
) -> None:
    """Rerun Philosopher's filter and report at one FDR level in its own workspace."""
    level_dir = run_dir / "sweep" / f"fdr_{level:g}"
    level_dir.mkdir(parents=True)
    _philosopher(["workspace", "--init", "--nocheck"], level_dir, executable)
    _philosopher(["database", "--annotate", str(target_decoy_fasta), "--prefix", DECOY_PREFIX], level_dir, executable)
    _philosopher(
        ["filter", *_filter_arguments(level), "--tag", DECOY_PREFIX, "--pepxml", str(run_dir / experiment_name)],
        level_dir,
        executable,
    )
    _philosopher(["report"], level_dir, executable)
    _philosopher(["workspace", "--clean", "--nocheck"], level_dir, executable)
    if not (level_dir / "psm.tsv").is_file():
        raise RuntimeError(f"philosopher wrote no psm.tsv in {level_dir}")


@app.command()
def search(run_dir: Path = typer.Option(..., help="A directory written by intact.py prepare-dda.")) -> None:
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
        filter_level(run_dir, target_decoy_fasta, level)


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
    columns = [*PSM_COLUMNS, "Spectrum"] if runs is not None else PSM_COLUMNS
    frame = pd.read_csv(psm_path, sep="\t", usecols=columns, keep_default_na=False)
    proteins = frame[["Protein", "Mapped Proteins"]].apply(lambda row: target_proteins(row.to_dict()), axis=1)
    frame = frame.loc[proteins.map(bool)].copy()
    if runs is not None:
        frame["run"] = frame["Spectrum"].str.rsplit(".", n=3).str[0]
        if set(frame["run"]) - runs:
            raise ValueError(f"Unexpected acquisitions in {psm_path}")
    return flag_entrapment_hits(frame, proteins.loc[frame.index].map(";".join), frame["Peptide"], MIN_LENGTH)


def sweep_rows(
    receipt: dict,
    accepted_by_level: dict[float, pd.DataFrame],
    max_length: int | None,
    runs: list[str] | None = None,
) -> list[dict]:
    """Evaluate every estimator at every FDR level and evidence filter for one panel.

    Panel members longer than ``max_length``, the search's digest bound, cannot be identified
    whole and are not counted. The paired estimator ranks by the best Percolator
    probability of each peptide, the DDA counterpart of ranking by PEP. If ``runs`` is
    supplied, count each acquisition separately using the pooled-filtered rows, including
    empty runs.
    """
    target_panel, entrap_panel = panel_sides(receipt, MIN_LENGTH, max_length)
    pairs = panel_pairs(receipt, MIN_LENGTH, max_length)
    rows = []
    for level, accepted in sorted(accepted_by_level.items()):
        populations = [(None, accepted)] if runs is None else [(run, accepted.loc[accepted.run == run]) for run in runs]
        for run, population in populations:
            for evidence_filter, subset in (
                ("none", population),
                ("accept_list", population[population["Probability"].map(passes_percolator_probability).astype(bool)]),
            ):
                rows.append(
                    {
                        **({"run": run} if run is not None else {}),
                        "target": receipt["target"],
                        "donor": receipt["entrap"],
                        "arm": "shuffled" if pairs is not None else "foreign",
                        "evidence_filter": evidence_filter,
                        "fdr_level": level,
                        **estimate_panel(
                            subset, target_panel, entrap_panel, pairs, "Probability", higher_is_better=True
                        ),
                    }
                )
    return rows


@app.command()
def analyze(
    output_root: Path = typer.Option(DDA_OUTPUT_ROOT),
    panel_prefix: str = typer.Option(INTACT_PANEL_PREFIX),
) -> None:
    """Sweep every completed DDA search of one generation and write the estimator table."""
    configure_logging()
    rows = []
    for run_dir in sorted(output_root.glob(f"*/dda_{panel_prefix}_*")):
        if not all(sweep_psm(run_dir, level).is_file() for level in FDR_LEVELS):
            logger.warning("{}: sweep incomplete, skipped", run_dir)
            continue
        receipt = json.loads((run_dir / "entrapment_sets.json").read_text(encoding="utf-8"))
        rows.extend(
            sweep_rows(
                receipt,
                {level: load_accepted(sweep_psm(run_dir, level)) for level in FDR_LEVELS},
                SEARCHABLE_MAX_LENGTH,
            )
        )
        logger.info("swept {}", run_dir)
    if not rows:
        raise RuntimeError(f"no completed DDA searches under {output_root}")
    sweep = pd.DataFrame(rows)
    table_path = output_root / "dda_qsweep.csv"
    sweep.to_csv(table_path, index=False)
    working = sweep[sweep.fdr_level == WORKING_LEVEL]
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
        working.groupby(["arm", "evidence_filter"])[["lower_bound", "combined", "paired"]].mean().round(3).to_string(),
    )


@app.command()
def panels(
    output_root: Path = typer.Option(DDA_OUTPUT_ROOT),
    out_dir: Path = typer.Option(DEFAULT_PANEL_DIR),
) -> None:
    """Render the four calibration tiles of the DDA sweep as one lettered supplementary figure.

    The page is one column wide and laid out in points like Figure 3: the tiles are drawn,
    the room their ticks, labels and titles take is measured, and the tiles are resized until
    those decorations fill the width; the page is as tall as what it holds.
    """
    configure_logging()
    sweep = pd.read_csv(output_root / "dda_qsweep.csv")
    apply_panel_style()
    fig = plt.figure(figsize=(PAGE_W_PT / PT_PER_INCH, PAGE_W_PT / PT_PER_INCH), dpi=plot_settings.export["dpi"])
    axes = [fig.add_axes([0, 0, 0.1, 0.1]) for _ in CALIBRATION_TILES]
    for ax, (arm, estimators, evidence_filter) in zip(axes, CALIBRATION_TILES, strict=True):
        calibration_tile(ax, sweep, arm, list(estimators), evidence_filter, "fdr_level")
        ax.set_title(tile_title(arm, evidence_filter, f"PSM probability ≥ {ACCEPT_PROBABILITY}", wrap=True))
    legend = estimator_legend(fig)

    def place() -> list[float]:
        grid = calibration_grid(fig, axes, legend, 0.0, 0.0, PAGE_W_PT)
        fig.set_size_inches(PAGE_W_PT / PT_PER_INCH, grid.bottom / PT_PER_INCH)
        place_grid(fig, axes, legend, grid)
        return [grid.bottom, *chain.from_iterable(grid.boxes)]

    layout.settle_layout(fig, place)
    grid = calibration_grid(fig, axes, legend, 0.0, 0.0, PAGE_W_PT)
    for ax, letter, left in zip(axes, "abcd", grid.letters, strict=True):
        layout.panel_letter(fig, left, layout.title_baseline_pt(ax), letter)
    layout.save_artwork(fig, out_dir / "entrapment_dda.pdf")
    plt.close(fig)
    logger.info("wrote {} ({:.1f} x {:.1f} pt)", out_dir / "entrapment_dda.pdf", PAGE_W_PT, grid.bottom)


if __name__ == "__main__":
    app()
