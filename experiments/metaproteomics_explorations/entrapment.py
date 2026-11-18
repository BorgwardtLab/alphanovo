"""Evaluate the pooled gut search with paired shuffled entrapment controls.

Submit with the shared search-stage executor. Preparation generates
controls from the original predictions, followed by the pooled FragPipe search,
the Philosopher threshold sweep and rendering.
"""

import shutil
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyteomics import fasta

from alphanovo.cli import dda_search, extend_fasta
from alphanovo.cli.search import submit_stages
from alphanovo.entrapment.controls import prediction_universe, shuffled_controls, write_interleaved_database
from alphanovo.entrapment.panels import SHUFFLED_SEED, universe_screen_receipt
from alphanovo.utils.fasta_mapping import read_fasta_records
from alphanovo.utils.figures import layout
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style
from alphanovo.utils.figures.units import PT_PER_INCH, PT_PER_MM
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.entrapment import calibration, dda
from experiments.metaproteomics_explorations.metaproteome_inputs import read_json, write_json

DEFAULT_CONFIG = Path(__file__).with_suffix(".yaml")
app = typer.Typer(add_completion=False, no_args_is_help=True)


class Stage(StrEnum):
    """Dependent steps of the pooled shuffled-control experiment."""

    PREPARE = "prepare"
    SEARCH = "search"
    ANALYZE = "analyze"
    RENDER = "render"


def prepare_controls(config: dict, prepared: dict) -> dict:
    """Construct controls and keep the candidates that received one.

    Parameters
    ----------
    config : dict
        Source, output, scratch and preparation resources.
    prepared : dict
        Existing pooled search preparation record.

    Returns
    -------
    dict
        Complete pairing and screening receipt.
    """
    root = Path(config["paths"]["output_dir"])
    source = Path(config["source_root"])
    original = prepared["candidate_populations"]["pooled"]
    records = list(read_fasta_records(original["targets"]))
    source_targets = {normalize_peptide_sequence(sequence) for _, sequence in records}
    if len(source_targets) != len(records):
        raise ValueError("Frozen candidate FASTA contains repeated I/L-equivalent sequences")
    runs = read_json(source / "inputs" / "COMPLETE.json")["runs"]
    universe, patterns = prediction_universe([Path(run["prediction"]) for run in runs])
    logger.info("Screening against {} proposed sequences and {} bag patterns", len(universe), len(patterns))
    pairs, iterations, dropped = shuffled_controls(
        sorted(source_targets),
        universe,
        patterns,
        extend_fasta.load_reference_fasta([Path(prepared["common_reference"])]),
        Path(config["scratch_root"]) / "shuffle_candidates.csv",
        workers=config["workflow"]["stages"]["prepare"]["cpus_per_task"],
    )
    targets = {parent for parent, _ in pairs}
    target_path = root / "inputs" / "targets.faa"
    with target_path.open("x") as handle:
        fasta.write(
            ((header, sequence) for header, sequence in records if normalize_peptide_sequence(sequence) in targets),
            output=handle,
        )
    receipt = {
        "target": "pooled",
        "entrap": "shuffled",
        "r": len(pairs) / len(targets),
        "n_target": len(targets),
        "n_source_target": len(source_targets),
        "dropped_unshufflable_targets": dropped,
        "n_entrap": len(pairs),
        "T_A": [parent for parent, _ in pairs],
        "E_A": [control for _, control in pairs],
        "pairs": pairs,
        "shuffle_seed": SHUFFLED_SEED,
        "target_universe_screen": universe_screen_receipt(),
        "inputs": {
            "targets": str(target_path),
            "source_targets": original["targets"],
            "retention": original["retention"],
            "reference": prepared["common_reference"],
            "predictions": [run["prediction"] for run in runs],
        },
        "prediction_universe_sequences": len(universe),
        "prediction_universe_bag_patterns": len(patterns),
        "selection": prepared["selection"],
        "shuffle_filter_iterations": iterations,
    }
    write_json(root / "entrapment_sets.json", receipt)
    return receipt


def _prepare(config: DictConfig) -> None:
    root = Path(config.paths.output_dir)
    inputs = root / "inputs"
    inputs.mkdir(exist_ok=False)
    prepared = read_json(Path(config.source_root) / "PREPARED.json")
    receipt = prepare_controls(config, prepared)
    original = next(row for row in prepared["searches"] if row["name"] == "pooled_augmented")
    standard = next(row for row in prepared["searches"] if row["name"] == "pooled_standard")
    database = inputs / "pooled_shuffled.faa"
    write_interleaved_database(
        Path(receipt["inputs"]["targets"]), Path(standard["database"]), receipt["pairs"], database
    )
    search_config = OmegaConf.load(original["config"])
    workflow = inputs / "pooled_shuffled.workflow"
    manifest = inputs / "pooled_shuffled.fp-manifest"
    shutil.copyfile(search_config.paths.fragpipe_manifest, manifest)
    contents = dda_search.read_workflow(Path(search_config.paths.fragpipe_workflow))
    contents, replacements = dda_search.DATABASE_LINE.subn(lambda match: match[1] + str(database), contents)
    if replacements != 1:
        raise ValueError("The saved workflow must have exactly one database path")
    workflow.write_text(contents)
    search_config.paths.target_decoy_fasta = str(database)
    search_config.paths.fragpipe_workflow = str(workflow)
    search_config.paths.fragpipe_manifest = str(manifest)
    search_config.paths.output_dir = str(root / "search")
    search_config.paths.scratch_root = config.scratch_root
    search_config.workflow.stages.search = config.workflow.stages.search
    search_config.workflow.executor = config.workflow.executor
    OmegaConf.save(search_config, inputs / "search.yaml", resolve=True)
    write_json(
        root / "PREPARED.json",
        {"source": original["config"], "config": str(inputs / "search.yaml"), "runs": original["run_stems"]},
    )


def _search(config: DictConfig) -> None:
    root = Path(config.paths.output_dir)
    search_config = OmegaConf.load(read_json(root / "PREPARED.json")["config"])
    dda_search.run_dda_search(search_config, scratch_root=Path(config.scratch_root))


def _analyze(config: DictConfig) -> None:
    root = Path(config.paths.output_dir)
    prepared = read_json(root / "PREPARED.json")
    search_config = OmegaConf.load(prepared["config"])
    settings = dda_search.workflow_fields(Path(search_config.paths.fragpipe_workflow).read_text())
    max_length = int(settings["msfragger.digest_max_length"])
    receipt = read_json(root / "entrapment_sets.json")
    executable = Path(search_config.tools.tools_folder) / dda.PHILOSOPHER_TOOL
    pooled, by_run = [], []
    for level in dda.FDR_LEVELS:
        dda.filter_level(
            root / "search",
            Path(search_config.paths.target_decoy_fasta),
            level,
            search_config.msfragger.experiment,
            executable,
        )
        hits = dda.load_accepted(dda.sweep_psm(root / "search", level), set(prepared["runs"]))
        combined = dda.sweep_rows(receipt, {level: hits}, max_length=max_length)
        pooled.extend(combined)
        by_run.extend(dda.sweep_rows(receipt, {level: hits}, max_length=max_length, runs=prepared["runs"]))
        logger.info("FDR {}: {}", level, combined)
    pd.DataFrame(pooled).to_csv(root / "dda_qsweep.csv", index=False)
    pd.DataFrame(by_run).to_csv(root / "dda_qsweep_per_run.csv", index=False)
    working = [row for row in pooled if row["fdr_level"] == calibration.WORKING_LEVEL]
    before, after = working
    write_json(
        root / "entrapment_summary.json",
        {
            "counting_unit": "distinct I/L-equivalent complete candidate and shuffled-control sequences",
            "denominator": "accepted candidate plus entrapment peptides, excluding reference-shared assignments",
            "min_length": dda.MIN_LENGTH,
            "max_length": max_length,
            "working_level": calibration.WORKING_LEVEL,
            "estimates": working,
            "retained_candidates_fraction": after["N_T"] / before["N_T"],
        },
    )


def render_calibration(root: Path) -> None:
    """Draw the two pooled shuffled-control comparisons using Figure 3 styling.

    Parameters
    ----------
    root : pathlib.Path
        Directory containing ``dda_qsweep.csv`` and receiving PDF/PNG artwork.
    """
    sweep = pd.read_csv(root / "dda_qsweep.csv")
    apply_panel_style()
    width = plot_settings.preset_sizes["single"] * PT_PER_MM
    fig = plt.figure(figsize=(width / PT_PER_INCH, width / PT_PER_INCH), dpi=plot_settings.export["dpi"])
    axes = [fig.add_axes([0, 0, 0.1, 0.1]) for _ in range(2)]
    for ax, evidence in zip(axes, ("none", "accept_list"), strict=True):
        calibration.calibration_tile(
            ax, sweep, "shuffled", list(calibration.ESTIMATOR_STYLE), evidence, "fdr_level", annotation_format=".4f"
        )
        ax.set_title(calibration.tile_title("shuffled", evidence, "PSM probability ≥ 0.99", wrap=True))
    legend = calibration.estimator_legend(fig)
    note = fig.text(
        0,
        0,
        "denominator: accepted candidate + entrapment peptides",
        ha="center",
        va="top",
        fontsize=plot_settings.font_sizes["small"],
    )

    def place() -> list[float]:
        grid = calibration.calibration_grid(fig, axes, legend, 0, 0, width)
        note_top = grid.bottom + layout.LEGEND_GAP_PT
        note_extent = layout.extent_pt(fig, [note])
        height = note_top + note_extent[3] - note_extent[1]
        fig.set_size_inches(width / PT_PER_INCH, height / PT_PER_INCH)
        calibration.place_grid(fig, axes, legend, grid)
        note.set_position(layout.page_point(fig, width / 2, note_top))
        return [height, *grid.boxes[0]]

    layout.settle_layout(fig, place)
    for ax, letter in zip(axes, "ab", strict=True):
        left = ax.get_position().x0 * width - layout.decorations_pt(ax)[0]
        layout.panel_letter(fig, left, layout.title_baseline_pt(ax), letter)
    layout.save_artwork(fig, root / "entrapment_calibration.pdf")
    plt.close(fig)


def _run_stage(config: DictConfig, stage: Stage) -> None:
    OmegaConf.resolve(config)
    root = Path(config.paths.output_dir)
    configure_logging(root / f"{stage.value}.log")
    if stage == Stage.RENDER:
        render_calibration(root)
    else:
        {Stage.PREPARE: _prepare, Stage.SEARCH: _search, Stage.ANALYZE: _analyze}[stage](config)


@app.command("run")
def run(
    stage: Annotated[Stage, typer.Option()],
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = DEFAULT_CONFIG,
) -> None:
    """Execute one stage inside an existing SLURM allocation."""
    _run_stage(OmegaConf.load(config), stage)


@app.command("submit")
def submit(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = DEFAULT_CONFIG,
    stage: Annotated[
        Stage | None, typer.Option(help="Submit only this stage, using existing inputs when needed.")
    ] = None,
) -> None:
    """Submit the dependent stages with the shared SLURM executor."""
    configuration = OmegaConf.load(config)
    root = Path(configuration.paths.output_dir)
    steps = (stage,) if stage is not None else tuple(Stage)
    if Stage.PREPARE in steps:
        root.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(configuration, root / "entrapment.yaml", resolve=True)
    jobs = submit_stages(
        configuration,
        steps,
        {step.value: (_run_stage, (step,)) for step in steps},
        "submitted_jobs.json" if stage is None else f"submitted_{stage.value}.json",
    )
    for name, job_id in jobs.items():
        typer.echo(f"{name}={job_id}")


if __name__ == "__main__":
    app()
