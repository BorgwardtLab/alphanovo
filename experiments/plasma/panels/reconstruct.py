import shutil
import subprocess
import sys
from pathlib import Path

import typer
from loguru import logger

app = typer.Typer(add_completion=False)
COMMAND_COUNT_MAX = 32
COMMAND_TIMEOUT_SECONDS = 600


def _python_module(module: str, *arguments: str | Path) -> tuple[str, ...]:
    return (sys.executable, "-m", module, *(str(argument) for argument in arguments))


def _cohort_panel_commands(data: Path, panels: Path) -> tuple[tuple[str, ...], ...]:
    sample = "experiments.plasma.panels.plasma_sample_panels"
    ig = "experiments.plasma.panels.ig_panels"
    private = "experiments.plasma.panels.plasma_private_ig_panels"
    cross_donor = "experiments.plasma.panels.plasma_cross_donor_ig_panels"
    return (
        _python_module(sample, "search-yield", "--data-root", data, "--out-dir", panels),
        _python_module(sample, "prep-replication", "--data-root", data, "--out-dir", panels),
        _python_module(sample, "prep-replication-matrix", "--data-root", data, "--out-dir", panels),
        _python_module(ig, "ig-origin-shares", "--data-root", data, "--out-dir", panels),
        _python_module(ig, "dia-confirmed-origins", "--data-root", data, "--out-dir", panels),
        _python_module(ig, "ig-by-donor", "--data-root", data, "--out-dir", panels),
        _python_module(ig, "ig-donor-concordance", "--data-root", data, "--out-dir", panels),
        _python_module(ig, "ig-donor-spread", "--data-root", data, "--out-dir", panels),
        _python_module(ig, "private-pair-counts", "--data-root", data, "--out-dir", panels),
        _python_module(ig, "private-pair-fractions", "--data-root", data, "--out-dir", panels),
        _python_module(private, "private-owner-heatmap", "--data-root", data, "--out-dir", panels),
        _python_module(private, "private-owner-rank", "--data-root", data, "--out-dir", panels),
        _python_module(private, "private-owner-concordance", "--data-root", data, "--out-dir", panels),
        _python_module(private, "private-detection-multiplicity", "--data-root", data, "--out-dir", panels),
        _python_module(private, "private-ig-by-donor", "--data-root", data, "--out-dir", panels),
        _python_module(cross_donor, "--data-root", data, "--out-dir", panels),
        _python_module("experiments.plasma.panels.plasma_literature_panels", "--data-root", data, "--out-dir", panels),
    )


def _origin_panel_commands(data: Path, partial: Path, panels: Path) -> tuple[tuple[str, ...], ...]:
    donut = "experiments.plasma.panels.plasma_origin_donut"
    sankey = "experiments.plasma.panels.plasma_sankey"
    return (
        _python_module("experiments.plasma.panels.plasma_origin_flow", "--data-root", data, "--out-dir", panels),
        _python_module(donut, "partial-origins-pie", "--mapping-dir", partial, "--out-dir", panels),
        _python_module(donut, "grouped-origins-pie", "--data-root", data, "--out-dir", panels),
        _python_module(donut, "alphanovo-origins-pie", "--data-root", data, "--out-dir", panels),
        _python_module(sankey, "render", "--data-root", data, "--out-dir", panels),
        _python_module(sankey, "render-grouped", "--data-root", data, "--out-dir", panels),
    )


def reconstruction_commands(bundle_root: Path, output_root: Path) -> tuple[tuple[str, ...], ...]:
    """Return the bounded, explicit command sequence for every current plasma figure."""
    data = bundle_root / "inputs/cohort"
    bcr = bundle_root / "results/bcr"
    airr = bundle_root / "figure_inputs/airr_matched_records"
    partial = bundle_root / "results/partial_origins_resolved9"
    mirrors = bundle_root / "results/vc_junction_mirrors"
    science = bundle_root / "results/figure_room/panel_science.json"
    panels = output_root / "panels_current"
    report = output_root / "plasma_figure_room.html"
    commands = (
        *_cohort_panel_commands(data, panels),
        *_origin_panel_commands(data, partial, panels),
        _python_module(
            "experiments.plasma.panels.plasma_bcr_panels",
            "run",
            "--results-dir",
            bcr,
            "--ig-fasta-dir",
            airr,
            "--out-dir",
            panels,
        ),
        _python_module(
            "experiments.plasma.panels.vc_junction_mirror_panel",
            "--mirror-dir",
            mirrors,
            "--out-dir",
            panels,
        ),
        _python_module(
            "experiments.plasma.panels.figure4",
            "--data-root",
            data,
            "--results-dir",
            bcr,
            "--ig-fasta-dir",
            airr,
            "--analysis-dir",
            bundle_root / "results",
            "--out-dir",
            panels,
        ),
        _python_module(
            "experiments.plasma.panels.figure_room",
            "--panel-dir",
            panels,
            "--science-path",
            science,
            "--bundle-root",
            bundle_root,
            "--output",
            report,
        ),
    )
    assert len(commands) <= COMMAND_COUNT_MAX
    assert len(commands) == len(set(commands))
    return commands


@app.command()
def render(
    bundle_root: Path = typer.Option(..., "--bundle-root", help="Generation-bound figure data bundle."),
    output_root: Path = typer.Option(..., "--output-root", help="New output directory."),
    command_timeout_seconds: int = typer.Option(
        COMMAND_TIMEOUT_SECONDS,
        "--command-timeout-seconds",
        min=1,
        help="Maximum time for each bounded panel command.",
    ),
) -> None:
    """Rebuild all current plasma panels, Figure 4, and the interactive figure room."""
    if not bundle_root.is_dir():
        raise FileNotFoundError(f"figure bundle not found: {bundle_root}")
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite reconstruction output: {output_root}")
    temporary = output_root.with_name(f".{output_root.name}.tmp")
    if temporary.exists():
        raise FileExistsError(f"stale reconstruction staging directory: {temporary}")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.mkdir()
    try:
        commands = reconstruction_commands(bundle_root, temporary)
        for index, command in enumerate(commands, start=1):
            logger.info("figure command {}/{}: {}", index, len(commands), " ".join(command))
            # The command list contains fixed internal Python modules and never invokes a shell.
            subprocess.run(command, check=True, timeout=command_timeout_seconds)  # noqa: S603
        temporary.replace(output_root)
    except BaseException:
        try:
            shutil.rmtree(temporary)
        except OSError:
            logger.exception("failed to remove reconstruction staging directory {}", temporary)
        raise
    typer.echo(f"Panels: {output_root / 'panels_current'}")
    typer.echo(f"Figure room: {output_root / 'plasma_figure_room.html'}")


if __name__ == "__main__":
    app()
