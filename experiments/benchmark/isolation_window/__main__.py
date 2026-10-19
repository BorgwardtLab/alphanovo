"""Generate isolation-window comparison data without standalone figure panels."""

import typer

from experiments.benchmark.isolation_window import (
    analyze,
    precursor_inputs,
    reference_histograms,
    scan_geometry,
    transitions,
)
from experiments.benchmark.isolation_window.prepare import prepare

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
app.command("prepare")(prepare)
app.command("analyze")(analyze.run)
app.command("precursors")(precursor_inputs.run)
app.command("histograms")(reference_histograms.run)
app.command("transitions")(transitions.run)
app.command("scan-geometry")(scan_geometry.run)


if __name__ == "__main__":
    app()
