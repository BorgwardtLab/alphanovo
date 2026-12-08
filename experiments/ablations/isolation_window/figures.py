"""Canonical plotting commands for the isolation-window comparison."""

import typer

from experiments.ablations.isolation_window import reference_histograms

app = typer.Typer(no_args_is_help=True)
app.command("reference-histograms")(reference_histograms.run)


@app.callback()
def main() -> None:
    """Render isolation-window reference histograms."""


if __name__ == "__main__":
    app()
