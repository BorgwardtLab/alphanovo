"""The ``alphanovo`` command, which offers the command-line tools as subcommands."""

import typer

from alphanovo.cli import extend_fasta

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """Work with the peptides that AlphaNovo sequenced from mass spectra."""


app.command("extend-fasta")(extend_fasta.main)
