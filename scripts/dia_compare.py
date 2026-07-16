#!/usr/bin/env python3
"""Compare same-version and historical DIA pipeline outputs."""

import json
from os import link
from pathlib import Path
from uuid import uuid4

import typer

from alphanovo.cli.dia_compare import (
    assert_exact_table,
    compare_historical_reports,
    compare_prediction_directories,
)

app = typer.Typer(no_args_is_help=True)


def _write_json(output: Path, report: dict[str, object]) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            f"{json.dumps(report, allow_nan=False, indent=2, sort_keys=True)}\n",
            encoding="utf-8",
        )
        try:
            link(temporary, output)
        except FileExistsError as error:
            raise FileExistsError(f"Refusing to overwrite existing output: {output}") from error
    finally:
        temporary.unlink(missing_ok=True)


@app.command()
def exact(reference: Path, candidate: Path, output: Path | None = None) -> None:
    """Require exact scientific equality after canonical ordering."""
    if reference.is_dir() and candidate.is_dir():
        report = compare_prediction_directories(reference, candidate)
    elif reference.is_file() and candidate.is_file():
        assert_exact_table(reference, candidate)
        report = {
            "reference": str(reference),
            "candidate": str(candidate),
            "exact": True,
        }
    else:
        raise ValueError("Reference and candidate must both be files or both be directories.")

    if output is None:
        typer.echo(json.dumps(report, allow_nan=False, indent=2, sort_keys=True))
    else:
        _write_json(output, report)


@app.command()
def historical(reference: Path, candidate: Path, output: Path, fdr: float = 0.01) -> None:
    """Write a descriptive cross-version DIA-NN report comparison."""
    _write_json(output, compare_historical_reports(reference, candidate, fdr))


if __name__ == "__main__":
    app()
