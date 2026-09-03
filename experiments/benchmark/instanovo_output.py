"""Validate whole-file InstaNovo prediction outputs before publication."""

from __future__ import annotations

import csv
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help="Validate a whole-file InstaNovo prediction CSV.")


# Keep group mode because callers invoke the explicit ``validate`` subcommand.
@app.callback()
def main() -> None:
    """Validate InstaNovo prediction artifacts."""


def _count_mgf_spectra(path: Path) -> int:
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if "BEGIN IONS" in line and line.strip() == "BEGIN IONS":
                count += 1
    return count


def _count_csv_rows(path: Path) -> int:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"prediction CSV is empty: {path}") from exc
        if not header or any(not column.strip() for column in header):
            raise ValueError(f"prediction CSV has an invalid header: {path}")
        rows = 0
        for line_number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(
                    f"prediction CSV row {line_number} has {len(row)} fields, expected {len(header)}: {path}"
                )
            rows += 1
    return rows


def _validate(mgf: Path, prediction_csv: Path) -> tuple[bool | None, str]:
    try:
        expected = _count_mgf_spectra(mgf)
    except (OSError, UnicodeError) as exc:
        return None, f"could not inspect source MGF: {exc}"
    try:
        observed = _count_csv_rows(prediction_csv)
    except OSError as exc:
        return None, f"could not inspect prediction CSV: {exc}"
    except (UnicodeError, csv.Error, ValueError) as exc:
        return False, str(exc)
    if observed != expected:
        return False, f"prediction CSV has {observed} data rows, expected {expected} spectra: {prediction_csv}"
    return True, f"valid prediction CSV: {prediction_csv} ({observed} rows)"


@app.command()
def validate(mgf: Path, prediction_csv: Path) -> None:
    """Require one parseable prediction row per MGF spectrum.

    Parameters
    ----------
    mgf : Path
        Source MGF whose ``BEGIN IONS`` records define the expected row count.
    prediction_csv : Path
        InstaNovo prediction CSV to validate.
    """
    valid, detail = _validate(mgf, prediction_csv)
    typer.echo(detail, err=valid is not True)
    if valid is None:
        raise typer.Exit(2)
    if not valid:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
