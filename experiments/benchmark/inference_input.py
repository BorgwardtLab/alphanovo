"""Remove reference annotations from benchmark MGFs before running model inference.

Keep spectrum identities, acquisition headers and fragment peaks. Spectra with
unknown acquisition charge remain in scoring references but are excluded from
inference; a companion file records their positions for restoring predictions.
"""

import os
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import TextIO

import typer

from experiments.benchmark.artifacts import _write_json

INPUT_PLACEHOLDER = "__BENCHMARK_INPUT_MGF__"
_ACQUISITION_HEADERS = ("TITLE=", "SCANS=", "PEPMASS=", "CHARGE=", "RTINSECONDS=")
app = typer.Typer(add_completion=False)


def _acquisition_line(row: str) -> bool:
    value = row.strip()
    return (
        not value
        or value in {"BEGIN IONS", "END IONS"}
        or value.startswith(_ACQUISITION_HEADERS)
        or ("=" not in value and value[0] in "+-.0123456789")
    )


def _known_charge(block: list[str]) -> bool:
    charges = [row.strip().removeprefix("CHARGE=") for row in block if row.startswith("CHARGE=")]
    if len(charges) != 1:
        raise ValueError("every reference MGF spectrum requires an explicit acquisition charge")
    charge = int(charges[0].removesuffix("+"))
    if charge < 0:
        raise ValueError("reference acquisition charge must be nonnegative; zero denotes unavailable")
    return charge > 0


def _stage_blocks(reference: TextIO, output: TextIO) -> list[bool]:
    available = []
    block = None
    emitted = False
    for line in reference:
        value = line.strip()
        if value == "BEGIN IONS":
            if block is not None:
                raise ValueError("native MGF source has nested spectrum blocks")
            block = [line]
            continue
        if block is None:
            if not value and emitted:
                output.write(line)
            continue
        block.append(line)
        if value != "END IONS":
            continue
        known = _known_charge(block)
        available.append(known)
        if known:
            output.writelines(row for row in block if _acquisition_line(row))
            emitted = True
        block = None
    if block is not None:
        raise ValueError("native MGF source has an unterminated spectrum block")
    return available


def _dense_native_ids(source: Path, target: TextIO) -> None:
    index = -1
    with source.open() as handle:
        for line in handle:
            output = line
            if line.strip() == "BEGIN IONS":
                index += 1
            if line.startswith("TITLE="):
                output = f"TITLE=Index={index}\n"
            elif line.startswith("SCANS="):
                output = f"SCANS={index}\n"
            target.write(output)


def stage_mgf(source: Path, target: Path) -> None:
    """Copy spectra and acquisition headers while excluding reference annotations.

    Parameters
    ----------
    source : Path
        Labelled reference MGF whose spectrum identities and order are retained.
    target : Path
        Separate inference input, replaced atomically on every invocation.
        Spectra with unknown charge remain in scoring references and are
        excluded from inference; a receipt maps inference IDs to source
        spectrum positions.
    """
    if source.resolve() == target.resolve():
        raise ValueError("reference MGF and inference input must have different paths")
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(descriptor, "w") as output, source.open() as reference:
            available = _stage_blocks(reference, output)
        if not all(available):
            dense_descriptor, dense_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
            try:
                with os.fdopen(dense_descriptor, "w") as output:
                    _dense_native_ids(Path(temporary), output)
                os.replace(dense_name, temporary)
            finally:
                Path(dense_name).unlink(missing_ok=True)
        os.replace(temporary, target)
        _write_json(
            target.with_suffix(target.suffix + ".availability.json"),
            {
                "source": str(source.resolve()),
                "source_spectra": len(available),
                "native_spectra": sum(available),
                "source_rows": [i for i, known in enumerate(available) if known],
                "unavailable_rows": [i for i, known in enumerate(available) if not known],
                "unavailable_reason": "unavailable_acquisition_charge",
            },
            replace=True,
        )
    finally:
        Path(temporary).unlink(missing_ok=True)


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def run(context: typer.Context, source: Path, target: Path) -> None:
    """Prepare an unlabelled MGF and run the native command following ``--``."""
    command = context.args
    if not command or not any(INPUT_PLACEHOLDER in argument for argument in command):
        raise typer.BadParameter("native command must contain the benchmark input placeholder")
    stage_mgf(source, target)
    command = [argument.replace(INPUT_PLACEHOLDER, shlex.quote(str(target.resolve()))) for argument in command]
    result = subprocess.run(command, check=False)  # noqa: S603
    raise typer.Exit(result.returncode)


if __name__ == "__main__":
    app()
