#!/bin/bash
#SBATCH --job-name=missing_five_v083
#SBATCH --partition=p.hpcl91,p.hpcl94g
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --array=0-23%2
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/missing_five_v083_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/missing_five_v083_%A_%a.err
set -euo pipefail
export PATH="/fs/home/hartout/.pixi/bin:$PATH"

if (( $# != 0 )); then
  echo "FATAL: this launcher accepts no positional arguments" >&2
  exit 64
fi

readonly REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
readonly SUITE_ROOT=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
readonly LOG_ROOT="$SUITE_ROOT/logs"
readonly TASK_ID="${SLURM_ARRAY_TASK_ID:?submit this launcher as its declared SLURM array}"

if [[ ! "$TASK_ID" =~ ^([0-9]|1[0-9]|2[0-3])$ ]]; then
  echo "FATAL: SLURM_ARRAY_TASK_ID must be in [0, 23], got '$TASK_ID'" >&2
  exit 64
fi

cd "$REPO"
mkdir -p "$LOG_ROOT"
uv run --frozen --no-sync python - "$TASK_ID" <<'PY'

import csv
import os
import shlex
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import typer

from experiments.benchmark.derive_five_v083_predictions import (
    EXPECTED_DERIVED_MODELS,
    NATIVE_CTC_MODELS,
    applicable_competitors,
)
from experiments.benchmark.models.competitor_runner import build_run_command, output_ext
from experiments.benchmark.registry import ModelSpec, load_models

CELL = "five_deleaked"
SOURCE_CELL = "five_leaked"
SUITE_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628")
CURATED_ROOT = SUITE_ROOT / "curated" / "five_v083_deleaked"
MISSING_MGF_ROOT = CURATED_ROOT / "missing_mgf"
OUTPUT_ROOT = SUITE_ROOT / "predictions" / f".{CELL}_missing"
MODELS_PATH = Path("experiments/benchmark/config/models.yaml")
EXPECTED_MODELS = EXPECTED_DERIVED_MODELS
MISSING_SPECIES = (
    ("Chromera_Velia", 236),
    ("Monodelphis_domestica", 175),
    ("Oryzias_latipes", 212),
)
SPARSE_OUTPUT_MODELS = frozenset({"AdaNovo", "Casanovo", "ModaNovo"})
TASK_COUNT = len(EXPECTED_MODELS) * len(MISSING_SPECIES)

app = typer.Typer(add_completion=False)


def _count_mgf_spectra(path: Path, expected_rows: int) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"missing curated augmentation MGF: {path}")
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.rstrip("\r\n") == "BEGIN IONS":
                count += 1
                if count > expected_rows:
                    raise ValueError(f"augmentation MGF has more than {expected_rows} spectra: {path}")
    if count != expected_rows:
        raise ValueError(f"augmentation MGF row mismatch for {path}: {count}/{expected_rows}")
    return count


def _count_delimited_rows(path: Path, delimiter: str, expected_rows: int) -> int:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        header = next(reader, None)
        if not header or any(column == "" for column in header):
            raise ValueError(f"prediction table has no valid header: {path}")
        count = 0
        for row in reader:
            if not row:
                raise ValueError(f"prediction table contains a blank record: {path}")
            count += 1
            if count > expected_rows:
                raise ValueError(f"prediction table has more than {expected_rows} rows: {path}")
    return count


def _count_mztab_rows(path: Path, expected_rows: int) -> int:
    header_width: int | None = None
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\r\n").split("\t")
            if fields[0] == "PSH":
                if header_width is not None:
                    raise ValueError(f"mzTab has multiple PSH records: {path}")
                header_width = len(fields)
            elif fields[0] == "PSM":
                if header_width is None or len(fields) != header_width:
                    raise ValueError(f"mzTab has a malformed PSM record: {path}")
                count += 1
                if count > expected_rows:
                    raise ValueError(f"mzTab has more than {expected_rows} PSM rows: {path}")
    if header_width is None:
        raise ValueError(f"mzTab has no PSH record: {path}")
    return count


def _count_output_rows(path: Path, model: ModelSpec, expected_rows: int) -> int:
    if model.output_format == "mztab":
        return _count_mztab_rows(path, expected_rows)
    if model.output_format == "csv":
        return _count_delimited_rows(path, ",", expected_rows)
    if model.output_format == "tsv":
        return _count_delimited_rows(path, "\t", expected_rows)
    raise ValueError(f"unsupported registered output format for {model.name}: {model.output_format}")


def _valid_output_rows(model: ModelSpec, actual_rows: int, expected_spectra: int) -> bool:
    if model.name in SPARSE_OUTPUT_MODELS:
        return actual_rows <= expected_spectra
    return actual_rows == expected_spectra


def _reject_existing_output(output: Path, model: ModelSpec, expected_rows: int) -> None:
    if not os.path.lexists(output):
        return
    if not output.is_file() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite non-regular output path: {output}")
    try:
        existing_rows = _count_output_rows(output, model, expected_rows)
    except (OSError, UnicodeError, ValueError) as error:
        raise FileExistsError(f"refusing to overwrite malformed existing output {output}: {error}") from error
    state = "complete" if _valid_output_rows(model, existing_rows, expected_rows) else "incomplete"
    raise FileExistsError(
        f"refusing to overwrite {state} existing output for {model.name} "
        f"({existing_rows}/{expected_rows} rows): {output}"
    )

def _run_model(command: list[str], model: ModelSpec) -> subprocess.CompletedProcess:
    if model.name != "PiHelixNovo2":
        return subprocess.run(command, check=False)
    with TemporaryDirectory(prefix="pihelixnovo2-", dir="/tmp") as temporary_directory:
        environment = os.environ.copy()
        environment["PIHELIXNOVO2_TMPDIR"] = temporary_directory
        return subprocess.run(command, check=False, env=environment)



@app.command()
def main(task_id: int = typer.Argument(..., min=0, max=TASK_COUNT - 1)) -> None:
    """Run one registered model and missing-species pair.

    Parameters
    ----------
    task_id : int
        Zero-based SLURM array task identifier in the closed interval [0, 23].
    """
    models = applicable_competitors(load_models(MODELS_PATH))
    model_names = tuple(model.name for model in models)
    if model_names != EXPECTED_MODELS:
        raise RuntimeError(f"applicable competitor registry drifted: {model_names!r} != {EXPECTED_MODELS!r}")
    if len(models) * len(MISSING_SPECIES) != TASK_COUNT:
        raise RuntimeError(f"invalid launcher cross-product size: {len(models)} x {len(MISSING_SPECIES)}")

    model_index, species_index = divmod(task_id, len(MISSING_SPECIES))
    model = models[model_index]
    species, expected_rows = MISSING_SPECIES[species_index]
    if model.kind != "competitor":
        raise RuntimeError(f"array mapping selected non-competitor model: {model.name}")
    if model.name.startswith("AlphaNovo") or model.name == "RNoVA" or model.name in NATIVE_CTC_MODELS:
        raise RuntimeError(f"array mapping selected prohibited model: {model.name}")
    if not model.applies_to(SOURCE_CELL) or not model.applies_to(CELL):
        raise RuntimeError(f"array mapping selected model inapplicable to prediction reuse: {model.name}")

    mgf = MISSING_MGF_ROOT / f"{species}.mgf"
    output = OUTPUT_ROOT / model.name / f"{species}.{output_ext(model)}"
    observed_spectra = _count_mgf_spectra(mgf, expected_rows)
    _reject_existing_output(output, model, expected_rows)
    output.parent.mkdir(parents=True, exist_ok=True)

    command = build_run_command(model, mgf, output)
    typer.echo(
        f"RUN: array={task_id} model={model.name} species={species} "
        f"spectra={observed_spectra} output={output}"
    )
    typer.echo(f"COMMAND: {shlex.join(command)}")
    completed = _run_model(command, model)
    if completed.returncode != 0:
        raise RuntimeError(f"{model.name} exited with status {completed.returncode}: {output}")
    if not output.is_file() or output.is_symlink():
        raise RuntimeError(f"{model.name} did not create a regular prediction file: {output}")

    actual_rows = _count_output_rows(output, model, expected_rows)
    if not _valid_output_rows(model, actual_rows, expected_rows):
        raise RuntimeError(
            f"prediction row mismatch for {model.name}/{species}: "
            f"{actual_rows} rows from {expected_rows} spectra: {output}"
        )
    typer.echo(f"DONE: {model.name} {species} ({actual_rows} rows from {expected_rows} spectra): {output}")


if __name__ == "__main__":
    app()
PY
