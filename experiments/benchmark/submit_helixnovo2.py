"""Build offline SLURM scripts for the pi-HelixNovo2 benchmark."""

from __future__ import annotations

import csv
import re
import shlex
from pathlib import Path

import typer

from experiments.benchmark.registry import DatasetCell, load_datasets, load_models
from experiments.benchmark.run_helixnovo2 import _count_spectra
from experiments.benchmark.score import score_competitor
from experiments.benchmark.staging import bench_root, prediction_dir

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = Path("/fs/pool/pool-hartout/benchmark/helixnovo2")
MODELS_YAML = Path("experiments/benchmark/config/models.yaml")
DATASETS_YAML = Path("experiments/benchmark/config/datasets.yaml")
MODEL_NAME = "PiHelixNovo2"
CELLS = (
    "five_deleaked",
    "five_leaked",
    "nine_species",
)

app = typer.Typer(add_completion=False)

_SAFE_SBATCH_PATH = re.compile(r"/[A-Za-z0-9._/-]*")
_SAFE_DATASET_JOB = re.compile(r"[A-Za-z0-9._-]+:[A-Za-z0-9._-]+")


def _absolute(path: Path, name: str) -> Path:
    path = Path(path)
    if not path.is_absolute():
        raise ValueError(f"{name} must be an absolute path")
    if _SAFE_SBATCH_PATH.fullmatch(str(path)) is None:
        raise ValueError(f"{name} contains characters unsafe for an #SBATCH path: {path!s}")
    return path


def _existing_log_directory(log_dir: Path) -> Path:
    if log_dir.is_symlink() or not log_dir.is_dir():
        raise NotADirectoryError(f"log directory must already exist as a real directory: {log_dir}")
    return log_dir


def _verify_runtime_command(runtime_root: Path) -> str:
    runtime_root = _absolute(runtime_root, "runtime_root")
    return (
        "uv run --offline --frozen --no-sync python -m "
        "experiments.benchmark.helixnovo2_audit verify-runtime "
        f"{shlex.quote(str(runtime_root))}"
    )


def _validate_runtag(runtag: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", runtag) is None:
        raise ValueError(f"unsafe runtag: {runtag!r}")
    return runtag


def _common_setup(repo_root: Path) -> list[str]:
    return [
        "set -euo pipefail",
        "umask 077",
        "export PATH=/fs/home/hartout/.local/bin:/fs/home/hartout/.pixi/bin:/usr/local/bin:/usr/bin:/bin",
        'export JOB_TMP="/tmp/pihelixnovo2-${SLURM_JOB_ID}"',
        'mkdir -p "$JOB_TMP/uv-cache"',
        'export UV_CACHE_DIR="$JOB_TMP/uv-cache"',
        "export UV_OFFLINE=1",
        "export UV_FROZEN=1",
        "export UV_NO_SYNC=1",
        "export PIP_NO_INDEX=1",
        "unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY NO_PROXY",
        f"cd {shlex.quote(str(repo_root))}",
    ]


def _l40s_capacity_guard(minimum_free: int = 4) -> list[str]:
    """Emit a shell guard refusing to start without enough free L40S GPUs.

    This family MUST NOT run on Hopper. The `helixnovo` env pins torch 1.13.1+cu117, whose gencode
    list ends at sm_86 and ships no PTX, so on an sm_90 card the CUB prefix-scan behind
    `nonzero()`/boolean-mask indexing returns garbage instead of raising: `greedy_decode` emits no
    tokens and the job still exits 0. Measured on the PTM cell, 29 of 58 strata came back with a
    100%-empty prediction column and a per-batch-constant score, and 6 of those passed the
    converter's old range check and were scored -- one published a fabricated `pep_precision` of
    1.0 built from zero predictions. See `reinference.sbatch:18-30`, which documented the fault
    before this driver was written, and `model_runners/pihelixnovo2/run.sh`, which now refuses at
    the point of execution.

    L40S is sm_89: major 8, so the sm_86 cubins load and run correctly.
    """
    return [
        "FREE_L40S=$(scontrol show nodes -o | awk '",
        "  /Partitions=p\\.hpcl93/ {",
        "    cfg = 0; alloc = 0",
        "    for (i = 1; i <= NF; i++) {",
        "      if ($i ~ /^CfgTRES=/) {",
        '        count = split(substr($i, 9), entries, ",")',
        "        for (j = 1; j <= count; j++) if (entries[j] ~ /^gres\\/gpu:l40s=/) {",
        '          split(entries[j], value, "="); cfg = value[2]',
        "        }",
        "      }",
        "      if ($i ~ /^AllocTRES=/) {",
        '        count = split(substr($i, 11), entries, ",")',
        "        for (j = 1; j <= count; j++) if (entries[j] ~ /^gres\\/gpu:l40s=/) {",
        '          split(entries[j], value, "="); alloc = value[2]',
        "        }",
        "      }",
        "    }",
        "    free += cfg - alloc",
        "  }",
        "  END { print free + 0 }')",
        f"if (( FREE_L40S < {minimum_free} )); then",
        f'  echo "Capacity guard: $FREE_L40S free L40S remain; require at least {minimum_free}." >&2',
        "  exit 75",
        "fi",
    ]


def _array_cases(variable: str, values: tuple[str, ...]) -> list[str]:
    lines = ["case $SLURM_ARRAY_TASK_ID in"]
    lines.extend(f"  {index}) {variable}={shlex.quote(value)} ;;" for index, value in enumerate(values))
    lines.extend(
        [
            '  *) echo "Unknown task ID $SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;',
            "esac",
        ]
    )
    return lines


def dataset_jobs(datasets: dict[str, DatasetCell]) -> list[str]:
    """Enumerate deterministic PiHelixNovo2 cell-dataset work identifiers.

    Parameters
    ----------
    datasets : dict[str, DatasetCell]
        Configured benchmark cells to enumerate.

    Returns
    -------
    list[str]
        Work identifiers in ``cell:mgf-stem`` form.

    Raises
    ------
    ValueError
        If a cell or work identifier is unknown, unsafe, or duplicated.
    """
    unknown_cells = set(datasets) - set(CELLS)
    if unknown_cells:
        raise ValueError(f"unknown PiHelixNovo2 cells: {sorted(unknown_cells)}")
    jobs = [
        f"{cell_key}:{mgf.stem}"
        for cell_key in CELLS
        if cell_key in datasets
        for mgf in sorted(datasets[cell_key].mgf_dir.glob("*.mgf"))
    ]
    if len(jobs) != len(set(jobs)) or any(_SAFE_DATASET_JOB.fullmatch(job) is None for job in jobs):
        raise ValueError("invalid or duplicate PiHelixNovo2 dataset work identifier")
    return jobs


def _prediction_rows(path: Path) -> int:
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header != ["title", "prediction", "score"]:
            raise RuntimeError(f"invalid prediction header: {path}")
        return sum(1 for _ in reader)


def _native_rows(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def unfinished_dataset_jobs(root: Path, datasets: dict[str, DatasetCell]) -> list[str]:
    """Select unfinished work while validating any existing predictions.

    Parameters
    ----------
    root : pathlib.Path
        Benchmark run root containing the prediction tree.
    datasets : dict[str, DatasetCell]
        Configured benchmark cells to inspect.

    Returns
    -------
    list[str]
        Work identifiers with no existing output artifacts.

    Raises
    ------
    RuntimeError
        If an existing output is incomplete or has a row-count mismatch.
    """
    unfinished: list[str] = []
    for job in dataset_jobs(datasets):
        cell_key, species = job.split(":", 1)
        mgf = datasets[cell_key].mgf_dir / f"{species}.mgf"
        pred = prediction_dir(root, MODEL_NAME, cell_key)
        csv_output = pred / f"{species}.csv"
        native_output = pred / f"{species}_denovo.txt"
        log_output = pred / f"{species}.log"
        rank_outputs = sorted(pred.glob(f"{species}_*_denovo.txt"))
        paths = (csv_output, native_output, log_output)
        if not any(path.exists() or path.is_symlink() for path in (*paths, *rank_outputs)):
            unfinished.append(job)
            continue
        completed = all(path.is_file() and not path.is_symlink() for path in paths) and not rank_outputs
        if not completed:
            raise RuntimeError(f"incomplete output for {job}")
        expected = _count_spectra(mgf)
        if _prediction_rows(csv_output) != expected or _native_rows(native_output) != expected:
            raise RuntimeError(f"invalid completed output for {job}")
    return unfinished


def build_smoke_sbatch(repo_root: Path, artifact_root: Path) -> str:
    """Build the single-spectrum H100 smoke-test script.

    Parameters
    ----------
    repo_root : pathlib.Path
        Absolute repository root.
    artifact_root : pathlib.Path
        Absolute approved pi-HelixNovo2 artifact root.

    Returns
    -------
    str
        Complete URL-free sbatch script.
    """
    repo_root = _absolute(repo_root, "repo_root")
    artifact_root = _absolute(artifact_root, "artifact_root")
    runtime_root = artifact_root / "runtime"
    source = runtime_root / "source"
    checkpoint = runtime_root / "pi-helixnovo2_massivekb.sanitized.ckpt"
    config = source / "config.yaml"
    mgf = repo_root / "experiments/benchmark/envs/helixnovo/pi-HelixNovo/sample_data/denovo_sample/sample.mgf"
    output = artifact_root / "smoke" / "sample.csv"
    log_dir = _existing_log_directory(artifact_root / "logs")
    runtime_python = _absolute(
        repo_root / "experiments/benchmark/envs/.pixi/envs/adanovo/bin/python",
        "runtime_python",
    )
    lines = [
        "#!/bin/bash",
        "#SBATCH --job-name=pihelixnovo2_smoke",
        "#SBATCH --partition=p.hpcl93",
        "#SBATCH --qos=normal",
        "#SBATCH --nice=10000",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        "#SBATCH --gres=gpu:l40s:1",
        "#SBATCH --cpus-per-task=4",
        "#SBATCH --mem=32G",
        "#SBATCH --time=00:30:00",
        "#SBATCH --export=NONE",
        f"#SBATCH --output={log_dir}/smoke_%j.out",
        f"#SBATCH --error={log_dir}/smoke_%j.err",
        "",
        *_common_setup(repo_root),
        *_l40s_capacity_guard(1),
        f'mkdir -p {shlex.quote(str(output.parent))} "$JOB_TMP/pihelixnovo2"',
        _verify_runtime_command(runtime_root),
        (
            f"{shlex.quote(str(runtime_python))} -c "
            "'import torch; assert torch.cuda.is_available(); "
            "print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))'"
        ),
        "uv run --offline --frozen --no-sync python -m experiments.benchmark.run_helixnovo2 \\",
        f"  --source {shlex.quote(str(source))} \\",
        f"  --checkpoint {shlex.quote(str(checkpoint))} \\",
        f"  --config {shlex.quote(str(config))} \\",
        f"  --mgf {shlex.quote(str(mgf))} \\",
        f"  --output {shlex.quote(str(output))} \\",
        '  --temp-dir "$JOB_TMP/pihelixnovo2" \\',
        f"  --runtime-python {shlex.quote(str(runtime_python))} \\",
        "  --no-filesystem-sandbox \\",
        "  --no-network-sandbox",
    ]
    return "\n".join(lines) + "\n"


def build_suite_sbatch(
    repo_root: Path,
    runtag: str = "20260628",
    *,
    begin: str | None = None,
) -> tuple[str, list[str]]:
    """Build the five-cell packed H100 inference job.

    Parameters
    ----------
    repo_root : pathlib.Path
        Absolute repository root.
    runtag : str, optional
        Existing benchmark-suite run tag.

    Returns
    -------
    tuple[str, list[str]]
        Complete sbatch script and ordered model/cell job identifiers.
    """
    repo_root = _absolute(repo_root, "repo_root")
    runtag = _validate_runtag(runtag)
    if begin is not None and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}", begin) is None:
        raise ValueError(f"unsafe begin time: {begin!r}")
    root = _absolute(bench_root(runtag), "benchmark_root")
    log_dir = _existing_log_directory(root / "logs")
    jobs = tuple(f"{MODEL_NAME}:{cell}" for cell in CELLS)
    lines = [
        "#!/bin/bash",
        "#SBATCH --job-name=pihelixnovo2_suite",
        "#SBATCH --partition=p.hpcl93",
        "#SBATCH --qos=normal",
        "#SBATCH --nice=10000",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=4",
        "#SBATCH --gres=gpu:l40s:4",
        "#SBATCH --cpus-per-task=4",
        "#SBATCH --mem=256G",
        "#SBATCH --time=36:00:00",
        "#SBATCH --export=NONE",
        *([f"#SBATCH --begin={begin}"] if begin is not None else []),
        f"#SBATCH --output={log_dir}/pihelixnovo2_%j.out",
        f"#SBATCH --error={log_dir}/pihelixnovo2_%j.err",
        "",
        *_common_setup(repo_root),
        *_l40s_capacity_guard(),
        f"RUNTAG={shlex.quote(runtag)}",
        "export RUNTAG",
        "export SLURM_EXPORT_ENV=ALL",
        'mkdir -p "$JOB_TMP/pihelixnovo2"',
        _verify_runtime_command(ARTIFACT_ROOT / "runtime"),
        "run_cell() {",
        '  local job="$1"',
        '  local cell="${job#*:}"',
        '  export PIHELIXNOVO2_TMPDIR="$JOB_TMP/pihelixnovo2/$cell"',
        '  mkdir -p "$PIHELIXNOVO2_TMPDIR"',
        "  srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:l40s:1 \\",
        '    uv run --offline --frozen --no-sync python -m experiments.benchmark.submit dispatch "$job" --runtag "$RUNTAG"',
        "}",
        "export -f run_cell",
        "printf '%s\\n' \\",
        *(f"  {shlex.quote(job)} \\" for job in jobs[:-1]),
        f"  {shlex.quote(jobs[-1])} \\",
        "  | xargs -r -n1 -P4 bash -c 'run_cell \"$1\"' _",
    ]
    return "\n".join(lines) + "\n", list(jobs)


def build_score_sbatch(repo_root: Path, runtag: str = "20260628") -> tuple[str, list[str]]:
    """Build the five-cell CPU scoring array.

    Parameters
    ----------
    repo_root : pathlib.Path
        Absolute repository root.
    runtag : str, optional
        Existing benchmark-suite run tag.

    Returns
    -------
    tuple[str, list[str]]
        Complete sbatch script and ordered model/cell job identifiers.
    """
    repo_root = _absolute(repo_root, "repo_root")
    runtag = _validate_runtag(runtag)
    root = _absolute(bench_root(runtag), "benchmark_root")
    log_dir = _existing_log_directory(root / "logs")
    jobs = [f"{MODEL_NAME}:{cell}" for cell in CELLS]
    lines = [
        "#!/bin/bash",
        "#SBATCH --job-name=pihelixnovo2_score",
        "#SBATCH --partition=p.hpcl94c",
        "#SBATCH --qos=normal",
        "#SBATCH --nice=10000",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        "#SBATCH --array=0-4%3",
        "#SBATCH --cpus-per-task=8",
        "#SBATCH --mem=192G",
        "#SBATCH --time=04:00:00",
        "#SBATCH --export=NONE",
        f"#SBATCH --output={log_dir}/pihelixnovo2_score_%A_%a.out",
        f"#SBATCH --error={log_dir}/pihelixnovo2_score_%A_%a.err",
        "",
        *_common_setup(repo_root),
        *_array_cases("CELL", CELLS),
        f"RUNTAG={shlex.quote(runtag)}",
        'uv run --offline --frozen --no-sync python -m experiments.benchmark.submit_helixnovo2 score-cell "$CELL" --runtag "$RUNTAG"',
    ]
    return "\n".join(lines) + "\n", jobs


def _emit(script: str, *, dry_run: bool) -> None:
    if not dry_run:
        raise typer.BadParameter("only --dry-run script generation is supported; submit the reviewed file with sbatch")
    typer.echo(script, nl=False)


@app.command()
def smoke(dry_run: bool = typer.Option(False, "--dry-run")) -> None:  # noqa: FBT001, FBT003
    """Print the smoke-test sbatch script without submitting it."""
    _emit(build_smoke_sbatch(REPO_ROOT, ARTIFACT_ROOT), dry_run=dry_run)


@app.command()
def suite(
    dry_run: bool = typer.Option(False, "--dry-run"),  # noqa: FBT001, FBT003
    runtag: str = typer.Option("20260628"),
    begin: str | None = typer.Option(None),
) -> None:
    """Print the five-cell inference sbatch script without submitting it."""
    script, _ = build_suite_sbatch(REPO_ROOT, runtag, begin=begin)
    _emit(script, dry_run=dry_run)


@app.command()
def score(
    dry_run: bool = typer.Option(False, "--dry-run"),  # noqa: FBT001, FBT003
    runtag: str = typer.Option("20260628"),
) -> None:
    """Print the five-cell scoring sbatch script without submitting it."""
    script, _ = build_score_sbatch(REPO_ROOT, runtag)
    _emit(script, dry_run=dry_run)


@app.command("score-cell", hidden=True)
def score_cell(cell: str, runtag: str = "20260628") -> None:
    """Score one completed pi-HelixNovo2 benchmark cell."""
    runtag = _validate_runtag(runtag)
    if cell not in CELLS:
        raise typer.BadParameter(f"unknown pi-HelixNovo2 cell: {cell!r}")
    models = load_models(MODELS_YAML)
    datasets = load_datasets(DATASETS_YAML)
    model = models[MODEL_NAME]
    dataset = datasets[cell]
    root = bench_root(runtag)
    output = root / "metrics" / f"{MODEL_NAME}_{cell}.csv"
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing metrics: {output}")
    score_competitor(model, dataset, prediction_dir(root, MODEL_NAME, cell), output)


if __name__ == "__main__":
    app()
