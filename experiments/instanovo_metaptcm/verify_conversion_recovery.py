"""Verify real-data conversion after graceful interruption and a process-group kill."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Annotated

import typer
from experiments.instanovo_metaptcm.freeze_source import verify_snapshot
from experiments.instanovo_metaptcm.recovery_io import atomic_write_json, file_sha256

app = typer.Typer(pretty_exceptions_enable=False)


def command(source: Path, output: Path, workers: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "experiments.instanovo_metaptcm.local_only",
        str(Path(__file__).with_name("convert_data.py")),
        "--source-root",
        str(source),
        "--output-dir",
        str(output),
        "--resume",
        "--source-split",
        "train_peptdeep_bootstrap_5",
        "--shard-count",
        "8",
        "--rows-per-shard",
        "100000000",
        "--validation-rows-per-shard",
        "100000000",
        "--workers",
        str(workers),
        "--seed",
        "42",
    ]


def run_attempt(source: Path, output: Path, workers: int, interruption: str | None) -> dict:
    """Own the entire test process group and bound both execution and shutdown."""
    output.parent.mkdir(parents=True, exist_ok=True)
    suffix = interruption or ("resume" if output.exists() else "baseline")
    log_path = output.parent / f"{output.name}_{suffix}.log"
    started = time.monotonic()
    signalled = False
    saved_shards = 0
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command(source, output, workers), stdout=log, stderr=log, start_new_session=True
        )
        try:
            for _ in range(12000):
                if process.poll() is not None:
                    break
                receipts = list((output / ".recovery/shards").glob("*.json"))
                if interruption is not None and receipts and not signalled:
                    saved_shards = len(receipts)
                    if interruption == "SIGKILL":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.send_signal(signal.SIGUSR1)
                    signalled = True
                time.sleep(0.05)
            else:
                raise TimeoutError("Conversion verification exceeded its bounded attempt")
            result = process.wait(timeout=30)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=30)
    expected = -signal.SIGKILL if interruption == "SIGKILL" else 75 if interruption else 0
    if result != expected or (interruption is not None and not signalled):
        raise AssertionError(
            f"Expected interrupted exit {expected}, received {result}; inspect {log_path}"
        )
    return {
        "exit_code": result,
        "seconds": time.monotonic() - started,
        "committed_shards_before_signal": saved_shards,
        "log": str(log_path),
    }


def scientific_files(output: Path) -> dict[str, str]:
    paths = sorted(output.glob("train/*.parquet")) + sorted(output.glob("validation/*.parquet"))
    paths.extend(output / name for name in ("residues.yaml", "vocabulary.json"))
    if not 3 <= len(paths) <= 128:
        raise ValueError("Unexpected verification output file count")
    return {str(path.relative_to(output)): file_sha256(path) for path in paths}


def verify(source: Path, output: Path, workers: int) -> dict:
    source, output = source.resolve(strict=True), output.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Verification output overlaps its read-only source")
    if output.exists():
        raise FileExistsError("Verification requires a fresh output directory")
    output.mkdir(parents=True)
    baseline = output / "baseline"
    report = {"source": str(source), "workers": workers, "cases": {}}
    report["cases"]["baseline"] = run_attempt(source, baseline, workers, None)
    expected = scientific_files(baseline)
    for interruption in ("SIGUSR1", "SIGKILL"):
        resumed = output / interruption.lower()
        stopped = run_attempt(source, resumed, workers, interruption)
        resumed_attempt = run_attempt(source, resumed, workers, None)
        actual = scientific_files(resumed)
        if actual != expected:
            raise AssertionError(
                f"Resumed {interruption} conversion changed scientific output bytes"
            )
        report["cases"][interruption] = {
            "interrupted": stopped,
            "resumed": resumed_attempt,
            "byte_identical_scientific_files": len(actual),
        }
    manifest = json.loads((baseline / "conversion_manifest.json").read_text())
    report["conversion_manifest"] = manifest
    report["verified"] = True
    atomic_write_json(output / "conversion_recovery_report.json", report)
    return report


@app.command()
def main(
    source_root: Annotated[Path, typer.Option(exists=True)],
    output_dir: Annotated[Path, typer.Option()],
    workers: Annotated[int, typer.Option(min=1, max=8)] = 8,
) -> None:
    verify_snapshot(Path(__file__).resolve().parents[2])
    result = verify(source_root.resolve(strict=True), output_dir, workers)
    print(
        json.dumps(
            {
                "verified": result["verified"],
                "report": str(output_dir / "conversion_recovery_report.json"),
            }
        )
    )


if __name__ == "__main__":
    app()
