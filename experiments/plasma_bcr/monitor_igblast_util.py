"""Monitor CPU utilization of the full-depth IgBLAST jobs over their lifetime.

Reads the ``jobid -> (sample, cores)`` map written by submit_igblast_proportional.sh,
polls ``sacct``/``squeue`` on an interval, and appends a CSV row per poll with the
running/pending counts and CPU efficiency. Efficiency uses the *requested physical
cores* as the denominator (we run one thread per physical core, not per hyperthread),
so 100% means every requested thread is busy and a drop signals idle cores / tail.

Usage
-----
::

    python3 monitor_igblast_util.py --map <job_cores.tsv> --interval 60 --out <util.csv>

Stops once no tracked job is RUNNING or PENDING.
"""

from __future__ import annotations

import csv
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import typer

app = typer.Typer(add_completion=False)


def parse_totalcpu(s: str) -> float:
    """Parse a Slurm TotalCPU string to seconds.

    Handles ``DD-HH:MM:SS``, ``HH:MM:SS`` and ``MM:SS.mmm`` forms.
    """
    s = s.strip()
    if not s:
        return 0.0
    days = 0
    if "-" in s:
        d, s = s.split("-", 1)
        days = int(d)
    parts = s.split(":")
    parts = [float(p) for p in parts]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    h, m, sec = parts
    return days * 86400 + h * 3600 + m * 60 + sec


def load_map(map_path: Path) -> dict[str, int]:
    """Return ``{jobid: requested_physical_cores}`` from the submit map."""
    cores: dict[str, int] = {}
    with open(map_path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            cores[row["jobid"].strip()] = int(row["cores"])
    return cores


def sacct_snapshot(jobids: list[str]) -> dict[str, tuple[str, int, float]]:
    """Return ``{jobid: (state, elapsed_raw_s, total_cpu_s)}`` for parent job lines."""
    sacct = shutil.which("sacct")
    if sacct is None:
        raise RuntimeError("sacct is not available on PATH")
    out = subprocess.run(  # noqa: S603
        [sacct, "-j", ",".join(jobids), "--format=JobID,State,ElapsedRaw,TotalCPU", "-P", "-n"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    snap: dict[str, tuple[str, int, float]] = {}
    for line in out.splitlines():
        jobid, state, elapsed, totalcpu = line.split("|")
        if "." in jobid:  # skip .batch/.extern sub-steps; the parent rolls up TotalCPU
            continue
        snap[jobid] = (state.split()[0], int(elapsed or 0), parse_totalcpu(totalcpu))
    return snap


@app.command()
def main(
    map_path: Path = typer.Option(..., "--map", help="job_cores.tsv from the submit script"),
    interval: int = typer.Option(60, "--interval", help="Seconds between polls"),
    out: Path = typer.Option(..., "--out", help="Output CSV path"),
) -> None:
    """Poll job utilization until all tracked jobs finish."""
    cores = load_map(map_path)
    jobids = list(cores)
    out.parent.mkdir(parents=True, exist_ok=True)

    prev_used = prev_alloc = 0.0
    with open(out, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["timestamp", "n_running", "n_pending", "n_done", "alloc_cores_running", "cum_eff_pct", "interval_eff_pct"]
        )
        fh.flush()
        while True:
            snap = sacct_snapshot(jobids)
            n_running = n_pending = n_done = 0
            alloc_cores_running = 0
            used = alloc = 0.0
            for jid, c in cores.items():
                state, elapsed, totalcpu = snap.get(jid, ("PENDING", 0, 0.0))
                used += totalcpu
                alloc += c * elapsed
                if state == "RUNNING":
                    n_running += 1
                    alloc_cores_running += c
                elif state == "PENDING":
                    n_pending += 1
                else:
                    n_done += 1
            cum_eff = 100.0 * used / alloc if alloc > 0 else 0.0
            d_used, d_alloc = used - prev_used, alloc - prev_alloc
            interval_eff = 100.0 * d_used / d_alloc if d_alloc > 0 else 0.0
            prev_used, prev_alloc = used, alloc
            ts = datetime.now(UTC).isoformat(timespec="seconds")
            writer.writerow(
                [ts, n_running, n_pending, n_done, alloc_cores_running, f"{cum_eff:.1f}", f"{interval_eff:.1f}"]
            )
            fh.flush()
            if n_running == 0 and n_pending == 0:
                break
            time.sleep(interval)


if __name__ == "__main__":
    app()
