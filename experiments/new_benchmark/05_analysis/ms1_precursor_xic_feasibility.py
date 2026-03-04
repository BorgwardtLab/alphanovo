#!/usr/bin/env python3
"""MS1 precursor peak & XIC extraction feasibility analysis for MetaPtCM v0.8.

Reads the HF dirty precursor Arrow shards and cross-references with raw file
availability to produce a comprehensive report on:
1. How many MS2 spectra have an MS1 precursor peak (PIF > 0)
2. For how many spectra XIC extraction is feasible (mzML with MS1 scans exist)

SAFETY: This script is strictly read-only on the source directories. All output
goes to stdout or an explicit output path.

Usage:
    uv run experiments/new_benchmark/05_analysis/ms1_precursor_xic_feasibility.py \
        --hf-dirty-dir /fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/training/hf_dirty \
        --projects-dir /fs/pool/pool-mann-projects/metaptcm/projects \
        --output-path experiments/new_benchmark/05_analysis/ms1_xic_feasibility_report.md
"""

from __future__ import annotations

import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

import pyarrow as pa
import pyarrow.compute as pc
import typer
from loguru import logger

app = typer.Typer()


@dataclass
class ProjectStats:
    total: int = 0
    pif_zero: int = 0
    pif_positive: int = 0
    pif_sum: float = 0.0
    pif_min: float = float("inf")
    pif_max: float = float("-inf")
    rt_min: float = float("inf")
    rt_max: float = float("-inf")
    raw_names: set = field(default_factory=set)


def scan_arrow_shards(hf_dirty_dir: Path) -> dict[str, ProjectStats]:
    """Scan all Arrow shards and collect per-project statistics.

    Parameters
    ----------
    hf_dirty_dir : Path
        Path to the HF dirty dataset directory (containing precursor/ subdir).

    Returns
    -------
    dict[str, ProjectStats]
        Per-project statistics keyed by project name.
    """
    precursor_dir = hf_dirty_dir / "precursor"
    shards = sorted(precursor_dir.glob("data-*-of-*.arrow"))
    logger.info(f"Found {len(shards)} arrow shards in {precursor_dir}")

    stats: dict[str, ProjectStats] = defaultdict(ProjectStats)

    for i, shard_path in enumerate(shards):
        if i % 50 == 0:
            logger.info(f"Processing shard {i}/{len(shards)}...")

        reader = pa.ipc.open_stream(str(shard_path))
        batch = reader.read_next_batch()

        projects_col = batch.column("metadata_project_name")
        pif_col = batch.column("pif")
        rt_col = batch.column("rt")
        raw_name_col = batch.column("metadata_raw_name")

        unique_projects = pc.unique(projects_col).to_pylist()

        for proj in unique_projects:
            mask = pc.equal(projects_col, proj)
            proj_pif = pc.filter(pif_col, mask)
            proj_rt = pc.filter(rt_col, mask)
            proj_raw = pc.filter(raw_name_col, mask)

            n = len(proj_pif)
            n_zero = pc.sum(pc.equal(proj_pif, 0.0)).as_py()

            s = stats[proj]
            s.total += n
            s.pif_zero += n_zero
            s.pif_positive += n - n_zero
            s.pif_sum += pc.sum(proj_pif).as_py()

            batch_pif_min = pc.min(proj_pif).as_py()
            batch_pif_max = pc.max(proj_pif).as_py()
            if batch_pif_min < s.pif_min:
                s.pif_min = batch_pif_min
            if batch_pif_max > s.pif_max:
                s.pif_max = batch_pif_max

            batch_rt_min = pc.min(proj_rt).as_py()
            batch_rt_max = pc.max(proj_rt).as_py()
            if batch_rt_min < s.rt_min:
                s.rt_min = batch_rt_min
            if batch_rt_max > s.rt_max:
                s.rt_max = batch_rt_max

            s.raw_names.update(pc.unique(proj_raw).to_pylist())

    return dict(stats)


@dataclass
class RawFileInventory:
    mzml_count: int = 0
    mzml_lowercase_count: int = 0
    raw_count: int = 0
    bruker_d_count: int = 0
    mzml_files: list[Path] = field(default_factory=list)
    raw_files: list[Path] = field(default_factory=list)


def inventory_raw_files(projects_dir: Path, project_names: list[str]) -> dict[str, RawFileInventory]:
    """Walk project raw_data directories and catalog available file formats.

    Parameters
    ----------
    projects_dir : Path
        Path to the metaptcm projects directory.
    project_names : list[str]
        List of project names to inventory.

    Returns
    -------
    dict[str, RawFileInventory]
        Per-project file inventory.
    """
    inventories: dict[str, RawFileInventory] = {}

    for proj in project_names:
        raw_data_dir = projects_dir / proj / "raw_data"
        inv = RawFileInventory()

        if not raw_data_dir.exists():
            inventories[proj] = inv
            continue

        for f in raw_data_dir.rglob("*"):
            if not f.is_file():
                continue
            suffix = f.suffix.lower()
            if suffix == ".mzml":
                if f.suffix == ".mzML":
                    inv.mzml_count += 1
                else:
                    inv.mzml_lowercase_count += 1
                inv.mzml_files.append(f)
            elif suffix == ".raw":
                inv.raw_count += 1
                inv.raw_files.append(f)
            elif f.name.endswith(".d") or (f.parent.name.endswith(".d") and f.name == "analysis.tdf"):
                inv.bruker_d_count += 1

        inventories[proj] = inv

    return inventories


def spot_check_mzml_ms1(mzml_files: list[Path], max_scans: int = 2000) -> dict[str, dict]:
    """Spot-check mzML files for MS1 scan presence.

    Parameters
    ----------
    mzml_files : list[Path]
        List of mzML files to check.
    max_scans : int
        Maximum number of scans to read per file.

    Returns
    -------
    dict[str, dict]
        Per-file results with ms1_count, ms2_count, and scan density.
    """
    from pyteomics import mzml

    results = {}

    for mzml_path in mzml_files:
        ms1_count = 0
        ms2_count = 0
        first_rt = None
        last_rt = None

        scans_read = 0
        try:
            with mzml.read(str(mzml_path)) as reader:
                for scans_read, spectrum in enumerate(reader):
                    level = spectrum.get("ms level", 0)
                    scan_time = spectrum.get("scanList", {}).get("scan", [{}])[0].get("scan start time", None)

                    if level == 1:
                        ms1_count += 1
                    elif level == 2:
                        ms2_count += 1

                    if scan_time is not None:
                        if first_rt is None:
                            first_rt = scan_time
                        last_rt = scan_time

                    if scans_read >= max_scans:
                        break
        except Exception as e:
            logger.warning(f"Failed to read {mzml_path.name}: {e}")
            results[str(mzml_path)] = {"error": str(e)}
            continue

        rt_range = (last_rt - first_rt) if first_rt is not None and last_rt is not None else 0
        ms1_per_min = ms1_count / rt_range if rt_range > 0 else 0

        results[str(mzml_path)] = {
            "ms1_count": ms1_count,
            "ms2_count": ms2_count,
            "scans_checked": scans_read + 1,
            "rt_range_min": rt_range,
            "ms1_per_min": ms1_per_min,
            "has_ms1": ms1_count > 0,
        }

    return results


def classify_project(inv: RawFileInventory) -> str:
    """Classify a project's XIC feasibility.

    Parameters
    ----------
    inv : RawFileInventory
        File inventory for the project.

    Returns
    -------
    str
        One of: "mzml_ready", "raw_convertible", "no_files".
    """
    if inv.mzml_count > 0 or inv.mzml_lowercase_count > 0:
        return "mzml_ready"
    if inv.raw_count > 0:
        return "raw_convertible"
    return "no_files"


def generate_report(
    project_stats: dict[str, ProjectStats],
    inventories: dict[str, RawFileInventory],
    ms1_checks: dict[str, dict],
) -> str:
    """Generate the markdown feasibility report.

    Parameters
    ----------
    project_stats : dict[str, ProjectStats]
        Per-project arrow scan statistics.
    inventories : dict[str, RawFileInventory]
        Per-project raw file inventories.
    ms1_checks : dict[str, dict]
        MS1 spot-check results.

    Returns
    -------
    str
        Markdown report content.
    """
    total_spectra = sum(s.total for s in project_stats.values())
    total_pif_pos = sum(s.pif_positive for s in project_stats.values())
    total_pif_zero = sum(s.pif_zero for s in project_stats.values())

    mzml_ready_spectra = 0
    raw_convertible_spectra = 0
    no_files_spectra = 0

    for proj, s in project_stats.items():
        inv = inventories.get(proj, RawFileInventory())
        cat = classify_project(inv)
        if cat == "mzml_ready":
            mzml_ready_spectra += s.total
        elif cat == "raw_convertible":
            raw_convertible_spectra += s.total
        else:
            no_files_spectra += s.total

    lines = []
    lines.append("# MetaPtCM MS1 Precursor Peak & XIC Feasibility Report")
    lines.append("")
    lines.append("## MS1 Precursor Peak Summary (PIF)")
    lines.append("")
    lines.append("| Metric | Count | Percentage |")
    lines.append("|--------|-------|-----------|")
    lines.append(f"| Total MS2 spectra | {total_spectra:,} | 100.00% |")
    pif_pos_pct = total_pif_pos / total_spectra * 100 if total_spectra > 0 else 0
    pif_zero_pct = total_pif_zero / total_spectra * 100 if total_spectra > 0 else 0
    lines.append(f"| PIF > 0 (MS1 precursor measured) | {total_pif_pos:,} | {pif_pos_pct:.2f}% |")
    lines.append(f"| PIF = 0 (no MS1 precursor) | {total_pif_zero:,} | {pif_zero_pct:.2f}% |")
    lines.append("")

    lines.append("## XIC Extraction Feasibility")
    lines.append("")
    lines.append("| Category | Spectra | % of total |")
    lines.append("|----------|---------|-----------|")
    lines.append(
        f"| mzML available (direct XIC) | {mzml_ready_spectra:,} | {mzml_ready_spectra / total_spectra * 100:.2f}% |"
    )
    lines.append(
        f"| .raw only (needs conversion) | {raw_convertible_spectra:,} | {raw_convertible_spectra / total_spectra * 100:.2f}% |"
    )
    lines.append(f"| No raw files | {no_files_spectra:,} | {no_files_spectra / total_spectra * 100:.2f}% |")
    after_conversion = mzml_ready_spectra + raw_convertible_spectra
    lines.append(
        f"| **After conversion** | **{after_conversion:,}** | **{after_conversion / total_spectra * 100:.2f}%** |"
    )
    lines.append("")

    lines.append("## Per-Project Breakdown")
    lines.append("")
    lines.append(
        f"| {'Project':<22} | {'Spectra':>12} | {'PIF>0':>12} | {'PIF=0':>8} | {'PIF>0%':>7} | {'mzML':>5} | {'raw':>5} | {'XIC Status':<16} |"
    )
    lines.append(f"|{'-' * 24}|{'-' * 14}|{'-' * 14}|{'-' * 10}|{'-' * 9}|{'-' * 7}|{'-' * 7}|{'-' * 18}|")
    for proj in sorted(project_stats.keys()):
        s = project_stats[proj]
        inv = inventories.get(proj, RawFileInventory())
        cat = classify_project(inv)
        pct = s.pif_positive / s.total * 100 if s.total > 0 else 0
        lines.append(
            f"| {proj:<22} | {s.total:>12,} | {s.pif_positive:>12,} | {s.pif_zero:>8,} | {pct:>6.2f}% | {inv.mzml_count + inv.mzml_lowercase_count:>5} | {inv.raw_count:>5} | {cat:<16} |"
        )
    lines.append("")

    lines.append("## Projects with PIF=0 Spectra")
    lines.append("")
    pif_zero_projects = [(p, s) for p, s in project_stats.items() if s.pif_zero > 0]
    pif_zero_projects.sort(key=lambda x: x[1].pif_zero, reverse=True)
    lines.append("| Project | PIF=0 Count | % of project |")
    lines.append("|---------|------------|--------------|")
    for proj, s in pif_zero_projects:
        pct = s.pif_zero / s.total * 100 if s.total > 0 else 0
        lines.append(f"| {proj} | {s.pif_zero:,} | {pct:.2f}% |")
    lines.append("")

    if ms1_checks:
        lines.append("## mzML MS1 Spot-Check Results")
        lines.append("")
        lines.append("| File | MS1 | MS2 | Scans Checked | MS1/min | Has MS1 |")
        lines.append("|------|-----|-----|---------------|---------|---------|")
        for fpath, result in ms1_checks.items():
            fname = Path(fpath).name
            if "error" in result:
                lines.append(f"| {fname} | ERROR | - | - | - | {result['error'][:40]} |")
            else:
                lines.append(
                    f"| {fname} | {result['ms1_count']} | {result['ms2_count']} | {result['scans_checked']} | {result['ms1_per_min']:.1f} | {'Yes' if result['has_ms1'] else 'No'} |"
                )
        lines.append("")

    return "\n".join(lines)


@app.command()
def analyze(
    hf_dirty_dir: Annotated[
        Path,
        typer.Option("--hf-dirty-dir", help="Path to HF dirty dataset directory"),
    ] = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/training/hf_dirty"),
    projects_dir: Annotated[
        Path,
        typer.Option("--projects-dir", help="Path to metaptcm projects directory"),
    ] = Path("/fs/pool/pool-mann-projects/metaptcm/projects"),
    output_path: Annotated[
        Path | None,
        typer.Option("--output-path", help="Output report path (default: stdout)"),
    ] = None,
    spot_check_count: Annotated[
        int,
        typer.Option("--spot-check-count", help="Number of mzML files to spot-check per project"),
    ] = 1,
    convert_sample_projects: Annotated[
        str | None,
        typer.Option(
            "--convert-sample",
            help="Comma-separated list of raw-only projects to convert for validation",
        ),
    ] = None,
    tmp_mzml_dir: Annotated[
        Path,
        typer.Option("--tmp-mzml-dir", help="Temp dir for converted mzML files"),
    ] = Path("experiments/new_benchmark/05_analysis/tmp_mzml"),
    keep_tmp: Annotated[
        bool,
        typer.Option("--keep-tmp", help="Keep temporary converted mzML files"),
    ] = False,
) -> None:
    """Run MS1 precursor peak & XIC feasibility analysis."""
    logger.info("Phase 1: Scanning arrow shards...")
    project_stats = scan_arrow_shards(hf_dirty_dir)
    total = sum(s.total for s in project_stats.values())
    logger.info(f"Scanned {total:,} spectra across {len(project_stats)} projects")

    logger.info("Phase 2: Inventorying raw files...")
    inventories = inventory_raw_files(projects_dir, list(project_stats.keys()))
    for proj, inv in inventories.items():
        cat = classify_project(inv)
        logger.debug(f"  {proj}: {cat} (mzML={inv.mzml_count}, raw={inv.raw_count})")

    logger.info("Phase 3: Spot-checking mzML files for MS1 scans...")
    mzml_to_check = []
    checked_projects = set()
    for proj in sorted(inventories.keys()):
        inv = inventories[proj]
        if inv.mzml_files and proj not in checked_projects:
            mzml_to_check.append(inv.mzml_files[0])
            checked_projects.add(proj)
            if len(mzml_to_check) >= spot_check_count * len(inventories):
                break
    ms1_checks = spot_check_mzml_ms1(mzml_to_check[:20])

    converted_checks = {}
    if convert_sample_projects:
        sample_projects = [p.strip() for p in convert_sample_projects.split(",")]
        logger.info(f"Phase 4: Converting sample raw-only projects: {sample_projects}")
        for proj in sample_projects:
            inv = inventories.get(proj)
            if not inv or not inv.raw_files:
                logger.warning(f"  {proj}: no raw files found, skipping")
                continue

            proj_tmp = tmp_mzml_dir / proj
            proj_tmp.mkdir(parents=True, exist_ok=True)

            sample_raw = inv.raw_files[0]
            logger.info(f"  Converting {sample_raw.name} from {proj}...")

            import subprocess

            for runtime in ["apptainer", "singularity"]:
                runtime_path = shutil.which(runtime)
                if runtime_path:
                    break
            else:
                logger.error("No container runtime found, skipping conversion")
                break

            image = "docker://chambm/pwiz-skyline-i-agree-to-the-vendor-licenses:latest"
            cmd = [
                runtime_path,
                "exec",
                "--bind",
                f"{sample_raw.parent.resolve()}:/input:ro",
                "--bind",
                f"{proj_tmp.resolve()}:/output",
                image,
                "wine",
                "msconvert",
                "--mzML",
                "--filter",
                "peakPicking vendor msLevel=1-2",
                "-o",
                "/output",
                f"/input/{sample_raw.name}",
            ]

            try:
                subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=600)  # noqa: S603
                converted_mzmls = list(proj_tmp.glob("*.mzML"))
                if converted_mzmls:
                    logger.info(f"  Converted: {converted_mzmls[0].name}")
                    check = spot_check_mzml_ms1(converted_mzmls[:1])
                    converted_checks.update(check)
            except Exception as e:
                logger.error(f"  Conversion failed for {proj}: {e}")

    all_ms1_checks = {**ms1_checks, **converted_checks}

    logger.info("Phase 5: Generating report...")
    report = generate_report(project_stats, inventories, all_ms1_checks)

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report)
        logger.info(f"Report written to {output_path}")
    else:
        print(report)

    if not keep_tmp and tmp_mzml_dir.exists():
        shutil.rmtree(tmp_mzml_dir)
        logger.info(f"Cleaned up temporary directory: {tmp_mzml_dir}")


def main() -> None:
    """Run the CLI application."""
    app()


if __name__ == "__main__":
    main()
