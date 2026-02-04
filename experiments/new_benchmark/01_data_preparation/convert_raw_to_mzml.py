#!/usr/bin/env python3
"""Convert Thermo RAW files to mzML format using msconvert via apptainer/singularity.

This script provides a wrapper around ProteoWizard's msconvert tool for converting
Thermo RAW files to mzML format. It uses apptainer/singularity to run the
ProteoWizard container.

Usage:
    uv run experiments/new_benchmark/convert_raw_to_mzml.py \
        --input-dir /path/to/raw_files \
        --output-dir /path/to/mzml_output

Requirements:
    - apptainer or singularity must be installed
    - The ProteoWizard container image (will be pulled automatically if not present)
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

app = typer.Typer()

# Default container image for ProteoWizard
PROTEOWIZARD_IMAGE = "docker://chambm/pwiz-skyline-i-agree-to-the-vendor-licenses:latest"


def find_container_runtime() -> str:
    """Find available container runtime (apptainer or singularity).

    Returns
    -------
    str
        Path to the container runtime executable.

    Raises
    ------
    RuntimeError
        If neither apptainer nor singularity is found.
    """
    for runtime in ["apptainer", "singularity"]:
        path = shutil.which(runtime)
        if path:
            return path

    raise RuntimeError("Neither apptainer nor singularity found. Please install one of them.")


def convert_single_file(
    raw_file: Path,
    output_dir: Path,
    container_runtime: str,
    container_image: str,
    extra_args: list[str] | None = None,
) -> bool:
    """Convert a single RAW file to mzML format.

    Parameters
    ----------
    raw_file : Path
        Path to the input RAW file.
    output_dir : Path
        Directory where the output mzML file will be saved.
    container_runtime : str
        Path to the container runtime (apptainer/singularity).
    container_image : str
        Container image to use.
    extra_args : list[str] | None
        Additional arguments to pass to msconvert.

    Returns
    -------
    bool
        True if conversion was successful, False otherwise.
    """
    if extra_args is None:
        extra_args = []

    # Construct msconvert command
    # We need to bind the input and output directories
    input_dir = raw_file.parent.resolve()
    output_dir = output_dir.resolve()

    # msconvert arguments
    msconvert_args = [
        "--mzML",  # Output format
        "--filter",
        "peakPicking vendor msLevel=1-2",  # Peak picking
        "--filter",
        "zeroSamples removeExtra",  # Remove zero samples
        "-o",
        "/output",  # Output directory (inside container)
        f"/input/{raw_file.name}",  # Input file (inside container)
        *extra_args,
    ]

    # Full command with container
    cmd = [
        container_runtime,
        "exec",
        "--bind",
        f"{input_dir}:/input:ro",
        "--bind",
        f"{output_dir}:/output",
        container_image,
        "wine",
        "msconvert",
        *msconvert_args,
    ]

    logger.info(f"Converting {raw_file.name}...")
    logger.debug(f"Command: {' '.join(cmd)}")

    try:
        result = subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            text=True,
            check=True,
        )
        logger.debug(f"stdout: {result.stdout}")
        if result.stderr:
            logger.debug(f"stderr: {result.stderr}")

        # Check if output file was created
        expected_output = output_dir / f"{raw_file.stem}.mzML"
        if expected_output.exists():
            logger.info(f"Successfully converted {raw_file.name} -> {expected_output.name}")
            return True
        logger.warning(f"Conversion completed but output file not found: {expected_output}")
        return False  # noqa: TRY300

    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to convert {raw_file.name}: {e}")
        logger.error(f"stdout: {e.stdout}")
        logger.error(f"stderr: {e.stderr}")
        return False


@app.command()
def convert(  # noqa: C901
    input_dir: Annotated[
        Path,
        typer.Option("--input-dir", "-i", help="Directory containing RAW files"),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory for output mzML files"),
    ],
    pattern: Annotated[
        str,
        typer.Option("--pattern", "-p", help="Glob pattern for RAW files"),
    ] = "*.raw",
    container_image: Annotated[
        str,
        typer.Option("--image", help="Container image for ProteoWizard"),
    ] = PROTEOWIZARD_IMAGE,
    skip_existing: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--skip-existing", help="Skip files that already have mzML output"),
    ] = True,
) -> None:
    """Convert Thermo RAW files to mzML format using msconvert.

    This script uses apptainer/singularity to run ProteoWizard's msconvert tool.
    The container image will be pulled automatically if not present locally.
    """
    # Find container runtime
    try:
        container_runtime = find_container_runtime()
        logger.info(f"Using container runtime: {container_runtime}")
    except RuntimeError as e:
        logger.error(str(e))
        raise typer.Exit(1) from e

    # Validate input directory
    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        raise typer.Exit(1)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find RAW files
    raw_files = list(input_dir.glob(pattern))
    if not raw_files:
        logger.warning(f"No files matching '{pattern}' found in {input_dir}")
        raise typer.Exit(0)

    logger.info(f"Found {len(raw_files)} RAW files to convert")

    # Filter out files that already have mzML output
    if skip_existing:
        files_to_convert = []
        for raw_file in raw_files:
            expected_output = output_dir / f"{raw_file.stem}.mzML"
            if expected_output.exists():
                logger.info(f"Skipping {raw_file.name} (output already exists)")
            else:
                files_to_convert.append(raw_file)
        raw_files = files_to_convert

    if not raw_files:
        logger.info("All files already converted")
        raise typer.Exit(0)

    logger.info(f"Converting {len(raw_files)} files...")

    # Convert each file
    successful = 0
    failed = 0
    for raw_file in raw_files:
        if convert_single_file(raw_file, output_dir, container_runtime, container_image):
            successful += 1
        else:
            failed += 1

    logger.info(f"Conversion complete: {successful} successful, {failed} failed")

    if failed > 0:
        raise typer.Exit(1)


@app.command()
def list_files(
    input_dir: Annotated[
        Path,
        typer.Option("--input-dir", "-i", help="Directory containing RAW files"),
    ],
    pattern: Annotated[
        str,
        typer.Option("--pattern", "-p", help="Glob pattern for RAW files"),
    ] = "*.raw",
) -> None:
    """List RAW files that would be converted."""
    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        raise typer.Exit(1)

    raw_files = list(input_dir.glob(pattern))
    if not raw_files:
        logger.warning(f"No files matching '{pattern}' found in {input_dir}")
        raise typer.Exit(0)

    logger.info(f"Found {len(raw_files)} files:")
    for f in sorted(raw_files):
        print(f"  {f.name}")


def main() -> None:
    """Run the CLI application."""
    app()


if __name__ == "__main__":
    main()
