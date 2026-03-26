"""Run the logo plot pipeline for datasets defined in datasets.yaml.

Pipeline
--------
::

    datasets.yaml
         |
         v
    +------------------+
    | Load config      |  Read dataset paths and default
    |                  |  parameters from YAML.
    +------------------+
         |
         v
    +------------------+
    | For each dataset |  Run 00 -> 01 -> 02 -> 03
    |                  |  with configured parameters.
    +------------------+
         |
         v
    output/{dataset}/logos/
"""

import subprocess
import sys
from pathlib import Path

import typer
import yaml
from loguru import logger

app = typer.Typer()

CONFIG_PATH = Path(__file__).parent / "datasets.yaml"
SCRIPTS_DIR = Path(__file__).parent
PYTHON = sys.executable
DEFAULT_NETMHCPAN_HOME = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/netmhcpan4.2/netMHCpan-4.2"


def load_config(config_path: Path) -> dict:
    """Load datasets.yaml configuration.

    Parameters
    ----------
    config_path : Path
        Path to the YAML config file.

    Returns
    -------
    dict
        Parsed configuration with ``datasets`` and ``defaults`` keys.
    """
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_step(script: str, args: list[str]) -> None:
    """Run a pipeline script as a subprocess.

    Parameters
    ----------
    script : str
        Script filename relative to the scripts directory.
    args : list[str]
        Command-line arguments for the script.

    Raises
    ------
    SystemExit
        If the subprocess returns a non-zero exit code.
    """
    cmd = [PYTHON, str(SCRIPTS_DIR / script), *args]
    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)  # noqa: S603
    if result.returncode != 0:
        logger.error(f"{script} failed with exit code {result.returncode}")
        raise SystemExit(result.returncode)


def run_pipeline(name: str, dataset: dict, defaults: dict, output_base: Path) -> None:
    """Run the full pipeline for a single dataset.

    Parameters
    ----------
    name : str
        Dataset name (used for output directory).
    dataset : dict
        Dataset-specific configuration.
    defaults : dict
        Default parameters from the config.
    """
    input_dir = dataset["input_dir"]
    output_dir = output_base / name
    output_dir.mkdir(parents=True, exist_ok=True)

    min_score = dataset.get("min_score", defaults.get("min_score"))
    length = dataset.get("length", defaults.get("length", 9))
    rank_threshold = dataset.get("rank_threshold", defaults.get("rank_threshold", 2.0))
    netmhcpan_home = dataset.get("netmhcpan_home", defaults.get("netmhcpan_home", DEFAULT_NETMHCPAN_HOME))
    alleles = dataset.get("alleles", defaults.get("alleles"))
    min_peptides = dataset.get("min_peptides", defaults.get("min_peptides", 20))
    il_normalize = dataset.get("il_normalize", defaults.get("il_normalize", True))
    formats = dataset.get("formats", defaults.get("formats", "pdf"))

    logger.info(f"=== Dataset: {name} ===")
    logger.info(f"Input: {input_dir}")
    logger.info(f"Output: {output_dir}")

    # Step 0: CSV to FASTA
    step0_args = [
        "--input-dir",
        str(input_dir),
        "--output",
        str(output_dir / "peptides.fasta"),
    ]
    if min_score is not None:
        step0_args.extend(["--min-score", str(min_score)])
    run_step("00_csv_to_fasta.py", step0_args)

    # Step 1: Filter 9-mers
    step1_args = [
        "--input",
        str(output_dir / "peptides.fasta"),
        "--output",
        str(output_dir / "filtered_9mers.tsv"),
        "--length",
        str(length),
    ]
    if not il_normalize:
        step1_args.append("--no-il-normalize")
    run_step("01_filter_9mers.py", step1_args)

    # Step 2: Predict binding
    step2_args = [
        "--input",
        str(output_dir / "filtered_9mers.tsv"),
        "--output",
        str(output_dir / "binding_predictions.tsv"),
        "--rank-threshold",
        str(rank_threshold),
        "--netmhcpan-home",
        str(netmhcpan_home),
    ]
    if alleles:
        step2_args.extend(["--alleles", ",".join(alleles)])
    run_step("02_predict_binding.py", step2_args)

    # Step 3: Plot logos
    step3_args = [
        "--input",
        str(output_dir / "binding_predictions.tsv"),
        "--output-dir",
        str(output_dir / "logos"),
        "--min-peptides",
        str(min_peptides),
        "--format",
        str(formats),
    ]
    run_step("03_plot_logos.py", step3_args)

    logger.info(f"=== Done: {name} ===")


@app.command()
def main(
    dataset: str = typer.Option("all", "--dataset", "-d", help="Dataset name from datasets.yaml, or 'all'"),
    config: Path = typer.Option(CONFIG_PATH, "--config", "-c", help="Path to datasets.yaml"),
    output_dir: Path = typer.Option(
        Path("experiments/logo/data/alphanovo"), "--output-dir", "-o", help="Base output directory"
    ),
) -> None:
    """Run the logo plot pipeline for configured datasets."""
    if not config.exists():
        logger.error(f"Config file not found: {config}")
        raise typer.Exit(code=1)

    cfg = load_config(config)
    datasets = cfg.get("datasets", {})
    defaults = cfg.get("defaults", {})

    if dataset == "all":
        names = list(datasets.keys())
    elif dataset in datasets:
        names = [dataset]
    else:
        logger.error(f"Unknown dataset '{dataset}'. Available: {', '.join(datasets.keys())}")
        raise typer.Exit(code=1)

    logger.info(f"Running pipeline for: {', '.join(names)}")

    for name in names:
        run_pipeline(name, datasets[name], defaults, output_dir)


if __name__ == "__main__":
    app()
