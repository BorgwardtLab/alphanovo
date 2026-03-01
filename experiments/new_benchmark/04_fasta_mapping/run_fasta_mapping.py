#!/usr/bin/env python3
"""Generate FASTA mapping cache for a dataset's predictions.

Maps predicted peptide sequences to a reference proteome FASTA file using
Aho-Corasick substring matching, then saves the result as a parquet file
in the dataset's cache directory.

Usage
-----
::

    cd /fs/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat-new-benchmark

    # AlphaNovo predictions (winnow CSVs)
    uv run python experiments/new_benchmark/04_fasta_mapping/run_fasta_mapping.py \\
        --dataset monodelphis --model alphanovo

    # InstaNovo predictions
    uv run python experiments/new_benchmark/04_fasta_mapping/run_fasta_mapping.py \\
        --dataset monodelphis --model instanovo

    # Custom FASTA path
    uv run python experiments/new_benchmark/04_fasta_mapping/run_fasta_mapping.py \\
        --dataset chromera_velia --model alphanovo \\
        --fasta data/chromera_velia/14_uniprotkb_Chromera_Velia_2024_11_28.fasta

    # All datasets and models
    uv run python experiments/new_benchmark/04_fasta_mapping/run_fasta_mapping.py \\
        run-all
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from loguru import logger

# Import dataset_paths from calibration common
_CALIBRATION_DIR = Path(__file__).resolve().parent.parent / "03_calibration"
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))

from common import dataset_paths, discover_datasets  # noqa: E402

from alphanovo.utils.fasta_mapping import parse_fasta, peptide_search

app = typer.Typer(help="Generate FASTA mapping caches for benchmark predictions.")

_VALID_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
_UNIMOD_RE = re.compile(r"\[UNIMOD:\d+\]")

MODELS = ("alphanovo", "instanovo")


def _normalize_sequence(seq: str) -> str:
    """Remove modifications, keep standard AAs, normalize I→L."""
    if pd.isna(seq):
        return ""
    seq = _UNIMOD_RE.sub("", str(seq))
    seq = "".join(c for c in seq.upper() if c in _VALID_AA)
    return seq.replace("I", "L")


def _find_fasta(dataset_root: Path) -> Path:
    """Auto-discover a single FASTA file in the dataset root."""
    fasta_files = sorted(dataset_root.glob("*.fasta"))
    if not fasta_files:
        raise FileNotFoundError(
            f"No .fasta file found in {dataset_root}. Download the reference proteome from UniProtKB."
        )
    if len(fasta_files) > 1:
        logger.warning(f"Multiple FASTA files found in {dataset_root}, using: {fasta_files[0].name}")
    return fasta_files[0]


def _load_predictions(
    model: str,
    dataset_root: Path,
    predictions_dir: Path,
) -> pd.DataFrame:
    """Load prediction CSVs for a model and extract sequences + scores.

    Parameters
    ----------
    model : str
        ``"alphanovo"`` or ``"instanovo"``.
    dataset_root : Path
        Dataset root directory.
    predictions_dir : Path
        Directory containing prediction CSVs.

    Returns
    -------
    pd.DataFrame
        Columns: ``sequence``, ``raw_score``, and optionally ``winnow_score``.
    """
    if model == "alphanovo":
        csv_files = sorted(predictions_dir.glob("*_winnow.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No winnow CSV files found in {predictions_dir}")
        logger.info(f"Loading {len(csv_files)} AlphaNovo winnow CSVs")
        dfs = []
        for csv_file in csv_files:
            df = pd.read_csv(csv_file)
            dfs.append(df)
        combined = pd.concat(dfs, ignore_index=True)

        result = pd.DataFrame(
            {
                "sequence": combined["preds"].apply(_normalize_sequence),
                "raw_score": combined["confidence"],
            }
        )

        # Add winnow_score if available (for winnow variant)
        if "group" in combined.columns:
            result["winnow_score"] = combined["confidence"]

        return result

    if model == "instanovo":
        # InstaNovo predictions may be in a single CSV
        instanovo_dir = dataset_root / "predictions_instanovo"
        csv_path = instanovo_dir / "instanovo_predictions.csv"
        if not csv_path.exists():
            # Try legacy path
            csv_path = dataset_root / "winnow_results" / "instanovo" / "preprocessed_predictions.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"InstaNovo predictions not found. Checked:\n"
                f"  {instanovo_dir / 'instanovo_predictions.csv'}\n"
                f"  {dataset_root / 'winnow_results' / 'instanovo' / 'preprocessed_predictions.csv'}"
            )

        logger.info(f"Loading InstaNovo predictions from {csv_path}")
        df = pd.read_csv(csv_path)

        # InstaNovo CSVs may use 'predictions', 'preds', or 'sequence' column
        if "predictions" in df.columns:
            seq_col = "predictions"
        elif "preds" in df.columns:
            seq_col = "preds"
        else:
            seq_col = "sequence"
        score_col = next(
            (c for c in ("confidence", "log_probs", "log_probability") if c in df.columns),
            "log_probability",
        )

        return pd.DataFrame(
            {
                "sequence": df[seq_col].apply(_normalize_sequence),
                "raw_score": df[score_col],
            }
        )

    raise ValueError(f"Unknown model: {model}")


def _run_mapping(
    dataset: str,
    model: str,
    fasta_path: Path | None,
    cache_name: str | None,
    predictions_dir: Path | None = None,
) -> None:
    """Run FASTA mapping for one (dataset, model) pair."""
    paths = dataset_paths(dataset)

    # Find FASTA
    if fasta_path is None:
        fasta_path = _find_fasta(paths.root)
    if not fasta_path.exists():
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")
    logger.info(f"Using FASTA: {fasta_path}")

    # Parse FASTA
    logger.info("Parsing FASTA proteome...")
    fasta = parse_fasta(fasta_path)
    logger.info(f"Parsed {len(fasta)} protein sequences")

    # Load predictions
    predictions = _load_predictions(model, paths.root, predictions_dir or paths.predictions)
    logger.info(f"Loaded {len(predictions)} predictions for {model}")

    # Deduplicate sequences for efficient search
    unique_seqs = predictions["sequence"].unique()
    unique_seqs = [s for s in unique_seqs if s]  # filter empty
    logger.info(f"Unique sequences to search: {len(unique_seqs)}")

    # Run Aho-Corasick search
    logger.info("Running Aho-Corasick peptide search...")

    def il_normalizer(s: str) -> str:
        return s.upper().replace("I", "L")

    not_found, _, _ = peptide_search(unique_seqs, fasta, normalizer=il_normalizer)
    found = set(unique_seqs) - not_found
    logger.info(
        f"FASTA matches: {len(found)} / {len(unique_seqs)} unique sequences "
        f"({100 * len(found) / len(unique_seqs):.1f}%)"
    )

    # Map back to all predictions
    predictions["maps_to_fasta"] = predictions["sequence"].isin(found)

    # Save cache
    if cache_name is None:
        cache_name = f"{model}_raw"
    cache_dir = paths.cache
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_path = cache_dir / f"{cache_name}_with_fasta_mapping.parquet"
    predictions.to_parquet(output_path, index=False)
    logger.info(
        f"Saved cache: {output_path} ({len(predictions)} rows, {predictions['maps_to_fasta'].sum()} FASTA matches)"
    )


@app.command()
def run(
    dataset: Annotated[
        str,
        typer.Option("--dataset", help="Dataset name"),
    ] = "monodelphis",
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Model: alphanovo or instanovo"),
    ] = "alphanovo",
    fasta: Annotated[
        Path | None,
        typer.Option("--fasta", help="Path to FASTA file (auto-discovered if omitted)"),
    ] = None,
    cache_name: Annotated[
        str | None,
        typer.Option("--cache-name", help="Cache file prefix (default: {model}_raw)"),
    ] = None,
    predictions_dir: Annotated[
        Path | None,
        typer.Option("--predictions-dir", help="Override predictions directory"),
    ] = None,
) -> None:
    """Generate FASTA mapping cache for a single dataset and model."""
    if model not in MODELS:
        logger.error(f"Unknown model: {model}. Expected one of {MODELS}")
        raise typer.Exit(1)

    logger.info(f"FASTA mapping: {dataset} / {model}")
    _run_mapping(dataset, model, fasta, cache_name, predictions_dir=predictions_dir)
    logger.info("Done!")


@app.command()
def run_all(
    fasta: Annotated[
        Path | None,
        typer.Option("--fasta", help="Override FASTA path for all datasets"),
    ] = None,
) -> None:
    """Generate FASTA mapping caches for all discovered datasets and both models."""
    datasets = discover_datasets()
    logger.info(f"Discovered {len(datasets)} datasets: {datasets}")

    for ds in datasets:
        for model in MODELS:
            try:
                logger.info(f"\n{'=' * 60}")
                logger.info(f"Processing: {ds} / {model}")
                logger.info(f"{'=' * 60}")
                _run_mapping(ds, model, fasta, cache_name=None)
            except FileNotFoundError as e:
                logger.warning(f"Skipping {ds}/{model}: {e}")
                continue

    logger.info("\nAll done!")


if __name__ == "__main__":
    app()
