"""Split synthetic data into training and validation sets with zero sequence overlap.

Selects a subset of HDF files for validation, extracts all unique sequences
from the remaining training files in parallel, filters the validation files
to remove any sequences that also appear in the training set, and caps the
validation set at a maximum number of samples.

Usage
-----
    uv run python scripts/preprocessing/split_synthetic_data.py \
        --input-dir /path/to/all_files \
        --output-dir /path/to/output \
        --val-fraction 0.1 \
        --max-val-samples 8192 \
        --n-workers 12 \
        --seed 3407
"""

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from alphabase.peptide.fragment import remove_unused_fragments
from alphabase.spectral_library.flat import SpecLibFlat

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def extract_sequences_from_file(file_path: Path) -> set[str]:
    """Extract all unique peptide sequences from an HDF file.

    Parameters
    ----------
    file_path : Path
        Path to an HDF file with SpecLibFlat structure.

    Returns
    -------
    set[str]
        Set of unique peptide sequences.
    """
    with h5py.File(file_path, "r") as f:
        raw_seqs = f["library"]["precursor_df"]["sequence"][:]
        sequences = {s.decode("utf-8") if isinstance(s, bytes) else s for s in raw_seqs}
    logger.info("Extracted %d unique sequences from %s", len(sequences), file_path.name)
    return sequences


def build_filtered_validation(
    val_files: list[Path],
    training_sequences: set[str],
    output_path: Path,
    max_samples: int,
    seed: int,
) -> int:
    """Load validation files, filter overlapping sequences, subsample, and save.

    Parameters
    ----------
    val_files : list[Path]
        Paths to validation HDF files.
    training_sequences : set[str]
        Set of unique sequences in training data.
    output_path : Path
        Path to save the final filtered validation HDF file.
    max_samples : int
        Maximum number of validation samples to keep.
    seed : int
        Random seed for subsampling.

    Returns
    -------
    int
        Number of precursors in the final validation file.
    """
    all_precursor_dfs = []
    all_fragment_dfs = []

    for file_path in val_files:
        with h5py.File(file_path, "r") as f:
            precursor_data = {}
            for col in f["library"]["precursor_df"]:
                raw = f["library"]["precursor_df"][col][:]
                if col in (
                    "sequence",
                    "mods",
                    "mod_sites",
                    "activation",
                    "metadata_partition_name",
                    "metadata_project_name",
                    "metadata_raw_name",
                ):
                    precursor_data[col] = np.vectorize(lambda x: x.decode("utf-8") if isinstance(x, bytes) else x)(raw)
                else:
                    precursor_data[col] = raw

            fragment_data = {
                "mz": f["library"]["fragment_df"]["mz"][:],
                "intensity": f["library"]["fragment_df"]["intensity"][:],
            }

        precursor_df = pd.DataFrame(precursor_data)
        fragment_df = pd.DataFrame(fragment_data)

        initial_count = len(precursor_df)
        mask = ~precursor_df["sequence"].isin(training_sequences)
        precursor_df = precursor_df[mask]

        logger.info(
            "%s: %d -> %d after filtering overlapping sequences",
            file_path.name,
            initial_count,
            len(precursor_df),
        )

        if not precursor_df.empty:
            all_precursor_dfs.append(precursor_df)
            all_fragment_dfs.append(fragment_df)

    if not all_precursor_dfs:
        logger.error("No validation samples remain after filtering.")
        return 0

    # Concatenate all validation data
    combined_precursor_df = pd.concat(all_precursor_dfs, ignore_index=True)
    combined_fragment_df = pd.concat(all_fragment_dfs, ignore_index=True)
    logger.info("Combined validation: %d precursors", len(combined_precursor_df))

    # Subsample if exceeding max
    if len(combined_precursor_df) > max_samples:
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(combined_precursor_df), size=max_samples, replace=False)
        indices = np.sort(indices)
        combined_precursor_df = combined_precursor_df.iloc[indices].reset_index(drop=True)
        logger.info("Subsampled to %d validation precursors", max_samples)

    # Build SpecLibFlat and fix fragment indices
    filtered_lib = SpecLibFlat()
    filtered_lib._precursor_df = combined_precursor_df
    filtered_lib._fragment_df = combined_fragment_df
    filtered_lib._protein_df = pd.DataFrame()

    filtered_lib._precursor_df, filtered_fragment_df = remove_unused_fragments(
        filtered_lib.precursor_df,
        (filtered_lib._fragment_df,),
        frag_start_col="flat_frag_start_idx",
        frag_stop_col="flat_frag_stop_idx",
    )
    filtered_lib._fragment_df = filtered_fragment_df[0]

    final_count = len(filtered_lib.precursor_df)
    logger.info("Final validation set: %d precursors", final_count)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    filtered_lib.save_hdf(str(output_path))
    logger.info("Saved validation data to %s", output_path)
    return final_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Split synthetic data into train/val with zero sequence overlap.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing all synthetic HDF files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory (will create training/ and filtered_validation/ subdirs).",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help="Fraction of files to use for validation (default: 0.1).",
    )
    parser.add_argument(
        "--max-val-samples",
        type=int,
        default=8192,
        help="Maximum number of validation samples (default: 8192).",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=12,
        help="Number of parallel workers for sequence extraction (default: 12).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=3407,
        help="Random seed for file selection and subsampling (default: 3407).",
    )
    args = parser.parse_args()

    all_files = sorted(args.input_dir.glob("*.hdf"))
    if not all_files:
        logger.error("No HDF files found in %s", args.input_dir)
        return

    logger.info("Found %d HDF files in %s", len(all_files), args.input_dir)

    # Select validation files
    rng = np.random.default_rng(args.seed)
    n_val = max(1, int(len(all_files) * args.val_fraction))
    val_indices = set(rng.choice(len(all_files), size=n_val, replace=False))
    val_files = [f for i, f in enumerate(all_files) if i in val_indices]
    train_files = [f for i, f in enumerate(all_files) if i not in val_indices]

    logger.info(
        "Split: %d training files, %d validation files",
        len(train_files),
        len(val_files),
    )
    logger.info("Validation files: %s", [f.name for f in val_files])

    # Create training directory with symlinks
    train_dir = args.output_dir / "training"
    train_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Creating symlinks for training files...")
    for f in train_files:
        dst = train_dir / f.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(f.resolve())

    # Extract sequences from training files in parallel
    logger.info(
        "Extracting unique sequences from %d training files with %d workers...",
        len(train_files),
        args.n_workers,
    )
    training_sequences: set[str] = set()
    with ProcessPoolExecutor(max_workers=args.n_workers) as executor:
        for seq_set in executor.map(extract_sequences_from_file, train_files):
            training_sequences |= seq_set
    logger.info("Found %d unique training sequences", len(training_sequences))

    # Filter validation files, merge, subsample, and save as single HDF
    val_output_path = args.output_dir / "filtered_validation" / "validation.hdf"
    total_val = build_filtered_validation(
        val_files,
        training_sequences,
        val_output_path,
        args.max_val_samples,
        args.seed,
    )

    logger.info("Done. %d total validation precursors.", total_val)

    # Save training sequences for reference
    seq_file = args.output_dir / "training_sequences.txt"
    with open(seq_file, "w") as fh:
        fh.write("\n".join(sorted(training_sequences)))
    logger.info("Saved %d training sequences to %s", len(training_sequences), seq_file)


if __name__ == "__main__":
    main()
