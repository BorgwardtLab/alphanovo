"""
Shared helper functions for processing peptide sequence predictions and calculating metrics.

This module contains common functionality used by both Casanovo and InstaNovo processing scripts.
"""

import glob
import os
from collections.abc import Callable
from typing import Any

import pandas as pd
import torch
from loguru import logger
from pyteomics import mgf

from alphanovo.model.evaluate import get_batchable_metrics, get_unbatchable_metrics
from alphanovo.peptides import parse_modified_sequence
from alphanovo.tokenizers import Alphabet, BatchConverter


def _extract_precursor_mz(params: dict) -> float:
    """Extract precursor m/z from spectrum parameters."""
    if "pepmass" not in params:
        return 0.0

    pepmass = params["pepmass"]
    if isinstance(pepmass, (list, tuple)):
        return float(pepmass[0])
    return float(pepmass)


def _extract_precursor_charge(params: dict) -> int:
    """Extract precursor charge from spectrum parameters."""
    if "charge" not in params:
        return 1

    charge = params["charge"]
    if isinstance(charge, (list, tuple)):
        return int(charge[0])
    return int(charge)


def _read_mgf_labels(
    mgf_file: str,
) -> tuple[list[str], list[str], list[str], list[float], list[int]]:
    """Read every reference label independently of the model vocabulary."""
    sequences = []
    mods = []
    sites = []
    prec_mz = []
    prec_charge = []

    with mgf.read(mgf_file, use_index=False) as spectra:
        for spectrum_index, spectrum in enumerate(spectra):
            params = spectrum["params"]
            label = params.get("seq")
            context = (
                f"{mgf_file}: spectrum_index={spectrum_index}, "
                f"title={params.get('title')!r}, scans={params.get('scans')!r}, label={label!r}"
            )
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"{context}: a nonempty reference label is required")
            try:
                sequence, annotations, positions, _ = parse_modified_sequence(label)
            except ValueError as error:
                raise ValueError(f"{context}: {error}") from error
            sequences.append(sequence)
            mods.append(";".join(annotations))
            sites.append(";".join(map(str, positions)))
            prec_mz.append(_extract_precursor_mz(params))
            prec_charge.append(_extract_precursor_charge(params))

    return sequences, mods, sites, prec_mz, prec_charge


def extract_aa_sequence_and_mod_details(
    sequences: list[str | float | None],
    *,
    source: str,
) -> tuple[list[str], list[str], list[str]]:
    """Parse predictions, preserving missing predictions as abstentions.

    Parameters
    ----------
    sequences : list[str | float | None]
        Raw peptide labels; empty strings and missing CSV values are abstentions.
        Nonempty malformed labels raise instead of becoming empty predictions.
    source : str
        Prediction file reported with the position and original label on failure.

    Returns
    -------
    tuple[list[str], list[str], list[str]]
        Tuple containing (sequences, mods, mod_sites)
    """
    processed_sequences = []
    processed_mods = []
    processed_mod_sites = []

    for prediction_index, seq in enumerate(sequences):
        label = "" if pd.isna(seq) else seq
        context = f"{source}: prediction_index={prediction_index}, label={seq!r}"
        if not isinstance(label, str):
            raise TypeError(f"{context}: a peptide label must be a string")
        try:
            aa_sequence, mods, mod_sites, _ = parse_modified_sequence(label)

            processed_sequences.append(aa_sequence)
            processed_mods.append(";".join(mods) if mods else "")
            processed_mod_sites.append(";".join(map(str, mod_sites)) if mod_sites else "")

        except ValueError as error:
            raise ValueError(f"{context}: {error}") from error

    return processed_sequences, processed_mods, processed_mod_sites


def tokenize_sequences(sequences: list[str], mods: list[str], mod_sites: list[str]) -> torch.Tensor:
    """Tokenize processed sequences.

    Parameters
    ----------
    sequences : list[str]
        List of amino acid sequences
    mods : list[str]
        List of modifications (semicolon-separated)
    mod_sites : list[str]
        List of modification sites (semicolon-separated)

    Returns
    -------
    torch.Tensor
        Tensor containing tokenized sequences
    """
    batch = {"sequence": sequences, "mods": mods, "mod_sites": mod_sites}

    alphabet = Alphabet()
    batch_converter = BatchConverter(alphabet)

    _, tokenized = batch_converter.process_batch(batch)
    return tokenized


def _filter_valid_metrics(
    metrics_dict: dict[str, Any],
    conf: torch.Tensor | None,
    prec_mz: torch.Tensor | None,
    prec_charge: torch.Tensor | None,
) -> dict[str, Any]:
    """Filter metrics based on available data."""
    valid_metrics = {}

    for metric_name, metric in metrics_dict.items():
        logger.debug(f"Checking requirements for {metric_name}...")

        if metric.conf_required and conf is None:
            logger.info(f"Skipping {metric_name}: confidence scores required")
            continue

        if metric.prec_mz_required and prec_mz is None:
            logger.info(f"Skipping {metric_name}: precursor m/z required")
            continue

        if metric.prec_charge_required and prec_charge is None:
            logger.info(f"Skipping {metric_name}: precursor charge required")
            continue

        valid_metrics[metric_name] = metric

    return valid_metrics


def _update_metrics(  # noqa: PLR0913 # Too many arguments
    metrics: dict[str, Any],
    preds: torch.Tensor,
    targets: torch.Tensor,
    prec_mz: torch.Tensor | None,
    prec_charge: torch.Tensor | None,
    conf: torch.Tensor | None,
    alphabet: Alphabet,
) -> None:
    """Update metrics with predictions."""
    for name, metric in metrics.items():
        if name in get_unbatchable_metrics("test", alphabet):
            continue

        logger.debug(f"Updating {name}...")
        metric.update(preds, targets, prec_mz=prec_mz, prec_charge=prec_charge, conf=conf)


def _compute_metric_results(  # noqa: PLR0913 # Too many arguments
    metrics: dict[str, Any],
    preds: torch.Tensor,
    targets: torch.Tensor,
    prec_mz: torch.Tensor | None,
    prec_charge: torch.Tensor | None,
    conf: torch.Tensor | None,
    alphabet: Alphabet,
) -> dict[str, Any]:
    """Compute final results from updated metrics."""
    results = {}

    for name, metric in metrics.items():
        if name in get_unbatchable_metrics("test", alphabet):
            results[name] = metric.compute_unbatched(preds, targets, prec_mz, prec_charge, conf)
        else:
            results[name] = metric.compute()
        logger.info(f"Metric {name}: {results[name]}")

    logger.debug(f"Calculated metrics: {results}")
    return results


def calculate_metrics(  # noqa: PLR0913 # Too many arguments
    preds: torch.Tensor,
    targets: torch.Tensor,
    alphabet: Alphabet,
    prec_mz: torch.Tensor | None = None,
    prec_charge: torch.Tensor | None = None,
    conf: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Calculate various peptide and amino acid level metrics.

    Parameters
    ----------
    preds : torch.Tensor
        Predicted tokenized sequences
    targets : torch.Tensor
        Target tokenized sequences
    alphabet : Alphabet
        Alphabet object for token conversion
    prec_mz : torch.Tensor | None
        Precursor m/z values
    prec_charge : torch.Tensor | None
        Precursor charge values
    conf : torch.Tensor | None, optional
        Peptide-level confidence scores. Defaults to None.

    Returns
    -------
    dict
        Dictionary containing calculated metrics
    """
    batchable_metrics = get_batchable_metrics(
        "test",
        alphabet,
        precursor_mass_tol=50.0,
        precursor_match_mode="ppm",
        isotope_error_range=(0, 1),
    )
    unbatchable_metrics = get_unbatchable_metrics("test", alphabet)

    metrics_dict = {**batchable_metrics, **unbatchable_metrics}

    valid_metrics = _filter_valid_metrics(metrics_dict, conf, prec_mz, prec_charge)

    _update_metrics(valid_metrics, preds, targets, prec_mz, prec_charge, conf, alphabet)

    return _compute_metric_results(valid_metrics, preds, targets, prec_mz, prec_charge, conf, alphabet)


def _load_ground_truth(
    mgf_path: str,
) -> tuple[list[str], list[str], list[str], torch.Tensor | None, torch.Tensor | None] | None:
    """Load and process ground truth from MGF file."""
    sequences, mods, mod_sites, prec_mz, prec_charge = _read_mgf_labels(mgf_path)

    prec_mz_tensor = None
    prec_charge_tensor = None

    if prec_mz and len(prec_mz) == len(sequences):
        prec_mz_tensor = torch.tensor(prec_mz, dtype=torch.float32)

    if prec_charge and len(prec_charge) == len(sequences):
        prec_charge_tensor = torch.tensor(prec_charge, dtype=torch.int32)

    return sequences, mods, mod_sites, prec_mz_tensor, prec_charge_tensor


def _tokenize_and_calculate_metrics(  # noqa: PLR0913 # Too many arguments
    pred_sequences: list[str],
    pred_mods: list[str],
    pred_mod_sites: list[str],
    mgf_sequences: list[str],
    mgf_mods: list[str],
    mgf_mod_sites: list[str],
    prec_mz_tensor: torch.Tensor | None,
    prec_charge_tensor: torch.Tensor | None,
    conf_tensor: torch.Tensor | None,
) -> dict[str, Any] | None:
    """Tokenize sequences and calculate metrics."""
    logger.info("Tokenizing sequences...")

    pred_tokenized = tokenize_sequences(pred_sequences, pred_mods, pred_mod_sites)
    mgf_tokenized = tokenize_sequences(mgf_sequences, mgf_mods, mgf_mod_sites)

    alphabet = Alphabet()

    return calculate_metrics(
        pred_tokenized,
        mgf_tokenized,
        alphabet,
        prec_mz_tensor,
        prec_charge_tensor,
        conf=conf_tensor,
    )


def process_file_pair(
    pred_path: str,
    mgf_path: str,
    load_predictions_func: Callable[[str], Any],
) -> dict[str, Any] | None:
    """Process and calculate metrics for a pair of prediction and MGF files.

    Parameters
    ----------
    pred_path : str
        Path to prediction file (mztab or csv)
    mgf_path : str
        Path to MGF file with ground truth
    load_predictions_func : callable
        Function to load predictions (format-specific)

    Returns
    -------
    dict
        Dictionary containing calculated metrics, or None if an error occurs.
    """
    pred_data = load_predictions_func(pred_path)
    if pred_data is None:
        return None

    pred_sequences, pred_mods, pred_mod_sites, conf_tensor = pred_data

    gt_data = _load_ground_truth(mgf_path)
    if gt_data is None:
        return None

    mgf_sequences, mgf_mods, mgf_mod_sites, prec_mz_tensor, prec_charge_tensor = gt_data
    if len(pred_sequences) != len(mgf_sequences):
        logger.error(
            f"Sequence count mismatch between predictions ({len(pred_sequences)}) and ground truth ({len(mgf_sequences)})"
        )
        return None

    return _tokenize_and_calculate_metrics(
        pred_sequences,
        pred_mods,
        pred_mod_sites,
        mgf_sequences,
        mgf_mods,
        mgf_mod_sites,
        prec_mz_tensor,
        prec_charge_tensor,
        conf_tensor,
    )


def extract_species_name(filename: str) -> str:
    """Extract species name from the filename."""
    base_name = os.path.basename(filename)
    species_name = os.path.splitext(base_name)[0]
    species_name = species_name.removesuffix("_predictions")
    species_name = species_name.removesuffix("_reverse_false")
    return species_name.removesuffix("_default")


def export_prediction_folder(
    pred_dir: str,
    mgf_dir: str,
    output_csv: str,
    file_extension: str,
    load_predictions_func: Callable[[str], Any],
) -> None:
    """Export tokenized predictions for all files in a folder.

    Parameters
    ----------
    pred_dir : str
        Directory containing prediction files
    mgf_dir : str
        Directory containing ground truth MGF files
    output_csv : str
        Path to output CSV file
    file_extension : str
        File extension to look for
    load_predictions_func : callable
        Function to load predictions (format-specific)
    """
    pred_files = glob.glob(os.path.join(pred_dir, f"*{file_extension}"))

    if not pred_files:
        logger.info(f"No {file_extension} files found in {pred_dir}")
        return

    all_export_data: list[dict[str, Any]] = []

    for pred_path in pred_files:
        species_name = extract_species_name(pred_path)
        mgf_path = os.path.join(mgf_dir, f"{species_name}.mgf")

        if not os.path.exists(mgf_path):
            logger.warning(f"Warning: Corresponding MGF file not found for {species_name}")
            continue

        logger.info(f"Processing {species_name} for export...")

        pred_data = load_predictions_func(pred_path)
        if pred_data is None:
            continue

        pred_sequences, pred_mods, pred_mod_sites, conf_tensor = pred_data

        gt_data = _load_ground_truth(mgf_path)
        if gt_data is None:
            continue

        mgf_sequences, mgf_mods, mgf_mod_sites, _prec_mz_tensor, _prec_charge_tensor = gt_data

        if len(pred_sequences) != len(mgf_sequences):
            logger.error(
                f"Sequence count mismatch between predictions ({len(pred_sequences)}) and ground truth ({len(mgf_sequences)})"
            )
            continue

        pred_tokenized = tokenize_sequences(pred_sequences, pred_mods, pred_mod_sites)
        mgf_tokenized = tokenize_sequences(mgf_sequences, mgf_mods, mgf_mod_sites)

        alphabet = Alphabet()
        for i in range(len(pred_tokenized)):
            pred_list = pred_tokenized[i].tolist()
            mgf_list = mgf_tokenized[i].tolist()

            pred_decoded = alphabet.decode(pred_tokenized[i], remove_special_tokens=True, to_mass_equivalent=True)

            mgf_decoded = alphabet.decode(mgf_tokenized[i], remove_special_tokens=True, to_mass_equivalent=True)

            row_data = {
                "species": species_name,
                "pred_sequences": pred_list,
                "mgf_sequences": mgf_list,
                "is_correct": pred_decoded == mgf_decoded,
            }

            if conf_tensor is not None:
                row_data["score"] = conf_tensor[i].item()

            all_export_data.append(row_data)

    if all_export_data:
        df = pd.DataFrame(all_export_data)
        df.to_csv(output_csv, index=False)
        logger.info(f"All tokenized predictions exported to {output_csv}")
    else:
        logger.info("No predictions to export")


def process_prediction_folder(
    pred_dir: str,
    mgf_dir: str,
    output_csv: str,
    file_extension: str,
    load_predictions_func: Callable[[str], Any],
) -> None:
    """Process all prediction files in a folder and create a CSV summary.

    Parameters
    ----------
    pred_dir : str
        Directory containing prediction files
    mgf_dir : str
        Directory containing ground truth MGF files
    output_csv : str
        Path to output CSV file
    file_extension : str
        File extension to look for
    load_predictions_func : callable
        Function to load predictions (format-specific)
    """
    pred_files = glob.glob(os.path.join(pred_dir, f"*{file_extension}"))

    if not pred_files:
        logger.info(f"No {file_extension} files found in {pred_dir}")
        return

    results: list[dict[str, Any]] = []

    for pred_path in pred_files:
        species_name = extract_species_name(pred_path)
        mgf_path = os.path.join(mgf_dir, f"{species_name}.mgf")

        if not os.path.exists(mgf_path):
            logger.warning(f"Warning: Corresponding MGF file not found for {species_name}")
            continue

        logger.info(f"Processing {species_name}...")
        metrics = process_file_pair(pred_path, mgf_path, load_predictions_func)

        if metrics:
            metrics["species"] = species_name
            results.append(metrics)

    if results:
        df = pd.DataFrame(results)

        if "species" in df.columns:
            cols = df.columns.tolist()
            cols.remove("species")
            cols = ["species", *cols]
            df = df[cols]
        else:
            logger.warning("Species column not found in metrics results, cannot reorder.")

        df.to_csv(output_csv, index=False)
        logger.info(f"Results saved to {output_csv}")
    else:
        logger.info("No results to save")
