"""
Shared helper functions for processing peptide sequence predictions and calculating metrics.

This module contains common functionality used by both Casanovo and InstaNovo processing scripts.
"""

import glob
import json
import mmap
import os
import re
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from loguru import logger

from alphanovo.constants import AMINO_ACIDS
from alphanovo.model.evaluate import get_batchable_metrics, get_unbatchable_metrics
from alphanovo.tokenizers import Alphabet, BatchConverter
from alphanovo.utils.converters.modification_parser import ModificationParser
from alphanovo.utils.metrics import PeptideMassView, mass_peptide_match
from external_model_evals.peptide import (
    UNRESOLVED_MODIFICATION,
    _canonicalize_reference_row,
    evaluation_alphabet,
    parse_prediction,
)
from external_model_evals.reference_evidence import reference_repair_rows

_PRECURSOR_MZ_TOLERANCE = 1e-3
GroundTruthKey = tuple[str, str, str, int, float]


@dataclass(frozen=True, slots=True)
class PreparedGroundTruth:
    """Parsed and positionally filtered ground truth for one MGF.

    Attributes
    ----------
    sequence, mods, mod_sites : list[str]
        Exact parsed peptide fields for accepted source rows.
    charge : torch.Tensor
        Precursor charges for accepted source rows.
    precursor_mz : torch.Tensor
        Precursor mass-to-charge ratios for accepted source rows.
    source_row_excluded : torch.Tensor
        Boolean source-row exclusion mask. It starts with parser failures and,
        when an HDF is supplied, also marks parsed MGF rows absent from the HDF.
    retained_source_rows : torch.Tensor
        Original zero-based MGF row indices retained in the denominator.
    """

    sequence: list[str]
    mods: list[str]
    mod_sites: list[str]
    charge: torch.Tensor
    precursor_mz: torch.Tensor
    source_row_excluded: torch.Tensor
    retained_source_rows: torch.Tensor


@dataclass(frozen=True, slots=True)
class PreparedFilePair:
    """Aligned metric inputs and the evaluation alphabet defining their tokens.

    Attributes
    ----------
    predictions, targets : torch.Tensor
        Tokenized predictions and ground truth on the retained source rows.
    precursor_mz, charge : torch.Tensor
        Aligned precursor metadata.
    confidence : torch.Tensor or None
        Aligned model confidence, when available.
    alphabet : Alphabet
        Shared token semantics, including prediction-only mass shifts.
    """

    predictions: torch.Tensor
    targets: torch.Tensor
    precursor_mz: torch.Tensor
    charge: torch.Tensor
    confidence: torch.Tensor | None
    alphabet: Alphabet


@dataclass(frozen=True, slots=True)
class SpectrumKeys:
    """Precursor identity of an ordered run of spectra, one entry per spectrum.

    Attributes
    ----------
    titles : list[str]
        Spectrum title, the value of the MGF ``TITLE=`` line.
    charges : list[int]
        Precursor charge.
    precursor_mz : list[float]
        Precursor mass-to-charge ratio.
    """

    titles: list[str]
    charges: list[int]
    precursor_mz: list[float]


@dataclass(frozen=True, slots=True)
class LoadedPredictions:
    """One model's predictions for one export, with the alignment the loader observed.

    Attributes
    ----------
    sequences, mods, mod_sites : list[str]
        Per-prediction peptide sequence / modification / modification-site
        lists, all of equal length.
    confidence : torch.Tensor | None
        Per-prediction confidence scores, or ``None`` when the export carries no
        usable score column.
    index_addressed : bool
        True when every prediction sits at its own spectrum position and
        interior gaps are pre-filled, so list position is spectrum index. False
        when the loader found no scan index in the file and returned the
        predictions in flat file order. This is what the loader observed in the
        file it just read, never a property asserted about the model or the
        format: the same loader reports True for an export that carries scan
        indices and False for one that does not.
    source_spectra : SpectrumKeys | None
        The spectrum each prediction was produced from, in the same flat file
        order as ``sequences``, when the export names its spectra but carries no
        scan index (ModaNovo writes ``spectra_ref`` as the bare peak filename,
        the spectrum title as ``opt_title``, and the precursor it read next to
        them). ``None`` when the export names nothing, and ``None`` on every
        index-addressed export because the scan index wins on precedence. Only
        the MGF can resolve these names, so the caller that holds both files
        places the predictions; see :func:`_reconcile_prediction_length`.
    """

    sequences: list[str]
    mods: list[str]
    mod_sites: list[str]
    confidence: torch.Tensor | None
    index_addressed: bool
    source_spectra: SpectrumKeys | None = None


_MGF_HEADER_FIELD = re.compile(rb"^(BEGIN IONS|PEPMASS=|CHARGE=|SEQ=)([^\r\n]*)", re.MULTILINE)


def _parse_charge(raw: bytes) -> int:
    """Read an MGF charge field, which carries its sign as a suffix."""
    text = raw.strip()
    if not text:
        return 1
    if text.endswith(b"+"):
        return int(text[:-1])
    if text.endswith(b"-"):
        return -int(text[:-1])
    return int(text)


def extract_spectrum_info(
    mgf_file: str,
    *,
    require_precursors: bool = False,
) -> tuple[list[str], list[float], list[int]]:
    """Extract sequences, precursor m/z, and charge from MGF file.

    Scans header lines directly instead of going through a full MGF reader.
    Only ``SEQ``, ``PEPMASS`` and ``CHARGE`` are used here, but a reader
    materialises every peak into m/z and intensity arrays first, and peaks are
    the overwhelming majority of an MGF: the nine-species cell is 13 GB of text
    of which the fields below are a few percent. Matching in C over a mapped
    buffer and touching only the matched lines keeps the cost at the bytes we
    actually need.

    Defaults match the reader-based behaviour this replaced: a spectrum with no
    ``SEQ`` yields ``""``, no ``PEPMASS`` yields ``0.0``, and no ``CHARGE``
    yields ``1``.

    Parameters
    ----------
    mgf_file : str
        Path to MGF file
    require_precursors : bool, optional
        Reject missing, nonfinite or nonpositive precursor fields instead of
        applying the ordinary parser defaults.

    Returns
    -------
    tuple[list[str], list[float], list[int]]
        Tuple containing (sequences, precursor_mz, precursor_charge)
    """
    sequences: list[str] = []
    prec_mz: list[float] = []
    prec_charge: list[int] = []

    with open(mgf_file, "rb") as handle:
        if os.fstat(handle.fileno()).st_size == 0:
            return sequences, prec_mz, prec_charge
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as buffer:
            for match in _MGF_HEADER_FIELD.finditer(buffer):
                key, value = match.group(1), match.group(2)
                if key == b"BEGIN IONS":
                    sequences.append("")
                    prec_mz.append(float("nan") if require_precursors else 0.0)
                    prec_charge.append(0 if require_precursors else 1)
                elif not sequences:
                    # A field before the first BEGIN IONS belongs to the file
                    # header, not to any spectrum.
                    continue
                elif key == b"SEQ=":
                    sequences[-1] = value.decode().strip()
                elif key == b"PEPMASS=":
                    prec_mz[-1] = float(value.split()[0])
                else:
                    prec_charge[-1] = _parse_charge(value)

    assert len(prec_mz) == len(sequences)
    assert len(prec_charge) == len(sequences)
    if require_precursors and (
        not np.isfinite(prec_mz).all() or any(mz <= 0 for mz in prec_mz) or any(charge <= 0 for charge in prec_charge)
    ):
        raise ValueError("certified MGF must provide finite positive precursor m/z and charge for every row")
    return sequences, prec_mz, prec_charge


def extract_aa_sequence_and_mod_details(
    sequences: list[str],
    *,
    accept_malformed_pyroglu: bool = False,
    prediction: bool = False,
) -> tuple[list[str], list[str], list[str], list[bool]]:
    """Parse raw peptides using the ground-truth or prediction vocabulary.

    Parameters
    ----------
    sequences : list[str]
        List of raw sequences
    accept_malformed_pyroglu : bool, optional
        Forwarded to :meth:`ModificationParser.parse_modifications` to accept
        malformed N-terminal pyro-Glu encodings. Defaults to False.
    prediction : bool, optional
        Parse the model vocabulary with mass-preserving modification semantics.
        Malformed predictions retain an unresolved token so they remain emitted
        errors. Ground truth keeps the strict curated parsing contract.

    Returns
    -------
    tuple[list[str], list[str], list[str], list[bool]]
        Tuple containing (sequences, mods, mod_sites, parse_failed) where
        parse_failed[i] is True when the sequence at index i could not be parsed.
    """
    processed_sequences = []
    processed_mods = []
    processed_mod_sites = []
    parse_failed = []

    for raw_sequence in sequences:
        try:
            if prediction:
                aa_sequence, mods, mod_sites = parse_prediction(raw_sequence)
            else:
                aa_sequence, mods, mod_sites, _ = ModificationParser.parse_modifications(
                    raw_sequence, accept_malformed_pyroglu=accept_malformed_pyroglu
                )

            processed_sequences.append(aa_sequence)
            processed_mods.append(";".join(mods) if mods else "")
            processed_mod_sites.append(";".join(map(str, mod_sites)) if mod_sites else "")
            parse_failed.append(False)

        except ValueError as error:
            logger.error(f"Error processing sequence {raw_sequence}: {error}")
            processed_sequences.append("")
            processed_mods.append(UNRESOLVED_MODIFICATION if prediction else "")
            processed_mod_sites.append("0" if prediction else "")
            parse_failed.append(True)
            continue

    return processed_sequences, processed_mods, processed_mod_sites, parse_failed


def tokenize_sequences(
    sequences: list[str], mods: list[str], mod_sites: list[str], alphabet: Alphabet | None = None
) -> torch.Tensor:
    """Tokenize processed sequences.

    Parameters
    ----------
    sequences : list[str]
        List of amino acid sequences
    mods : list[str]
        List of modifications (semicolon-separated)
    mod_sites : list[str]
        List of modification sites (semicolon-separated)
    alphabet : Alphabet, optional
        Token semantics for predictions; defaults to the ground-truth alphabet.

    Returns
    -------
    torch.Tensor
        Tensor containing tokenized sequences
    """
    batch = {"sequence": sequences, "mods": mods, "mod_sites": mod_sites}

    if alphabet is None:
        alphabet = Alphabet()
    batch_converter = BatchConverter(alphabet)

    _, tokenized = batch_converter.process_batch(batch)
    return tokenized


def encode_reference_annotations(
    prepared: PreparedGroundTruth,
    *additional_modifications: Sequence[str],
) -> tuple[torch.Tensor, Alphabet]:
    """Strictly encode prepared references with one mass-preserving alphabet.

    Parameters
    ----------
    prepared : PreparedGroundTruth
        Reference peptide strings and their modification annotations.
    *additional_modifications : collections.abc.Sequence[str]
        Prediction-side annotation collections to include in the shared alphabet.

    Returns
    -------
    tuple[torch.Tensor, Alphabet]
        Encoded references and the alphabet defining both reference and additional
        prediction annotations.

    Raises
    ------
    ValueError
        If reference fields differ in length, an annotation does not match its
        declared site/residue, or any reference would encode as unknown.
    """
    n_references = len(prepared.sequence)
    if len(prepared.mods) != n_references or len(prepared.mod_sites) != n_references:
        raise ValueError(
            "Prepared reference field lengths differ: "
            f"sequence={n_references}, mods={len(prepared.mods)}, mod_sites={len(prepared.mod_sites)}"
        )

    canonical_mods: list[str] = []
    canonical_sites: list[str] = []
    for sequence, modifications, mod_sites in zip(
        prepared.sequence,
        prepared.mods,
        prepared.mod_sites,
        strict=True,
    ):
        row_mods, row_sites = _canonicalize_reference_row(sequence, modifications, mod_sites)
        canonical_mods.append(row_mods)
        canonical_sites.append(row_sites)

    alphabet = evaluation_alphabet(canonical_mods, *additional_modifications)
    tokens = tokenize_sequences(prepared.sequence, canonical_mods, canonical_sites, alphabet=alphabet)
    unknown_rows = torch.where((tokens == alphabet.unk_idx).any(dim=1))[0].tolist()
    if unknown_rows:
        raise ValueError(f"Reference annotations encoded as unknown on rows {unknown_rows[:10]}")
    assert tokens.shape[0] == n_references
    assert len(canonical_mods) == len(canonical_sites)
    return tokens, alphabet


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
    metric_names: Collection[str] | None = None,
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
    metric_names : Collection[str], optional
        Restrict computation to these metric keys. This avoids evaluating
        unused metrics, especially mass AUC, which recomputes peptide matches
        at each threshold. Defaults to computing every metric.

    Returns
    -------
    dict
        Dictionary containing calculated metrics

    Raises
    ------
    ValueError
        If ``metric_names`` names a metric this function cannot build.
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
    if metric_names is not None:
        unknown = sorted(set(metric_names).difference(metrics_dict))
        if unknown:
            raise ValueError(f"unknown metric names: {unknown}")
        metrics_dict = {name: metric for name, metric in metrics_dict.items() if name in metric_names}
        assert metrics_dict, "metric_names selected nothing"

    valid_metrics = _filter_valid_metrics(metrics_dict, conf, prec_mz, prec_charge)

    _update_metrics(valid_metrics, preds, targets, prec_mz, prec_charge, conf, alphabet)

    return _compute_metric_results(valid_metrics, preds, targets, prec_mz, prec_charge, conf, alphabet)


def _load_ground_truth(
    mgf_path: str,
    *,
    accept_malformed_pyroglu: bool = False,
) -> tuple[list[str], list[str], list[str], torch.Tensor | None, torch.Tensor | None, list[bool]]:
    """Load and process ground truth from MGF file.

    Returns the per-sequence ``parse_failed`` mask alongside the parsed data so
    callers can fail-soft on unparseable ground-truth sequences instead of
    aborting the whole cell. Some ground-truth MGFs carry malformed N-terminal
    mass-shift encodings (e.g. ``-145.085Q...`` == ``-(Q residue + NH3)``,
    ``-147.053E...`` == ``-(E residue + H2O)``, or ``Gln->pyro-Glu`` ``-17.027``
    applied to a non-Q residue) that :class:`ModificationParser` cannot resolve
    to an allowed modification. AlphaNovo's own HDF builder
    (``mgf_to_speclib``) already drops these same spectra via the identical
    parser, so excluding them here keeps the competitor denominator consistent
    with AlphaNovo and identical across every competitor model (the ground truth
    is shared per cell).
    """
    raw_sequences, prec_mz, prec_charge = extract_spectrum_info(mgf_path)

    logger.info("Processing ground truth sequences...")
    sequences, mods, mod_sites, parse_failed = extract_aa_sequence_and_mod_details(
        raw_sequences, accept_malformed_pyroglu=accept_malformed_pyroglu
    )

    prec_mz_tensor = None
    prec_charge_tensor = None

    if prec_mz and len(prec_mz) == len(sequences):
        prec_mz_tensor = torch.tensor(prec_mz, dtype=torch.float32)

    if prec_charge and len(prec_charge) == len(sequences):
        prec_charge_tensor = torch.tensor(prec_charge, dtype=torch.int32)

    return sequences, mods, mod_sites, prec_mz_tensor, prec_charge_tensor, parse_failed


def prepare_ground_truth(
    mgf_path: str,
    *,
    accept_malformed_pyroglu: bool = False,
    target_hdf: Path | None = None,
    reference_repair: Path | None = None,
) -> PreparedGroundTruth:
    """Parse and tokenize an MGF ground truth while preserving source positions.

    Parameters
    ----------
    mgf_path : str
        Path to the source MGF.
    accept_malformed_pyroglu : bool, optional
        Whether to accept the repository's explicitly supported malformed
        pyroglutamate encodings. Defaults to False.
    target_hdf : pathlib.Path, optional
        HDF whose retained spectrum rows define the shared evaluation
        denominator. The MGF rows are filtered to this exact ordered subset.
    reference_repair : pathlib.Path, optional
        Explicit approved repair attestation. A certified pair retains every
        source opportunity and uses its validated HDF annotations.

    Returns
    -------
    PreparedGroundTruth
        Retained rows, their tokens and precursor fields, plus the full
        source-row exclusion mask and retained source-row indices.
    """
    if reference_repair is not None:
        if target_hdf is None:
            raise ValueError("reference_repair requires a target HDF")
        repaired_rows = reference_repair_rows(Path(reference_repair), Path(mgf_path), Path(target_hdf))
        if repaired_rows is not None:
            return _prepare_repaired_ground_truth(
                mgf_path, Path(target_hdf), repaired_rows, accept_malformed_pyroglu=accept_malformed_pyroglu
            )
    sequence, mods, mod_sites, precursor_mz, charge, parse_failed = _load_ground_truth(
        mgf_path,
        accept_malformed_pyroglu=accept_malformed_pyroglu,
    )
    retained_source_rows = [index for index, failed in enumerate(parse_failed) if not failed]
    accepted_sequence = _select_indices(sequence, retained_source_rows)
    accepted_mods = _select_indices(mods, retained_source_rows)
    accepted_mod_sites = _select_indices(mod_sites, retained_source_rows)

    if precursor_mz is None:
        precursor_mz = torch.empty(0, dtype=torch.float32)
    else:
        precursor_mz = _select_tensor(precursor_mz, retained_source_rows)
        assert precursor_mz is not None
    if charge is None:
        charge = torch.empty(0, dtype=torch.int32)
    else:
        charge = _select_tensor(charge, retained_source_rows)
        assert charge is not None

    prepared = PreparedGroundTruth(
        sequence=accepted_sequence,
        mods=accepted_mods,
        mod_sites=accepted_mod_sites,
        charge=charge,
        precursor_mz=precursor_mz,
        source_row_excluded=torch.tensor(parse_failed, dtype=torch.bool),
        retained_source_rows=torch.tensor(retained_source_rows, dtype=torch.long),
    )
    if target_hdf is None:
        return prepared
    return align_ground_truth_to_hdf(prepared, target_hdf)


def _prepare_repaired_ground_truth(
    mgf_path: str,
    target_hdf: Path,
    repaired_rows: set[int],
    *,
    accept_malformed_pyroglu: bool,
) -> PreparedGroundTruth:
    """Use certified HDF labels without reparsing obsolete repaired MGF labels."""
    prepared = prepare_hdf_ground_truth(target_hdf)
    raw_sequences, mz, charges = extract_spectrum_info(mgf_path, require_precursors=True)
    if len(raw_sequences) != len(prepared.sequence):
        raise ValueError("certified reference repair must preserve every raw MGF opportunity")
    if not torch.equal(torch.tensor(charges, dtype=torch.int32), prepared.charge) or not torch.equal(
        torch.tensor(mz, dtype=torch.float32), prepared.precursor_mz
    ):
        raise ValueError("certified reference repair has different ordered precursor identities")
    hdf_keys = _ground_truth_keys(
        prepared.sequence, prepared.mods, prepared.mod_sites, prepared.charge.tolist(), prepared.precursor_mz.tolist()
    )
    unchanged = [row for row in range(len(raw_sequences)) if row not in repaired_rows]
    sequences, mods, sites, failed = extract_aa_sequence_and_mod_details(
        _select_indices(raw_sequences, unchanged), accept_malformed_pyroglu=accept_malformed_pyroglu
    )
    if any(failed):
        raise ValueError("certified reference repair has an undeclared unparseable MGF target")
    mgf_keys = _ground_truth_keys(
        sequences, mods, sites, _select_indices(charges, unchanged), _select_indices(mz, unchanged)
    )
    if mgf_keys != _select_indices(hdf_keys, unchanged):
        raise ValueError("certified reference repair has an undeclared target mismatch")
    return prepared


def _select_indices(values: list[Any], keep: list[int]) -> list[Any]:
    """Return a new list with only the elements at the ``keep`` positions."""
    return [values[i] for i in keep]


def _select_tensor(tensor: torch.Tensor | None, keep: list[int]) -> torch.Tensor | None:
    """Subset a 1-D tensor to the ``keep`` positions, preserving ``None``."""
    if tensor is None:
        return None
    return tensor[keep]


def _hdf_text(values: np.ndarray) -> list[str]:
    """Decode an HDF string column without changing text values."""
    return [value.decode() if isinstance(value, bytes) else str(value) for value in values]


def _ground_truth_keys(
    sequence: list[str],
    mods: list[str],
    mod_sites: list[str],
    charge: Sequence[int],
    precursor_mz: Sequence[float],
) -> list[GroundTruthKey]:
    """Build stable precursor-and-target identities for ordered row alignment."""
    keys: list[GroundTruthKey] = []
    for seq, row_mods, sites, row_charge, row_mz in zip(sequence, mods, mod_sites, charge, precursor_mz, strict=True):
        canonical_mods, canonical_sites = _canonicalize_reference_row(seq, row_mods, sites)
        # The validated sequence and sites already encode placement. Protein-
        # versus peptide-terminal specificity does not change the local chemistry.
        chemical_names = ";".join(annotation.partition("@")[0] for annotation in canonical_mods.split(";"))
        keys.append((seq, chemical_names, canonical_sites, int(row_charge), float(np.float32(row_mz))))
    return keys


def _hdf_ground_truth_fields(
    target_hdf: Path,
) -> tuple[list[str], list[str], list[str], torch.Tensor, torch.Tensor]:
    """Load canonical target and precursor columns from an HDF."""
    required = ("sequence", "mods", "mod_sites", "charge", "precursor_mz")
    with h5py.File(target_hdf, "r") as handle:
        group_path = "library/precursor_df"
        if group_path not in handle:
            raise ValueError(f"target HDF is missing {group_path}: {target_hdf}")
        group = handle[group_path]
        missing = [name for name in required if name not in group]
        if missing:
            raise ValueError(f"target HDF is missing alignment fields {missing}: {target_hdf}")
        return (
            _hdf_text(group["sequence"][:]),
            _hdf_text(group["mods"][:]),
            _hdf_text(group["mod_sites"][:]),
            torch.as_tensor(group["charge"][:], dtype=torch.int32),
            torch.as_tensor(group["precursor_mz"][:], dtype=torch.float32),
        )


def prepare_hdf_ground_truth(target_hdf: Path) -> PreparedGroundTruth:
    """Load the authoritative full reference denominator from an HDF.

    Parameters
    ----------
    target_hdf : pathlib.Path
        AlphaBase spectral-library HDF containing ``library/precursor_df``.

    Returns
    -------
    PreparedGroundTruth
        Every HDF row, with its exact sequence/modification annotations and no
        excluded source rows.

    Raises
    ------
    ValueError
        If required HDF columns differ in length.
    """
    target_hdf = Path(target_hdf)
    sequence, mods, mod_sites, charge, precursor_mz = _hdf_ground_truth_fields(target_hdf)
    n_references = len(sequence)
    if len(mods) != n_references or len(mod_sites) != n_references:
        raise ValueError(f"target HDF peptide fields differ in length: {target_hdf}")
    if charge.shape != (n_references,) or precursor_mz.shape != (n_references,):
        raise ValueError(f"target HDF precursor fields differ in length: {target_hdf}")

    prepared = PreparedGroundTruth(
        sequence=sequence,
        mods=mods,
        mod_sites=mod_sites,
        charge=charge,
        precursor_mz=precursor_mz,
        source_row_excluded=torch.zeros(n_references, dtype=torch.bool),
        retained_source_rows=torch.arange(n_references, dtype=torch.long),
    )
    assert prepared.retained_source_rows.shape == (n_references,)
    assert len(prepared.mods) == n_references
    return prepared


def _retained_hdf_indices(
    mgf_keys: list[GroundTruthKey],
    hdf_keys: list[GroundTruthKey],
    target_hdf: Path,
) -> list[int]:
    """Map each HDF row to its unambiguous position in the parsed MGF."""
    # Equal lengths force the ordered scan below to consume every MGF row.
    # Only a shortfall needs a multiset check for an indistinguishable dropped duplicate.
    if len(mgf_keys) != len(hdf_keys):
        mgf_counts = Counter(mgf_keys)
        hdf_counts = Counter(hdf_keys)
        if any(mgf_counts[key] > count for key, count in hdf_counts.items()):
            raise ValueError(
                "target HDF cannot be mapped unambiguously: a retained target identity "
                "also occurs among MGF rows absent from the HDF"
            )

    retained_indices: list[int] = []
    mgf_index = 0
    for hdf_index, hdf_key in enumerate(hdf_keys):
        while mgf_index < len(mgf_keys) and mgf_keys[mgf_index] != hdf_key:
            mgf_index += 1
        if mgf_index == len(mgf_keys):
            raise ValueError(f"target HDF row {hdf_index} is absent from the parsed MGF row order: {target_hdf}")
        retained_indices.append(mgf_index)
        mgf_index += 1
    return retained_indices


def _select_prepared_ground_truth(
    prepared: PreparedGroundTruth,
    retained_indices: list[int],
) -> PreparedGroundTruth:
    """Select aligned MGF rows while retaining their original source positions."""
    source_rows = prepared.retained_source_rows[retained_indices]
    source_row_excluded = torch.ones_like(prepared.source_row_excluded)
    source_row_excluded[source_rows] = False
    return PreparedGroundTruth(
        sequence=_select_indices(prepared.sequence, retained_indices),
        mods=_select_indices(prepared.mods, retained_indices),
        mod_sites=_select_indices(prepared.mod_sites, retained_indices),
        charge=prepared.charge[retained_indices],
        precursor_mz=prepared.precursor_mz[retained_indices],
        source_row_excluded=source_row_excluded,
        retained_source_rows=source_rows,
    )


def align_ground_truth_to_hdf(prepared: PreparedGroundTruth, target_hdf: Path) -> PreparedGroundTruth:
    """Filter parsed MGF targets to the exact ordered spectrum subset in an HDF.

    Parameters
    ----------
    prepared : PreparedGroundTruth
        Parsed MGF targets with original source-row positions.
    target_hdf : pathlib.Path
        HDF created from the same MGF. Its rows define the denominator.

    Returns
    -------
    PreparedGroundTruth
        The MGF targets reduced to the HDF rows in HDF order.

    Raises
    ------
    ValueError
        If the HDF is not an unambiguous ordered subset of the parsed MGF.
    """
    target_hdf = Path(target_hdf)
    hdf_sequence, hdf_mods, hdf_mod_sites, hdf_charge, hdf_precursor_mz = _hdf_ground_truth_fields(target_hdf)
    hdf_keys = _ground_truth_keys(
        hdf_sequence,
        hdf_mods,
        hdf_mod_sites,
        hdf_charge.tolist(),
        hdf_precursor_mz.tolist(),
    )
    if prepared.charge.shape != (len(prepared.sequence),):
        raise ValueError("parsed MGF has no complete precursor-charge column for HDF alignment")
    if prepared.precursor_mz.shape != (len(prepared.sequence),):
        raise ValueError("parsed MGF has no complete precursor-m/z column for HDF alignment")
    mgf_keys = _ground_truth_keys(
        prepared.sequence,
        prepared.mods,
        prepared.mod_sites,
        prepared.charge.tolist(),
        prepared.precursor_mz.tolist(),
    )
    retained_indices = _retained_hdf_indices(mgf_keys, hdf_keys, target_hdf)
    return _select_prepared_ground_truth(prepared, retained_indices)


def _parse_mgf_charge(value: str) -> int:
    """Parse an MGF ``CHARGE=`` value such as ``2+`` into its magnitude."""
    return int(value.split()[0].rstrip("+-"))


def _read_mgf_spectrum_keys(mgf_path: str, n_spectra: int) -> SpectrumKeys:
    """Read the title, precursor charge and precursor m/z of every MGF spectrum.

    Parameters
    ----------
    mgf_path : str
        Path to the ground-truth MGF.
    n_spectra : int
        Number of spectra the MGF parses to, used to prove that every spectrum
        contributed exactly one identity.

    Returns
    -------
    SpectrumKeys
        One entry per spectrum, in MGF file order.

    Raises
    ------
    ValueError
        If a spectrum block is missing any of the three fields, or the file does
        not hold exactly ``n_spectra`` identifiable blocks, either of which
        leaves spectra that no prediction can be matched against.
    """
    titles: list[str] = []
    charges: list[int] = []
    precursor_mz: list[float] = []
    title: str | None = None
    charge: int | None = None
    mz: float | None = None

    with open(mgf_path) as handle:
        for line in handle:
            if line.startswith("TITLE="):
                title = line.removeprefix("TITLE=").strip()
            elif line.startswith("CHARGE="):
                charge = _parse_mgf_charge(line.removeprefix("CHARGE="))
            elif line.startswith("PEPMASS="):
                mz = float(line.removeprefix("PEPMASS=").split()[0])
            elif line.startswith("END IONS"):
                if title is None or charge is None or mz is None:
                    raise ValueError(
                        f"Spectrum {len(titles)} of {mgf_path} is missing TITLE=, CHARGE= or "
                        f"PEPMASS=, so no prediction can be matched against it."
                    )
                titles.append(title)
                charges.append(charge)
                precursor_mz.append(mz)
                title = charge = mz = None

    if len(titles) != n_spectra:
        raise ValueError(
            f"{mgf_path} parses to {n_spectra} spectra but holds {len(titles)} identifiable "
            f"spectrum block(s), so predictions cannot be placed on them."
        )
    return SpectrumKeys(titles=titles, charges=charges, precursor_mz=precursor_mz)


def _unique_title_positions(mgf_keys: SpectrumKeys) -> dict[str, int] | None:
    """Index the MGF by title, or return ``None`` when a title names two spectra.

    The nine-species MGFs concatenate several source runs, so a title such as
    ``controllerType=0 controllerNumber=1 scan=48381`` recurs across unrelated
    spectra and stops being a key; those files must be resynced in order
    instead.
    """
    positions: dict[str, int] = {}
    for row, title in enumerate(mgf_keys.titles):
        if title in positions:
            return None
        positions[title] = row
    return positions


def _precursor_disagreement(row: int, position: int, source: SpectrumKeys, mgf_keys: SpectrumKeys) -> str:
    """Name the precursor field on which a prediction and a candidate spectrum differ.

    Returns an empty string when the precursors agree, which together with a
    matching title is what licenses placing the prediction on that spectrum.
    """
    if mgf_keys.charges[position] != source.charges[row]:
        return f"charge {source.charges[row]} != {mgf_keys.charges[position]}"
    delta = abs(mgf_keys.precursor_mz[position] - source.precursor_mz[row])
    if delta > _PRECURSOR_MZ_TOLERANCE:
        return f"m/z {source.precursor_mz[row]} != {mgf_keys.precursor_mz[position]} (delta {delta:.2e})"
    return ""


def _rows_by_unique_title(
    source: SpectrumKeys,
    positions: dict[str, int],
    mgf_keys: SpectrumKeys,
    pred_path: str,
    mgf_path: str,
) -> list[int]:
    """Look up the spectrum each prediction names, when a title is a key.

    Raises
    ------
    ValueError
        If a title is absent from the MGF, two predictions claim the same
        spectrum, or a claimed spectrum carries a different precursor.
    """
    rows: list[int] = []
    claimed = bytearray(len(mgf_keys.titles))
    for row, title in enumerate(source.titles):
        position = positions.get(title, -1)
        if position < 0:
            raise ValueError(
                f"Spectrum title {title!r} on row {row} of {pred_path} is absent from {mgf_path}. "
                f"The export names a spectrum its ground truth does not contain, so it was not "
                f"run against this MGF; re-run the model on this MGF and re-score."
            )
        if claimed[position]:
            raise ValueError(
                f"Duplicate spectrum title {title!r} in {pred_path} (row {row} claims spectrum "
                f"{position} again). Titles cannot address spectra unambiguously, so the export "
                f"cannot be aligned to {mgf_path}."
            )
        disagreement = _precursor_disagreement(row, position, source, mgf_keys)
        if disagreement:
            raise ValueError(
                f"Row {row} of {pred_path} names spectrum title {title!r}, which is spectrum "
                f"{position} of {mgf_path}, but their precursors disagree: {disagreement}. The "
                f"export was not produced from this ground truth; re-run the model and re-score."
            )
        claimed[position] = 1
        rows.append(position)
    return rows


def _rows_by_ordered_resync(
    source: SpectrumKeys,
    mgf_keys: SpectrumKeys,
    pred_path: str,
    mgf_path: str,
) -> list[int]:
    """Resync a filtered export to its source stream in one forward pass.

    ModaNovo reads the peak file in order and writes one row per spectrum it
    could decode, so its export is that stream minus the skips. Walking both
    sides once and taking, for each prediction, the next spectrum matching its
    title *and* precursor charge *and* precursor m/z therefore reconstructs the
    original correspondence; spectra walked past are the skips. Landings are
    strictly increasing by construction, and a prediction is never placed on a
    spectrum whose precursor disagrees with it.

    Raises
    ------
    ValueError
        If the walk reaches the end of the MGF without matching a prediction,
        which means the export is not this ground truth's filtered stream.
    """
    rows: list[int] = []
    cursor = 0
    n_spectra = len(mgf_keys.titles)

    for row, title in enumerate(source.titles):
        matched = -1
        near_miss = ""
        while cursor < n_spectra:
            if mgf_keys.titles[cursor] == title:
                disagreement = _precursor_disagreement(row, cursor, source, mgf_keys)
                if not disagreement:
                    matched = cursor
                    cursor += 1
                    break
                near_miss = f"spectrum {cursor} ({disagreement})"
            cursor += 1

        if matched < 0:
            detail = f"the closest candidate was {near_miss}" if near_miss else "no spectrum carries that title"
            raise ValueError(
                f"Row {row} of {pred_path} names spectrum title {title!r} with precursor charge "
                f"{source.charges[row]} and m/z {source.precursor_mz[row]}, but no spectrum after "
                f"position {rows[-1] if rows else -1} of {mgf_path} matches it: {detail}. The "
                f"export is not this ground truth's filtered stream; re-run the model on this MGF "
                f"and re-score."
            )
        rows.append(matched)
    return rows


def _scatter_to_spectra(
    loaded: LoadedPredictions,
    rows: list[int],
    n_spectra: int,
    pred_path: str,
    mgf_path: str,
) -> LoadedPredictions:
    """Lay predictions out at their spectrum positions, leaving skipped spectra empty.

    Raises
    ------
    ValueError
        If a prediction was left unplaced, or two of them claim one spectrum.
        With those excluded, the empty positions number exactly
        ``n_spectra - len(loaded.sequences)``: the spectra the model skipped.
    """
    n_pred = len(loaded.sequences)
    if len(rows) != n_pred:
        raise ValueError(
            f"Aligning {pred_path} to {mgf_path} placed {len(rows)} of {n_pred} predictions; every "
            f"prediction must land on exactly one spectrum."
        )

    sequences = [""] * n_spectra
    mods = [""] * n_spectra
    mod_sites = [""] * n_spectra
    claimed = bytearray(n_spectra)

    for row, position in enumerate(rows):
        if claimed[position]:
            raise ValueError(
                f"Aligning {pred_path} to {mgf_path} placed two predictions on spectrum "
                f"{position} (row {row} claims it again); every spectrum takes at most one."
            )
        claimed[position] = 1
        sequences[position] = loaded.sequences[row]
        mods[position] = loaded.mods[row]
        mod_sites[position] = loaded.mod_sites[row]

    confidence = loaded.confidence
    if confidence is not None:
        scattered = torch.full((n_spectra,), float("nan"), dtype=confidence.dtype)
        scattered[torch.tensor(rows, dtype=torch.long)] = confidence
        confidence = scattered

    return replace(
        loaded,
        sequences=sequences,
        mods=mods,
        mod_sites=mod_sites,
        confidence=confidence,
        index_addressed=True,
        source_spectra=None,
    )


def _align_to_source_spectra(
    loaded: LoadedPredictions,
    n_spectra: int,
    pred_path: str,
    mgf_path: str,
) -> LoadedPredictions:
    """Place every prediction on the ground-truth spectrum it was produced from.

    When the MGF's titles are unique a title is a key, so each prediction is
    looked up directly and a reordered export still aligns. When titles repeat,
    the export is resynced to the MGF in one forward pass instead. Either way
    the placement is checked against the precursor charge and m/z the export
    records, and every skipped spectrum keeps an empty prediction with NaN
    confidence so it stays in the denominator as a miss.

    Parameters
    ----------
    loaded : LoadedPredictions
        Predictions in flat file order, with ``source_spectra`` set.
    n_spectra : int
        Number of ground-truth spectra in the MGF (target length).
    pred_path, mgf_path : str
        Paths used for log / error messages and to read the MGF spectra.

    Returns
    -------
    LoadedPredictions
        Predictions of length ``n_spectra``, positioned by spectrum, with the
        consumed key cleared.

    Raises
    ------
    ValueError
        If any prediction cannot be placed on exactly one spectrum whose title
        and precursor match it.
    """
    source = loaded.source_spectra
    assert source is not None
    mgf_keys = _read_mgf_spectrum_keys(mgf_path, n_spectra)
    positions = _unique_title_positions(mgf_keys)

    if positions is not None:
        mode = "by unique spectrum title"
        rows = _rows_by_unique_title(source, positions, mgf_keys, pred_path, mgf_path)
    else:
        mode = "by ordered resync on title, precursor charge and precursor m/z"
        rows = _rows_by_ordered_resync(source, mgf_keys, pred_path, mgf_path)

    placed = _scatter_to_spectra(loaded, rows, n_spectra, pred_path, mgf_path)
    if len(loaded.sequences) == n_spectra:
        logger.info(f"{pred_path}: aligned all {n_spectra} predictions to {mgf_path} {mode}.")
    else:
        logger.warning(
            f"{pred_path} produced {len(loaded.sequences)} predictions for {n_spectra} spectra in "
            f"{mgf_path}; placed them on the spectra they name ({mode}) and left "
            f"{n_spectra - len(loaded.sequences)} spectrum(s) empty (counted as misses)."
        )
    return placed


def _reconcile_prediction_length(
    loaded: LoadedPredictions,
    n_spectra: int,
    pred_path: str,
    mgf_path: str,
) -> LoadedPredictions:
    """Align loaded predictions to the MGF spectrum count by position.

    Downstream scoring is strictly positional: prediction ``i`` is compared with
    ground-truth spectrum ``i``. A named source spectrum is always resolved,
    including when the export has exactly one prediction per spectrum, because
    a complete export may still be reordered. Otherwise an export carrying
    exactly one prediction per spectrum passes through unchanged. A model that
    does not emit a prediction for every spectrum (Casanovo and ModaNovo both
    drop spectra during preprocessing) falls short, and is reconciled with
    whichever key the loader found in the file:

    * A named source spectrum (``LoadedPredictions.source_spectra``, from
      ModaNovo's ``opt_title`` plus the precursor it read) identifies the
      spectrum behind every prediction, so each one is placed on the MGF row it
      names. Skipped spectra become empty predictions with NaN confidence: the
      model genuinely predicted nothing there, so the spectrum stays in the
      denominator and counts as a miss.
    * A scan index was already scattered to its positions by the loader, which
      sized the list to ``max(scan_index) + 1``; interior gaps are therefore
      pre-filled and only trailing positions can be missing. We right-pad those
      with empty predictions (NaN confidence), which likewise count as misses.
    * Neither key is fatal. In flat file order a missing interior spectrum
      shifts every later prediction onto the wrong ground truth, so the whole
      tail would score against the wrong spectra; we fail loudly instead of
      padding phantom misses onto misaligned ground truth.

    A prediction file whose scan index is sparse or colliding over-allocates the
    dense array to ``max(index) + 1 > n_spectra``. That mapping cannot be
    unambiguously realigned; we fail loudly and point at the ``*_seqidx`` MGF
    re-run rather than silently truncating or dropping predictions.

    Parameters
    ----------
    loaded : LoadedPredictions
        Predictions read from one export, carrying the alignment key the loader
        observed in that file. The key is a property of the file, not of the
        model or the format: a Casanovo-format mzTab whose ``spectra_ref`` omits
        ``index=`` (ModaNovo writes the bare peak filename) is read in flat row
        order and placed by the spectra its ``opt_title`` column names instead.
    n_spectra : int
        Number of ground-truth spectra in the MGF (target length).
    pred_path, mgf_path : str
        Paths used for log / error messages, and for a named-spectrum key to
        read the MGF spectra.

    Returns
    -------
    LoadedPredictions
        ``loaded`` with its prediction lists (and confidence tensor) resized to
        ``n_spectra``.

    Raises
    ------
    ValueError
        If a named source spectrum cannot be matched to exactly one MGF
        spectrum, if the loader produced more predictions than there are spectra
        (sparse or colliding scan index), or if it produced fewer from an export
        with no alignment key at all, where the tail is positionally misaligned.
    """
    n_pred = len(loaded.sequences)

    if loaded.source_spectra is not None:
        return _align_to_source_spectra(loaded, n_spectra, pred_path, mgf_path)

    if n_pred == n_spectra:
        return loaded

    if n_pred > n_spectra:
        raise ValueError(
            f"Sequence count mismatch: {pred_path} produced {n_pred} predictions but "
            f"{mgf_path} has {n_spectra} spectra. This indicates a sparse or colliding "
            f"scan index in the prediction file (a dense array over-allocated to "
            f"max(index)+1). The Index->spectrum mapping cannot be unambiguously "
            f"realigned; re-run the model on the *_seqidx MGF (dense 0-based, unique "
            f"scan indices matching MGF file order) and re-score."
        )

    if not loaded.index_addressed:
        raise ValueError(
            f"Sequence count mismatch: {pred_path} produced {n_pred} predictions but "
            f"{mgf_path} has {n_spectra} spectra. This export is flat row-order (the "
            f"loader found neither a scan index nor a spectrum title to scatter on), so a "
            f"shortfall means an interior spectrum is missing and every later prediction is "
            f"aligned to the wrong ground truth. Re-run the model so it emits one prediction "
            f"per spectrum (or an export that names its spectra) and re-score."
        )

    pad = n_spectra - n_pred
    logger.warning(
        f"{pred_path} produced {n_pred} predictions for {n_spectra} spectra in {mgf_path}; "
        f"right-padding {pad} trailing spectrum(s) with empty predictions (counted as misses)."
    )
    confidence = loaded.confidence
    if confidence is not None:
        confidence = torch.cat([confidence, torch.full((pad,), float("nan"), dtype=confidence.dtype)])

    return replace(
        loaded,
        sequences=[*loaded.sequences, *([""] * pad)],
        mods=[*loaded.mods, *([""] * pad)],
        mod_sites=[*loaded.mod_sites, *([""] * pad)],
        confidence=confidence,
    )


def prepare_file_pair(  # noqa: PLR0913
    pred_path: str,
    mgf_path: str,
    load_predictions_func: Callable[[str], LoadedPredictions | None],
    *,
    accept_malformed_pyroglu: bool = False,
    prepared: PreparedGroundTruth | None = None,
    target_hdf: Path | None = None,
    reference_repair: Path | None = None,
) -> PreparedFilePair:
    """Load, align, filter, and tokenize one prediction/ground-truth pair.

    Parameters
    ----------
    pred_path : str
        Saved model prediction file.
    mgf_path : str
        Source MGF whose row positions address the predictions.
    load_predictions_func : callable
        Format-specific prediction loader.
    accept_malformed_pyroglu : bool, optional
        Whether MGF parsing accepts the known malformed pyro-Glu encodings.
        Used only when ``prepared`` is not supplied.
    prepared : PreparedGroundTruth, optional
        Ground truth parsed by the caller. When present, it takes precedence
        over ``accept_malformed_pyroglu``, ``target_hdf`` and ``reference_repair``.
    target_hdf : pathlib.Path, optional
        HDF whose retained rows define the denominator when this function
        parses ``mgf_path`` itself.
    reference_repair : pathlib.Path, optional
        Explicit attestation passed to reference preparation when needed.

    Returns
    -------
    PreparedFilePair
        Metric inputs aligned to retained source rows and their shared alphabet.

    Raises
    ------
    ValueError
        If predictions cannot be loaded or aligned to the MGF source rows.
    """
    loaded = load_predictions_func(pred_path)
    if loaded is None:
        raise ValueError(f"No predictions loaded from {pred_path}")

    if prepared is None:
        prepared = prepare_ground_truth(
            mgf_path,
            accept_malformed_pyroglu=accept_malformed_pyroglu,
            target_hdf=target_hdf,
            reference_repair=reference_repair,
        )
    loaded = _reconcile_prediction_length(loaded, len(prepared.source_row_excluded), pred_path, mgf_path)

    keep = prepared.retained_source_rows.tolist()
    n_excluded = len(prepared.source_row_excluded) - len(keep)
    if n_excluded:
        logger.warning(
            f"Excluding {n_excluded} of {len(prepared.source_row_excluded)} MGF spectra in {mgf_path} "
            "outside the shared parsed/HDF target denominator."
        )
        loaded = replace(
            loaded,
            sequences=_select_indices(loaded.sequences, keep),
            mods=_select_indices(loaded.mods, keep),
            mod_sites=_select_indices(loaded.mod_sites, keep),
            confidence=_select_tensor(loaded.confidence, keep),
        )

    targets, alphabet = encode_reference_annotations(prepared, loaded.mods)
    predictions = tokenize_sequences(loaded.sequences, loaded.mods, loaded.mod_sites, alphabet=alphabet)
    unknown_prediction_rows = torch.where((predictions == alphabet.unk_idx).any(dim=1))[0].tolist()
    if unknown_prediction_rows:
        raise ValueError(f"Predictions encoded as unknown on rows {unknown_prediction_rows[:10]}")
    return PreparedFilePair(
        predictions=predictions,
        targets=targets,
        precursor_mz=prepared.precursor_mz,
        charge=prepared.charge,
        confidence=loaded.confidence,
        alphabet=alphabet,
    )


def target_backbone_id(tokens: Sequence[int], alphabet: Alphabet) -> str:
    """Return the I/L-normalized reference backbone used for cluster resampling.

    Generic terminal deltas contribute no residue; residue-specific terminal
    modifications contribute their attached residue. Unknown target tokens are
    errors rather than evidence for a shortened backbone.
    """
    residues: list[str] = []
    for index in tokens:
        if index == alphabet.unk_idx:
            raise ValueError("Unknown reference token cannot define a backbone cluster")
        if index in alphabet.special_indices:
            continue
        token = alphabet.idx_to_tok[index]
        if "@" in token:
            location = token.strip("[]").rsplit("@", 1)[1]
            residue = location.split("^", 1)[0]
            if location in {"Any_N-term", "Protein_N-term", "Any_C-term", "Protein_C-term"}:
                continue
        else:
            residue = token
        if len(residue) != 1 or residue not in AMINO_ACIDS:
            raise ValueError(f"Reference token cannot define a backbone cluster: {token!r}")
        residues.append("L" if residue == "I" else residue)
    if not residues:
        raise ValueError("Empty reference cannot define a backbone cluster")
    return "".join(residues)


def psm_rows(
    species_name: str,
    predictions: torch.Tensor,
    targets: torch.Tensor,
    confidence: torch.Tensor | None,
    alphabet: Alphabet,
) -> list[dict[str, Any]]:
    """Build the per-PSM export rows for one already-aligned pair.

    Takes the tokens :func:`prepare_file_pair` returned, so a caller gets the
    metrics and the PSM table from one parse of the ground truth instead of
    two.

    Parameters
    ----------
    species_name : str
        Species key recorded on every row.
    predictions, targets : torch.Tensor
        Aligned tokenized predictions and ground truth, one row per spectrum.
    confidence : torch.Tensor or None
        Per-spectrum score, omitted from the rows when the loader found none.
    alphabet : Alphabet
        Token semantics used to resolve masses.

    Returns
    -------
    list[dict]
        One row per spectrum: species, stable spectrum ID, I/L-normalized target
        backbone, token lists and JSON mass arrays, peptide correctness, whether
        the model emitted a peptide, and any available native ranking score.
        Unresolved predicted masses are serialized as JSON null.
    """
    n_spectra = len(predictions)
    assert len(targets) == n_spectra
    assert confidence is None or len(confidence) == n_spectra
    mass_view = PeptideMassView(alphabet)

    rows: list[dict[str, Any]] = []
    for index in range(n_spectra):
        pred_masses = mass_view(predictions[index].tolist())
        target_masses = mass_view(targets[index].tolist())
        row: dict[str, Any] = {
            "species": species_name,
            "spectrum_id": f"{species_name}:{index}",
            "backbone_id": target_backbone_id(targets[index].tolist(), alphabet),
            "pred_sequences": predictions[index].tolist(),
            "mgf_sequences": targets[index].tolist(),
            "pred_masses": json.dumps([mass if np.isfinite(mass) else None for mass in pred_masses], allow_nan=False),
            "target_masses": json.dumps(target_masses, allow_nan=False),
            "is_correct": mass_peptide_match(target_masses, pred_masses),
            # Emission is determined from peptide content, independently of whether
            # confidence exists. Invalid emitted chemistry remains in precision's
            # denominator; blank peptides are abstentions even if a score was written.
            "emitted": len(pred_masses) > 0,
        }
        if confidence is not None:
            row["score"] = confidence[index].item()
        rows.append(row)
    assert len(rows) == n_spectra
    return rows


def process_file_pair(  # noqa: PLR0913
    pred_path: str,
    mgf_path: str,
    load_predictions_func: Callable[[str], LoadedPredictions | None],
    *,
    accept_malformed_pyroglu: bool = False,
    target_hdf: Path | None = None,
    reference_repair: Path | None = None,
    metric_names: Collection[str] | None = None,
) -> dict[str, Any]:
    """Process and calculate metrics for a pair of prediction and MGF files.

    Parameters
    ----------
    pred_path : str
        Path to prediction file (mztab or csv)
    mgf_path : str
        Path to MGF file with ground truth
    load_predictions_func : callable
        Function to load predictions (format-specific), returning a
        :class:`LoadedPredictions` carrying the alignment key the loader found
        in the file it read.
    target_hdf : pathlib.Path, optional
        HDF whose retained rows define the evaluation denominator.
    reference_repair : pathlib.Path, optional
        Explicit attestation authorizing validated HDF reference repairs.
    metric_names : Collection[str], optional
        Metric objects to evaluate; None evaluates the full metric set.

    Returns
    -------
    dict
        Dictionary containing calculated metrics.

    Raises
    ------
    ValueError
        If predictions cannot be loaded (loader returned None), the loader
        produced MORE predictions than there are spectra, or it produced fewer
        from an export with no alignment key (see
        :func:`_reconcile_prediction_length`). A shortfall from an export that
        names its spectra is reconciled instead of raising, so every spectrum is
        scored: by title scatter when it carries ``opt_title`` (ModaNovo), by
        right-padding trailing misses when it is index-addressed (Casanovo).

    Notes
    -----
    Unparseable ground truth is excluded without aborting the cell. When
    ``target_hdf`` is supplied, any additional MGF rows absent from the HDF are
    excluded too. The paired prediction rows are filtered at the same source
    positions, so every model uses the HDF-defined denominator.
    """
    pair = prepare_file_pair(
        pred_path,
        mgf_path,
        load_predictions_func,
        accept_malformed_pyroglu=accept_malformed_pyroglu,
        target_hdf=target_hdf,
        reference_repair=reference_repair,
    )
    return calculate_metrics(
        pair.predictions,
        pair.targets,
        pair.alphabet,
        pair.precursor_mz,
        pair.charge,
        pair.confidence,
        metric_names=metric_names,
    )


def extract_species_name(filename: str) -> str:
    """Extract the canonical species key from a prediction/MGF filename.

    Strips the known prediction-file suffixes, then canonicalizes to lowercase
    with hyphens mapped to underscores so the key matches
    ``experiments.benchmark.staging.normalize_species`` on the AlphaNovo side
    (e.g. ``Chromera-Velia`` and ``chromera_velia`` collapse to one key,
    avoiding orphaned per-species predictions).
    """
    species_name = os.path.basename(filename)
    # Strip only KNOWN extensions, not splitext: "H.-sapiens" has an embedded dot and
    # splitext would mangle the bare stem to "H" (desyncing it from "H.-sapiens.mgf").
    for ext in (".mgf", ".mztab", ".csv", ".tsv", ".hdf"):
        species_name = species_name.removesuffix(ext)
    species_name = species_name.removesuffix("_predictions")
    species_name = species_name.removesuffix("_reverse_false")
    species_name = species_name.removesuffix("_default")
    return species_name.lower().replace("-", "_")


def _resolve_mgf_path(species_name: str, mgf_dir: str, pred_path: str) -> str:
    """Find the MGF file whose canonical species name matches ``species_name``.

    Both sides are canonicalized via :func:`extract_species_name`, so a prediction
    stem and its MGF can differ in case/hyphenation (e.g. ``Apis-mellifera.mgf`` vs
    a ``apis_mellifera`` key) and still pair. This is the L1 fix: match by canonical
    key on both sides rather than formatting the key into a literal filename, which
    would 404 on the real hyphen/capitalised MGF names.

    Parameters
    ----------
    species_name : str
        Canonical species key (output of :func:`extract_species_name`).
    mgf_dir : str
        Directory of ground-truth MGF files.
    pred_path : str
        Prediction file path, used only for the error message.

    Returns
    -------
    str
        Path to the matching MGF file.

    Raises
    ------
    FileNotFoundError
        If no MGF in ``mgf_dir`` canonicalizes to ``species_name``.
    """
    for mgf_path in glob.glob(os.path.join(mgf_dir, "*.mgf")):
        if extract_species_name(mgf_path) == species_name:
            return mgf_path
    raise FileNotFoundError(
        f"MGF file not found for species '{species_name}' in {mgf_dir} (prediction file: {pred_path})"
    )


def _resolve_hdf_path(species_name: str, hdf_dir: str, pred_path: str) -> Path:
    """Find the HDF whose canonical species name matches ``species_name``."""
    matches = [
        Path(path) for path in glob.glob(os.path.join(hdf_dir, "*.hdf")) if extract_species_name(path) == species_name
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one HDF for species '{species_name}' in {hdf_dir}, found {len(matches)} "
            f"(prediction file: {pred_path})"
        )
    return matches[0]


def export_prediction_folder(  # noqa: PLR0913 # Too many arguments
    pred_dir: str,
    mgf_dir: str,
    output_csv: str,
    file_extension: str,
    load_predictions_func: Callable[[str], LoadedPredictions | None],
    *,
    accept_malformed_pyroglu: bool = False,
    hdf_dir: str | None = None,
    reference_repair: Path | None = None,
) -> None:
    """Export tokenized predictions with headline peptide correctness.

    Parameters
    ----------
    pred_dir : str
        Directory containing prediction files
    mgf_dir : str
        Directory containing ground truth MGF files
    hdf_dir : str, optional
        Directory containing HDF files whose rows define the denominator.
    reference_repair : pathlib.Path, optional
        Explicit attestation authorizing validated HDF reference repairs.
    output_csv : str
        Path to output CSV file
    file_extension : str
        File extension to look for.
    load_predictions_func : callable
        Function returning a :class:`LoadedPredictions` carrying any scan-index
        or named-spectrum alignment key observed in that file. Exported
        ``is_correct`` values use the same NOVOR mass-matching semantics as the
        headline peptide metric.
    accept_malformed_pyroglu : bool, default=False
        Whether to retain the benchmark's explicitly supported malformed
        pyroglutamate ground-truth notation.
    """
    pred_files = [path for path in glob.iglob(os.path.join(pred_dir, f"*{file_extension}")) if os.path.isfile(path)]

    if not pred_files:
        logger.info(f"No {file_extension} files found in {pred_dir}")
        return

    all_export_data: list[dict[str, Any]] = []

    for pred_path in pred_files:
        species_name = extract_species_name(pred_path)
        mgf_path = _resolve_mgf_path(species_name, mgf_dir, pred_path)

        logger.info(f"Processing {species_name} for export...")

        target_hdf = _resolve_hdf_path(species_name, hdf_dir, pred_path) if hdf_dir is not None else None
        pair = prepare_file_pair(
            pred_path,
            mgf_path,
            load_predictions_func,
            accept_malformed_pyroglu=accept_malformed_pyroglu,
            target_hdf=target_hdf,
            reference_repair=reference_repair,
        )
        all_export_data.extend(psm_rows(species_name, pair.predictions, pair.targets, pair.confidence, pair.alphabet))

    if all_export_data:
        df = pd.DataFrame(all_export_data)
        df.to_csv(output_csv, index=False)
        logger.info(f"All tokenized predictions exported to {output_csv}")
    else:
        logger.info("No predictions to export")


def process_prediction_folder(  # noqa: PLR0913 # Too many arguments
    pred_dir: str,
    mgf_dir: str,
    output_csv: str,
    file_extension: str,
    load_predictions_func: Callable[[str], LoadedPredictions | None],
    *,
    accept_malformed_pyroglu: bool = False,
    hdf_dir: str | None = None,
    reference_repair: Path | None = None,
    metric_names: Collection[str] | None = None,
) -> None:
    """Process all prediction files in a folder and create a CSV summary.

    Parameters
    ----------
    pred_dir : str
        Directory containing prediction files
    mgf_dir : str
        Directory containing ground truth MGF files
    hdf_dir : str, optional
        Directory containing HDF files whose rows define the denominator.
    reference_repair : pathlib.Path, optional
        Explicit attestation authorizing validated HDF reference repairs.
    metric_names : Collection[str], optional
        Metric objects to evaluate; None evaluates the full metric set.
    output_csv : str
        Path to output CSV file
    file_extension : str
        File extension to look for
    load_predictions_func : callable
        Function to load predictions (format-specific), returning a
        :class:`LoadedPredictions` whose ``index_addressed`` flag reports how
        the loader positioned the predictions it read.
    """
    pred_files = [path for path in glob.iglob(os.path.join(pred_dir, f"*{file_extension}")) if os.path.isfile(path)]

    if not pred_files:
        logger.info(f"No {file_extension} files found in {pred_dir}")
        return

    results: list[dict[str, Any]] = []

    for pred_path in pred_files:
        species_name = extract_species_name(pred_path)
        mgf_path = _resolve_mgf_path(species_name, mgf_dir, pred_path)
        target_hdf = _resolve_hdf_path(species_name, hdf_dir, pred_path) if hdf_dir is not None else None

        logger.info(f"Processing {species_name}...")
        metrics = process_file_pair(
            pred_path,
            mgf_path,
            load_predictions_func,
            accept_malformed_pyroglu=accept_malformed_pyroglu,
            target_hdf=target_hdf,
            reference_repair=reference_repair,
            metric_names=metric_names,
        )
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
