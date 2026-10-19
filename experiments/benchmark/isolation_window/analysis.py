"""Native-score paired inference analysis with authoritative source references.

Adapted from AlphaNovo isolation-window analysis, retaining paired backbone
resampling and saved-prediction correctness semantics:
https://github.com/MannLabs/alphanovo/blob/35a2c0d2a8d2265bfd7471daebb98f4388bdb3dc/experiments/ablations/isolation_window/analysis.py
"""

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
from pyarrow import ipc

from alphanovo.dataset.dataset import BaseSpectraDataset
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data_tensors import coerce_token_sequences
from alphanovo.utils.metrics import mass_peptide_match
from experiments.benchmark.isolation_window.inference_evidence import completed_job, verify_input_identity

MODES = ("ppm", "window")
OPERATING_POINTS = ("score_ge_zero", "all_emitted")
METRICS = ("precision", "recall", "coverage")
REFERENCE_FIELDS = ("spec_idx", "sequence", "mods", "mod_sites")


@dataclass(frozen=True)
class PairedDataset:
    """Store identical source spectra and paired native-score predictions.

    Parameters
    ----------
    name, regime : str
        Manifest dataset identity and acquisition regime.
    spectrum_ids, backbones : numpy.ndarray
        Unique source spectrum IDs and unmodified I/L-normalized backbones.
    scores, emitted, correct : numpy.ndarray
        Spectrum-by-mode matrices in ``MODES`` order. Correctness has no gate.
    metadata : dict
        Verified source, checkpoint, configuration and output identities.
    """

    name: str
    regime: str
    spectrum_ids: np.ndarray
    backbones: np.ndarray
    scores: np.ndarray
    emitted: np.ndarray
    correct: np.ndarray
    metadata: dict


def sha256(path: Path) -> str:
    """Return a streaming SHA-256 identity for an existing artifact.

    Parameters
    ----------
    path : pathlib.Path
        Existing artifact to read.

    Returns
    -------
    str
        Hexadecimal SHA-256 digest of the complete file.
    """
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _reference_rows(path: Path) -> list[dict]:
    if path.suffix == ".hdf":
        with h5py.File(path, "r") as handle:
            columns = {name: handle[f"library/precursor_df/{name}"][:] for name in REFERENCE_FIELDS}
        return [dict(zip(columns, values, strict=True)) for values in zip(*columns.values(), strict=True)]
    if path.suffix == ".arrow":
        with pa.memory_map(str(path), "r") as handle:
            return [row for batch in ipc.open_stream(handle) for row in batch.select(REFERENCE_FIELDS).to_pylist()]
    return []


def source_references(dataset: dict, alphabet: Alphabet) -> tuple[dict, dict]:
    """Encode authoritative labels while retaining their unmodified backbone.

    Parameters
    ----------
    dataset : dict
        Manifested HDF/Arrow dataset with file identities already verified.
    alphabet : Alphabet
        Alphabet instantiated by this checkout's inference controller.

    Returns
    -------
    tuple of dict
        Spectrum IDs mapped to backbones and full CLS/sequence/EOS tokens.
    """
    backbones, references = {}, {}
    for identity in dataset["files"]:
        for row in _reference_rows(Path(identity["path"])):
            identifier = int(row["spec_idx"])
            sequence, mods, sites = (BaseSpectraDataset._normalize_value(row[key]) for key in REFERENCE_FIELDS[1:])
            if identifier in backbones or not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", sequence):
                raise ValueError(f"Invalid or duplicate source reference: {dataset['name']}/{identifier}")
            if len(mods.split(";")) != len(sites.split(";")):
                raise ValueError(f"Unpaired source modifications: {dataset['name']}/{identifier}")
            tokens = alphabet.encode(sequence, mods, sites)
            if alphabet.unk_idx in tokens:
                raise ValueError(f"Source label is outside inference alphabet: {dataset['name']}/{identifier}")
            backbones[identifier] = sequence.replace("I", "L")
            references[identifier] = (alphabet.cls_idx, *tokens, alphabet.eos_idx)
    if not backbones:
        raise ValueError(f"No authoritative source references: {dataset['name']}")
    return backbones, references


def score_rows(rows: list[dict], alphabet: Alphabet, references: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ungated mass correctness after exact saved-truth verification.

    Parameters
    ----------
    rows : list of dict
        Saved best-beam prediction rows.
    alphabet : Alphabet
        Actual inference alphabet, including chemical aliases.
    references : dict
        Authoritative full reference tokens indexed by spectrum ID.

    Returns
    -------
    tuple of numpy.ndarray
        Native scores, emission indicators, and confidence-independent matches.
    """
    assert rows, "Require at least one saved spectrum prediction."
    predictions = coerce_token_sequences(row["peptide_prediction"] for row in rows)
    truths = coerce_token_sequences(row["truth"] for row in rows)
    for row, truth, prediction in zip(rows, truths, predictions, strict=True):
        tokens = truth.tolist()
        while tokens and tokens[-1] == alphabet.padding_idx:
            tokens.pop()
        if tuple(tokens) != references[int(row["spec_idx"])]:
            raise ValueError(f"Saved truth differs from encoded source reference: {row['spec_idx']}")
        if any(token not in alphabet.idx_to_tok for token in prediction.tolist()):
            raise ValueError(f"Prediction token is outside inference alphabet: {row['spec_idx']}")
    emitted = np.asarray([any(int(token) not in alphabet.special_indices for token in pred) for pred in predictions])
    scores = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    if not np.isfinite(scores[emitted]).all():
        raise ValueError("Every emitted prediction must have a finite native score.")
    # Keep the historical token-mass comparison: terminal tokens remain distinct
    # entries rather than folding them into adjacent residues.
    masses = [
        [
            [alphabet.idx_to_mass[int(token)] for token in sequence if int(token) not in alphabet.special_indices]
            for sequence in group
        ]
        for group in (truths, predictions)
    ]
    correct = np.asarray([mass_peptide_match(truth, pred) for truth, pred in zip(*masses, strict=True)], dtype=bool)
    if np.any(correct & ~emitted):
        raise ValueError("An empty prediction cannot be correct.")
    return scores, emitted, correct


def _scientific_settings(config: dict, mode: str) -> dict:
    inference = dict(config["inference"])
    if inference.pop("precursor_match_mode") != mode:
        raise ValueError(f"Manifest profile does not use its declared precursor mode: {mode}")
    for name in ("model", "peak_path", "output_path"):
        inference.pop(name)
    return {key: config[key] for key in ("model", "preprocessing", "augmentation", "loaders", "data")} | {
        "inference": inference,
        "training_seed": config["training"]["seed"],
    }


def _prediction_rows(job: dict) -> tuple[list[dict], dict]:
    files = list((Path(job["destination"]) / "results").glob("*_predictions.csv"))
    if len(files) != 1:
        raise ValueError(f"Expected one prediction file: {job['destination']}")
    with files[0].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(int(row["beam_rank"]) != 0 for row in rows):
        raise ValueError("Require nonempty best-beam prediction rows.")
    identifiers = [int(row["spec_idx"]) for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Prediction spectrum IDs must be unique.")
    return rows, {"path": str(files[0]), "sha256": sha256(files[0])}


def _dataset_pair(record: dict, dataset: dict, jobs: dict, alphabet: Alphabet) -> PairedDataset:
    backbones, references = source_references(dataset, alphabet)
    order = sorted(backbones)
    scores, emitted, correct, settings = [], [], [], {}
    measurement = None
    for mode in MODES:
        job = jobs[(dataset["name"], mode)]
        config = completed_job(record, job)
        current = _scientific_settings(config, mode)
        if measurement is not None and current != measurement:
            raise ValueError(f"Paired settings differ beyond precursor_match_mode: {dataset['name']}")
        measurement = current
        rows, prediction_identity = _prediction_rows(job)
        positions = {int(row["spec_idx"]): row for row in rows}
        if set(positions) != set(order):
            raise ValueError(f"Exact prediction/source spectrum coverage differs: {dataset['name']}/{mode}")
        native, emissions, matches = score_rows([positions[index] for index in order], alphabet, references)
        scores.append(native)
        emitted.append(emissions)
        correct.append(matches)
        settings[mode] = {
            "destination": job["destination"],
            "config_sha256": job["config_sha256"],
            "predictions": prediction_identity,
            "correct_negative_score": int(np.sum(matches & (native < 0))),
            "nonfinite_empty_scores": int(np.sum(~emissions & ~np.isfinite(native))),
        }
    return PairedDataset(
        dataset["name"],
        dataset["regime"],
        np.asarray(order),
        np.asarray([backbones[index] for index in order]),
        np.column_stack(scores),
        np.column_stack(emitted),
        np.column_stack(correct),
        {
            "dataset": dataset,
            "checkpoint": record["checkpoints"]["baseline"],
            "settings": measurement,
            "modes": settings,
            "exact_spectrum_pairing": True,
            "exact_source_truth_pairing": True,
        },
    )


def load_pairs(manifest: Path) -> tuple[list[PairedDataset], dict]:
    """Load completed paired baseline profiles with unchanged manifested inputs.

    Parameters
    ----------
    manifest : pathlib.Path
        Existing metadata inference manifest.

    Returns
    -------
    tuple
        Aligned species datasets and the inference alphabet audit.
    """
    record = json.loads(manifest.read_text())
    jobs = {}
    for job in record["jobs"]:
        if job["variant"] == "baseline" and job["profile"] in {f"metadata_{mode}" for mode in MODES}:
            key = (job["dataset"], job["profile"].removeprefix("metadata_"))
            if key in jobs:
                raise ValueError(f"Duplicate paired inference job: {key}")
            verify_input_identity(record, job)
            jobs[key] = job
    expected = {(dataset["name"], mode) for dataset in record["datasets"] for mode in MODES}
    if set(jobs) != expected or not expected:
        raise ValueError("Require both baseline metadata profiles for every manifested dataset.")
    alphabet = Alphabet()
    vocabulary = {
        "tok_to_idx": alphabet.tok_to_idx,
        "idx_to_mass": alphabet.idx_to_mass,
        "special_indices": sorted(alphabet.special_indices),
    }
    root = Path(__file__).resolve().parents[3]
    producers = [
        "alphanovo/runtime/controller.py",
        "alphanovo/runtime/mixins.py",
        "alphanovo/constants/__init__.py",
        "alphanovo/constants/constants.py",
        "alphanovo/constants/vocabulary.yaml",
        "alphanovo/tokenizers/tokenizers.py",
        "alphanovo/utils/metrics.py",
    ]
    audit = {
        "constructor": "alphanovo.runtime.controller.ModelController: Alphabet()",
        "vocabulary": vocabulary,
        "vocabulary_sha256": hashlib.sha256(json.dumps(vocabulary, sort_keys=True).encode()).hexdigest(),
        "producer_sha256": {name: sha256(root / name) for name in producers},
    }
    audit["correctness"] = "NOVOR on historical non-special token masses; no native-score gate"
    return [_dataset_pair(record, dataset, jobs, alphabet) for dataset in record["datasets"]], audit


def _validate_pair(pair: PairedDataset) -> None:
    size = len(pair.spectrum_ids)
    if not size or len(np.unique(pair.spectrum_ids)) != size or len(pair.backbones) != size:
        raise ValueError("Require unique spectra and one paired backbone per spectrum.")
    if pair.scores.shape != (size, 2) or pair.emitted.shape != (size, 2) or pair.correct.shape != (size, 2):
        raise ValueError("Paired arrays must have one column per precursor mode.")
    if pair.emitted.dtype != np.bool_ or pair.correct.dtype != np.bool_:
        raise ValueError("Emission and correctness arrays must be boolean.")
    if not np.isfinite(pair.scores[pair.emitted]).all() or np.any(pair.correct & ~pair.emitted):
        raise ValueError("Require finite emission scores and no correct empty predictions.")


def _point(pair: PairedDataset, column: int, threshold: float, retained: np.ndarray) -> dict:
    n_retained, n_correct = int(retained.sum()), int((retained & pair.correct[:, column]).sum())
    n_spectra = len(pair.spectrum_ids)
    return {
        "dataset": pair.name,
        "regime": pair.regime,
        "mode": MODES[column],
        "threshold": threshold,
        "n_spectra": n_spectra,
        "n_emitted": int(pair.emitted[:, column].sum()),
        "n_retained": n_retained,
        "n_correct": n_correct,
        "precision": n_correct / n_retained if n_retained else float("nan"),
        "recall": n_correct / n_spectra,
        "coverage": n_retained / n_spectra,
    }


def native_curves(pair: PairedDataset) -> list[dict]:
    """Sweep all distinct emitted scores, retaining every tie together.

    Parameters
    ----------
    pair : PairedDataset
        Aligned spectra and predictions for both precursor modes.

    Returns
    -------
    list of dict
        Empirical precision, recall and coverage at each native threshold,
        including the initial point with no retained predictions.
    """
    _validate_pair(pair)
    rows = []
    for column in range(2):
        indices = np.flatnonzero(pair.emitted[:, column])
        indices = indices[np.argsort(-pair.scores[indices, column], kind="stable")]
        rows.append(_point(pair, column, float("inf"), np.zeros(len(pair.spectrum_ids), dtype=bool)))
        if not len(indices):
            continue
        scores = pair.scores[indices, column]
        ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(indices) - 1]
        cumulative = np.cumsum(pair.correct[indices, column])
        base = rows[-1]
        for end in ends:
            retained, correct = int(end + 1), int(cumulative[end])
            rows.append(
                base
                | {
                    "threshold": float(scores[end]),
                    "n_retained": retained,
                    "n_correct": correct,
                    "precision": correct / retained,
                    "recall": correct / len(pair.spectrum_ids),
                    "coverage": retained / len(pair.spectrum_ids),
                }
            )
    return rows


def operating_points(pair: PairedDataset) -> list[dict]:
    """Report zero-score and all-emitted endpoints with explicit denominators.

    Parameters
    ----------
    pair : PairedDataset
        Aligned spectra and predictions for both precursor modes.

    Returns
    -------
    list of dict
        Correct, emitted and retained prediction counts with precision,
        recall and coverage for every mode and operating point.
    """
    _validate_pair(pair)
    rows = []
    for name in OPERATING_POINTS:
        threshold = 0.0 if name == "score_ge_zero" else float("-inf")
        for column in range(2):
            retained = pair.emitted[:, column] & (pair.scores[:, column] >= threshold)
            rows.append(
                _point(pair, column, threshold, retained)
                | {"operating_point": name, "n_backbones": len(np.unique(pair.backbones))}
            )
    return rows


def _rate_array(counts: np.ndarray, retained: np.ndarray, correct: np.ndarray) -> np.ndarray:
    assert np.all(counts > 0), "Every bootstrap draw must contain reference spectra."
    precision = np.full(correct.shape, np.nan, dtype=float)
    np.divide(correct, retained, out=precision, where=retained > 0)
    return np.stack((precision, correct / counts[:, None], retained / counts[:, None]), axis=-1)


def _bootstrap_draws(pair: PairedDataset, replicates: int, seed: int) -> tuple[np.ndarray, int]:
    groups, membership, counts = np.unique(pair.backbones, return_inverse=True, return_counts=True)
    n_groups = len(groups)
    retained = np.zeros((n_groups, 4), dtype=np.int64)
    correct = np.zeros_like(retained)
    masks = np.concatenate((pair.emitted & (pair.scores >= 0), pair.emitted), axis=1)
    np.add.at(retained, membership, masks)
    np.add.at(correct, membership, masks & np.tile(pair.correct, (1, 2)))
    rng = np.random.default_rng(seed)
    draws = np.empty((replicates, 2, 2, 3), dtype=float)
    probabilities = np.full(n_groups, 1 / n_groups)
    for start in range(0, replicates, 32):
        stop = min(start + 32, replicates)
        weights = rng.multinomial(n_groups, probabilities, size=stop - start)
        if not np.all(weights.sum(axis=1) == n_groups):
            raise RuntimeError("Bootstrap did not retain the full observed cluster draw size.")
        sampled = _rate_array(weights @ counts, weights @ retained, weights @ correct)
        draws[start:stop] = sampled.reshape(stop - start, 2, 2, 3)
    return draws, n_groups


def _percentile_interval(samples: np.ndarray, n_units: int) -> tuple[float, float, str]:
    """Keep unavailable percentile intervals explicit.

    Adapted from AlphaNovo ``percentile_interval``, fixing the comparison's
    central interval coverage and omitting the unused self-reference option:
    https://github.com/MannLabs/alphanovo/blob/35a2c0d2a8d2265bfd7471daebb98f4388bdb3dc/alphanovo/utils/bootstrap.py
    """
    if samples.ndim != 1 or len(samples) < 2 or n_units < 1:
        raise ValueError("Supply scalar draws and a positive backbone count.")
    if n_units < 2:
        status = "insufficient_units"
    elif not np.isfinite(samples).all():
        status = "incomplete_support"
    elif np.ptp(samples) == 0:
        status = "degenerate"
    else:
        low, high = map(float, np.quantile(samples, [0.025, 0.975]))
        if low < high:
            return low, high, "estimable"
        status = "degenerate"
    return float("nan"), float("nan"), status


def paired_differences(pair: PairedDataset, *, replicates: int = 2000, seed: int = 42) -> tuple[list[dict], np.ndarray]:
    """Bootstrap window-minus-ppm rates using paired full-size backbone draws.

    Parameters
    ----------
    pair : PairedDataset
        Exactly aligned spectra, native scores and source backbones.
    replicates : int, default=2000
        Number of paired backbone resamples.
    seed : int, default=42
        Seed for the multinomial full-cluster bootstrap.

    Returns
    -------
    tuple
        Difference rows in percentage points and absolute draws shaped
        ``(replicates, operating_points, modes, metrics)``. An undefined
        precision replicate invalidates its interval and is counted explicitly.
    """
    _validate_pair(pair)
    if replicates < 2:
        raise ValueError("Require at least two bootstrap replicates.")
    draws, n_groups = _bootstrap_draws(pair, replicates, seed)
    points = operating_points(pair)
    rows = []
    for point_index, point_name in enumerate(OPERATING_POINTS):
        for metric_index, metric in enumerate(METRICS):
            samples = (draws[:, point_index, 1, metric_index] - draws[:, point_index, 0, metric_index]) * 100
            undefined = int(np.count_nonzero(~np.isfinite(samples)))
            low, high, status = _percentile_interval(samples, n_groups)
            if undefined:
                status = "undefined_precision_replicates"
            delta = (points[2 * point_index + 1][metric] - points[2 * point_index][metric]) * 100
            rows.append(
                {
                    "dataset": pair.name,
                    "regime": pair.regime,
                    "operating_point": point_name,
                    "metric": metric,
                    "delta_pp": delta,
                    "lower_pp": low,
                    "upper_pp": high,
                    "status": status,
                    "undefined_replicates": undefined,
                    "n_replicates": replicates,
                    "n_spectra": len(pair.spectrum_ids),
                    "n_backbones": n_groups,
                }
            )
    return rows, draws
