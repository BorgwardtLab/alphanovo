"""Paired inference analysis with source references."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.bootstrap import multinomial_weights, percentile_interval
from alphanovo.utils.data_tensors import coerce_token_sequences
from alphanovo.utils.mass_metrics import mass_peptide_match
from alphanovo.utils.metrics import MassRecallAtFDR
from experiments.ablations.prediction_inputs import (
    align_prediction_rows,
    load_checkpoint_alphabet,
    load_inference_config,
    prediction_rows,
    source_references,
)

MODES = ("ppm", "window")
OPERATING_POINTS = ("score_ge_zero", "all_emitted")
METRICS = ("precision", "recall", "coverage")


@dataclass(frozen=True)
class PairedDataset:
    """Store identical source spectra and paired predictions.

    Parameters
    ----------
    name, regime : str
        Dataset name and acquisition regime.
    spectrum_ids, backbones : numpy.ndarray
        Unique source spectrum IDs and unmodified I/L-normalized backbones.
    scores, emitted, correct : numpy.ndarray
        Spectrum-by-mode matrices in ``MODES`` order. Correctness has no gate.
    metadata : dict
        Source and prediction paths with the paired scientific settings.
    """

    name: str
    regime: str
    spectrum_ids: np.ndarray
    backbones: np.ndarray
    scores: np.ndarray
    emitted: np.ndarray
    correct: np.ndarray
    metadata: dict


def score_rows(rows: list[dict], alphabet: Alphabet, references: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ungated mass correctness after matching saved and source labels.

    Parameters
    ----------
    rows : list of dict
        Saved best-beam prediction rows.
    alphabet : Alphabet
        Actual inference alphabet, including chemical aliases.
    references : dict
        Source reference tokens indexed by spectrum ID.

    Returns
    -------
    tuple of numpy.ndarray
        Scores, emission indicators, and confidence-independent matches.
    """
    predictions = coerce_token_sequences(row["peptide_prediction"] for row in rows)
    truths = coerce_token_sequences(row["truth"] for row in rows)
    for row, truth in zip(rows, truths, strict=True):
        tokens = truth.tolist()
        while tokens and tokens[-1] == alphabet.padding_idx:
            tokens.pop()
        if tuple(tokens) != references[int(row["spec_idx"])]:
            raise ValueError(f"Saved truth differs from encoded source reference: {row['spec_idx']}")
    emitted = np.asarray([any(int(token) not in alphabet.special_indices for token in pred) for pred in predictions])
    scores = np.asarray([float(row["uncalibrated_score"]) for row in rows], dtype=np.float64)
    if not np.isfinite(scores[emitted]).all():
        raise ValueError("Every emitted prediction must have a finite score.")
    width = max(len(row) for group in (predictions, truths) for row in group)
    metric = MassRecallAtFDR(alphabet=alphabet, max_len=width)
    padded_predictions, padded_truths = metric.pad_and_stack_sequences(predictions, truths)
    correct = np.asarray(
        [
            mass_peptide_match(truth, prediction)
            for prediction, truth in zip(
                alphabet.get_residue_masses(padded_predictions), alphabet.get_residue_masses(padded_truths), strict=True
            )
        ],
        dtype=bool,
    )
    return scores, emitted, correct


def _dataset_pair(dataset: dict, jobs: dict, alphabet: Alphabet) -> PairedDataset:
    backbones, references = source_references(dataset, alphabet)
    order = sorted(backbones)
    scores, emitted, correct, settings = [], [], [], {}
    configs = {mode: load_inference_config(jobs[(dataset["name"], mode)]) for mode in MODES}
    for mode in MODES:
        job = jobs[(dataset["name"], mode)]
        config = configs[mode]
        if (
            load_checkpoint_alphabet(config["inference"]["model"]["checkpoint"]).checkpoint_state()
            != alphabet.checkpoint_state()
        ):
            raise ValueError(f"Checkpoint vocabularies differ: {dataset['name']}/{mode}")
        rows, prediction_path = prediction_rows(Path(config["inference"]["output_path"]))
        rows = align_prediction_rows(rows, order, f"{dataset['name']}/{mode}")
        mode_scores, emissions, matches = score_rows(rows, alphabet, references)
        scores.append(mode_scores)
        emitted.append(emissions)
        correct.append(matches)
        settings[mode] = {
            "destination": job["destination"],
            "predictions": prediction_path,
            "config": config,
            "correct_negative_score": int(np.sum(matches & (mode_scores < 0))),
            "nonfinite_empty_scores": int(np.sum(~emissions & ~np.isfinite(mode_scores))),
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
            "checkpoint": configs["ppm"]["inference"]["model"]["checkpoint"],
            "settings": configs["ppm"],
            "modes": settings,
        },
    )


def load_pairs(manifest: Path) -> list[PairedDataset]:
    """Load paired baseline predictions and align them with source references.

    Parameters
    ----------
    manifest : pathlib.Path
        Existing metadata inference manifest.

    Returns
    -------
    list of PairedDataset
        Species datasets aligned by exact spectrum IDs and source labels.
    """
    record = json.loads(manifest.read_text())
    jobs = {}
    for job in record["jobs"]:
        if job["variant"] == "baseline" and job["profile"] in {"metadata_ppm", "holdouts"}:
            key = (job["dataset"], "ppm" if job["profile"] == "metadata_ppm" else "window")
            if key in jobs:
                raise ValueError(f"Duplicate paired inference job: {key}")
            jobs[key] = job
    expected = {(dataset["name"], mode) for dataset in record["datasets"] for mode in MODES}
    if set(jobs) != expected:
        raise ValueError("Require both baseline metadata profiles for every manifested dataset.")
    config = load_inference_config(next(iter(jobs.values())))
    alphabet = load_checkpoint_alphabet(config["inference"]["model"]["checkpoint"])
    return [_dataset_pair(dataset, jobs, alphabet) for dataset in record["datasets"]]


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


def operating_points(pair: PairedDataset) -> list[dict]:
    """Report zero-score and all-emitted endpoints with explicit denominators."""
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
    start = 0
    for weights in multinomial_weights(n_groups, replicates, rng):
        stop = start + len(weights)
        sampled = _rate_array(weights @ counts, weights @ retained, weights @ correct)
        draws[start:stop] = sampled.reshape(stop - start, 2, 2, 3)
        start = stop
    return draws, n_groups


def paired_differences(pair: PairedDataset, *, replicates: int = 2000, seed: int = 42) -> tuple[list[dict], np.ndarray]:
    """Bootstrap window-minus-ppm rates using paired full-size backbone draws.

    Parameters
    ----------
    pair : PairedDataset
        Exactly aligned spectra, scores and source backbones.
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
    if replicates < 2:
        raise ValueError("Require at least two bootstrap replicates.")
    points = operating_points(pair)
    draws, n_groups = _bootstrap_draws(pair, replicates, seed)
    rows = []
    for point_index, point_name in enumerate(OPERATING_POINTS):
        for metric_index, metric in enumerate(METRICS):
            samples = (draws[:, point_index, 1, metric_index] - draws[:, point_index, 0, metric_index]) * 100
            undefined = int(np.count_nonzero(~np.isfinite(samples)))
            low, high, status = percentile_interval(samples, n_groups)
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
