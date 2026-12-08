"""Load and align completed inference outputs for ablation analysis."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alphanovo.tokenizers import Alphabet, DecodeDirection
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


@dataclass(frozen=True)
class InferenceSelection:
    """Select one explicit inference profile from a completed manifest.

    Parameters
    ----------
    manifest : pathlib.Path
        Existing evaluation manifest.
    variant : str
        Actual checkpoint variant recorded in the manifest, independent of its
        figure alias.
    profile : str
        Scientific profile whose outputs enter the comparison.
    decoder : {"n_to_c", "c_to_n"} or None
        Rank one decoder's candidates alone; ``None`` uses the fused ranking.
    """

    manifest: Path
    variant: str
    profile: str = "holdouts"
    decoder: DecodeDirection | None = None


@dataclass(frozen=True)
class PairedSpectrumCorrectness:
    """Store peptide correctness per spectrum across aligned model variants.

    Parameters
    ----------
    name : str
        Explicit panel label.
    variants : tuple of str
        Column order of ``correctness``.
    spectrum_ids : tuple
        Unique ``(dataset, spec_idx)`` spectrum identities.
    backbone_ids : numpy.ndarray
        Unmodified I/L-normalized reference sequences, shared across species.
    correctness : numpy.ndarray
        Boolean array shaped ``(spectra, variants)`` using the recorded metric.
    metadata : dict
        Source paths and effective decoding settings.
    """

    name: str
    variants: tuple[str, ...]
    spectrum_ids: tuple[tuple[str, int], ...]
    backbone_ids: np.ndarray
    correctness: np.ndarray
    metadata: dict
    reference: str = "baseline"


def score_predictions(rows: list[dict], alphabet: Alphabet) -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:
    """Reconstruct recorded peptide success, including its existing confidence gate.

    Parameters
    ----------
    rows : list of dict
        Best-beam prediction CSV records, one per spectrum, with truth, prediction and score fields.
    alphabet : Alphabet
        Vocabulary restored from the selected checkpoint.

    Returns
    -------
    numpy.ndarray
        Per-spectrum success according to the existing mass metric.
    tuple
        Reference token sequences after padding and truncation.
    """
    metric = MassRecallAtFDR(alphabet=alphabet)
    predictions = coerce_token_sequences(row["peptide_prediction"] for row in rows)
    targets = coerce_token_sequences(row["truth"] for row in rows)
    predictions, targets = metric.pad_and_stack_sequences(predictions, targets)
    scores = np.asarray([float(row["uncalibrated_score"]) for row in rows])
    if not np.isfinite(scores).all():
        raise ValueError("Prediction scores must be finite.")
    matches = np.asarray(
        [
            mass_peptide_match(target, prediction)
            for prediction, target in zip(
                alphabet.get_residue_masses(predictions), alphabet.get_residue_masses(targets), strict=True
            )
        ],
        dtype=bool,
    )
    matches &= scores >= 0
    references = tuple(tuple(row) for row in targets.tolist())
    return matches, references


def _measurement_settings(config: dict) -> dict:
    inference = dict(config["inference"])
    for name in ("model", "peak_path", "output_path"):
        inference.pop(name)
    decode_fields = ("prediction_method", "num_return_sequences", "use_constraints", "do_sample", "use_kv_cache")
    return {
        "inference": inference,
        "preprocessing": config["preprocessing"],
        "augmentation": config["augmentation"],
        "decode": {name: config["model"][name] for name in decode_fields},
        "is_preprocessed": config["loaders"]["is_preprocessed"],
    }


def _selection_jobs(selection: InferenceSelection) -> tuple[dict, dict[str, dict], DecodeDirection | None]:
    record = json.loads(selection.manifest.read_text())
    jobs = {}
    for job in record["jobs"]:
        if job["variant"] == selection.variant and job["profile"] == selection.profile:
            if job["dataset"] in jobs:
                raise ValueError(f"Duplicate selected evaluation for {selection.variant}/{job['dataset']}.")
            jobs[job["dataset"]] = job
    return record, jobs, selection.decoder


def _load_dataset_pair(
    name: str, variants: tuple[str, ...], selections: dict
) -> tuple[list[tuple[str, int]], list[str], np.ndarray, dict]:
    reference_record, _reference_jobs, _decoder = selections[variants[0]]
    source = next(item for item in reference_record["datasets"] if item["name"] == name)
    configs = {variant: load_inference_config(selections[variant][1][name]) for variant in variants}
    reference_checkpoint = configs[variants[0]]["inference"]["model"]["checkpoint"]
    alphabet = load_checkpoint_alphabet(reference_checkpoint)
    vocabulary = alphabet.checkpoint_state()
    backbones, source_tokens = source_references(source, alphabet)
    order = sorted(backbones)
    reference_tokens = None
    columns, settings = [], {}
    for variant in variants:
        record, jobs, decoder = selections[variant]
        dataset = next(item for item in record["datasets"] if item["name"] == name)
        config = configs[variant]
        checkpoint = config["inference"]["model"]["checkpoint"]
        if checkpoint != reference_checkpoint and load_checkpoint_alphabet(checkpoint).checkpoint_state() != vocabulary:
            raise ValueError(f"Checkpoint vocabularies differ: {variant}/{name}.")
        rows, _path = prediction_rows(Path(config["inference"]["output_path"]), decoder=decoder)
        rows = align_prediction_rows(rows, order, f"{variant}/{name}")
        correct, aligned_tokens = score_predictions(rows, alphabet)
        if reference_tokens is not None and aligned_tokens != reference_tokens:
            raise ValueError(f"Reference truths differ for {variant}/{name}.")
        reference_tokens = aligned_tokens
        columns.append(correct)
        settings[variant] = {
            "profile": jobs[name]["profile"],
            "beams_per_decoder": config["model"]["n_beams"],
            "decoder": decoder or "both",
            "total_beams": (1 if decoder else 2) * config["model"]["n_beams"],
            "training_seed": config["training"]["seed"]["random_seed"],
            "checkpoint": checkpoint,
            "measurement": _measurement_settings(config),
            "source_inputs": dataset,
            "evaluation_directory": jobs[name]["destination"],
        }
    for identifier, tokens in zip(order, reference_tokens, strict=True):
        expected = source_tokens[identifier]
        expected += (alphabet.padding_idx,) * (len(tokens) - len(expected))
        if tokens != expected:
            raise ValueError(f"Prediction truth differs from the encoded source reference: {name}/{identifier}")
    return (
        [(name, identifier) for identifier in order],
        [backbones[i] for i in order],
        np.column_stack(columns),
        settings,
    )


def load_aligned_panel(
    selections: dict[str, InferenceSelection],
    *,
    name: str,
    datasets: list[str] | None = None,
    reference: str = "baseline",
) -> PairedSpectrumCorrectness:
    """Load a paired panel with aligned spectra and source reference labels.

    Parameters
    ----------
    selections : dict
        Variant names mapped to explicit manifests and inference profiles.
    name : str
        Human-readable panel label.
    datasets : list of str, optional
        Explicit dataset subset; otherwise require identical complete coverage.
    reference : str, default="baseline"
        Row alias used as the paired reference, independent of its checkpoint
        variant and inference profile.

    Returns
    -------
    PairedSpectrumCorrectness
        Spectrum-weighted correctness and global reference backbone identities.
    """
    variants = (reference, *(variant for variant in selections if variant != reference))
    parsed = {variant: _selection_jobs(selections[variant]) for variant in variants}
    names = sorted(parsed[reference][1]) if datasets is None else datasets
    if len(set(names)) != len(names):
        raise ValueError("Panel datasets must be unique.")
    for variant, (_record, jobs, _decoder) in parsed.items():
        if datasets is None and set(jobs) != set(names):
            raise ValueError(f"Dataset coverage differs for {variant}.")
    identities, backbones, matrices, metadata = [], [], [], {}
    for dataset in names:
        ids, groups, correct, settings = _load_dataset_pair(dataset, variants, parsed)
        identities.extend(ids)
        backbones.extend(groups)
        matrices.append(correct)
        metadata[dataset] = settings
    return PairedSpectrumCorrectness(
        name, variants, tuple(identities), np.asarray(backbones), np.concatenate(matrices), metadata, reference
    )
