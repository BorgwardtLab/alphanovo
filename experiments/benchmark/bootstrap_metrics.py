"""Paired backbone-cluster bootstrap for saved benchmark predictions.

Spectrum resampling is available only as a conditional diagnostic. The primary
points remain spectrum-weighted; backbone-balanced sensitivity points weight
each reference backbone equally before reducing each endpoint.
"""

import csv
import hashlib
import json
import os
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from itertools import pairwise
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import typer

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data_tensors import coerce_token_sequences
from alphanovo.utils.metrics import MassPrecisionRecallBatched, PeptideMassView, recall_at_fdr
from experiments.benchmark.models.competitor_runner import output_ext
from experiments.benchmark.registry import CFG, DEFAULT_RUNTAG, DatasetCell, ModelSpec, load_datasets, load_models
from experiments.benchmark.score import hdf_keeps_all_spectra, reference_repair_inputs
from experiments.benchmark.score_alphanovo_subset import prepare_alphanovo_pair
from experiments.benchmark.staging import bench_root, normalize_species, prediction_dir, temporary_sibling
from external_model_evals._common import publishes_fdr
from external_model_evals.alphanovo import load_alphabet_contract
from external_model_evals.eval_casanovo_predictions import _load_casanovo_predictions_helper
from external_model_evals.eval_instanovo_predictions import _load_instanovo_predictions_helper
from external_model_evals.eval_piprimenovo_predictions import _load_piprimenovo_predictions_helper
from external_model_evals.eval_rnova_predictions import load_rnova_predictions
from external_model_evals.external_model_helpers import (
    LoadedPredictions,
    PreparedGroundTruth,
    prepare_file_pair,
    prepare_ground_truth,
    prepare_hdf_ground_truth,
    target_backbone_id,
)

RACE_METRICS = ("pep_recall", "pep_precision", "aa_recall", "aa_precision", "fdr_recall")
_REQUIRED_ARRAYS = {"pep_match", "pred_nonempty", "aa_matches", "aa_predicted", "aa_target", "backbone_id"}
CACHE_SCHEMA_VERSION = 9
OUTPUT_SCHEMA_VERSION = 3


def _token_rows(alphabet: Alphabet, sequences: object) -> list[list[int]]:
    if isinstance(sequences, torch.Tensor) and sequences.ndim == 2:
        rows = sequences
    else:
        rows = (torch.as_tensor(row).reshape(-1) for row in sequences)
    special_indices = set(alphabet.special_indices) - {alphabet.unk_idx}
    return [[token for token in map(int, row.tolist()) if token not in special_indices] for row in rows]


def _canonical_rows(alphabet: Alphabet, rows: list[list[int]]) -> list[list[int]]:
    equivalences = alphabet.mass_equivalences_idx
    return [[equivalences.get(token, token) for token in row] for row in rows]


def _row_hash(alphabet: Alphabet, rows: list[list[int]]) -> str:
    digest = hashlib.sha256(b"mass-rows-v1\0")
    for row in rows:
        payload = ",".join(f"{float(alphabet.token_masses[token]):.6f}" for token in row)
        digest.update(payload.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _alphanovo_inputs(prediction_path: Path, target_hdf: Path) -> tuple[object, object, torch.Tensor]:
    frame = pd.read_csv(prediction_path)
    required = {"truth", "peptide_prediction", "score", "spec_idx", "beam_rank"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"AlphaNovo prediction is missing columns: {sorted(missing)}")
    best = frame.loc[frame["beam_rank"].astype(int).eq(0)].copy()
    if best.empty or best["spec_idx"].duplicated().any():
        raise ValueError("AlphaNovo prediction must contain one best-beam row per spectrum")

    dataset_path = "library/precursor_df/spec_idx"
    with h5py.File(target_hdf, "r") as handle:
        if dataset_path not in handle:
            raise ValueError(f"AlphaNovo target HDF is missing {dataset_path}: {target_hdf}")
        hdf_spec_idx = np.asarray(handle[dataset_path][:], dtype=np.int64)
    prediction_spec_idx = pd.to_numeric(best["spec_idx"], errors="raise").to_numpy(dtype=np.int64)

    if np.all(hdf_spec_idx == 0):
        expected = np.arange(len(hdf_spec_idx), dtype=np.int64)
        if len(prediction_spec_idx) != len(expected) or not np.array_equal(
            np.sort(prediction_spec_idx),
            expected,
        ):
            raise ValueError(
                "AlphaNovo target HDF uses legacy all-zero spec_idx values, "
                f"but predictions are not indexed as contiguous HDF rows: {target_hdf}"
            )
        best["_target_row"] = prediction_spec_idx
    else:
        positions = {int(spec_idx): row for row, spec_idx in enumerate(hdf_spec_idx)}
        if len(positions) != len(hdf_spec_idx):
            raise ValueError(f"AlphaNovo target HDF has duplicate spec_idx values: {target_hdf}")
        unknown = sorted(set(map(int, prediction_spec_idx)).difference(positions))
        if unknown:
            raise ValueError(f"AlphaNovo predictions contain spec_idx values absent from the target HDF: {unknown[:5]}")
        best["_target_row"] = [positions[int(spec_idx)] for spec_idx in prediction_spec_idx]
    best = best.sort_values("_target_row", kind="stable")

    predictions = coerce_token_sequences(best["peptide_prediction"].tolist())
    targets = coerce_token_sequences(best["truth"].tolist())
    confidence = torch.as_tensor(pd.to_numeric(best["score"], errors="raise").to_numpy())
    return predictions, targets, confidence


def _competitor_loader(score_sub: str, prediction_column: str | None) -> Callable[[str], LoadedPredictions | None]:
    if score_sub == "casanovo":
        return _load_casanovo_predictions_helper
    if score_sub == "instanovo":
        if prediction_column is None:
            raise ValueError("prediction_column is required for instanovo-format predictions")
        return partial(_load_instanovo_predictions_helper, instanovo_column=prediction_column)
    if score_sub == "piprimenovo":
        return _load_piprimenovo_predictions_helper
    if score_sub == "rnova":
        return load_rnova_predictions
    raise ValueError(f"unsupported score_sub: {score_sub}")


def _cache_arrays(
    predictions: object,
    target_rows: list[list[int]],
    confidence: torch.Tensor | None,
    alphabet: Alphabet,
) -> dict[str, np.ndarray]:
    pred_rows = _token_rows(alphabet, predictions)
    if len(pred_rows) != len(target_rows):
        raise ValueError("predictions and targets must have the same row count")

    matcher = MassPrecisionRecallBatched(alphabet=alphabet)
    mass_view = PeptideMassView(alphabet)
    pred_masses = [mass_view(row) for row in pred_rows]
    target_masses = [mass_view(row) for row in target_rows]
    aa_matches = np.fromiter(
        (matcher._novor_match(target, pred) for target, pred in zip(target_masses, pred_masses, strict=True)),
        dtype=np.int32,
        count=len(target_rows),
    )
    aa_target = np.fromiter(map(len, target_masses), dtype=np.int32, count=len(target_masses))
    aa_predicted = np.fromiter(map(len, pred_masses), dtype=np.int32, count=len(pred_masses))
    arrays = {
        "pep_match": ((aa_target > 0) & (aa_predicted == aa_target) & (aa_matches == aa_target)).astype(np.int8),
        "pred_nonempty": (aa_predicted > 0).astype(np.int8),
        "aa_matches": aa_matches,
        "aa_predicted": aa_predicted,
        "aa_target": aa_target,
        "backbone_id": np.asarray([target_backbone_id(row, alphabet) for row in target_rows]),
    }
    if confidence is not None:
        values = confidence.detach().cpu().numpy().astype(np.float64, copy=True)
        if values.shape != (len(target_rows),):
            raise ValueError("confidence must have one value per spectrum")
        arrays["confidence"] = values
    return arrays


def _reject_source_output_overlap(source_paths: Sequence[Path], output_paths: Sequence[Path]) -> None:
    sources = {Path(path).resolve() for path in source_paths}
    for output in output_paths:
        resolved = Path(output).resolve()
        for source in sources:
            if resolved == source or (resolved.exists() and source.exists() and resolved.samefile(source)):
                raise ValueError(f"output artifact overlaps source artifact: output={output}, source={source}")


def _write_cache(path: Path, arrays: dict[str, np.ndarray], metadata: dict[str, object]) -> None:
    _reject_source_output_overlap(
        [
            Path(str(metadata[field]))
            for field in ("prediction_path", "target_mgf_path", "target_hdf_path", "alphabet_contract_path")
            if metadata.get(field) is not None
        ]
        + [Path(str(item["path"])) for item in metadata["reference_repair_inputs"]],
        [path, path.with_suffix(".json")],
    )
    npz_tmp = temporary_sibling(path)
    json_path = path.with_suffix(".json")
    json_tmp = temporary_sibling(json_path)
    try:
        with npz_tmp.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        json_tmp.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        os.replace(npz_tmp, path)
        os.replace(json_tmp, json_path)
    finally:
        npz_tmp.unlink(missing_ok=True)
        json_tmp.unlink(missing_ok=True)


def _validate_cache_input_path(
    metadata: dict[str, object],
    label: str,
    path_field: str,
    *,
    required: bool,
) -> None:
    recorded_path = metadata[path_field]
    if recorded_path is None:
        if required:
            raise ValueError(f"cache is missing required {label} input path")
        return
    if not isinstance(recorded_path, str) or not Path(recorded_path).is_absolute():
        raise ValueError(f"cache {label} input path is not an absolute path")


def _load_cache(path: Path) -> tuple[dict[str, np.ndarray], dict[str, object]]:  # noqa: C901 - validate the complete cache contract
    metadata = json.loads(path.with_suffix(".json").read_text())
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if not _REQUIRED_ARRAYS.issubset(arrays):
        raise ValueError(f"cache is missing arrays: {sorted(_REQUIRED_ARRAYS.difference(arrays))}")
    lengths = {len(values) for values in arrays.values()}
    if len(lengths) != 1 or lengths.pop() != metadata.get("n_spectra"):
        raise ValueError("cache row count does not match its metadata")
    backbones = arrays["backbone_id"]
    if (
        backbones.ndim != 1
        or backbones.dtype.kind != "U"
        or any(not value or any(letter not in "ACDEFGHKLMNPQRSTVWY" for letter in value) for value in backbones)
    ):
        raise ValueError("cache backbone identities must be nonempty I/L-normalized reference sequences")
    if any(values.ndim != 1 for values in arrays.values()):
        raise ValueError("cache arrays must be one-dimensional")
    if any(not np.isin(arrays[name], [0, 1]).all() for name in ("pep_match", "pred_nonempty")):
        raise ValueError("cache match/emission masks must be binary")
    if np.any(arrays["pep_match"] > arrays["pred_nonempty"]):
        raise ValueError("cache contains a correct peptide without an emitted prediction")
    required_metadata = {
        "cache_schema_version",
        "model_kind",
        "model",
        "dataset",
        "species",
        "n_spectra",
        "prediction_path",
        "target_mgf_path",
        "target_hdf_path",
        "alphabet_contract_path",
        "target_row_sha256",
        "confidence_available",
        "backbone_identity",
        "reference_repair_path",
        "reference_repair_inputs",
    }
    if not required_metadata.issubset(metadata):
        raise ValueError(f"cache metadata is missing: {sorted(required_metadata.difference(metadata))}")
    if metadata["cache_schema_version"] != CACHE_SCHEMA_VERSION:
        raise ValueError(f"cache schema version {metadata['cache_schema_version']} != required {CACHE_SCHEMA_VERSION}")
    if metadata["backbone_identity"] != "aligned_reference_unmodified_I_to_L":
        raise ValueError("cache backbone identity contract is invalid")
    model_kind = metadata["model_kind"]
    if model_kind not in {"alphanovo", "competitor"}:
        raise ValueError(f"cache has invalid model_kind: {model_kind!r}")
    _validate_cache_input_path(metadata, "prediction", "prediction_path", required=True)
    _validate_cache_input_path(metadata, "target MGF", "target_mgf_path", required=True)
    _validate_cache_input_path(
        metadata,
        "target HDF",
        "target_hdf_path",
        required=model_kind == "alphanovo",
    )
    _validate_cache_input_path(
        metadata,
        "alphabet contract",
        "alphabet_contract_path",
        required=model_kind == "alphanovo",
    )
    repair = metadata["reference_repair_path"]
    if repair is not None and (not isinstance(repair, str) or not Path(repair).is_absolute()):
        raise ValueError("cache reference repair path is not an absolute path")
    if bool(metadata["confidence_available"]) != ("confidence" in arrays):
        raise ValueError("cache confidence metadata does not match its arrays")
    return arrays, metadata


def build_cache(  # noqa: PLR0913
    prediction_path: Path,
    target_mgf: Path,
    output_path: Path,
    *,
    model: str,
    dataset: str,
    species: str,
    model_kind: str | None = None,
    score_sub: str | None = None,
    prediction_column: str | None = None,
    accept_malformed_pyroglu: bool = False,
    alphabet_contract: Path | None = None,
    target_hdf: Path | None = None,
    reference_repair: Path | None = None,
    prepared: PreparedGroundTruth | None = None,
) -> None:
    """Build one aligned per-spectrum statistics cache."""
    prediction_path = Path(prediction_path)
    target_mgf = Path(target_mgf)
    target_hdf = Path(target_hdf) if target_hdf is not None else None
    output_path = Path(output_path)
    repair_inputs = reference_repair_inputs(reference_repair)
    kind = model_kind or ("alphanovo" if model == "AlphaNovo" else "competitor")
    if alphabet_contract is not None and kind != "alphanovo":
        raise ValueError("alphabet_contract is supported only for AlphaNovo caches")
    if kind == "alphanovo" and alphabet_contract is None:
        raise ValueError("AlphaNovo caches require the saved alphabet contract")
    if kind == "alphanovo" and target_hdf is None:
        raise ValueError("AlphaNovo caches require target_hdf to recover target row order")
    prediction_alphabet = (
        load_alphabet_contract(Path(alphabet_contract)) if alphabet_contract is not None else Alphabet()
    )
    if prepared is None:
        if kind == "alphanovo" and reference_repair is None:
            assert target_hdf is not None
            prepared = prepare_hdf_ground_truth(target_hdf)
        else:
            prepared = prepare_ground_truth(
                str(target_mgf),
                accept_malformed_pyroglu=accept_malformed_pyroglu,
                target_hdf=target_hdf,
                reference_repair=reference_repair,
            )
    if kind == "alphanovo":
        assert target_hdf is not None
        pair = prepare_alphanovo_pair(prediction_path, target_hdf, prediction_alphabet, prepared)
        predictions, targets, confidence = pair.predictions, pair.targets, pair.confidence
        alphabet = pair.alphabet
        target_rows = _token_rows(alphabet, targets)
        expected_rows = target_rows
    elif kind == "competitor":
        if score_sub is None:
            raise ValueError("competitor caches require score_sub")
        loader = _competitor_loader(score_sub, prediction_column)
        pair = prepare_file_pair(
            str(prediction_path),
            str(target_mgf),
            loader,
            prepared=prepared,
        )
        predictions, targets, confidence = pair.predictions, pair.targets, pair.confidence
        alphabet = pair.alphabet
        target_rows = _token_rows(alphabet, targets)
        expected_rows = target_rows
    else:
        raise ValueError("model_kind must be 'alphanovo' or 'competitor'")

    target_row_sha256 = _row_hash(alphabet, expected_rows)

    arrays = _cache_arrays(predictions, target_rows, confidence, alphabet)
    metadata = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "model_kind": kind,
        "model": model,
        "dataset": dataset,
        "species": species,
        "n_spectra": len(target_rows),
        "prediction_path": str(prediction_path.resolve()),
        "target_mgf_path": str(target_mgf.resolve()),
        "target_row_sha256": target_row_sha256,
        "confidence_available": confidence is not None,
        "alphabet_contract_path": str(Path(alphabet_contract).resolve()) if alphabet_contract is not None else None,
        "target_hdf_path": str(target_hdf.resolve()) if target_hdf is not None else None,
        "reference_repair_path": str(reference_repair.resolve()) if reference_repair is not None else None,
        "reference_repair_inputs": repair_inputs,
        "backbone_identity": "aligned_reference_unmodified_I_to_L",
    }
    _write_cache(output_path, arrays, metadata)
    _load_cache(output_path)


def _species_path(paths: Sequence[Path], species: str, label: str) -> Path:
    matches = [path for path in paths if normalize_species(path.name) == species]
    if len(matches) != 1:
        raise ValueError(f"{label}: expected one path for {species!r}, found {len(matches)}")
    return matches[0]


def build_registered_cache(
    model: ModelSpec,
    cell: DatasetCell,
    root: Path,
    species: str,
    *,
    prepared: PreparedGroundTruth | None = None,
) -> Path:
    """Build one bootstrap cache from the canonical model and cell registries.

    Parameters
    ----------
    model : ModelSpec
        Registered model whose native prediction is scored.
    cell : DatasetCell
        Registered dataset cell supplying the aligned target MGF.
    root : pathlib.Path
        Benchmark suite root containing predictions and bootstrap artifacts.
    species : str
        Canonical normalized species key.
    prepared : PreparedGroundTruth, optional
        Shared parsed targets reused across models in one dataset/species group.

    Returns
    -------
    pathlib.Path
        Validated cache NPZ path.
    """
    if not model.applies_to(cell.key):
        raise ValueError(f"{model.name} is not applicable to {cell.key}")
    mgf = _species_path(list(Path(cell.mgf_dir).glob("*.mgf")), species, f"{cell.key} MGF")
    pred_root = prediction_dir(root, model.name, cell.key)
    if model.kind == "alphanovo":
        species_dir = _species_path(
            [path for path in pred_root.iterdir() if path.is_dir()],
            species,
            f"{model.name}/{cell.key} predictions",
        )
        prediction = species_dir / f"{species_dir.name}_predictions.csv"
    else:
        extension = output_ext(model)
        prediction = _species_path(
            list(pred_root.glob(f"*.{extension}")),
            species,
            f"{model.name}/{cell.key} predictions",
        )
    if not prediction.is_file():
        raise FileNotFoundError(f"missing prediction file: {prediction}")
    output = root / "bootstrap" / "cache" / "model_stats" / model.name / cell.key / f"{species}.npz"
    contract = model.alphabet_contract_for(cell.key)
    if model.kind == "alphanovo" and contract is None:
        raise ValueError(f"{model.name}/{cell.key} requires a saved alphabet contract")
    target_hdf = None
    if cell.hdf_dir is not None:
        target_hdf = _species_path(list(Path(cell.hdf_dir).glob("*.hdf")), species, f"{cell.key} HDF")
    elif model.kind == "alphanovo":
        raise ValueError(f"{model.name}/{cell.key} requires an HDF directory for row alignment")
    build_cache(
        prediction,
        mgf,
        output,
        model=model.name,
        dataset=cell.key,
        species=species,
        model_kind=model.kind,
        score_sub=model.score_sub,
        prediction_column=model.prediction_column,
        accept_malformed_pyroglu=hdf_keeps_all_spectra(cell),
        alphabet_contract=Path(contract) if contract is not None else None,
        target_hdf=target_hdf,
        reference_repair=cell.reference_repair,
        prepared=prepared,
    )
    return output


def build_registered_cache_group(
    models: Sequence[ModelSpec],
    cell: DatasetCell,
    root: Path,
    species: str,
) -> list[Path]:
    """Build every requested model cache from one ground-truth parse."""
    if cell.hdf_dir is None:
        raise ValueError(f"{cell.key} requires an HDF directory for row alignment")
    mgf = _species_path(list(Path(cell.mgf_dir).glob("*.mgf")), species, f"{cell.key} MGF")
    target_hdf = _species_path(list(Path(cell.hdf_dir).glob("*.hdf")), species, f"{cell.key} HDF")
    prepared = prepare_ground_truth(
        str(mgf),
        accept_malformed_pyroglu=hdf_keeps_all_spectra(cell),
        target_hdf=target_hdf,
        reference_repair=cell.reference_repair,
    )
    return [build_registered_cache(model, cell, root, species, prepared=prepared) for model in models]


def _weight_chunks(
    n_spectra: int,
    num_replicates: int,
    seed: int,
    chunk_size: int,
) -> Iterator[np.ndarray]:
    """Yield exact-N multinomial spectrum weights from one deterministic stream.

    ``rng.multinomial(n_spectra, 1 / n_spectra, ...)`` is the textbook
    non-parametric bootstrap -- draw ``n_spectra`` spectra with replacement --
    encoded as per-spectrum multiplicities rather than as a resampled index
    array. Four properties motivate that encoding over a gathered index array,
    or over Poisson / Dirichlet weights whose totals fluctuate:

    1. Every statistic in :func:`_reduce` is linear in the per-spectrum counts,
       so a replicate costs a handful of dot products against cached arrays
       that never move. Gathering rows would rebuild the entire per-spectrum
       table once per model per replicate.
    2. Multiplicities do not reorder rows, so :func:`_bootstrap_replicates`
       sorts each model by confidence once and reuses that permutation for
       every FDR sweep. A resampled index array forces an O(N log N) re-sort
       per model per replicate.
    3. ``weights.sum()`` is exactly ``n_spectra`` in every draw, so the recall
       and FDR denominators are one constant shared by every model and every
       replicate. Poisson weights make the denominator itself random, which
       runs the FDR threshold search against a different total each draw.
    4. The direct point estimate is the degenerate all-ones draw, so point and
       replicates go through one kernel and cannot drift apart.

    Weights are drawn in chunks because the full matrix does not fit a sane
    memory budget: 5,000 replicates over the 355,245-spectrum ``five_leaked``
    cell is 14.2 GB of int64, against 91 MB for the default 32-wide chunk.
    Chunking does not perturb the draws -- one generator is consumed in order,
    so a given ``(n_spectra, num_replicates, seed)`` yields identical weights
    at any chunk size.

    References
    ----------
    .. [1] Efron, B. and Tibshirani, R. J. (1993). *An Introduction to the
           Bootstrap*. Chapman & Hall. Non-parametric bootstrap, and the
           percentile intervals reported by :func:`_bootstrap_replicates`.
    .. [2] Davison, A. C. and Hinkley, D. V. (1997). *Bootstrap Methods and
           Their Application*. Cambridge University Press. Frequency
           (multiplicity) representation of a resample, used here.

    Yields
    ------
    numpy.ndarray
        Integer weights of shape ``(chunk, n_spectra)``, each row summing to
        exactly ``n_spectra``.
    """
    if n_spectra <= 0 or num_replicates < 2 or chunk_size <= 0:
        raise ValueError("n_spectra and chunk_size must be positive and num_replicates must be at least two")
    rng = np.random.default_rng(seed)
    probabilities = np.full(n_spectra, 1.0 / n_spectra)
    for start in range(0, num_replicates, chunk_size):
        size = min(chunk_size, num_replicates - start)
        weights = rng.multinomial(n_spectra, probabilities, size=size)
        # Property 3 above only holds if every row really sums to n_spectra, so check it
        # rather than trust the generator contract. Once per chunk, not per replicate, to
        # keep it off the reduce path.
        assert weights.shape == (size, n_spectra)
        assert np.all(weights.sum(axis=1) == n_spectra)
        yield weights


def _fdr_recall(
    arrays: dict[str, np.ndarray],
    weights: np.ndarray,
    fdr: float = 0.05,
    order: np.ndarray | None = None,
    denominator: float | None = None,
) -> float:
    recall, _threshold = recall_at_fdr(
        arrays["pep_match"],
        arrays["confidence"],
        fdr=fdr,
        weights=weights,
        denominator=float(weights.sum()) if denominator is None else denominator,
        order=order,
    )
    return recall


def _reduce(
    arrays: dict[str, np.ndarray],
    weights: np.ndarray,
    order: np.ndarray | None = None,
    *,
    include_fdr: bool = True,
    fdr: float = 0.05,
) -> dict[str, float]:
    """Reduce one weighted draw to the race metrics.

    Every numerator and denominator here is a dot product against a
    per-spectrum array, which is what lets :func:`_weight_chunks` express a
    resample as multiplicities instead of gathered rows. Keep it that way: a
    statistic that is not linear in the weights cannot be bootstrapped from
    this cache without re-materializing the resampled table.

    ``order`` is the caller's fixed descending-confidence permutation. Weights
    are multiplicities, so resampling never reorders rows and one sort serves
    every replicate.
    """
    total = float(weights.sum())
    target_aa = float(np.dot(weights, arrays["aa_target"]))
    predicted_aa = float(np.dot(weights, arrays["aa_predicted"]))
    matched_aa = float(np.dot(weights, arrays["aa_matches"]))
    predicted_peptides = float(np.dot(weights, arrays["pred_nonempty"]))
    matched_peptides = float(np.dot(weights, arrays["pep_match"]))
    values = {
        "pep_recall": matched_peptides / total if total else float("nan"),
        "pep_precision": 1.0 if predicted_peptides == 0 else matched_peptides / predicted_peptides,
        "aa_recall": matched_aa / target_aa if target_aa else float("nan"),
        "aa_precision": (
            1.0 if predicted_peptides == 0 else matched_aa / predicted_aa if predicted_aa else float("nan")
        ),
    }
    if include_fdr and "confidence" in arrays:
        values["fdr_recall"] = (
            _fdr_recall(arrays, weights, fdr=fdr, order=order, denominator=total) if total else float("nan")
        )
    return values


def _atomic_outputs(
    output_prefix: Path,
    summary: pd.DataFrame,
    replicates: dict[str, np.ndarray],
    provenance: dict[str, object],
) -> None:
    paths = {
        "csv": output_prefix.with_suffix(".csv"),
        "npz": output_prefix.with_suffix(".npz"),
        "json": output_prefix.with_suffix(".json"),
    }
    temporary = {name: temporary_sibling(path) for name, path in paths.items()}
    try:
        summary.to_csv(temporary["csv"], index=False)
        with temporary["npz"].open("wb") as handle:
            np.savez_compressed(handle, **replicates)
        output_metadata = {
            **provenance,
            "output_schema_version": OUTPUT_SCHEMA_VERSION,
        }
        temporary["json"].write_text(json.dumps(output_metadata, indent=2, sort_keys=True) + "\n")
        for name, path in paths.items():
            os.replace(temporary[name], path)
    finally:
        for path in temporary.values():
            path.unlink(missing_ok=True)


def _source_arrays(record: dict[str, object]) -> list[dict[str, np.ndarray]]:
    """Reload leaf caches and check paired scientific metadata."""
    if "members" in record:
        return [arrays for member in record["members"] for arrays in _source_arrays(member)]
    path = Path(str(record["cache_path"]))
    arrays, current = _load_cache(path)
    if any(
        record.get(name) != current.get(name)
        for name in ("model", "dataset", "species", "n_spectra", "target_row_sha256", "backbone_identity")
    ):
        raise ValueError("bootstrap source cache scientific identity does not match its record")
    return [arrays]


def validate_outputs(output_prefix: Path) -> pd.DataFrame:  # noqa: C901, PLR0912, PLR0915 - reconcile the complete statistical bundle
    """Validate scientific identities, direct points, and replicate summaries."""
    output_prefix = Path(output_prefix)
    csv_path, npz_path = output_prefix.with_suffix(".csv"), output_prefix.with_suffix(".npz")
    metadata = json.loads(output_prefix.with_suffix(".json").read_text())
    if metadata.get("output_schema_version") != OUTPUT_SCHEMA_VERSION:
        raise ValueError("bootstrap output schema is stale")
    unit = metadata.get("resampling_unit")
    if unit not in {"backbone", "spectrum"}:
        raise ValueError("bootstrap provenance is missing its resampling unit")
    summary = pd.read_csv(csv_path)
    required = {
        "model",
        "dataset",
        "species",
        "metric",
        "point",
        "point_backbone_balanced",
        "bootstrap_mean",
        "bootstrap_std",
        "ci_low",
        "ci_high",
        "interval_status",
        "num_replicates",
        "n_spectra",
        "n_backbones",
        "seed",
        "resampling_unit",
        "estimand",
    }
    if not required.issubset(summary):
        raise ValueError(f"bootstrap summary is missing columns: {sorted(required.difference(summary))}")
    if summary.duplicated(["model", "metric"]).any():
        raise ValueError("bootstrap summary contains duplicate endpoints")
    models = metadata.get("model_order")
    if not models or set(models) != set(summary["model"]) or set(models) != set(metadata["caches"]):
        raise ValueError("bootstrap model cohort does not match provenance")
    for name in ("dataset", "species", "num_replicates", "seed", "n_spectra", "resampling_unit"):
        if not summary[name].eq(metadata[name]).all():
            raise ValueError(f"bootstrap summary {name} does not match provenance")
    all_parts = {model: _source_arrays(metadata["caches"][model]) for model in models}
    first_parts = all_parts[models[0]]
    for parts in all_parts.values():
        if not parts:
            raise ValueError("bootstrap provenance has no source cache members")
        if len(parts) != len(first_parts) or any(
            not np.array_equal(left["backbone_id"], right["backbone_id"])
            for left, right in zip(parts, first_parts, strict=True)
        ):
            raise ValueError("bootstrap source cache alignment differs across models")
    macro = bool(metadata.get("macro"))
    if macro and metadata.get("aggregation") != "equal_stratum_macro":
        raise ValueError("macro bootstrap provenance is missing equal-stratum aggregation")
    species_order = metadata.get("species_order", [metadata["species"]])
    if len(species_order) != len(set(species_order)):
        raise ValueError("bootstrap provenance repeats strata")
    for model in models:
        record = metadata["caches"][model]
        records = record.get("members", [record])
        if [member["species"] for member in records] != species_order or any(
            member["model"] != model or member["dataset"] != metadata["dataset"] for member in records
        ):
            raise ValueError("bootstrap source cohort does not match model/dataset/stratum provenance")
    for name, expected in {
        "estimand": "equal_stratum_mean_of_spectrum_weighted_metrics" if macro else "spectrum_weighted",
        "balanced_estimand": (
            "equal_stratum_mean_of_equal_backbone_row_weighted_ratios" if macro else "equal_backbone_row_weighted_ratio"
        ),
        "inference_scope": "backbone_cluster" if unit == "backbone" else "conditional_on_spectra",
    }.items():
        if name not in summary or not summary[name].eq(expected).all():
            raise ValueError(f"bootstrap summary {name} does not match its statistical contract")
    with np.load(npz_path, allow_pickle=False) as archive:
        if archive.files != metadata.get("replicate_keys"):
            raise ValueError("bootstrap NPZ keys do not match provenance")
        expected_keys = {f"{row.model}__{row.metric}" for row in summary.itertuples()}
        if set(archive.files) != expected_keys:
            raise ValueError("bootstrap summary endpoint cohort does not match replicates")
        for model, source_parts in all_parts.items():
            macro = bool(metadata.get("macro"))
            parts = source_parts
            if not macro:
                names = set.intersection(*(set(part) for part in parts))
                parts = [{name: np.concatenate([part[name] for part in parts]) for name in names}]
            direct, balanced = [], []
            for arrays in parts:
                _, weights, _ = _cluster_layout(arrays["backbone_id"], str(unit))
                kwargs = {"include_fdr": publishes_fdr(model_name=model), "fdr": metadata.get("fdr", 0.05)}
                direct.append(_reduce(arrays, np.ones(len(weights)), **kwargs))
                balanced.append(_reduce(arrays, weights, **kwargs))
            if any(set(values) != set(direct[0]) for values in direct):
                raise ValueError("bootstrap source endpoint cohorts differ across strata")
            model_rows = summary.loc[summary["model"].eq(model)]
            if set(model_rows["metric"]) != set(direct[0]):
                raise ValueError("bootstrap summary endpoint cohort differs from source caches")
            all_backbones = np.concatenate([part["backbone_id"] for part in parts])
            n_backbones = len(np.unique(all_backbones))
            n_spectra = len(all_backbones)
            # Macro intervals must also have at least two independent units in every stratum.
            n_units = min(
                len(np.unique(part["backbone_id"])) if unit == "backbone" else len(part["backbone_id"])
                for part in parts
            )
            for row in model_rows.itertuples():
                samples = archive[f"{model}__{row.metric}"]
                if samples.shape != (metadata["num_replicates"],) or np.isinf(samples).any():
                    raise ValueError("bootstrap replicate count or values are invalid")
                point = float(np.mean([values[row.metric] for values in direct]))
                balanced_point = float(np.mean([values[row.metric] for values in balanced]))
                low, high, status = _interval(samples, point, n_units)
                actual = [
                    row.point,
                    row.point_backbone_balanced,
                    row.bootstrap_mean,
                    row.bootstrap_std,
                    row.ci_low,
                    row.ci_high,
                ]
                expected = [point, balanced_point, samples.mean(), samples.std(ddof=1), low, high]
                if not np.allclose(actual, expected, rtol=1e-10, atol=1e-12, equal_nan=True):
                    raise ValueError("bootstrap summary does not reconcile with source points or replicate intervals")
                if row.interval_status != status or row.n_backbones != n_backbones or row.n_spectra != n_spectra:
                    raise ValueError("bootstrap interval status or reference counts do not reconcile")
    return summary


def _load_model_caches(
    cache_paths: list[Path],
    output_prefix: Path,
) -> dict[tuple[str, str], tuple[dict[str, np.ndarray], dict[str, object]]]:
    if not cache_paths:
        raise ValueError("cache_paths cannot be empty")
    caches: dict[tuple[str, str], tuple[dict[str, np.ndarray], dict[str, object]]] = {}
    sources = [member for path in map(Path, cache_paths) for member in (path, path.with_suffix(".json"))]
    for path in map(Path, cache_paths):
        arrays, metadata = _load_cache(path)
        key = (str(metadata["model"]), str(metadata["species"]))
        if key in caches:
            raise ValueError(f"duplicate model cache: {key[0]} / {key[1]}")
        caches[key] = arrays, {**metadata, "cache_path": str(path.resolve())}
        sources.extend(
            Path(str(metadata[field]))
            for field in ("prediction_path", "target_mgf_path", "target_hdf_path", "alphabet_contract_path")
            if metadata.get(field) is not None
        )
    _reject_source_output_overlap(
        sources,
        [Path(output_prefix).with_suffix(suffix) for suffix in (".csv", ".npz", ".json")],
    )
    return caches


def _interval(samples: np.ndarray, point: float, n_units: int) -> tuple[float, float, str]:
    """Conservative percentile interval: require all draws and nonzero variation.

    The empirical bootstrap cannot infer unobserved failures at a 0/1 boundary.
    A constant empirical distribution therefore supplies no interval, not certainty.
    Missing draws are never discarded to condition on an easier subset.
    """
    if not np.isfinite(point):
        status = "undefined_point"
    elif n_units < 2:
        status = "insufficient_units"
    elif not np.isfinite(samples).all():
        status = "incomplete_support"
    elif np.ptp(samples) == 0:
        status = "degenerate"
    else:
        low, high = np.quantile(samples, [0.025, 0.975])
        if low < high:
            return float(low), float(high), "estimable"
        status = "degenerate"
    return float("nan"), float("nan"), status


def _cluster_layout(backbones: np.ndarray, resampling_unit: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Return unit membership, backbone-balanced row weights, and draw size."""
    if resampling_unit not in {"backbone", "spectrum"}:
        raise ValueError("resampling_unit must be 'backbone' or 'spectrum'")
    _, inverse, counts = np.unique(backbones, return_inverse=True, return_counts=True)
    balanced = 1.0 / counts[inverse]
    if resampling_unit == "spectrum":
        return np.arange(len(backbones)), balanced, len(backbones)
    return inverse, balanced, len(counts)


def _summary_row(  # noqa: PLR0913 - keep statistical axes and estimands explicit
    model: str,
    dataset: str,
    species: str,
    metric: str,
    point: float,
    balanced: float,
    samples: np.ndarray,
    *,
    n_spectra: int,
    n_backbones: int,
    n_units: int,
    num_replicates: int,
    seed: int,
    resampling_unit: str,
    estimand: str = "spectrum_weighted",
) -> dict[str, object]:
    low, high, status = _interval(samples, point, n_units)
    return {
        "model": model,
        "dataset": dataset,
        "species": species,
        "metric": metric,
        "point": point,
        "point_backbone_balanced": balanced,
        "estimand": estimand,
        "balanced_estimand": (
            "equal_backbone_row_weighted_ratio"
            if estimand == "spectrum_weighted"
            else "equal_stratum_mean_of_equal_backbone_row_weighted_ratios"
        ),
        "bootstrap_mean": float(samples.mean()),
        "bootstrap_std": float(samples.std(ddof=1)),
        "ci_low": low,
        "ci_high": high,
        "interval_status": status,
        "num_replicates": num_replicates,
        "n_spectra": n_spectra,
        "n_backbones": n_backbones,
        "seed": seed,
        "resampling_unit": resampling_unit,
        "inference_scope": "backbone_cluster" if resampling_unit == "backbone" else "conditional_on_spectra",
    }


def _bootstrap_replicates(  # noqa: PLR0913 - all cohort and sampling axes are required
    caches: dict[str, tuple[dict[str, np.ndarray], dict[str, object]]],
    *,
    dataset: str,
    species: str,
    n_spectra: int,
    num_replicates: int,
    seed: int,
    chunk_size: int,
    resampling_unit: str = "backbone",
    fdr: float = 0.05,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], list[str]]:
    """Use the same reference-cluster multiplicities for every compared model."""
    backbones = next(iter(caches.values()))[0]["backbone_id"]
    if any(not np.array_equal(backbones, arrays["backbone_id"]) for arrays, _ in caches.values()):
        raise ValueError("cache alignment: models disagree on reference backbone identities")
    inverse, balanced_weights, n_units = _cluster_layout(backbones, resampling_unit)
    n_backbones = len(np.unique(backbones))
    include_fdr = {model: publishes_fdr(model_name=model) for model in caches}
    orders = {
        model: np.argsort(-arrays["confidence"], kind="stable")
        for model, (arrays, _) in caches.items()
        if "confidence" in arrays and include_fdr[model]
    }

    def reduce_model(model: str, arrays: dict[str, np.ndarray], weights: np.ndarray) -> dict[str, float]:
        return _reduce(arrays, weights, orders.get(model), include_fdr=include_fdr[model], fdr=fdr)

    points = {model: reduce_model(model, arrays, np.ones(n_spectra)) for model, (arrays, _) in caches.items()}
    balanced = {model: reduce_model(model, arrays, balanced_weights) for model, (arrays, _) in caches.items()}
    replicates = {
        f"{model}__{metric}": np.empty(num_replicates, dtype=np.float64)
        for model, values in points.items()
        for metric in values
    }
    index = 0
    for chunk in _weight_chunks(n_units, num_replicates, seed, chunk_size):
        for cluster_weights in chunk:
            weights = cluster_weights[inverse]
            for model, (arrays, _) in caches.items():
                for metric, value in reduce_model(model, arrays, weights).items():
                    replicates[f"{model}__{metric}"][index] = value
            index += 1
    rows = [
        _summary_row(
            model,
            dataset,
            species,
            metric,
            point,
            balanced[model][metric],
            replicates[f"{model}__{metric}"],
            n_spectra=n_spectra,
            n_backbones=n_backbones,
            n_units=n_units,
            num_replicates=num_replicates,
            seed=seed,
            resampling_unit=resampling_unit,
        )
        for model, values in points.items()
        for metric, point in values.items()
    ]
    return pd.DataFrame(rows), replicates, list(caches)


def bootstrap_group(  # noqa: PLR0913 - explicit paired sampling controls
    cache_paths: list[Path],
    output_prefix: Path,
    *,
    num_replicates: int,
    seed: int,
    chunk_size: int = 32,
    resampling_unit: str = "backbone",
) -> pd.DataFrame:
    """Bootstrap one aligned dataset-by-species model group."""
    keyed = _load_model_caches(cache_paths, output_prefix)
    caches = {model: value for (model, _species), value in keyed.items()}
    if len(caches) != len(keyed):
        raise ValueError("bootstrap_group expects exactly one species; use bootstrap_pooled_group to pool species")

    alignment = {
        (
            metadata["dataset"],
            metadata["species"],
            metadata["n_spectra"],
            metadata["target_row_sha256"],
        )
        for _arrays, metadata in caches.values()
    }
    if len(alignment) != 1:
        raise ValueError("cache alignment: models do not share one target row order")
    dataset, species, n_spectra, _row_hash_value = alignment.pop()

    summary, replicates, model_order = _bootstrap_replicates(
        caches,
        dataset=str(dataset),
        species=str(species),
        n_spectra=int(n_spectra),
        num_replicates=num_replicates,
        seed=seed,
        chunk_size=chunk_size,
        resampling_unit=resampling_unit,
    )
    provenance = {
        "num_replicates": num_replicates,
        "seed": seed,
        "n_spectra": int(n_spectra),
        "dataset": dataset,
        "species": species,
        "model_order": model_order,
        "metric_order": list(RACE_METRICS),
        "replicate_keys": list(replicates),
        "resampling_unit": resampling_unit,
        "caches": {model: metadata for model, (_arrays, metadata) in caches.items()},
    }
    output_prefix = Path(output_prefix)
    _atomic_outputs(output_prefix, summary, replicates, provenance)
    return validate_outputs(output_prefix)


def bootstrap_pooled_group(  # noqa: PLR0913 - pooled identity needs every axis named
    cache_paths: list[Path],
    output_prefix: Path,
    *,
    regime: str,
    species_order: Sequence[str],
    num_replicates: int,
    seed: int,
    chunk_size: int = 32,
    resampling_unit: str = "backbone",
) -> pd.DataFrame:
    """Bootstrap one spectrum-pooled group spanning several species.

    The species caches are concatenated in ``species_order`` into a single
    sample, so a replicate resamples spectra across the whole pool and each
    species contributes in proportion to its spectrum count. ``fdr_recall``
    therefore uses one global confidence ranking over the pooled cell rather
    than a per-species ranking.

    Parameters
    ----------
    cache_paths : list[pathlib.Path]
        Per-model, per-species caches covering every model in every species.
    output_prefix : pathlib.Path
        Bundle prefix receiving the ``.csv``, ``.npz``, and ``.json`` outputs.
    regime : str
        Pooled-group label written to the bundle's ``species`` field.
    species_order : collections.abc.Sequence[str]
        Concatenation order; must match the supplied caches exactly.
    num_replicates : int
        Bootstrap replicate count.
    seed : int
        Seed for the shared multinomial draw stream.
    chunk_size : int, optional
        Replicates drawn per chunk. Defaults to 32.

    Returns
    -------
    pandas.DataFrame
        The validated pooled summary, one row per model and metric.

    Raises
    ------
    ValueError
        If the caches span several datasets, do not cover ``species_order``
        exactly, disagree on a species' target row order, or give one model
        confidence in some species but not others.
    """
    keyed = _load_model_caches(cache_paths, output_prefix)
    species_list = list(species_order)
    if len(set(species_list)) != len(species_list):
        raise ValueError("species_order contains duplicates")

    datasets = {str(metadata["dataset"]) for _arrays, metadata in keyed.values()}
    if len(datasets) != 1:
        raise ValueError(f"pooled caches span several datasets: {sorted(datasets)}")
    dataset = datasets.pop()

    supplied_species = {species for _model, species in keyed}
    if supplied_species != set(species_list):
        raise ValueError(f"pooled caches cover {sorted(supplied_species)} but species_order is {sorted(species_list)}")
    models = sorted({model for model, _species in keyed})
    incomplete = {model: sorted(set(species_list) - {s for m, s in keyed if m == model}) for model in models}
    incomplete = {model: missing for model, missing in incomplete.items() if missing}
    if incomplete:
        raise ValueError(f"pooled group is not rectangular; missing species per model: {incomplete}")

    species_sizes: list[int] = []
    for species in species_list:
        alignment = {
            (metadata["n_spectra"], metadata["target_row_sha256"])
            for (_model, cache_species), (_arrays, metadata) in keyed.items()
            if cache_species == species
        }
        if len(alignment) != 1:
            raise ValueError(f"cache alignment: models do not share one target row order for {species}")
        species_sizes.append(int(alignment.pop()[0]))

    caches: dict[str, tuple[dict[str, np.ndarray], dict[str, object]]] = {}
    for model in models:
        parts = [keyed[(model, species)] for species in species_list]
        has_confidence = {"confidence" in arrays for arrays, _metadata in parts}
        if len(has_confidence) != 1:
            raise ValueError(f"{model} has peptide confidence in some pooled species but not others")
        names = set(parts[0][0]).intersection(*(set(arrays) for arrays, _metadata in parts[1:]))
        pooled_arrays = {name: np.concatenate([arrays[name] for arrays, _metadata in parts]) for name in sorted(names)}
        caches[model] = (
            pooled_arrays,
            {
                "model": model,
                "dataset": dataset,
                "species": regime,
                "confidence_available": has_confidence.pop(),
                "members": [metadata for _arrays, metadata in parts],
            },
        )

    n_spectra = sum(species_sizes)
    summary, replicates, model_order = _bootstrap_replicates(
        caches,
        dataset=dataset,
        species=regime,
        n_spectra=n_spectra,
        num_replicates=num_replicates,
        seed=seed,
        chunk_size=chunk_size,
        resampling_unit=resampling_unit,
    )
    provenance = {
        "num_replicates": num_replicates,
        "seed": seed,
        "n_spectra": n_spectra,
        "dataset": dataset,
        "species": regime,
        "pooled": True,
        "species_order": species_list,
        "species_n_spectra": dict(zip(species_list, species_sizes, strict=True)),
        "model_order": model_order,
        "metric_order": list(RACE_METRICS),
        "replicate_keys": list(replicates),
        "resampling_unit": resampling_unit,
        "caches": {model: metadata for model, (_arrays, metadata) in caches.items()},
    }
    output_prefix = Path(output_prefix)
    _atomic_outputs(output_prefix, summary, replicates, provenance)
    return validate_outputs(output_prefix)


def bootstrap_macro_group(  # noqa: C901, PLR0913 - paired overlapping-stratum resampling
    cache_paths: list[Path],
    output_prefix: Path,
    *,
    replicates: int = 2000,
    seed: int = 42,
    fdr: float = 0.05,
    resampling_unit: str = "backbone",
) -> pd.DataFrame:
    """Equal-stratum macro bootstrap with one shared reference-backbone stream.

    A backbone appearing in several strata receives the SAME multiplicity in
    each. Empty resampled strata make a draw undefined, never silently absent
    from the macro denominator. Spectrum resampling is a conditional diagnostic.
    """
    keyed = _load_model_caches(cache_paths, output_prefix)
    datasets = {str(meta["dataset"]) for _, meta in keyed.values()}
    if len(datasets) != 1:
        raise ValueError("macro caches must belong to one dataset")
    dataset = datasets.pop()
    species = sorted({species for _, species in keyed})
    models = sorted({model for model, _ in keyed})
    if set(keyed) != {(model, stratum) for model in models for stratum in species}:
        raise ValueError("macro model cohorts differ across strata")
    references = []
    for stratum in species:
        members = [keyed[(model, stratum)] for model in models]
        alignment = {(meta["n_spectra"], meta["target_row_sha256"]) for _, meta in members}
        reference = members[0][0]["backbone_id"]
        if len(alignment) != 1 or any(not np.array_equal(arrays["backbone_id"], reference) for arrays, _ in members):
            raise ValueError(f"macro reference alignment differs across models for {stratum}")
        references.append(reference)
    all_backbones = np.concatenate(references)
    inverse, _, n_units = _cluster_layout(all_backbones, resampling_unit)
    offsets = np.cumsum([0, *map(len, references)])
    memberships = [inverse[left:right] for left, right in pairwise(offsets)]
    orders = {
        key: np.argsort(-arrays["confidence"], kind="stable")
        for key, (arrays, _) in keyed.items()
        if "confidence" in arrays and publishes_fdr(model_name=key[0])
    }

    def reduce_part(model: str, stratum: str, weights: np.ndarray) -> dict[str, float]:
        arrays = keyed[(model, stratum)][0]
        values = _reduce(
            arrays, weights, orders.get((model, stratum)), include_fdr=publishes_fdr(model_name=model), fdr=fdr
        )
        return values if weights.sum() else {metric: float("nan") for metric in values}

    points, balanced = {}, {}
    for model in models:
        direct_parts, balanced_parts = [], []
        for stratum, reference in zip(species, references, strict=True):
            _, weights, _ = _cluster_layout(reference, resampling_unit)
            direct_parts.append(reduce_part(model, stratum, np.ones(len(reference))))
            balanced_parts.append(reduce_part(model, stratum, weights))
        if any(set(part) != set(direct_parts[0]) for part in direct_parts):
            raise ValueError(f"macro endpoint cohorts differ across strata for {model}")
        points[model] = {metric: float(np.mean([part[metric] for part in direct_parts])) for metric in direct_parts[0]}
        balanced[model] = {
            metric: float(np.mean([part[metric] for part in balanced_parts])) for metric in direct_parts[0]
        }
    draws = {f"{model}__{metric}": np.empty(replicates) for model in models for metric in points[model]}
    index = 0
    for chunk in _weight_chunks(n_units, replicates, seed, 32):
        for cluster_weights in chunk:
            for model in models:
                parts = [
                    reduce_part(model, stratum, cluster_weights[membership])
                    for stratum, membership in zip(species, memberships, strict=True)
                ]
                for metric in points[model]:
                    draws[f"{model}__{metric}"][index] = np.mean([part[metric] for part in parts])
            index += 1
    min_units = min(len(np.unique(ref)) if resampling_unit == "backbone" else len(ref) for ref in references)
    rows = [
        _summary_row(
            model,
            dataset,
            "macro",
            metric,
            point,
            balanced[model][metric],
            draws[f"{model}__{metric}"],
            n_spectra=len(all_backbones),
            n_backbones=len(np.unique(all_backbones)),
            n_units=min_units,
            num_replicates=replicates,
            seed=seed,
            resampling_unit=resampling_unit,
            estimand="equal_stratum_mean_of_spectrum_weighted_metrics",
        )
        for model in models
        for metric, point in points[model].items()
    ]
    provenance = {
        "macro": True,
        "dataset": dataset,
        "species": "macro",
        "species_order": species,
        "aggregation": "equal_stratum_macro",
        "num_replicates": replicates,
        "seed": seed,
        "fdr": fdr,
        "n_spectra": len(all_backbones),
        "resampling_unit": resampling_unit,
        "model_order": models,
        "metric_order": list(RACE_METRICS),
        "replicate_keys": list(draws),
        "caches": {model: {"members": [keyed[(model, stratum)][1] for stratum in species]} for model in models},
    }
    output_prefix = Path(output_prefix)
    _atomic_outputs(output_prefix, pd.DataFrame(rows), draws, provenance)
    return validate_outputs(output_prefix)


def _manifest_record(path: Path, task_id: int) -> dict[str, str]:
    """Read one zero-based CSV manifest row."""
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not 0 <= task_id < len(rows):
        raise ValueError(f"manifest task {task_id} is outside the {len(rows)} rows in {path}")
    return rows[task_id]


def bootstrap_registered_group(  # noqa: PLR0913
    group_manifest: Path,
    model_manifest: Path,
    task_id: int,
    output_root: Path,
    *,
    num_replicates: int = 5000,
    seed: int = 42,
    chunk_size: int = 32,
    resampling_unit: str = "backbone",
) -> pd.DataFrame:
    """Bootstrap one manifest-selected dataset/species group.

    Parameters
    ----------
    group_manifest : pathlib.Path
        CSV with one dataset/species pair and its expected comma-delimited
        model roster per zero-based task row.
    model_manifest : pathlib.Path
        CSV mapping model/dataset/species rows to cache ``output_path`` values.
    task_id : int
        Zero-based row selected from ``group_manifest``.
    output_root : pathlib.Path
        Root receiving ``<dataset>/<species>/bootstrap`` bundles.
    num_replicates, seed, chunk_size : int
        Shared-draw bootstrap settings forwarded to :func:`bootstrap_group`.
    resampling_unit : {"backbone", "spectrum"}
        Backbone clusters by default; spectrum mode is a conditional diagnostic.

    Returns
    -------
    pandas.DataFrame
        Validated summary rows for the selected group.
    """
    group = _manifest_record(group_manifest, task_id)
    with Path(model_manifest).open(newline="") as handle:
        model_rows = [
            row
            for row in csv.DictReader(handle)
            if row["dataset"] == group["dataset"] and row["species"] == group["species"]
        ]
    actual_models = [row["model"] for row in model_rows]
    expected_models = group["models"].split(",")
    if len(actual_models) != len(set(actual_models)):
        raise ValueError(f"duplicate model rows for {group['dataset']}/{group['species']}")
    if set(actual_models) != set(expected_models):
        raise ValueError(
            f"model cache coverage differs for {group['dataset']}/{group['species']}: "
            f"{sorted(actual_models)} != {sorted(expected_models)}"
        )
    caches = [Path(row["output_path"]) for row in model_rows]
    if not caches:
        raise ValueError(f"no model caches for {group['dataset']}/{group['species']}")
    missing = [path for path in caches if not path.is_file() or not path.with_suffix(".json").is_file()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} model caches; first: {missing[0]}")
    output_prefix = Path(output_root) / group["dataset"] / group["species"] / "bootstrap"
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    return bootstrap_group(
        caches,
        output_prefix,
        num_replicates=num_replicates,
        seed=seed,
        chunk_size=chunk_size,
        resampling_unit=resampling_unit,
    )


app = typer.Typer(no_args_is_help=True)


@app.command("build-cache")
def build_cache_command(  # noqa: PLR0913
    prediction_path: Path,
    target_mgf: Path,
    output_path: Path,
    model: str,
    dataset: str,
    species: str,
    model_kind: str | None = None,
    score_sub: str | None = None,
    prediction_column: str | None = None,
    accept_malformed_pyroglu: bool = False,  # noqa: FBT001, FBT002
    alphabet_contract: Path | None = None,
    target_hdf: Path | None = None,
    reference_repair: Path | None = None,
) -> None:
    """Build one simple aligned model cache."""
    build_cache(
        prediction_path,
        target_mgf,
        output_path,
        model=model,
        dataset=dataset,
        species=species,
        model_kind=model_kind,
        score_sub=score_sub,
        prediction_column=prediction_column,
        accept_malformed_pyroglu=accept_malformed_pyroglu,
        alphabet_contract=alphabet_contract,
        target_hdf=target_hdf,
        reference_repair=reference_repair,
    )
    typer.echo(output_path)


@app.command("build-registered-cache")
def build_registered_cache_command(
    model_name: str,
    cell_key: str,
    species: str,
    runtag: str = DEFAULT_RUNTAG,
) -> None:
    """Build one cache from canonical registry paths and scoring settings."""
    models = load_models(CFG / "models.yaml")
    cells = load_datasets(CFG / "datasets.yaml")
    if model_name not in models:
        raise typer.BadParameter(f"unknown model: {model_name}")
    if cell_key not in cells:
        raise typer.BadParameter(f"unknown cell: {cell_key}")
    output = build_registered_cache(
        models[model_name],
        cells[cell_key],
        bench_root(runtag),
        normalize_species(species),
    )
    typer.echo(output)


@app.command("build-registered-cache-group")
def build_registered_cache_group_command(
    group_manifest: Path,
    task_id: int,
    runtag: str = DEFAULT_RUNTAG,
) -> None:
    """Build one manifest-selected dataset/species cache group."""
    group = _manifest_record(group_manifest, task_id)
    models = load_models(CFG / "models.yaml")
    cells = load_datasets(CFG / "datasets.yaml")
    if group["dataset"] not in cells:
        raise typer.BadParameter(f"unknown cell: {group['dataset']}")
    model_names = group["models"].split(",")
    unknown_models = sorted(set(model_names).difference(models))
    if unknown_models:
        raise typer.BadParameter(f"unknown models: {unknown_models}")
    outputs = build_registered_cache_group(
        [models[name] for name in model_names],
        cells[group["dataset"]],
        bench_root(runtag),
        normalize_species(group["species"]),
    )
    typer.echo(f"{group['dataset']}/{group['species']}: {len(outputs)} caches")


@app.command("run")
def run_command(  # noqa: PLR0913 - explicit CLI options
    output_prefix: Path,
    cache: list[Path] = typer.Option(..., "--cache"),
    num_replicates: int = 5000,
    seed: int = 42,
    chunk_size: int = 32,
    resampling_unit: str = "backbone",
) -> None:
    """Run a paired backbone bootstrap (spectrum mode is conditional diagnostic)."""
    summary = bootstrap_group(
        cache,
        output_prefix,
        num_replicates=num_replicates,
        seed=seed,
        chunk_size=chunk_size,
        resampling_unit=resampling_unit,
    )
    typer.echo(f"{output_prefix}: {len(summary)} summary rows")


@app.command("run-registered-group")
def run_registered_group_command(  # noqa: PLR0913
    group_manifest: Path,
    model_manifest: Path,
    task_id: int,
    output_root: Path,
    num_replicates: int = 5000,
    seed: int = 42,
    chunk_size: int = 32,
    resampling_unit: str = "backbone",
) -> None:
    """Run one group selected from tracked cache manifests."""
    summary = bootstrap_registered_group(
        group_manifest,
        model_manifest,
        task_id,
        output_root,
        num_replicates=num_replicates,
        seed=seed,
        chunk_size=chunk_size,
        resampling_unit=resampling_unit,
    )
    typer.echo(f"{group_manifest}:{task_id}: {len(summary)} summary rows")


@app.command("run-pooled")
def run_pooled_command(  # noqa: PLR0913 - pooled identity needs every axis named
    output_prefix: Path,
    regime: str,
    species: list[str] = typer.Option(..., "--species"),
    cache: list[Path] = typer.Option(..., "--cache"),
    num_replicates: int = 5000,
    seed: int = 42,
    chunk_size: int = 32,
    resampling_unit: str = "backbone",
) -> None:
    """Run a paired cluster bootstrap over several spectrum-pooled species."""
    summary = bootstrap_pooled_group(
        cache,
        output_prefix,
        regime=regime,
        species_order=species,
        num_replicates=num_replicates,
        seed=seed,
        chunk_size=chunk_size,
        resampling_unit=resampling_unit,
    )
    typer.echo(f"{output_prefix}: {len(summary)} summary rows")


@app.command("run-macro")
def run_macro_command(  # noqa: PLR0913 - explicit CLI options
    output_prefix: Path = typer.Option(..., "--output-prefix"),
    cache_path: list[Path] = typer.Option(..., "--cache-path"),
    replicates: int = 2000,
    seed: int = 42,
    fdr: float = 0.05,
    resampling_unit: str = "backbone",
) -> None:
    """Run an equal-stratum macro with shared backbone weights across strata."""
    summary = bootstrap_macro_group(
        cache_path, output_prefix, replicates=replicates, seed=seed, fdr=fdr, resampling_unit=resampling_unit
    )
    typer.echo(f"{output_prefix}: {len(summary)} summary rows")


if __name__ == "__main__":
    app()
