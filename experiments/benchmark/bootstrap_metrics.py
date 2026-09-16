"""Vanilla spectrum bootstrap for saved benchmark predictions."""

import csv
import hashlib
import json
import os
from collections.abc import Callable, Iterator, Sequence
from functools import partial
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
from experiments.benchmark.registry import DEFAULT_RUNTAG, DatasetCell, ModelSpec, load_datasets, load_models
from experiments.benchmark.score import hdf_keeps_all_spectra, scoring_implementation_identity
from experiments.benchmark.score_alphanovo_subset import load_alphabet_contract, prepare_alphanovo_pair
from experiments.benchmark.staging import bench_root, normalize_species, prediction_dir, temporary_sibling
from external_model_evals._common import publishes_fdr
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
)

RACE_METRICS = ("pep_recall", "pep_precision", "aa_recall", "aa_precision", "fdr_recall")
_REQUIRED_ARRAYS = {"pep_match", "pred_nonempty", "aa_matches", "aa_predicted", "aa_target"}
CACHE_SCHEMA_VERSION = 6
CFG = Path("experiments/benchmark/config")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _token_rows(alphabet: Alphabet, sequences: object) -> list[list[int]]:
    if isinstance(sequences, torch.Tensor) and sequences.ndim == 2:
        rows = sequences
    else:
        rows = (torch.as_tensor(row).reshape(-1) for row in sequences)
    special_indices = alphabet.special_indices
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
    }
    if confidence is not None:
        values = confidence.detach().cpu().numpy().astype(np.float64, copy=True)
        if values.shape != (len(target_rows),):
            raise ValueError("confidence must have one value per spectrum")
        arrays["confidence"] = values
    return arrays


def _write_cache(path: Path, arrays: dict[str, np.ndarray], metadata: dict[str, object]) -> None:
    npz_tmp = temporary_sibling(path)
    json_path = path.with_suffix(".json")
    json_tmp = temporary_sibling(json_path)
    try:
        with npz_tmp.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        cache_metadata = {**metadata, "cache_npz_sha256": _sha256(npz_tmp)}
        json_tmp.write_text(json.dumps(cache_metadata, indent=2, sort_keys=True) + "\n")
        os.replace(npz_tmp, path)
        os.replace(json_tmp, json_path)
    finally:
        npz_tmp.unlink(missing_ok=True)
        json_tmp.unlink(missing_ok=True)


def _validate_cache_input(
    metadata: dict[str, object],
    label: str,
    path_field: str,
    digest_field: str,
    *,
    required: bool,
) -> None:
    recorded_path = metadata[path_field]
    recorded_digest = metadata[digest_field]
    if recorded_path is None or recorded_digest is None:
        if recorded_path is not None or recorded_digest is not None:
            raise ValueError(f"cache {label} input path and digest must either both be set or both be null")
        if required:
            raise ValueError(f"cache is missing required {label} input provenance")
        return
    if not isinstance(recorded_path, str) or not Path(recorded_path).is_absolute():
        raise ValueError(f"cache {label} input path is not an absolute path")
    path = Path(recorded_path)
    if not path.is_file():
        raise ValueError(f"cache {label} input is missing after cache build: {path}")
    if not isinstance(recorded_digest, str) or _sha256(path) != recorded_digest:
        raise ValueError(f"cache {label} input changed after cache build: {path}")


def _load_cache(path: Path) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    metadata = json.loads(path.with_suffix(".json").read_text())
    if metadata.get("cache_npz_sha256") != _sha256(path):
        raise ValueError("cache NPZ digest does not match its metadata")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if not _REQUIRED_ARRAYS.issubset(arrays):
        raise ValueError(f"cache is missing arrays: {sorted(_REQUIRED_ARRAYS.difference(arrays))}")
    lengths = {len(values) for values in arrays.values()}
    if len(lengths) != 1 or lengths.pop() != metadata.get("n_spectra"):
        raise ValueError("cache row count does not match its metadata")
    required_metadata = {
        "cache_schema_version",
        "model_kind",
        "model",
        "dataset",
        "species",
        "n_spectra",
        "prediction_sha256",
        "prediction_path",
        "target_sha256",
        "target_mgf_path",
        "target_hdf_sha256",
        "target_hdf_path",
        "alphabet_contract_sha256",
        "alphabet_contract_path",
        "target_row_sha256",
        "confidence_available",
        "cache_npz_sha256",
        "scoring_implementation_sha256",
    }
    if not required_metadata.issubset(metadata):
        raise ValueError(f"cache metadata is missing: {sorted(required_metadata.difference(metadata))}")
    if metadata["cache_schema_version"] != CACHE_SCHEMA_VERSION:
        raise ValueError(f"cache schema version {metadata['cache_schema_version']} != required {CACHE_SCHEMA_VERSION}")
    if metadata["scoring_implementation_sha256"] != scoring_implementation_identity():
        raise ValueError("cache scoring implementation is stale")
    model_kind = metadata["model_kind"]
    if model_kind not in {"alphanovo", "competitor"}:
        raise ValueError(f"cache has invalid model_kind: {model_kind!r}")
    _validate_cache_input(metadata, "prediction", "prediction_path", "prediction_sha256", required=True)
    _validate_cache_input(metadata, "target MGF", "target_mgf_path", "target_sha256", required=True)
    _validate_cache_input(
        metadata,
        "target HDF",
        "target_hdf_path",
        "target_hdf_sha256",
        required=model_kind == "alphanovo",
    )
    _validate_cache_input(
        metadata,
        "alphabet contract",
        "alphabet_contract_path",
        "alphabet_contract_sha256",
        required=model_kind == "alphanovo",
    )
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
    prepared: PreparedGroundTruth | None = None,
) -> None:
    """Build one aligned per-spectrum statistics cache."""
    prediction_path = Path(prediction_path)
    target_mgf = Path(target_mgf)
    target_hdf = Path(target_hdf) if target_hdf is not None else None
    output_path = Path(output_path)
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
        if kind == "alphanovo":
            assert target_hdf is not None
            prepared = prepare_hdf_ground_truth(target_hdf)
        else:
            prepared = prepare_ground_truth(
                str(target_mgf),
                accept_malformed_pyroglu=accept_malformed_pyroglu,
                target_hdf=target_hdf,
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
        "prediction_sha256": _sha256(prediction_path),
        "target_mgf_path": str(target_mgf.resolve()),
        "target_sha256": _sha256(target_mgf),
        "target_row_sha256": target_row_sha256,
        "confidence_available": confidence is not None,
        "alphabet_contract_path": str(Path(alphabet_contract).resolve()) if alphabet_contract is not None else None,
        "alphabet_contract_sha256": _sha256(Path(alphabet_contract)) if alphabet_contract is not None else None,
        "target_hdf_path": str(target_hdf.resolve()) if target_hdf is not None else None,
        "target_hdf_sha256": _sha256(target_hdf) if target_hdf is not None else None,
        "scoring_implementation_sha256": scoring_implementation_identity(),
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
        "pep_recall": matched_peptides / total,
        "pep_precision": 1.0 if predicted_peptides == 0 else matched_peptides / predicted_peptides,
        "aa_recall": matched_aa / target_aa if target_aa else float("nan"),
        "aa_precision": 1.0 if predicted_peptides == 0 else matched_aa / predicted_aa,
    }
    if include_fdr and "confidence" in arrays:
        values["fdr_recall"] = _fdr_recall(arrays, weights, order=order, denominator=total)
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
            "summary_csv_sha256": _sha256(temporary["csv"]),
            "replicates_npz_sha256": _sha256(temporary["npz"]),
        }
        temporary["json"].write_text(json.dumps(output_metadata, indent=2, sort_keys=True) + "\n")
        for name, path in paths.items():
            os.replace(temporary[name], path)
    finally:
        for path in temporary.values():
            path.unlink(missing_ok=True)


def validate_outputs(output_prefix: Path) -> pd.DataFrame:
    """Validate and load one bootstrap output bundle."""
    csv_path = output_prefix.with_suffix(".csv")
    npz_path = output_prefix.with_suffix(".npz")
    metadata = json.loads(output_prefix.with_suffix(".json").read_text())
    if metadata.get("summary_csv_sha256") != _sha256(csv_path):
        raise ValueError("bootstrap CSV digest does not match provenance")
    if metadata.get("replicates_npz_sha256") != _sha256(npz_path):
        raise ValueError("bootstrap NPZ digest does not match provenance")
    summary = pd.read_csv(csv_path)
    required = {
        "model",
        "dataset",
        "species",
        "metric",
        "point",
        "bootstrap_mean",
        "bootstrap_std",
        "ci_low",
        "ci_high",
        "num_replicates",
        "n_spectra",
        "seed",
    }
    if not required.issubset(summary.columns):
        raise ValueError(f"bootstrap summary is missing columns: {sorted(required.difference(summary.columns))}")
    numeric = summary[list(required.difference({"model", "dataset", "species", "metric"}))].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("bootstrap summary contains non-finite values")
    with np.load(npz_path, allow_pickle=False) as archive:
        if archive.files != metadata.get("replicate_keys"):
            raise ValueError("bootstrap NPZ keys do not match provenance")
        if any(archive[key].shape != (metadata["num_replicates"],) for key in archive.files):
            raise ValueError("bootstrap NPZ replicate count does not match provenance")
        if any(not np.isfinite(archive[key]).all() for key in archive.files):
            raise ValueError("bootstrap NPZ contains non-finite values")
    return summary


def _load_model_caches(
    cache_paths: list[Path],
) -> dict[tuple[str, str], tuple[dict[str, np.ndarray], dict[str, object]]]:
    if not cache_paths:
        raise ValueError("cache_paths cannot be empty")
    caches: dict[tuple[str, str], tuple[dict[str, np.ndarray], dict[str, object]]] = {}
    for path in map(Path, cache_paths):
        arrays, metadata = _load_cache(path)
        key = (str(metadata["model"]), str(metadata["species"]))
        if key in caches:
            raise ValueError(f"duplicate model cache: {key[0]} / {key[1]}")
        caches[key] = arrays, {**metadata, "cache_path": str(path.resolve())}
    return caches


def _bootstrap_replicates(  # noqa: PLR0913 - one draw stream needs every axis named
    caches: dict[str, tuple[dict[str, np.ndarray], dict[str, object]]],
    *,
    dataset: str,
    species: str,
    n_spectra: int,
    num_replicates: int,
    seed: int,
    chunk_size: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], list[str]]:
    """Draw one shared spectrum-resampling stream and reduce every model on it.

    One stream serves the whole group, so replicate ``i`` weights the same
    spectra for every model. That pairing is what makes between-model
    differences readable straight off the stored replicate arrays, and it holds
    only because exact-N weights give all models a common denominator; see
    :func:`_weight_chunks`.
    """
    include_fdr = {model: publishes_fdr(model_name=model) for model in caches}
    # Hoisted out of the replicate loop: multiplicity weights never reorder rows, so
    # one sort per model serves all ``num_replicates`` FDR sweeps.
    orders = {
        model: np.argsort(-arrays["confidence"], kind="stable")
        for model, (arrays, _) in caches.items()
        if "confidence" in arrays and include_fdr[model]
    }
    # The direct point estimate is the degenerate all-ones draw, so it shares the
    # replicate kernel exactly and the two cannot drift apart.
    points = {
        model: _reduce(
            arrays,
            np.ones(n_spectra, dtype=np.int64),
            orders.get(model),
            include_fdr=include_fdr[model],
        )
        for model, (arrays, _) in caches.items()
    }
    replicates = {
        f"{model}__{metric}": np.empty(num_replicates, dtype=np.float64)
        for model, values in points.items()
        for metric in values
    }

    replicate_index = 0
    for chunk in _weight_chunks(n_spectra, num_replicates, seed, chunk_size):
        for weights in chunk:
            for model, (arrays, _metadata) in caches.items():
                values = _reduce(
                    arrays,
                    weights,
                    orders.get(model),
                    include_fdr=include_fdr[model],
                )
                if not np.isfinite(np.fromiter(values.values(), dtype=float)).all():
                    raise ValueError(f"non-finite bootstrap metric for {model} at replicate {replicate_index}")
                for metric, value in values.items():
                    replicates[f"{model}__{metric}"][replicate_index] = value
            replicate_index += 1

    rows = []
    for model, values in points.items():
        for metric, point in values.items():
            samples = replicates[f"{model}__{metric}"]
            rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "species": species,
                    "metric": metric,
                    "point": point,
                    "bootstrap_mean": float(samples.mean()),
                    "bootstrap_std": float(samples.std(ddof=1)),
                    "ci_low": float(np.quantile(samples, 0.025)),
                    "ci_high": float(np.quantile(samples, 0.975)),
                    "num_replicates": num_replicates,
                    "n_spectra": n_spectra,
                    "seed": seed,
                }
            )
    return pd.DataFrame(rows), replicates, list(caches)


def _cache_provenance(metadata: dict[str, object]) -> dict[str, object]:
    cache_path = Path(str(metadata["cache_path"]))
    return {
        **metadata,
        "cache_sha256": _sha256(cache_path),
        "cache_metadata_sha256": _sha256(cache_path.with_suffix(".json")),
    }


def bootstrap_group(
    cache_paths: list[Path],
    output_prefix: Path,
    *,
    num_replicates: int,
    seed: int,
    chunk_size: int = 32,
) -> pd.DataFrame:
    """Bootstrap one aligned dataset-by-species model group."""
    keyed = _load_model_caches(cache_paths)
    caches = {model: value for (model, _species), value in keyed.items()}
    if len(caches) != len(keyed):
        raise ValueError("bootstrap_group expects exactly one species; use bootstrap_pooled_group to pool species")

    alignment = {
        (
            metadata["dataset"],
            metadata["species"],
            metadata["n_spectra"],
            metadata["target_sha256"],
            metadata["target_row_sha256"],
        )
        for _arrays, metadata in caches.values()
    }
    if len(alignment) != 1:
        raise ValueError("cache alignment: models do not share one target row order")
    dataset, species, n_spectra, _target_hash, _row_hash_value = alignment.pop()

    summary, replicates, model_order = _bootstrap_replicates(
        caches,
        dataset=str(dataset),
        species=str(species),
        n_spectra=int(n_spectra),
        num_replicates=num_replicates,
        seed=seed,
        chunk_size=chunk_size,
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
        "bootstrap_module_sha256": _sha256(Path(__file__)),
        "caches": {model: _cache_provenance(metadata) for model, (_arrays, metadata) in caches.items()},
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
    keyed = _load_model_caches(cache_paths)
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
            (metadata["n_spectra"], metadata["target_sha256"], metadata["target_row_sha256"])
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
                "members": [_cache_provenance(metadata) for _arrays, metadata in parts],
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
        "bootstrap_module_sha256": _sha256(Path(__file__)),
        "caches": {model: metadata for model, (_arrays, metadata) in caches.items()},
    }
    output_prefix = Path(output_prefix)
    _atomic_outputs(output_prefix, summary, replicates, provenance)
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
def run_command(
    output_prefix: Path,
    cache: list[Path] = typer.Option(..., "--cache"),
    num_replicates: int = 5000,
    seed: int = 42,
    chunk_size: int = 32,
) -> None:
    """Run one shared-draw spectrum bootstrap group."""
    summary = bootstrap_group(
        cache,
        output_prefix,
        num_replicates=num_replicates,
        seed=seed,
        chunk_size=chunk_size,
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
) -> None:
    """Run one shared-draw spectrum bootstrap over several pooled species."""
    summary = bootstrap_pooled_group(
        cache,
        output_prefix,
        regime=regime,
        species_order=species,
        num_replicates=num_replicates,
        seed=seed,
        chunk_size=chunk_size,
    )
    typer.echo(f"{output_prefix}: {len(summary)} summary rows")


if __name__ == "__main__":
    app()
