"""End-to-end episodic test-time optimization workflow."""

import json
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401
from alphanovo.fasta import FastaIndex, PeptideQuery
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.run_adapter import RunAdapter
from alphanovo.runtime import ModelController
from alphanovo.tokenizers import Alphabet, BatchConverter
from alphanovo.tto.fragments import annotate_projected_spectrum
from alphanovo.tto.matching import project_modifications, validate_projected_label
from alphanovo.tto.metrics import partition_metrics
from alphanovo.tto.optimization import AdaptationConfig, adapt_run
from alphanovo.tto.support import SupportCandidate, select_support
from alphanovo.utils.data import Results
from alphanovo.utils.prediction_speclib_writer import enrich_predictions_as_speclib, export_predictions_as_speclib


def _json_dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


@contextmanager
def _log_sink(log_path: Path) -> Iterator[None]:
    """Attach a per-run loguru file sink and remove it on exit.

    The sink is scoped so repeated ``run_workflow`` calls in one process (for
    example a sweep) neither accumulate handlers nor bleed one run's log lines
    into another run's file.
    """
    handler = logger.add(log_path)
    try:
        yield
    finally:
        logger.remove(handler)


def _to_device(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


@dataclass
class InferencePass:
    """Token and artifact representations retained from one inference pass."""

    rows: list[dict]
    predictions: dict[int, torch.Tensor]
    targets: dict[int, torch.Tensor]
    spectrum_batches: dict[int, dict]


@dataclass
class PreparedRun:
    """Configuration-independent state prepared once for a TTO run."""

    config: DictConfig
    controller: ModelController
    model: AlphaNovo
    loader: Iterable[dict]
    baseline: InferencePass
    candidates: list[SupportCandidate]
    support: list[SupportCandidate]
    adaptation_examples: list[dict]
    match_artifact: list[dict]
    ground_truth_available: bool
    fasta_index: FastaIndex
    baseline_bags: dict[int, str]


_PREDICTION_SPECLIB_COLUMNS = {
    "spec_idx",
    "sequence",
    "mods",
    "mod_sites",
    "score",
    "sequence_with_bags",
    "charge",
    "precursor_mz",
    "flat_frag_start_idx",
    "flat_frag_stop_idx",
}


def _require_one_run_input(hdf: Path | None, prediction_speclib: Path | None) -> tuple[Path, bool]:
    supplied = [path for path in (hdf, prediction_speclib) if path is not None]
    if len(supplied) != 1:
        raise ValueError("Provide exactly one of hdf or prediction_speclib.")
    input_path = supplied[0]
    if input_path.suffix.lower() != ".hdf" or not input_path.is_file():
        raise ValueError("TTO requires exactly one existing HDF file; Arrow and streaming inputs are unsupported.")
    return input_path, prediction_speclib is not None


def _read_prediction_speclib_table(path: Path) -> tuple[pd.DataFrame, int]:
    with h5py.File(path, "r") as hdf:
        precursor_group = hdf.get("library/precursor_df")
        fragment_group = hdf.get("library/fragment_df")
        if precursor_group is None or fragment_group is None:
            raise ValueError("Prediction SpecLib must contain library/precursor_df and library/fragment_df groups.")
        if not isinstance(precursor_group, h5py.Group) or not isinstance(fragment_group, h5py.Group):
            raise TypeError("Prediction SpecLib precursor_df and fragment_df entries must be HDF groups.")
        available = set(precursor_group.keys())
        missing = sorted(_PREDICTION_SPECLIB_COLUMNS - available)
        if missing:
            raise ValueError(f"Prediction SpecLib is missing required precursor columns: {missing}")
        fragment_mz = fragment_group.get("mz")
        if fragment_mz is None:
            raise ValueError("Prediction SpecLib is missing library/fragment_df/mz.")
        if not isinstance(fragment_mz, h5py.Dataset):
            raise TypeError("Prediction SpecLib library/fragment_df/mz entry must be an HDF dataset.")
        table = pd.DataFrame({column: precursor_group[column][()] for column in _PREDICTION_SPECLIB_COLUMNS})
        return table, len(fragment_mz)


def _validated_prediction_speclib_table(table: pd.DataFrame, fragment_count: int) -> pd.DataFrame:
    missing = sorted(_PREDICTION_SPECLIB_COLUMNS - set(table.columns))
    if missing:
        raise ValueError(f"Prediction SpecLib is missing required precursor columns: {missing}")
    if table.empty:
        raise ValueError("Prediction SpecLib contains no precursors.")

    table = table[list(_PREDICTION_SPECLIB_COLUMNS)].copy()
    table["spec_idx"] = pd.to_numeric(table["spec_idx"], errors="raise").astype(int)
    if table["spec_idx"].duplicated().any():
        duplicates = sorted(table.loc[table["spec_idx"].duplicated(keep=False), "spec_idx"].unique().tolist())
        raise ValueError(f"Prediction SpecLib contains duplicate spec_idx values: {duplicates[:10]}")

    for column in ("sequence", "mods", "mod_sites", "sequence_with_bags"):
        table[column] = (
            table[column]
            .fillna("")
            .map(lambda value: value.decode("utf-8") if isinstance(value, bytes) else str(value))
        )
    if (table["sequence"].str.len() == 0).any():
        raise ValueError("Prediction SpecLib contains empty prediction sequences.")

    for column in ("score", "precursor_mz"):
        table[column] = pd.to_numeric(table[column], errors="raise")
        if not np.isfinite(table[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Prediction SpecLib column {column!r} contains non-finite values.")
    table["charge"] = pd.to_numeric(table["charge"], errors="raise").astype(int)
    if (table["charge"] <= 0).any():
        raise ValueError("Prediction SpecLib contains non-positive precursor charges.")

    starts = pd.to_numeric(table["flat_frag_start_idx"], errors="raise").astype(int)
    stops = pd.to_numeric(table["flat_frag_stop_idx"], errors="raise").astype(int)
    if (starts < 0).any() or (stops < starts).any() or (stops > fragment_count).any():
        raise ValueError("Prediction SpecLib contains invalid flat fragment index ranges.")
    return table


def _load_prediction_speclib_baseline(
    alphabet: Alphabet,
    path: Path,
    dataset: Any,
    *,
    score_override_path: Path | None = None,
) -> tuple[InferencePass, dict[int, str]]:
    """Load baseline predictions embedded in an exported prediction SpecLib."""
    dataset_speclib = dataset.speclib_flat
    if dataset_speclib is None:
        raise ValueError("Prediction SpecLib input did not load as a SpecLibFlat dataset.")
    raw_table, fragment_count = _read_prediction_speclib_table(path)
    if score_override_path is not None:
        score_table = pd.read_csv(score_override_path, usecols=["spec_idx", "score"])
        score_table["spec_idx"] = pd.to_numeric(score_table["spec_idx"], errors="raise").astype(int)
        score_table["score"] = pd.to_numeric(score_table["score"], errors="raise")
        if score_table["spec_idx"].duplicated().any():
            raise ValueError(f"Prediction score override contains duplicate spec_idx values: {score_override_path}")
        if not np.isfinite(score_table["score"].to_numpy(dtype=float)).all():
            raise ValueError(f"Prediction score override contains non-finite values: {score_override_path}")
        raw_spec_idxs = pd.to_numeric(raw_table["spec_idx"], errors="raise").astype(int)
        if set(raw_spec_idxs) != set(score_table["spec_idx"]):
            raise ValueError("Prediction score override spec_idx values do not match the prediction SpecLib.")
        score_by_spec_idx = score_table.set_index("spec_idx")["score"]
        raw_table["score"] = raw_spec_idxs.map(score_by_spec_idx)
    table = _validated_prediction_speclib_table(raw_table, fragment_count)
    dataset_spec_idxs = set(pd.to_numeric(dataset_speclib.precursor_df["spec_idx"], errors="raise").astype(int))
    stored_spec_idxs = set(table["spec_idx"])
    if stored_spec_idxs != dataset_spec_idxs:
        raise ValueError("Prediction metadata spec_idx values do not match the spectra loaded by the data module.")

    converter = BatchConverter(alphabet)
    _sequences, token_batch = converter(
        {
            "sequence": table["sequence"].tolist(),
            "mods": table["mods"].tolist(),
            "mod_sites": table["mod_sites"].tolist(),
        }
    )
    rows = [
        {
            "spec_idx": int(spec_idx),
            "sequence": sequence,
            "mods": mods,
            "mod_sites": mod_sites,
            "score": float(score),
        }
        for spec_idx, sequence, mods, mod_sites, score in table[
            ["spec_idx", "sequence", "mods", "mod_sites", "score"]
        ].itertuples(index=False, name=None)
    ]
    predictions = {
        int(spec_idx): tokens.clone() for spec_idx, tokens in zip(table["spec_idx"].tolist(), token_batch, strict=True)
    }
    bags = dict(
        zip(
            table["spec_idx"].tolist(),
            table["sequence_with_bags"].tolist(),
            strict=True,
        )
    )
    return InferencePass(rows, predictions, {}, {}), bags


def _decode_top_predictions(
    model: AlphaNovo,
    loader: Iterable[dict],
    adapter: RunAdapter | None,
    *,
    collect_targets: bool = False,
    collect_spectra: bool = True,
) -> InferencePass:
    rows: list[dict] = []
    prediction_tokens: dict[int, torch.Tensor] = {}
    target_tokens: dict[int, torch.Tensor] = {}
    spectrum_batches: dict[int, dict] = {}
    model.eval()
    with torch.inference_mode():
        for cpu_batch in loader:
            clean_batch = dict(cpu_batch)
            clean_batch["gt_tokens"] = None
            device_batch = _to_device(clean_batch, model.device)
            output = model.inference_step(device_batch, prediction_method=model.prediction_method, run_adapter=adapter)
            predictions = output.prediction.detach().cpu()
            confidences = output.conf.detach().cpu()
            if predictions.ndim == 2:
                predictions = predictions.unsqueeze(1)
                confidences = confidences.unsqueeze(1)
            for index, spec_idx_tensor in enumerate(cpu_batch["spec_idx"]):
                spec_idx = int(spec_idx_tensor)
                best = int(torch.argmax(confidences[index]))
                best_tokens = predictions[index, best].clone()
                prediction_tokens[spec_idx] = best_tokens
                sequence, mods, mod_sites = model.alphabet.tokens_to_mod_annotations(best_tokens)
                if collect_targets:
                    if cpu_batch["gt_tokens"] is None:
                        raise ValueError("Ground-truth tokens are required to compute TTO benchmark metrics.")
                    target_tokens[spec_idx] = cpu_batch["gt_tokens"][index].detach().cpu().clone()
                rows.append(
                    {
                        "spec_idx": spec_idx,
                        "sequence": sequence,
                        "mods": mods,
                        "mod_sites": mod_sites,
                        "score": float(confidences[index, best]),
                    }
                )
                if collect_spectra:
                    spectrum_batches[spec_idx] = {
                        key: value[index : index + 1].detach().cpu()
                        for key, value in cpu_batch.items()
                        if isinstance(value, torch.Tensor) and key != "gt_tokens"
                    }
    return InferencePass(rows, prediction_tokens, target_tokens, spectrum_batches)


def _build_adaptation_examples(
    support: list[SupportCandidate],
    dataset: Any,
    tolerance: float,
) -> list[dict]:
    """Create projected, fragment-annotated support items once per run."""
    precursor_df = dataset.speclib_flat.precursor_df
    dataset_indices = {int(spec_idx): index for index, spec_idx in enumerate(precursor_df["spec_idx"])}
    examples: list[dict] = []
    for candidate in support:
        item = dict(dataset[dataset_indices[candidate.spec_idx]])
        item["sequence"] = candidate.label.sequence
        item["mods"] = candidate.label.mods
        item["mod_sites"] = candidate.label.mod_sites
        annotation = annotate_projected_spectrum(
            item["mzs"],
            candidate.label.sequence,
            candidate.label.mods,
            candidate.label.mod_sites,
            precursor_charge=int(item["charge"]),
            mass_error_ppm=tolerance,
        )
        for name in ("fragment_types", "fragment_charges", "fragment_numbers"):
            item[name] = annotation[name]
        examples.append(item)
    return examples


def _build_adaptation_batches(
    model: AlphaNovo,
    support: list[SupportCandidate],
    examples: list[dict],
    collate_fn: Callable[[list[dict]], dict],
    batch_size: int,
) -> list[tuple[dict, torch.Tensor]]:
    """Collate prepared support examples according to one adaptation config."""
    if batch_size <= 0:
        raise ValueError(f"Adaptation batch_size must be positive, got {batch_size}.")

    return [
        (
            _to_device(collate_fn(examples[start : start + batch_size]), model.device),
            torch.tensor(
                [candidate.score for candidate in support[start : start + batch_size]],
                device=model.device,
            ),
        )
        for start in range(0, len(examples), batch_size)
    ]


def _resolve_config(checkpoint: Path, hdf: Path, overrides: list[str]) -> DictConfig:
    with initialize_config_dir(version_base="1.3", config_dir=str(here() / "config")):
        config = compose(config_name="inference", overrides=overrides)
    config.inference.model.checkpoint = str(checkpoint)
    config.inference.peak_path = str(hdf)
    config.data.dataset_type = "in_memory"
    configured_devices = config.compute.devices
    if (isinstance(configured_devices, int) and configured_devices != 1) or (
        isinstance(configured_devices, (list, tuple)) and len(configured_devices) != 1
    ):
        raise ValueError("TTO MVP supports exactly one accelerator process.")
    if int(config.compute.num_nodes) != 1:
        raise ValueError("TTO MVP supports exactly one node and one accelerator process.")
    config.compute.devices = 1
    config.compute.num_nodes = 1
    config.logs.csv.enable = False
    config.logs.tb.enable = False
    config.logs.wandb.enable = False
    config.logs.comet.enable = False
    return config


def _prepare_support(  # noqa: PLR0913
    baseline: InferencePass,
    bag_by_spec_idx: dict[int, str],
    dataset: Any,
    model: AlphaNovo,
    config: DictConfig,
    fasta_index: FastaIndex,
) -> tuple[list[SupportCandidate], list[SupportCandidate], list[dict]]:
    """Resolve baseline predictions into validated FASTA-backed support."""
    precursor_df = dataset.speclib_flat.precursor_df
    precursor_by_spec_idx = precursor_df.set_index("spec_idx")[["precursor_mz", "charge"]].to_dict("index")
    queries = [
        PeptideQuery(
            sequence=row["sequence"],
            modified_sequence=model.alphabet.decode(
                baseline.predictions[row["spec_idx"]],
                remove_special_tokens=True,
            ),
            anchor_pattern=bag_by_spec_idx.get(row["spec_idx"]),
        )
        for row in baseline.rows
    ]
    match_results = fasta_index.match(queries)
    candidates: list[SupportCandidate] = []
    match_artifact: list[dict] = []
    for row, match_result in zip(baseline.rows, match_results, strict=True):
        match_artifact.append(
            {
                "spec_idx": row["spec_idx"],
                "score": row["score"],
                **match_result.to_dict(),
            }
        )
        match = match_result.unique_candidate
        if match is None:
            continue
        label = project_modifications(
            row["sequence"],
            match,
            row["mods"],
            row["mod_sites"],
        )
        precursor = precursor_by_spec_idx[row["spec_idx"]]
        if not validate_projected_label(
            label,
            model.alphabet,
            float(precursor["precursor_mz"]),
            int(precursor["charge"]),
            precursor_mass_tol=float(config.inference.precursor_mass_tol),
            isotope_error_range=tuple(config.inference.isotope_error_range),
            max_length=model.max_length,
        ):
            continue
        candidates.append(SupportCandidate(row["spec_idx"], row["score"], match, label))
    return candidates, select_support(candidates), match_artifact


def prepare_run(
    checkpoint: Path,
    hdf: Path | None,
    fasta_path: Path,
    *,
    overrides: list[str],
    prediction_speclib: Path | None = None,
) -> PreparedRun:
    """Load one run and prepare its configuration-independent baseline state."""
    input_path, uses_stored_predictions = _require_one_run_input(hdf, prediction_speclib)
    config = _resolve_config(checkpoint, input_path, overrides)
    controller = ModelController(config)
    controller.initialize_model(load_weights=True)
    controller.initialize_data_module(test_paths=str(input_path))
    controller.datamodule.setup(stage="test")
    model = controller.model
    device = torch.device("cuda" if config.compute.accelerator == "gpu" and torch.cuda.is_available() else "cpu")
    model.to(device)
    loader = controller.datamodule.predict_dataloader()

    dataset = controller.datamodule.test_dataset
    if uses_stored_predictions:
        baseline, bag_by_spec_idx = _load_prediction_speclib_baseline(model.alphabet, input_path, dataset)
    else:
        baseline = _decode_top_predictions(model, loader, None, collect_spectra=False)
        prediction_rows = [
            {
                "spec_idx": row["spec_idx"],
                "score": row["score"],
                "peptide_prediction": baseline.predictions[row["spec_idx"]],
            }
            for row in baseline.rows
        ]
        # Anchor-bag patterns are an optional match input. The speclib enrichment that
        # produces them assumes unique precursor keys, which per-spectrum predictions
        # violate whenever two spectra share a prediction. Treat it as best-effort so
        # matching still proceeds via exact/IL/mass-equivalent when enrichment fails.
        try:
            enriched = enrich_predictions_as_speclib(
                results=Results(metrics=None, predictions=pd.DataFrame(prediction_rows), name="tto_baseline"),
                alphabet=model.alphabet,
                dataset=dataset,
            )
        except ValueError as error:
            logger.warning(f"Anchor-bag enrichment unavailable; proceeding without anchor patterns: {error}")
            enriched = None
        bag_by_spec_idx = (
            enriched.precursor_df.set_index("spec_idx")["sequence_with_bags"].to_dict() if enriched is not None else {}
        )

    fasta_index = FastaIndex.from_path(fasta_path)
    candidates, support, match_artifact = _prepare_support(
        baseline,
        bag_by_spec_idx,
        dataset,
        model,
        config,
        fasta_index,
    )
    adaptation_examples = _build_adaptation_examples(
        support,
        dataset,
        float(config.inference.precursor_mass_tol),
    )
    baseline.spectrum_batches.clear()
    return PreparedRun(
        config=config,
        controller=controller,
        model=model,
        loader=loader,
        baseline=baseline,
        candidates=candidates,
        support=support,
        adaptation_examples=adaptation_examples,
        match_artifact=match_artifact,
        ground_truth_available=not uses_stored_predictions,
        fasta_index=fasta_index,
        baseline_bags=bag_by_spec_idx,
    )


def _fasta_map_stats(  # noqa: PLR0913
    rows: list[dict],
    prediction_tokens: dict[int, torch.Tensor],
    bags: dict[int, str],
    fasta_index: FastaIndex,
    alphabet: Alphabet,
    *,
    score_threshold: float = 0.9,
) -> dict:
    """Fraction of high-confidence predictions that map to the FASTA.

    Uses the full match stack (exact, I/L, anchor-bag, mass-equivalent), the same
    logic as ``extend_fasta``. Anchor-bag matching is only exercised for predictions
    with an available ``sequence_with_bags`` pattern in ``bags``.
    """
    selected = [row for row in rows if row["sequence"] and row["score"] >= score_threshold]
    if not selected:
        return {"score_threshold": score_threshold, "n": 0, "mapped": 0, "rate": 0.0}
    queries = [
        PeptideQuery(
            sequence=row["sequence"],
            modified_sequence=alphabet.decode(prediction_tokens[row["spec_idx"]], remove_special_tokens=True),
            anchor_pattern=bags.get(row["spec_idx"]),
        )
        for row in selected
    ]
    results = fasta_index.match(queries, use_anchor_bags=True, mass_equiv=True)
    mapped = sum(1 for result in results if result.matched)
    return {"score_threshold": score_threshold, "n": len(selected), "mapped": mapped, "rate": mapped / len(selected)}


def evaluate_prepared_run(
    prepared: PreparedRun,
    output_dir: Path,
    adaptation_config: AdaptationConfig,
    *,
    started_at: float | None = None,
) -> dict:
    """Adapt and evaluate one configuration against a prepared baseline."""
    started = time.perf_counter() if started_at is None else started_at
    output_dir.mkdir(parents=True, exist_ok=True)
    model = prepared.model
    adaptation_batches = _build_adaptation_batches(
        model,
        prepared.support,
        prepared.adaptation_examples,
        prepared.controller.datamodule.collate_fn,
        adaptation_config.batch_size,
    )
    adapter = RunAdapter(model.dim_model)
    adaptation = adapt_run(model, adapter, adaptation_batches, adaptation_config)
    adapted = _decode_top_predictions(
        model,
        prepared.loader,
        None if adaptation.skipped else adapter,
        collect_targets=prepared.ground_truth_available,
        collect_spectra=False,
    )

    pd.DataFrame(prepared.baseline.rows).to_csv(output_dir / "baseline_predictions.csv", index=False)
    pd.DataFrame(adapted.rows).to_csv(output_dir / "adapted_predictions.csv", index=False)
    _json_dump(output_dir / "fasta_matches.json", prepared.match_artifact)

    # Enrich the adapted predictions into a spectral library so they gain sequence_with_bags,
    # enabling anchor-bag FASTA matching on the adapted side (baseline already has bags).
    adapted_bags: dict[int, str] = {}
    if not adaptation.skipped:
        adapted_prediction_rows = [
            {
                "spec_idx": row["spec_idx"],
                "score": row["score"],
                "peptide_prediction": adapted.predictions[row["spec_idx"]],
            }
            for row in adapted.rows
        ]
        try:
            _adapted_speclib_path, adapted_lib = export_predictions_as_speclib(
                results=Results(metrics=None, predictions=pd.DataFrame(adapted_prediction_rows), name="tto_adapted"),
                alphabet=model.alphabet,
                dataset=prepared.controller.datamodule.test_dataset,
                output_path=output_dir / "adapted_speclib.hdf",
            )
            if adapted_lib is not None and "spec_idx" in adapted_lib.precursor_df.columns:
                adapted_bags = adapted_lib.precursor_df.set_index("spec_idx")["sequence_with_bags"].to_dict()
        except ValueError as error:
            logger.warning(f"Adapted spectral library not saved; adapted matching runs without bags: {error}")
    _json_dump(
        output_dir / "support_membership.json",
        [
            {"spec_idx": item.spec_idx, "score": item.score, "reference": item.match.reference}
            for item in prepared.support
        ],
    )
    _json_dump(
        output_dir / "projected_labels.json",
        [{"spec_idx": item.spec_idx, **asdict(item.label)} for item in prepared.support],
    )
    torch.save(adapter.state_dict(), output_dir / "adapter.pt")
    (output_dir / "resolved_config.yaml").write_text(
        OmegaConf.to_yaml(prepared.config, resolve=True),
        encoding="utf-8",
    )

    metrics = {
        "support_count": len(prepared.support),
        "support_peptide_count": len({item.match.reference for item in prepared.support}),
        "adaptation_skipped": adaptation.skipped,
        "skip_reason": adaptation.reason,
        "encoder_adapter_norm": adaptation.encoder_norm,
        "decoder_adapter_norm": adaptation.decoder_norm,
        "fragment_tolerance_ppm": float(prepared.config.inference.precursor_mass_tol),
        "runtime_seconds": time.perf_counter() - started,
        "adaptation": adaptation_config.to_dict(),
        "baseline_fasta_map": _fasta_map_stats(
            prepared.baseline.rows,
            prepared.baseline.predictions,
            prepared.baseline_bags,
            prepared.fasta_index,
            model.alphabet,
        ),
        "adapted_fasta_map": _fasta_map_stats(
            adapted.rows,
            adapted.predictions,
            adapted_bags,
            prepared.fasta_index,
            model.alphabet,
        ),
    }
    if prepared.ground_truth_available:
        eligible_pool = {candidate.spec_idx for candidate in prepared.candidates}
        support_indices = {candidate.spec_idx for candidate in prepared.support}
        metrics["ground_truth_evaluation"] = {"available": True}
        metrics["baseline"] = partition_metrics(
            prepared.baseline.rows,
            prepared.baseline.predictions,
            adapted.targets,
            eligible_pool,
            support_indices,
            model.alphabet,
        )
        metrics["adapted"] = partition_metrics(
            adapted.rows,
            adapted.predictions,
            adapted.targets,
            eligible_pool,
            support_indices,
            model.alphabet,
        )
    else:
        metrics["ground_truth_evaluation"] = {
            "available": False,
            "reason": "prediction spectral libraries contain baseline predictions, not ground truth",
        }
    _json_dump(output_dir / "metrics.json", metrics)
    return metrics


def run_prepared_workflow(
    prepared: PreparedRun,
    output_dir: Path,
    adaptation_config: AdaptationConfig,
) -> dict:
    """Evaluate one prepared run while producing its scoped log artifact."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with _log_sink(output_dir / "tto.log"):
        return evaluate_prepared_run(prepared, output_dir, adaptation_config)


def run_workflow(  # noqa: PLR0913
    checkpoint: Path,
    hdf: Path | None,
    fasta_path: Path,
    output_dir: Path,
    *,
    overrides: list[str],
    adaptation_config: AdaptationConfig = AdaptationConfig(),
    prediction_speclib: Path | None = None,
) -> dict:
    """Run baseline inference, episodic adaptation, and adapted inference."""
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    with _log_sink(output_dir / "tto.log"):
        prepared = prepare_run(
            checkpoint,
            hdf,
            fasta_path,
            overrides=overrides,
            prediction_speclib=prediction_speclib,
        )
        return evaluate_prepared_run(prepared, output_dir, adaptation_config, started_at=started)
