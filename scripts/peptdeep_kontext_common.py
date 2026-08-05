"""Shared peptdeep_kontext helpers for offline prediction scripts."""

import functools
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from alphabase.peptide.fragment import create_fragment_mz_dataframe
from peptdeep_kontext.datasets.context import Context
from peptdeep_kontext.datasets.feature_extractor import BertaFeatureExtractor
from peptdeep_kontext.datasets.prediction_dataset import (
    PrecursorNaaBatchSampler,
    PredictionDataset,
    PredictionDatasetConfig,
)
from peptdeep_kontext.datasets.utils import collate_prediction
from peptdeep_kontext.models.model import ContextDownstream
from peptdeep_kontext.utils.cfg import get_pretrained_model_config_from_dir
from torch.utils.data import DataLoader

from alphanovo.dataset.peptdeep_backbone import PEPTDEEP_FRAGMENT_TYPES


@functools.cache
def _get_feature_extractor() -> BertaFeatureExtractor:
    return BertaFeatureExtractor()


def peptide_support_mask(precursor_df: pd.DataFrame) -> np.ndarray:
    """Return Kontext's boolean support mask for a precursor dataframe."""
    return precursor_df.apply(_get_feature_extractor().is_supported_peptide, axis=1).to_numpy(dtype=bool)


def backfill_missing_contexts(context: Context, indicators: set[str]) -> None:
    """Add project-mean or global-mean context vectors for missing indicators."""
    missing = indicators.difference(context.contexts)
    if not missing:
        return

    vectors = {indicator: np.asarray(vector) for indicator, vector in context.contexts.items()}
    global_mean = np.mean(list(vectors.values()), axis=0).tolist()

    vectors_by_project: dict[str, list[np.ndarray]] = {}
    for indicator, vector in vectors.items():
        project = indicator.split("/", maxsplit=1)[0]
        vectors_by_project.setdefault(project, []).append(vector)
    project_means: dict[str, list[float]] = {
        project: np.mean(project_vectors, axis=0).tolist() for project, project_vectors in vectors_by_project.items()
    }

    for indicator in missing:
        project = indicator.split("/", maxsplit=1)[0]
        context.contexts[indicator] = project_means.get(project, global_mean)


def make_peptdeep_prediction_fn(
    model_root: Path,
    context_path: Path,
    *,
    batch_size: int,
) -> Callable[[pd.DataFrame], dict[str, np.ndarray]]:
    """Return a batched PeptDeep Kontext prediction function.

    Missing context indicators are filled with project-mean or global-mean
    vectors before prediction.
    """
    context = Context()
    context.load(str(context_path))
    dataset_config = PredictionDatasetConfig(
        feat_extractor="BertaFeatureExtractor",
        indicator_columns=["project", "partition", "raw_name"],
        drop_unsupported=False,
    )
    pretrained = get_pretrained_model_config_from_dir(str(model_root / "ContextDownstream"))
    model = ContextDownstream(pretrained.model_config)
    model.load_state_dict(torch.load(pretrained.pretrained_model_path, map_location="cpu"))
    if model.ms2_head is None:
        raise RuntimeError("ContextDownstream model does not expose an MS2 head.")
    supported_frag_types = tuple(model.ms2_head.supported_charged_frag_types)
    missing = [frag_type for frag_type in PEPTDEEP_FRAGMENT_TYPES if frag_type not in supported_frag_types]
    if missing:
        raise RuntimeError(f"ContextDownstream does not predict required fragment types {missing}.")
    expected_to_source = [supported_frag_types.index(frag_type) for frag_type in PEPTDEEP_FRAGMENT_TYPES]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)

    def predict(prediction_df: pd.DataFrame) -> dict[str, np.ndarray]:
        pred_df = prediction_df[
            ["sequence", "mods", "mod_sites", "charge", "nAA", "project", "partition", "raw_name", "row_id"]
        ].copy()
        indicators = set(
            pred_df["project"].str.cat(pred_df["partition"], sep="/").str.cat(pred_df["raw_name"], sep="/")
        )
        backfill_missing_contexts(context, indicators)
        dataset = PredictionDataset(dataset_config, pred_df, context)
        loader = DataLoader(
            dataset,
            batch_sampler=PrecursorNaaBatchSampler(dataset, batch_size=batch_size),
            collate_fn=collate_prediction,
        )
        row_ids = pred_df["row_id"].astype(str).to_numpy()
        predictions: dict[str, np.ndarray] = {}
        with torch.inference_mode():
            for batch in loader:
                output = model(batch["features"].to(device), batch["context"].to(device), None)["ms2"]
                aligned = np.clip(output.detach().cpu().numpy()[..., expected_to_source], 0.0, None).astype(np.float32)
                maxima = aligned.max(axis=(1, 2), keepdims=True)
                np.divide(aligned, maxima, out=aligned, where=maxima > 0.0)
                for item_index, original_index in enumerate(batch["original_index"].numpy()):
                    predictions[row_ids[int(original_index)]] = aligned[item_index]
        return predictions

    return predict


def build_fragment_mz_matrices(precursor_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build AlphaBase theoretical m/z matrices keyed by row id."""
    fragment_df = create_fragment_mz_dataframe(
        precursor_df[["sequence", "mods", "mod_sites", "nAA", "charge"]].copy(),
        list(PEPTDEEP_FRAGMENT_TYPES),
    )
    missing = set(PEPTDEEP_FRAGMENT_TYPES).difference(fragment_df.columns)
    if missing:
        raise RuntimeError(f"AlphaBase fragment table is missing expected columns: {sorted(missing)}.")
    matrices: dict[str, np.ndarray] = {}
    offset = 0
    for row in precursor_df[["row_id", "nAA"]].to_dict("records"):
        n_frag_rows = int(row["nAA"]) - 1
        stop = offset + n_frag_rows
        matrix = fragment_df.iloc[offset:stop][list(PEPTDEEP_FRAGMENT_TYPES)].to_numpy(dtype=np.float32)
        matrices[str(row["row_id"])] = matrix
        offset = stop
    if offset != len(fragment_df):
        raise RuntimeError(f"Consumed {offset} AlphaBase fragment rows but table has {len(fragment_df)} rows.")
    return matrices
