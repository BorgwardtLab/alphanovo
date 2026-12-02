#!/usr/bin/env python3
"""Fit the confidence head on labelled spectra decoded by a trained checkpoint and add it to that checkpoint."""

from collections import defaultdict
from pathlib import Path

import hydra
import torch
from loguru import logger
from omegaconf import DictConfig
from pyprojroot import here

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.model.confidence_head import (
    CandidateEvidence,
    candidate_labels,
    checkpoint_with_head,
    cut_list_features,
    fit,
    validation_spectra,
)
from alphanovo.runtime import ModelController
from alphanovo.utils.logging import configure_logging


def stacked(batches: list[torch.Tensor], padding_value: float) -> torch.Tensor:
    """Move per-batch tensors of shape ``(B, N, L, ...)`` into one tensor padded to the longest ``L``.

    Each batch is released as soon as it is copied, so the batches and the stacked tensor never both exist in full.
    ``batches`` is empty afterwards.
    """
    first = batches[0]
    length = max(batch.size(2) for batch in batches)
    result = torch.empty(
        (sum(len(batch) for batch in batches), first.size(1), length, *first.shape[3:]), dtype=first.dtype
    )
    end = len(result)
    while batches:
        batch = batches.pop()
        start = end - len(batch)
        result[start:end, :, : batch.size(2)] = batch
        result[start:end, :, batch.size(2) :] = padding_value
        end = start
    return result


@hydra.main(version_base="1.3", config_path=str(here() / "config"), config_name="confidence_head")
def main(config: DictConfig) -> None:
    """Decode labelled spectra, fit the head on their candidate lists cut to the first 1 to n candidates, and write
    the checkpoint with the head.

    ``n`` is ``confidence_head.n_candidates`` or the number of candidates the decode returns, whichever is smaller.
    The checkpoint, the decoding and the data are configured as for ``scripts/inference.py``. A head the checkpoint
    already holds is replaced.
    """
    spectra = Path(config.confidence_head.spectra)
    output = Path(config.confidence_head.output)
    configure_logging(output.with_suffix(".log"), level=config.logs.level)
    controller = ModelController(config)
    controller.initialize_model(load_weights=True)
    controller.initialize_data_module(test_paths=[str(spectra)])
    controller.datamodule.setup(stage="test")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = controller.model.to(device).eval()
    alphabet = model.alphabet
    parts = defaultdict(list)
    for batch in controller.datamodule.predict_dataloader(include_labels=True):
        if batch["gt_tokens"] is None:
            raise ValueError(f"The head is fitted on labelled spectra, and {spectra} holds spectra without a label.")
        on_device = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()
        }
        decoded, evidence = model.decode_with_evidence(
            {**on_device, "gt_tokens": None}, config.confidence_head.n_candidates
        )
        n_spectra, best = evidence.tokens.shape[:2]
        residue_correct, correct = candidate_labels(alphabet, evidence.tokens.cpu(), batch["gt_tokens"])
        parts["tokens"].append(evidence.tokens.cpu())
        parts["states"].append(evidence.states.half().cpu())
        parts["token_features"].append(evidence.token_features.float().cpu())
        parts["residue_correct"].append(residue_correct)
        parts["correct"].append(correct)
        parts["conf"].append(decoded.conf.reshape(n_spectra, -1)[:, :best].float().cpu())
        parts["generating_direction"].append(decoded.chosen_direction.reshape(n_spectra, -1)[:, :best].cpu())
        parts["precursors"].append(batch["precursors"])
        parts["validation"].append(validation_spectra(alphabet, batch["gt_tokens"]))

    evidence = CandidateEvidence(
        stacked(parts["tokens"], alphabet.padding_idx),
        stacked(parts["states"], 0.0),
        stacked(parts["token_features"], 0.0),
    )
    conf, generating_direction, precursors, correct, validation = (
        torch.cat(parts[name]) for name in ("conf", "generating_direction", "precursors", "correct", "validation")
    )
    features, rank = cut_list_features(
        evidence, conf, generating_direction, precursors[:, 1], precursors[:, 2], alphabet, model.isotope_error_range
    )
    head, validation_loss = fit(
        evidence,
        features.to(device),
        rank,
        stacked(parts["residue_correct"], padding_value=False),
        correct,
        validation.to(device),
        alphabet,
        config.confidence_head.seed,
    )
    checkpoint = torch.load(
        controller._get_latest_checkpoint(config.inference.model.checkpoint), map_location="cpu", weights_only=False
    )
    torch.save(checkpoint_with_head(checkpoint, head), output)
    logger.info(
        "Fitted on {:,} spectra, {:,} more left out; validation loss {:.4f}; written to {}",
        int((~validation).sum()),
        int(validation.sum()),
        validation_loss,
        output,
    )


if __name__ == "__main__":
    main()
