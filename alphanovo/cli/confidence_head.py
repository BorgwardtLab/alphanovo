"""Fit the confidence head on labelled spectra decoded by a trained checkpoint and add it to that checkpoint."""

from collections import defaultdict
from pathlib import Path
from typing import Annotated

import torch
import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from pyprojroot import here
from torch.nn import functional

import alphanovo.utils.resolvers  # noqa: F401 (register OmegaConf resolvers)
from alphanovo.model.confidence_head import (
    CandidateEvidence,
    candidate_labels,
    checkpoint_with_head,
    cut_list_features,
    fit,
    validation_spectra,
)
from alphanovo.runtime.controller import ModelController
from alphanovo.utils.logging import configure_logging

app = typer.Typer(add_completion=False)


def stacked(batches: list[torch.Tensor], padding_value: float) -> torch.Tensor:
    """Concatenate per-batch tensors of shape ``(B, N, L, ...)``, padded to the longest ``L``."""
    length = max(batch.size(2) for batch in batches)
    return torch.cat(
        [
            functional.pad(batch.movedim(2, -1), (0, length - batch.size(2)), value=padding_value).movedim(-1, 2)
            for batch in batches
        ]
    )


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def main(
    context: typer.Context,
    spectra: Annotated[Path, typer.Argument(help="Labelled spectra: a spectrum library (HDF) or an Arrow data set.")],
    output: Annotated[Path, typer.Option(help="Checkpoint written: the decoding checkpoint with the fitted head.")],
    n_candidates: Annotated[int, typer.Option(help="Most best candidates of a spectrum the head describes.")] = 20,
    seed: int = 0,
) -> None:
    """Decode labelled spectra, fit the head on their candidate lists cut to the first 1 to n candidates, and write
    the checkpoint with the head.

    ``n`` is ``n_candidates`` or the number of candidates the decode returns, whichever is smaller. Hydra overrides
    after ``--`` choose the checkpoint, the decoding and the data as for ``scripts/inference.py``. A head the
    checkpoint already holds is replaced.
    """
    configure_logging(output.with_suffix(".log"))
    with initialize_config_dir(config_dir=str(here() / "config"), version_base="1.3"):
        config = compose(config_name="inference", overrides=context.args)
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
        decoded, evidence = model.decode_with_evidence({**on_device, "gt_tokens": None}, n_candidates)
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
        seed,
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
    app()
