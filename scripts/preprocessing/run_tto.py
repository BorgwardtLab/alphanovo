"""Run peptdeep_kontext test-time optimisation to learn per-run context embeddings.

TTO freezes the pretrained ContextModel and learns one embedding per context indicator
(project / partition / raw file) by gradient descent against observed RT and MS2 targets. The
resulting ``context.json`` is what the downstream model consumes at prediction time; without
it every precursor falls back to a zero or mean context and the predicted backbones are worse.

This mirrors ``nbs/tto_tutorial.ipynb`` and ``configs/metaptcm8_nce_berta.py`` from
peptdeep_kontext, with the annotated library supplied by ``build_tto_speclib.py``.

Run with ``uv run --script``; peptdeep_kontext requires ``numpy<2``, which has no wheels for
the Python >=3.13 alphanovo requires, so the pinned dependencies below resolve into their own
environment::

    uv run --script scripts/preprocessing/run_tto.py --tto-speclib ... --model-dir ... --output ...
"""

# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "peptdeep_kontext @ git+https://github.com/MannLabs/peptdeep_kontext.git@1bc6ff90fc591f0a7f68451b281494b05adda77b",
#   "alphabase @ git+https://github.com/MannLabs/alphabase.git@9e80cf4775920dbb7276606cd173a17d079553f7",
#   "numpy==1.26.4",
#   "torch==2.13.0",
#   "pandas",
#   "typer==0.24.1",
#   "pyarrow",
#   "loguru",
# ]
# ///

import json
import logging
import sys
from pathlib import Path
from typing import Annotated

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import typer
from loguru import logger
from peptdeep_kontext.core.tto import TTOConfig, TTOManager
from peptdeep_kontext.datasets.dataset import DatasetConfig
from peptdeep_kontext.datasets.libloader import LibLoaderConfig
from peptdeep_kontext.utils.cfg import download_pretrained_models, get_pretrained_model_config_from_dir

from alphanovo.dataset.peptdeep_backbone import PEPTDEEP_FRAGMENT_TYPES
from alphanovo.utils.logging import configure_logging

app = typer.Typer(add_completion=False)

INDICATOR_COLUMNS = ["metadata_project_name", "metadata_partition_name", "metadata_raw_name"]


def _flatten_context(path: Path, context_dim: int) -> None:
    """Collapse the saved checkpoint nesting so each context is a flat vector.

    ``Context.save`` writes one entry per checkpoint, leaving a ``(1, dim)`` value when only the
    final checkpoint is kept. peptdeep_kontext broadcasts that away at prediction time, but
    ``alphanovo.dataset.context_lookup.ContextLookup`` validates the shape strictly and would
    reject the file during training.
    """
    contexts = json.loads(path.read_text())
    flattened = {}
    for key, value in contexts.items():
        vector = value[0] if value and isinstance(value[0], list) else value
        if len(vector) != context_dim:
            raise ValueError(f"Context {key!r} has {len(vector)} dimensions, expected {context_dim}.")
        flattened[key] = vector
    path.write_text(json.dumps(flattened))
    logger.info("Flattened {} context vectors to {} dimensions", len(flattened), context_dim)


@app.command()
def main(  # noqa: PLR0913
    tto_speclib: Annotated[Path, typer.Option(help="Annotated speclib HDF for TTO.")],
    output: Annotated[Path, typer.Option(help="Destination context.json.")],
    model_dir: Annotated[Path, typer.Option(help="Directory holding Kontext pretrained models.")],
    epochs: Annotated[int, typer.Option(min=1)] = 10,
    warmup_epochs: Annotated[int, typer.Option(min=0)] = 5,
    batch_size: Annotated[int, typer.Option(min=1)] = 10_000,
    learning_rate: Annotated[float, typer.Option("--lr", min=0.0)] = 0.1,
    context_regularization: Annotated[float, typer.Option(min=0.0)] = 0.001,
) -> None:
    """Learn context embeddings and write them to output."""
    output.parent.mkdir(parents=True, exist_ok=True)
    configure_logging(output.with_suffix(".log"))
    for noisy in ("httpx", "huggingface_hub", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    model_root = Path(download_pretrained_models(target_dir=str(model_dir)))
    context_model_dir = model_root / "ContextModel"
    logger.info("Using pretrained context model from {}", context_model_dir)
    pretrained_context_model = get_pretrained_model_config_from_dir(str(context_model_dir))

    tto_config = TTOConfig(
        tto_dataset_config=DatasetConfig(
            feat_extractor="BertaFeatureExtractor",
            indicator_columns=INDICATOR_COLUMNS,
            target_properties=["rt_norm", "ms2"],
        ),
        tto_lib_loader_config=LibLoaderConfig(
            root_dirs=[str(tto_speclib)],
            frag_types=list(PEPTDEEP_FRAGMENT_TYPES),
            verbose=True,
        ),
        pretrained_context_model=pretrained_context_model,
        verbose=True,
        tto_epochs=epochs,
        tto_warmup_epochs=warmup_epochs,
        tto_batch_size=batch_size,
        tto_lr=learning_rate,
        context_regularization=context_regularization,
    )

    TTOManager(tto_config=tto_config).run(str(output))
    _flatten_context(output, pretrained_context_model.model_config.latent_vector_dim)
    logger.info("Wrote learned contexts to {}", output)


if __name__ == "__main__":
    app()
