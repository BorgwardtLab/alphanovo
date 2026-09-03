"""Enumerate the (model, cell, species) inference tasks that must be re-run.

Two sources of work:

- **Wholesale-stale models** (:data:`STALE_MODELS`). Every export is invalid
  regardless of how complete the file looks, because the run that produced it
  is not the run we intend to report.
- **Missing species.** A cell where the model produced no file at all.

A short export is deliberately *not* grounds for re-inference on its own.
Casanovo and AdaNovo write ``spectra_ref`` as ``ms_run[N]:index=N``, so their
loaders scatter predictions to scan-index positions and a shortfall is
trailing-only: :func:`external_model_helpers._reconcile_prediction_length`
right-pads it into scored misses, which is the intended contract.

Writes a TSV manifest consumed by ``reinference.sbatch`` as an array index,
ordered largest-input-first so the long tail starts earliest.
"""

from __future__ import annotations

from pathlib import Path

import typer
from loguru import logger

from experiments.benchmark.models.competitor_runner import output_ext
from experiments.benchmark.registry import load_datasets, load_models
from experiments.benchmark.staging import bench_root, normalize_species, prediction_dir

CFG = Path("experiments/benchmark/config")

# Models whose every existing export must be regenerated, with the reason recorded
# in the manifest so a reader knows why a complete-looking file was discarded.
STALE_MODELS = {
    "ModaNovo": "repinned_v1.0.0",
    "PiHelixNovo": "author_recommended_massivekb_checkpoint",
    "PiHelixNovo2": "author_pinned_torch1.13_runtime",
}

app = typer.Typer(add_completion=False, help="Build the re-inference task manifest.")


@app.command()
def build(
    out_tsv: Path = typer.Option(..., "--out", help="Destination manifest TSV."),
    runtag: str = typer.Option("20260628", "--runtag"),
    model: list[str] = typer.Option(None, "--model", help="Restrict to these models."),
    cell: list[str] = typer.Option(None, "--cell", help="Restrict to these cells."),
) -> None:
    """Write one manifest row per species that needs re-inference."""
    models = load_models(CFG / "models.yaml")
    cells = load_datasets(CFG / "datasets.yaml")
    root = bench_root(runtag)
    want_model = set(model) if model else None
    want_cell = set(cell) if cell else None

    rows: list[tuple[int, str]] = []
    for spec in models.values():
        if spec.kind != "competitor" or (want_model and spec.name not in want_model):
            continue
        stale = STALE_MODELS.get(spec.name)
        for dataset in cells.values():
            if not spec.applies_to(dataset.key):
                continue
            if want_cell and dataset.key not in want_cell:
                continue
            pred_dir = prediction_dir(root, spec.name, dataset.key)
            for mgf in sorted(Path(dataset.mgf_dir).glob("*.mgf")):
                if mgf.name.startswith("."):
                    continue
                out = pred_dir / f"{mgf.stem}.{output_ext(spec)}"
                if stale:
                    reason = stale
                elif not out.exists():
                    reason = "missing"
                else:
                    continue
                size = mgf.stat().st_size
                species = normalize_species(mgf.name)
                rows.append((size, f"{spec.name}\t{dataset.key}\t{species}\t{mgf}\t{out}\t{reason}\t{size}"))
                logger.info(f"{spec.name}/{dataset.key}/{species}: {reason} ({size / 1e9:.2f} GB input)")

    rows.sort(key=lambda item: -item[0])
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_tsv.write_text("\n".join(line for _, line in rows) + "\n")
    total = sum(size for size, _ in rows)
    logger.info(f"wrote {len(rows)} tasks ({total / 1e9:.1f} GB of MGF input) to {out_tsv}")


if __name__ == "__main__":
    app()
