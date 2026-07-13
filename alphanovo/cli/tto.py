"""Typer CLI for per-run test-time optimization."""

import itertools
import json
from pathlib import Path
from typing import Annotated

import typer
import yaml

from alphanovo.tto.optimization import AdaptationConfig
from alphanovo.tto.workflow import prepare_run, run_prepared_workflow, run_workflow

app = typer.Typer(no_args_is_help=True)


@app.command()
def run(  # noqa: PLR0913
    checkpoint: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    fasta: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_dir: Annotated[Path, typer.Option()],
    hdf: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    prediction_speclib: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    override: Annotated[list[str] | None, typer.Option("--override", "-o")] = None,
    learning_rate: Annotated[float, typer.Option()] = 1e-2,
    steps: Annotated[int, typer.Option()] = 50,
    l2_coefficient: Annotated[float, typer.Option()] = 1e-3,
    loss_variant: Annotated[str, typer.Option()] = "full",
    batch_size: Annotated[int, typer.Option()] = 64,
) -> None:
    """Adapt and infer one in-memory HDF run on one accelerator process."""
    if (hdf is None) == (prediction_speclib is None):
        raise typer.BadParameter("Provide exactly one of --hdf or --prediction-speclib.")
    run_workflow(
        checkpoint,
        hdf,
        fasta,
        output_dir,
        overrides=override or [],
        adaptation_config=AdaptationConfig(
            learning_rate=learning_rate,
            steps=steps,
            l2_coefficient=l2_coefficient,
            loss_variant=loss_variant,
            batch_size=batch_size,
        ),
        prediction_speclib=prediction_speclib,
    )


def _pooled_primary(metrics: list[dict], phase: str, name: str) -> float:
    primary = [run_metrics[phase]["primary_non_support_pool"] for run_metrics in metrics]
    correct = sum(item["score_0.9_correct_count"] for item in primary)
    denominator_key = "score_0.9_selected_count" if name.endswith("precision") else "total_count"
    denominator = sum(item[denominator_key] for item in primary)
    return correct / denominator if denominator else 0.0


@app.command()
def sweep(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    checkpoint: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_dir: Annotated[Path, typer.Option()],
    override: Annotated[list[str] | None, typer.Option("--override", "-o")] = None,
) -> None:
    """Evaluate and select among the 36 fixed global development configurations."""
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    runs = data["runs"]
    output_dir.mkdir(parents=True, exist_ok=True)
    configs = [
        AdaptationConfig(
            learning_rate=learning_rate,
            steps=steps,
            l2_coefficient=l2_coefficient,
            loss_variant=loss_variant,
        )
        for learning_rate, steps, l2_coefficient, loss_variant in itertools.product(
            (1e-3, 1e-2, 5e-2),
            (10, 50, 200),
            (0.0, 1e-3),
            ("ce_composition", "full"),
        )
    ]
    metrics_by_config: list[list[dict]] = [[] for _config in configs]
    for run_entry in runs:
        prepared = prepare_run(
            checkpoint,
            Path(run_entry["hdf"]),
            Path(run_entry["fasta"]),
            overrides=override or [],
        )
        for index, config in enumerate(configs):
            metrics_by_config[index].append(
                run_prepared_workflow(
                    prepared,
                    output_dir / f"config_{index:02d}" / run_entry["name"],
                    config,
                )
            )

    results: list[dict] = []
    for index, (config, run_metrics) in enumerate(zip(configs, metrics_by_config, strict=True)):
        baseline_precision = _pooled_primary(run_metrics, "baseline", "score_0.9_precision")
        baseline_recall = _pooled_primary(run_metrics, "baseline", "score_0.9_recall")
        precision = _pooled_primary(run_metrics, "adapted", "score_0.9_precision")
        recall = _pooled_primary(run_metrics, "adapted", "score_0.9_recall")
        adapter_norm = sum(item["encoder_adapter_norm"] + item["decoder_adapter_norm"] for item in run_metrics)
        results.append(
            {
                "index": index,
                "config": config.to_dict(),
                "baseline_precision": baseline_precision,
                "baseline_recall": baseline_recall,
                "precision": precision,
                "recall": recall,
                "adapter_norm": adapter_norm,
                "eligible": precision >= baseline_precision and recall > baseline_recall,
            }
        )

    eligible = [result for result in results if result["eligible"]]
    selected = (
        min(
            eligible,
            key=lambda result: (
                -result["recall"],
                -result["precision"],
                result["config"]["steps"],
                result["adapter_norm"],
            ),
        )
        if eligible
        else None
    )
    selection = {
        "selected": None if selected is None else selected["config"],
        "decision": "no_adaptation" if selected is None else "adaptation",
        "results": results,
    }
    (output_dir / "sweep_selection.json").write_text(
        json.dumps(selection, indent=2, sort_keys=True),
        encoding="utf-8",
    )


if __name__ == "__main__":
    app()
