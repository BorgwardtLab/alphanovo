"""Run batch-wide leave-one-injection-out TTO pilots."""

from pathlib import Path
from typing import Annotated

import typer

from alphanovo.tto.batch import (
    BatchPilotConfig,
    fit_production_adapter,
    load_batch_manifest,
    prepare_batch_cache,
    run_batch_fold,
    run_cached_batch_config,
    run_production_config,
    run_production_inference,
)

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def validate(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    require_self_labels: Annotated[  # noqa: FBT002
        bool,
        typer.Option("--require-self-labels/--allow-missing-self-labels"),
    ] = True,
) -> None:
    """Validate all paths and injection identities in a batch manifest."""
    settings = load_batch_manifest(manifest, require_self_labels=require_self_labels)
    typer.echo(f"Validated {len(settings.injections)} injections.")


@app.command()
def fold(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    held_out: Annotated[str, typer.Option()],
) -> None:
    """Run the fixed 12-config grid for one held-out injection."""
    settings = load_batch_manifest(manifest)
    run_batch_fold(settings, held_out)


@app.command("prepare-cache")
def prepare_cache(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
) -> None:
    """Prepare shared FASTA-resolved support examples for split jobs."""
    settings = load_batch_manifest(manifest)
    prepare_batch_cache(settings)


@app.command("prepare-sweep-cache")
def prepare_sweep_cache(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    cache_dir: Annotated[Path, typer.Option(file_okay=False)],
    score_threshold: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.7,
    max_spectra_per_peptide: Annotated[int, typer.Option(min=1)] = 5,
) -> None:
    """Prepare a broad cache for support-threshold and cap sweeps."""
    settings = load_batch_manifest(manifest)
    prepare_batch_cache(
        settings,
        cache_dir=cache_dir,
        score_threshold=score_threshold,
        max_spectra_per_peptide=max_spectra_per_peptide,
    )


@app.command("run-config")
def run_config(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    held_out: Annotated[str, typer.Option()],
    config_index: Annotated[int, typer.Option(min=0, max=11)],
) -> None:
    """Run one of the 12 configurations using the shared support cache."""
    settings = load_batch_manifest(manifest)
    run_cached_batch_config(settings, held_out, config_index)


@app.command("run-sweep-config")
def run_sweep_config(  # noqa: PLR0913
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    held_out: Annotated[str, typer.Option()],
    output_dir: Annotated[Path, typer.Option(file_okay=False)],
    cache_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    learning_rate: Annotated[float, typer.Option(min=0.0)],
    support_epochs: Annotated[int, typer.Option(min=1)],
    l2_coefficient: Annotated[float, typer.Option(min=0.0)],
    score_threshold: Annotated[float, typer.Option(min=0.0, max=1.0)],
    max_spectra_per_peptide: Annotated[int, typer.Option(min=1)],
) -> None:
    """Run one custom held-out configuration from a broad support cache."""
    settings = load_batch_manifest(manifest)
    pilot = BatchPilotConfig(
        learning_rate=learning_rate,
        support_epochs=support_epochs,
        loss_variant="ce_composition",
        l2_coefficient=l2_coefficient,
    )
    run_cached_batch_config(
        settings,
        held_out,
        -1,
        pilot_config_override=pilot,
        output_dir_override=output_dir,
        cache_dir_override=cache_dir,
        score_threshold=score_threshold,
        max_spectra_per_peptide=max_spectra_per_peptide,
    )


@app.command("production")
def production(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_dir: Annotated[Path, typer.Option(file_okay=False)],
    config_index: Annotated[int, typer.Option(min=0, max=11)],
) -> None:
    """Fit one frozen configuration on all injections and decode all of them."""
    settings = load_batch_manifest(manifest)
    run_production_config(settings, output_dir, config_index)


@app.command("fit-production")
def fit_production(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_dir: Annotated[Path, typer.Option(file_okay=False)],
    config_index: Annotated[int, typer.Option(min=0, max=11)],
) -> None:
    """Fit one frozen configuration using support from every injection."""
    settings = load_batch_manifest(manifest)
    fit_production_adapter(settings, output_dir, config_index)


@app.command("infer-production")
def infer_production(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_dir: Annotated[Path, typer.Option(file_okay=False)],
    config_index: Annotated[int, typer.Option(min=0, max=11)],
    injection: Annotated[str, typer.Option()],
) -> None:
    """Apply one fitted production adapter to one injection."""
    settings = load_batch_manifest(manifest)
    run_production_inference(settings, output_dir, config_index, injection)


if __name__ == "__main__":
    app()
