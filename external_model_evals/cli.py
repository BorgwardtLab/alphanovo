"""Typer-powered CLI for evaluating external sequencing models."""

from pathlib import Path

import typer

from external_model_evals._common import EvalRunConfig, require_tokenized_output
from external_model_evals.eval_casanovo_predictions import DEFAULT_MGF_DIR as CASANOVO_MGF_DIR
from external_model_evals.eval_casanovo_predictions import run as run_casanovo
from external_model_evals.eval_instanovo_predictions import DEFAULT_INSTANOVO_COLUMN
from external_model_evals.eval_instanovo_predictions import DEFAULT_MGF_DIR as INSTANOVO_MGF_DIR
from external_model_evals.eval_instanovo_predictions import run as run_instanovo
from external_model_evals.eval_piprimenovo_predictions import DEFAULT_MGF_DIR as PIPRIMENOVO_MGF_DIR
from external_model_evals.eval_piprimenovo_predictions import run as run_piprimenovo

app = typer.Typer(help="Utilities for evaluating external sequencing models.")


def _validate_tokenized_options(
    *,
    export_tokenized_only: bool,
    export_tokenized_with_metrics: bool,
    output_tokenized: Path | None,
) -> str | None:
    """Validate tokenized export options and return the string path if present."""
    output_path = str(output_tokenized) if output_tokenized else None
    require_tokenized_output(
        export_tokenized_only=export_tokenized_only,
        export_tokenized_with_metrics=export_tokenized_with_metrics,
        output_tokenized=output_path,
        on_error=_raise_bad_parameter,
    )
    return output_path


def _raise_bad_parameter(message: str) -> None:
    """Raise a Typer-friendly error."""
    raise typer.BadParameter(message)


@app.command()
def casanovo(  # noqa: PLR0913
    pred_dir: Path = typer.Argument(..., help="Directory with Casanovo .mztab predictions"),
    mgf_dir: Path = typer.Option(Path(CASANOVO_MGF_DIR), "--mgf-dir", help="Directory with ground-truth MGF files"),
    hdf_dir: Path | None = typer.Option(None, "--hdf-dir", help="Directory with HDF rows defining the denominator"),
    output: Path = typer.Option(..., "--output", help="Destination CSV for the computed metrics"),
    *,
    export_tokenized_only: bool = typer.Option(
        default=False,
        help="Only export tokenized predictions, skip metrics calculation",
        show_default=True,
    ),
    export_tokenized_with_metrics: bool = typer.Option(
        default=False,
        help="Export tokenized predictions in addition to metrics",
        show_default=True,
    ),
    output_tokenized: Path | None = typer.Option(
        None,
        "--output-tokenized",
        help="Destination CSV for tokenized predictions",
    ),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging level", case_sensitive=False),
    accept_malformed_pyroglu: bool = typer.Option(
        False,  # noqa: FBT003
        "--accept-malformed-pyroglu",
        help=(
            "Accept malformed N-terminal pyro-Glu ground-truth encodings (-145.085Q / -147.053E). "
            "Enable only for cells whose HDF keeps these spectra so the competitor denominator matches AlphaNovo's."
        ),
    ),
) -> None:
    """Evaluate Casanovo predictions."""
    tokenized_path = _validate_tokenized_options(
        export_tokenized_only=export_tokenized_only,
        export_tokenized_with_metrics=export_tokenized_with_metrics,
        output_tokenized=output_tokenized,
    )
    config = EvalRunConfig(
        pred_dir=str(pred_dir),
        mgf_dir=str(mgf_dir),
        output=str(output),
        hdf_dir=str(hdf_dir) if hdf_dir is not None else None,
        export_tokenized_only=export_tokenized_only,
        export_tokenized_with_metrics=export_tokenized_with_metrics,
        output_tokenized=tokenized_path,
        log_level=log_level,
        accept_malformed_pyroglu=accept_malformed_pyroglu,
    )
    run_casanovo(config)


@app.command()
def instanovo(  # noqa: PLR0913
    pred_dir: Path = typer.Argument(..., help="Directory with InstaNovo CSV predictions"),
    mgf_dir: Path = typer.Option(Path(INSTANOVO_MGF_DIR), "--mgf-dir", help="Directory with ground-truth MGF files"),
    hdf_dir: Path | None = typer.Option(None, "--hdf-dir", help="Directory with HDF rows defining the denominator"),
    output: Path = typer.Option(..., "--output", help="Destination CSV for the computed metrics"),
    instanovo_column: str = typer.Option(
        DEFAULT_INSTANOVO_COLUMN,
        "--instanovo-column",
        help="Column name containing InstaNovo predictions",
    ),
    *,
    export_tokenized_only: bool = typer.Option(
        default=False,
        help="Only export tokenized predictions, skip metrics calculation",
        show_default=True,
    ),
    export_tokenized_with_metrics: bool = typer.Option(
        default=False,
        help="Export tokenized predictions in addition to metrics",
        show_default=True,
    ),
    output_tokenized: Path | None = typer.Option(
        None,
        "--output-tokenized",
        help="Destination CSV for tokenized predictions",
    ),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging level", case_sensitive=False),
    accept_malformed_pyroglu: bool = typer.Option(
        False,  # noqa: FBT003
        "--accept-malformed-pyroglu",
        help=(
            "Accept malformed N-terminal pyro-Glu ground-truth encodings (-145.085Q / -147.053E). "
            "Enable only for cells whose HDF keeps these spectra so the competitor denominator matches AlphaNovo's."
        ),
    ),
) -> None:
    """Evaluate InstaNovo predictions."""
    tokenized_path = _validate_tokenized_options(
        export_tokenized_only=export_tokenized_only,
        export_tokenized_with_metrics=export_tokenized_with_metrics,
        output_tokenized=output_tokenized,
    )
    config = EvalRunConfig(
        pred_dir=str(pred_dir),
        mgf_dir=str(mgf_dir),
        output=str(output),
        hdf_dir=str(hdf_dir) if hdf_dir is not None else None,
        export_tokenized_only=export_tokenized_only,
        export_tokenized_with_metrics=export_tokenized_with_metrics,
        output_tokenized=tokenized_path,
        log_level=log_level,
        accept_malformed_pyroglu=accept_malformed_pyroglu,
    )
    run_instanovo(config, instanovo_column=instanovo_column)


@app.command()
def piprimenovo(  # noqa: PLR0913
    pred_dir: Path = typer.Argument(..., help="Directory with PiPrimeNovo TSV predictions"),
    mgf_dir: Path = typer.Option(Path(PIPRIMENOVO_MGF_DIR), "--mgf-dir", help="Directory with ground-truth MGF files"),
    hdf_dir: Path | None = typer.Option(None, "--hdf-dir", help="Directory with HDF rows defining the denominator"),
    output: Path = typer.Option(..., "--output", help="Destination CSV for the computed metrics"),
    *,
    export_tokenized_only: bool = typer.Option(
        default=False,
        help="Only export tokenized predictions, skip metrics calculation",
        show_default=True,
    ),
    export_tokenized_with_metrics: bool = typer.Option(
        default=False,
        help="Export tokenized predictions in addition to metrics",
        show_default=True,
    ),
    output_tokenized: Path | None = typer.Option(
        None,
        "--output-tokenized",
        help="Destination CSV for tokenized predictions",
    ),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging level", case_sensitive=False),
    accept_malformed_pyroglu: bool = typer.Option(
        False,  # noqa: FBT003
        "--accept-malformed-pyroglu",
        help=(
            "Accept malformed N-terminal pyro-Glu ground-truth encodings (-145.085Q / -147.053E). "
            "Enable only for cells whose HDF keeps these spectra so the competitor denominator matches AlphaNovo's."
        ),
    ),
) -> None:
    """Evaluate PiPrimeNovo predictions."""
    tokenized_path = _validate_tokenized_options(
        export_tokenized_only=export_tokenized_only,
        export_tokenized_with_metrics=export_tokenized_with_metrics,
        output_tokenized=output_tokenized,
    )
    config = EvalRunConfig(
        pred_dir=str(pred_dir),
        mgf_dir=str(mgf_dir),
        output=str(output),
        hdf_dir=str(hdf_dir) if hdf_dir is not None else None,
        export_tokenized_only=export_tokenized_only,
        export_tokenized_with_metrics=export_tokenized_with_metrics,
        output_tokenized=tokenized_path,
        log_level=log_level,
        accept_malformed_pyroglu=accept_malformed_pyroglu,
    )
    run_piprimenovo(config)


if __name__ == "__main__":
    app()
