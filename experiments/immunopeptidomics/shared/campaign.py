"""Registry lookup and fresh HLA inference campaigns with explicit input records.

Legacy registry queries retain ``campaign DATASET [MODEL|--gt|--out-dir]``.
Use ``campaign run --help`` or ``campaign freeze-cohort --help`` for explicit campaigns.
"""

import glob
import subprocess
import sys
from pathlib import Path

import typer

from experiments.immunopeptidomics.shared.deleak import BENCHMARKS
from experiments.immunopeptidomics.shared.input_evidence import (
    freeze_cohort,
    input_inventory,
    load_cohort,
    require_reference_inputs,
)
from experiments.immunopeptidomics.shared.panel_style import MODEL_ORDER
from external_model_evals.alphanovo import load_alphabet_contract

app = typer.Typer(add_completion=False, help=__doc__)


def pred_dir(dataset: str, model: str) -> str:
    """Directory of native/adapted ``*_predictions.csv`` for one registered model."""
    return BENCHMARKS[dataset].pred_dirs[model]


def models_with_predictions(dataset: str) -> list[str]:
    """Registered models with predictions, in canonical plotting order (not a cohort definition)."""
    dirs = BENCHMARKS[dataset].pred_dirs
    return [m for m in MODEL_ORDER if m in dirs and glob.glob(f"{dirs[m]}/*_predictions.csv")]


@app.command("freeze-cohort")
def freeze(
    gt: Path = typer.Option(...),
    runs: Path = typer.Option(...),
    output: Path = typer.Option(...),
) -> None:
    """Freeze the existing declared run list and its full reference spectrum identities.

    Parameters
    ----------
    gt : Path
        Reference table containing spectrum identities and peptide labels.
    runs : Path
        Explicitly declared run list to select from the reference.
    output : Path
        Fresh path for the frozen cohort manifest.
    """
    freeze_cohort(gt, runs, output)


@app.command("run", context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def run_campaign(  # noqa: PLR0913 - explicit input inventory and output components
    ctx: typer.Context,
    cohort: Path = typer.Option(...),
    input_dir: Path = typer.Option(...),
    input_format: str = typer.Option(..., help="mgf or hdf"),
    pred_dir: Path = typer.Option(...),
    model: str = typer.Option(...),
    alphabet_contract: Path | None = typer.Option(
        None, help="Saved native AlphaNovo alphabet; required for native token-ID predictions."
    ),
) -> None:
    """Run COMMAND after -- with a declared spectrum inventory and fresh prediction outputs.

    COMMAND must consume {input_dir} and write {pred_dir}. Its adapter must emit
    a schema-valid CSV for every declared run, including runs on which the model fully abstains.
    """
    command = list(ctx.args)
    if command[:1] == ["--"]:
        command = command[1:]
    if not command or not any("{input_dir}" in part for part in command):
        raise typer.BadParameter("command must consume {input_dir}")
    if not any("{pred_dir}" in part for part in command):
        raise typer.BadParameter("command must write predictions to {pred_dir}")
    native = model in {"alphanovo", "AlphaNovo"}
    if native != (alphabet_contract is not None):
        raise typer.BadParameter("--alphabet-contract is required for AlphaNovo and unsupported for other models")
    if alphabet_contract is not None:
        alphabet_contract = alphabet_contract.resolve(strict=True)
        load_alphabet_contract(alphabet_contract)
    pred_dir = pred_dir.resolve()
    if pred_dir.exists() and any(pred_dir.iterdir()):
        raise ValueError(f"refusing existing artifacts in {pred_dir}; choose a fresh prediction directory")
    declared = load_cohort(cohort)
    inputs = input_inventory(input_dir, input_format)
    require_reference_inputs(declared["reference"]["path"], inputs, cohort)
    pred_dir.mkdir(parents=True, exist_ok=True)
    command = [
        part.replace("{input_dir}", str(input_dir.resolve())).replace("{pred_dir}", str(pred_dir)) for part in command
    ]
    outputs = [pred_dir / f"{run}_predictions.csv" for run in declared["runs"]]
    subprocess.run(command, check=True)  # noqa: S603 - user-requested argv, no shell
    actual = {str(path) for path in pred_dir.glob("*_predictions.csv")}
    if actual != {str(path) for path in outputs}:
        raise ValueError("prediction file set differs from predeclared cohort outputs")


if __name__ == "__main__":
    if sys.argv[1:2] and sys.argv[1] in BENCHMARKS:
        dataset = sys.argv[1]
        what = sys.argv[2] if len(sys.argv) > 2 else "--models"
        if what == "--models":
            print("\n".join(models_with_predictions(dataset)))
        elif what == "--gt":
            print(BENCHMARKS[dataset].gt)
        elif what == "--out-dir":
            print(BENCHMARKS[dataset].eval_dir)
        elif what == "--cohort":
            print(BENCHMARKS[dataset].cohort_path)
        elif what == "--alphabet-contract":
            print(BENCHMARKS[dataset].alphabet_contract(sys.argv[3]) or "")
        else:
            print(pred_dir(dataset, what))
    else:
        app()
