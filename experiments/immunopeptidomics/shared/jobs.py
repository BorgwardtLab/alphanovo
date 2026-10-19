"""Build HLA task arrays and execute staged inference and model adaptation."""

import importlib
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import typer
from omegaconf import DictConfig

from alphanovo.utils.submitit import SlurmCommand

SHARED = "experiments.immunopeptidomics.shared"
app = typer.Typer(add_completion=False, help=__doc__)


def _python(module: str, *args: str) -> list[str]:
    return [sys.executable, "-m", module, *map(str, args)]


def _commands(commands: list[list[str]], cwd: Path) -> list[SlurmCommand]:
    if not commands:
        raise ValueError("no HLA tasks selected")
    return [SlurmCommand(command, cwd, index) for index, command in enumerate(commands)]


def allele_tasks(options: DictConfig, args: list[str], cwd: Path) -> list[SlurmCommand]:
    """Build one task per distinct allele in the configured inventory.

    Parameters
    ----------
    options : DictConfig
        Allele inventory, producer module, output directory and extra arguments.
    args : list[str]
        Additional producer arguments.
    cwd : Path
        Source root used by every task.

    Returns
    -------
    list[SlurmCommand]
        Zero-based array tasks with explicit allele arguments.
    """
    alleles = (cwd / options.alleles).read_text().splitlines()
    assert alleles, "allele inventory must be nonempty"
    assert all(alleles), "alleles must be nonempty"
    assert len(set(alleles)) == len(alleles), "alleles must be unique"
    return _commands(
        [
            _python(options.module, "build", "--allele", allele, "--out-dir", options.output, *options.extra, *args)
            for allele in alleles
        ],
        cwd,
    )


def evaluation_tasks(options: DictConfig, args: list[str], cwd: Path) -> list[SlurmCommand]:
    """Freeze registered evaluation arguments into an array, optionally selecting indices.

    Parameters
    ----------
    options : DictConfig
        Optional dataset, variant and model selection.
    args : list[str]
        Explicit matrix indices for a partial rerun; omit for the complete selection.
    cwd : Path
        Source root used by every task.

    Returns
    -------
    list[SlurmCommand]
        Tasks carrying prediction, reference, cohort and alphabet paths explicitly.
    """
    registry = importlib.import_module(f"{SHARED}.deleak")
    matrix = registry.eval_matrix()
    indices = list(map(int, args)) if args else list(range(len(matrix)))
    assert len(set(indices)) == len(indices), "evaluation indices must be unique"
    if any(index < 0 or index >= len(matrix) for index in indices):
        raise ValueError("evaluation index outside the registered matrix")
    commands = []
    for index in indices:
        dataset, variant, model, predictions, gt, output = matrix[index]
        if options.dataset and dataset != options.dataset:
            continue
        if options.variant and variant != options.variant:
            continue
        if options.models and model not in options.models:
            continue
        benchmark = registry.BENCHMARKS[dataset]
        command = _python(__name__, "evaluate", dataset, predictions, gt, output, "--cohort", benchmark.cohort_path)
        contract = benchmark.alphabet_contract(model)
        if contract is not None:
            command += ["--alphabet-contract", contract]
        commands.append(command)
    return _commands(commands, cwd)


def inference_tasks(options: DictConfig, args: list[str], cwd: Path) -> list[SlurmCommand]:
    """Build staged inference tasks from an explicit raw inventory or HDF glob.

    Parameters
    ----------
    options : DictConfig
        Input inventory, HDF directory, checkpoint, output and inference overrides.
    args : list[str]
        Additional Hydra inference overrides.
    cwd : Path
        Source root used by every task.

    Returns
    -------
    list[SlurmCommand]
        One task per declared input run.
    """
    directory = Path(options.hdf_dir)
    if options.raw_list:
        names = Path(options.raw_list).read_text().splitlines()
        assert all(names), "declared inference runs must be nonempty"
        paths = [directory / f"{Path(name).stem}.hdf" for name in names]
    else:
        paths = sorted(directory.glob("*.hdf"))
    assert len(set(paths)) == len(paths), "inference inputs must be unique"
    return _commands(
        [
            _python(__name__, "inference", str(path), options.checkpoint, options.output, "--", *options.extra, *args)
            for path in paths
        ],
        cwd,
    )


def conversion_tasks(options: DictConfig, args: list[str], cwd: Path) -> list[SlurmCommand]:
    """Build complete-input HDF-to-MGF slices with explicit slice counts.

    Parameters
    ----------
    options : DictConfig
        Input/output directories, full reference, cohort and slice count.
    args : list[str]
        Unsupported; conversion uses the configured frozen input cohort.
    cwd : Path
        Source root used by every task.

    Returns
    -------
    list[SlurmCommand]
        Deterministically indexed conversion tasks.
    """
    assert not args, "configure conversion inputs in the recipe"
    assert int(options.slices) > 0, "configure a positive number of conversion slices"
    return _commands(
        [
            _python(
                f"{SHARED}.convert_slice",
                options.hdf_dir,
                options.output,
                options.gt,
                str(index),
                str(options.slices),
                options.cohort,
            )
            for index in range(int(options.slices))
        ],
        cwd,
    )


@app.command()
def evaluate(  # noqa: PLR0913 - frozen evaluation inputs are explicit
    dataset: str,
    predictions: str,
    gt: str,
    output: str,
    cohort: str = typer.Option(...),
    alphabet_contract: str | None = typer.Option(None),
) -> None:
    """Persist the declared run list and evaluate one frozen matrix task.

    Parameters
    ----------
    dataset, predictions, gt, output, cohort : str
        Registry key and prediction, reference, output-prefix and cohort paths.
    alphabet_contract : str or None
        Saved vocabulary required for native AlphaNovo token IDs.
    """
    registry = importlib.import_module(f"{SHARED}.deleak")
    shared = registry.write_shared_rawbases(dataset)
    evaluator = importlib.import_module(f"{SHARED}.eval_model")
    evaluator.evaluate_model(predictions, gt, output, shared, cohort, alphabet_contract)


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def inference(ctx: typer.Context, hdf: Path, checkpoint: Path, output: Path) -> None:
    """Stage a private precursor-compatible HDF and run native inference.

    Parameters
    ----------
    ctx : typer.Context
        Additional Hydra overrides following ``--``.
    hdf, checkpoint, output : Path
        Source spectra, model checkpoint and prediction destination.
    """
    if not hdf.is_file() or not hdf.stat().st_size:
        raise FileNotFoundError(f"missing prebuilt HDF: {hdf}")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="alphanovo-hla-", dir=os.environ.get("TMPDIR")) as temporary:
        staged = Path(temporary) / hdf.name
        subprocess.run(  # noqa: S603 - explicit Python argv, no shell
            _python("experiments.benchmark.precursor_inputs", "stage", str(hdf), str(staged)), check=True
        )
        overrides = list(ctx.args)
        if overrides[:1] == ["--"]:
            overrides = overrides[1:]
        subprocess.run(  # noqa: S603 - explicit Python argv, no shell
            [
                sys.executable,
                "scripts/inference.py",
                f"inference.model.checkpoint={checkpoint}",
                f"inference.peak_path={staged}",
                f"inference.output_path={output}",
                "inference.compute_metrics=false",
                "preprocessing.min_sequence_coverage=0",
                *overrides,
            ],
            check=True,
        )


@app.command()
def finalize(  # noqa: PLR0913 - explicit adaptation and frozen-cohort inputs
    dataset: str,
    work: Path,
    gt: Path,
    models: list[str] = typer.Option(..., "--model"),
    mgf_dir: Path | None = typer.Option(None),
    *,
    flat: bool = typer.Option(default=False),
    reset: bool = typer.Option(default=False),
    cohort: Path | None = typer.Option(None),
    include_alphanovo: bool = typer.Option(default=False),
    alphabet_contract: Path | None = typer.Option(None),
    alphanovo_pred: Path | None = typer.Option(None),
) -> None:
    """Adapt selected native outputs, then score the frozen reference cohort.

    Parameters
    ----------
    dataset : str
        Registry key used for native AlphaNovo inputs.
    work, gt : Path
        Native output root and full reference table.
    models : list[str]
        External models to adapt and evaluate.
    mgf_dir, cohort, alphabet_contract, alphanovo_pred : Path or None
        Explicit input spectra, frozen cohort, native vocabulary and native predictions.
    flat, reset, include_alphanovo : bool
        Use flat prediction directories, clear prior adaptations and evaluate native predictions.
    """
    assert models, "select external models to adapt"
    assert len(set(models)) == len(models), "select each external model once"
    adapter = importlib.import_module(f"{SHARED}.external_to_predictions")
    evaluator = importlib.import_module(f"{SHARED}.eval_model")
    registry = importlib.import_module(f"{SHARED}.deleak")
    cohort = cohort or Path(os.environ.get("COHORT_PATH", str(work / "input_cohort.json")))
    for model in models:
        output = work / f"predictions_{model}" if flat and model != "rnova" else work / "predictions" / model
        if reset and output.exists():
            shutil.rmtree(output)
        output.mkdir(parents=True, exist_ok=True)
        tool = "instanovo" if model == "instanovoplus" else model
        pattern = {
            "casanovo": "grp*.mztab",
            "instanovo": "grp*.csv",
            "modanovo": "grp*.mztab",
            "primenovo": "*.tsv",
            "rnova": "*_rnova_denovo_seq.csv",
        }[tool]
        source = work / ("mgf_rnova" if tool == "rnova" else tool)
        for path in sorted(source.glob(pattern)):
            if not path.stat().st_size:
                continue
            if tool == "casanovo":
                assert mgf_dir is not None, "Casanovo adaptation requires its input MGF directory"
                adapter.write_predictions(adapter.parse_casanovo(str(path)), str(mgf_dir), str(output))
            elif tool == "instanovo":
                assert mgf_dir is not None, "InstaNovo adaptation requires its input MGF directory"
                peptide = "instanovoplus_predictions" if model == "instanovoplus" else "instanovo_predictions_beam_0"
                score = f"{model}_prediction_log_probability"
                frame = adapter.parse_instanovo(str(path), peptide, score, listcol=model == "instanovoplus")
                adapter.write_predictions(frame, str(mgf_dir), str(output))
            else:
                parser = {
                    "modanovo": adapter.parse_modanovo,
                    "primenovo": adapter.parse_primenovo,
                    "rnova": adapter.parse_rnova,
                }[tool]
                frame = parser(str(path))
                if tool != "modanovo":
                    frame["rawbase"] = path.stem.removesuffix("_rnova_denovo_seq")
                adapter.write_predictions_direct(frame, str(output))
        evaluator.evaluate_model(str(output), str(gt), str(work / f"eval_{model}"), cohort_path=str(cohort))
    if include_alphanovo:
        benchmark = registry.BENCHMARKS[dataset]
        evaluator.evaluate_model(
            str(alphanovo_pred or benchmark.pred_dirs["alphanovo"]),
            str(gt),
            str(work / "eval_alphanovo"),
            cohort_path=str(cohort),
            alphabet_contract=alphabet_contract or benchmark.alphabet_contract("alphanovo"),
        )


@app.command()
def render(*, class_i: bool = typer.Option(default=False), jobs: int = typer.Option(4, min=1)) -> None:
    """Render the retained HLA panel families inside one allocation.

    Parameters
    ----------
    class_i : bool
        Render only the class-I length and motif producers, sequentially.
    jobs : int
        Maximum concurrent panel producers for the complete family.
    """
    if class_i:
        modules = [("hla_1.make_pxd6939_hla1_length_recall", []), ("hla_1.make_pxd6939_hla1_motif_mirror", [])]
        jobs = 1
    else:
        modules = [
            (module, args)
            for args in ([], ["--deleaked"])
            for module in ("hla_1.make_pxd6939_hla1_length_recall", "hla_2.make_pxd6939_length_recall")
        ]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [
            pool.submit(subprocess.run, _python(f"experiments.immunopeptidomics.{module}", *args), check=True)
            for module, args in modules
        ]
        for future in futures:
            future.result()


if __name__ == "__main__":
    app()
