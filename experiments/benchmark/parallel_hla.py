"""Run independent HLA evaluations with bounded process-level concurrency."""

from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from experiments.immunopeptidomics.shared.eval_model import evaluate_model


@dataclass(frozen=True)
class HlaEvaluationTask:
    """Inputs for one HLA model evaluation.

    Parameters
    ----------
    prediction_dir : str
        Directory containing the model predictions.
    reference_path : str
        Path to the frozen reference parquet file.
    output_prefix : str
        Prefix for every evaluation output.
    cohort_path : str
        Path to the frozen cohort description and spectrum membership.
    """

    prediction_dir: str
    reference_path: str
    output_prefix: str
    cohort_path: str
    alphabet_contract: str | None = None


def _run_hla_evaluation(task: HlaEvaluationTask) -> str:
    evaluate_model(
        task.prediction_dir,
        task.reference_path,
        task.output_prefix,
        cohort_path=task.cohort_path,
        alphabet_contract=task.alphabet_contract,
    )
    return task.output_prefix


def run_hla_evaluations(tasks: Iterable[HlaEvaluationTask], workers: int) -> list[str]:
    """Evaluate HLA models concurrently while preserving task order.

    Parameters
    ----------
    tasks : iterable of HlaEvaluationTask
        Complete evaluations to run. Output prefixes must be globally unique.
    workers : int
        Maximum number of worker processes.

    Returns
    -------
    list of str
        Output prefixes in the same order as ``tasks``.

    Raises
    ------
    ValueError
        If ``workers`` is less than one or output prefixes are not unique.
    """
    if workers < 1:
        raise ValueError("workers must be positive")

    task_batch = tuple(tasks)
    output_prefixes = [task.output_prefix for task in task_batch]
    if len(output_prefixes) != len(set(output_prefixes)):
        raise ValueError("HLA evaluation output prefixes must be unique")
    if not task_batch:
        return []

    with ProcessPoolExecutor(max_workers=min(workers, len(task_batch))) as executor:
        return list(executor.map(_run_hla_evaluation, task_batch))
