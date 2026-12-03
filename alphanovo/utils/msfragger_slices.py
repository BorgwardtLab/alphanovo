"""Search MSFragger database slices as tasks of one job array inside FragPipe's slice script.

FragPipe splits a large database with ``msfragger_pep_split.py`` from its own tools folder and
searches the slices one after another in the search job. The slices are independent until
FragPipe merges their scores. FragPipe runs the script with the Python it is configured with,
so a wrapper in that place hands the call to :func:`main`, which runs the script with only the
loop that starts the slices replaced: every slice becomes one task of a submitit job array with
its own CPUs and heap, and the search job waits for the array before FragPipe merges the slices.
Splitting, expect-value fitting and merging stay FragPipe's code, so the merged pepXML and pin
files match a sequential search. The tasks read the slice folders and acquisitions of the search
job, so both must be on storage every node can reach. Validated with ``calibrate_mass = 0``.
"""

import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import submitit

SLICE_SCRIPT_NAME = "msfragger_pep_split.py"
HEAP_OPTION = re.compile(r"-Xmx\d+G")
THREADS_LINE = re.compile(r"^num_threads\s*=\s*\d+", re.MULTILINE)
POLL_SECONDS = 30


def load_slice_script(script: Path) -> ModuleType:
    """Import FragPipe's slice script, which parses ``sys.argv`` and splits the database on import.

    Parameters
    ----------
    script : pathlib.Path
        FragPipe's ``msfragger_pep_split.py``.

    Returns
    -------
    types.ModuleType
        The script as a module, before its ``main`` runs.
    """
    # The merge step sends FragPipe's functions to worker processes, which look them up by module name.
    spec = importlib.util.spec_from_file_location("msfragger_pep_split", script)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load FragPipe's slice script: {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def with_heap(command: list[str], heap_gb: int) -> list[str]:
    """Replace the MSFragger heap of FragPipe's Java command.

    Parameters
    ----------
    command : list of str
        FragPipe's Java command for MSFragger, with one ``-Xmx<n>G`` option.
    heap_gb : int
        Heap of one slice task.

    Returns
    -------
    list of str
        The command with the slice task's heap.

    Examples
    --------
    >>> with_heap(["java", "-jar", "-Xmx400G", "MSFragger.jar"], 100)
    ['java', '-jar', '-Xmx100G', 'MSFragger.jar']
    """
    heaps = [index for index, part in enumerate(command) if HEAP_OPTION.fullmatch(part)]
    if len(heaps) != 1:
        raise ValueError(f"Expected one -Xmx<n>G option in the MSFragger command: {command}")
    return [*command[: heaps[0]], f"-Xmx{heap_gb}G", *command[heaps[0] + 1 :]]


def search_slice(command: list[str], parameters: Path, index: int, infiles: list[str]) -> None:
    """Search one database slice with every CPU of the task, as an array task.

    Parameters
    ----------
    command : list of str
        MSFragger Java command with the slice task's heap.
    parameters : pathlib.Path
        The slice's MSFragger parameters, in the slice's folder.
    index : int
        Slice number, passed to MSFragger as ``--partial``.
    infiles : list of str
        Acquisitions to search.
    """
    text, count = THREADS_LINE.subn(f"num_threads = {len(os.sched_getaffinity(0))}", parameters.read_text())
    if count != 1:
        raise ValueError(f"Expected one num_threads line in {parameters}")
    parameters.write_text(text)
    with (parameters.parent / "slice.log").open("wb") as log:
        subprocess.run(  # noqa: S603
            [*command, parameters.name, *infiles, "--partial", str(index)],
            cwd=parameters.parent,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def _print_log(index: int, total: int, parameters: Path) -> None:
    print(f"===== DB split {index + 1} of {total} =====", flush=True)
    sys.stdout.buffer.write((parameters.parent / "slice.log").read_bytes())
    sys.stdout.flush()


def search_slice_array(module: ModuleType, infiles: list[Path], settings: dict) -> None:
    """Search every database slice as one task of a job array and wait for all of them.

    The first failed task cancels the others and raises. Stopping the search job, for example
    by cancelling it, cancels the array too.

    Parameters
    ----------
    module : types.ModuleType
        FragPipe's slice script after it wrote each slice's database and parameters.
    infiles : list of pathlib.Path
        Acquisitions to search.
    settings : dict
        ``heap_gb`` of each task, submitit ``executor`` arguments and task ``resources``.
    """
    command = with_heap([os.fspath(part) for part in module.msfragger_cmd], settings["heap_gb"])
    parameters = list(module.param_part_paths)
    executor = submitit.AutoExecutor(**settings["executor"])
    executor.update_parameters(**settings["resources"])
    files = [os.fspath(path) for path in infiles]
    jobs = executor.map_array(
        search_slice, [command] * len(parameters), parameters, range(len(parameters)), [files] * len(parameters)
    )
    print(f"STARTED: {len(jobs)} DB splits as job array {jobs[0].job_id.split('_')[0]}", flush=True)
    index_of = {job.job_id: index for index, job in enumerate(jobs)}
    try:
        for job in submitit.helpers.as_completed(jobs, poll_frequency=POLL_SECONDS):
            index = index_of[job.job_id]
            try:
                job.result()
            except Exception as error:
                if (parameters[index].parent / "slice.log").exists():
                    _print_log(index, len(jobs), parameters[index])
                raise RuntimeError(f"MSFragger DB split {index + 1} failed in job {job.job_id}") from error
            print(f"DONE: DB split {index + 1} of {len(jobs)} in job {job.job_id}", flush=True)
    finally:
        for job in jobs:
            if not job.done():
                job.cancel(check=False)
    for index, path in enumerate(parameters):
        _print_log(index, len(jobs), path)


def _stop(signal_number: int, _frame: object) -> None:
    raise SystemExit(128 + signal_number)


def main(arguments: list[str]) -> None:
    """Run FragPipe's slice script with every slice searched as a job array task.

    Parameters
    ----------
    arguments : list of str
        A JSON file with the array's ``heap_gb``, submitit ``executor`` arguments and task
        ``resources``, then FragPipe's slice script and the arguments FragPipe passes to it.
    """
    settings_path, script, *script_arguments = arguments
    settings = json.loads(Path(settings_path).read_text())
    # Slurm stops a cancelled search with SIGTERM; leaving through Python cancels the array.
    signal.signal(signal.SIGTERM, _stop)
    sys.argv = [script, *script_arguments]
    module = load_slice_script(Path(script))
    module.run_msfragger = lambda infiles: search_slice_array(module, infiles, settings)
    module.main()
