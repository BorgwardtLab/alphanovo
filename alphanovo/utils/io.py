"""io.py.

I/O utilities.
"""

import importlib.util
import json
import os
import pickle
import random
import shutil
import time
from collections.abc import Generator, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from rich.progress import Progress, track

_numpy_generators: dict[int, np.random.Generator] = {}


def seed_worker(worker_id: int) -> None:
    """Initialize random number generators for a DataLoader worker.

    This function is intended to be used as the ``worker_init_fn`` argument
    to a PyTorch DataLoader. It seeds both a numpy Generator (stored in a
    module-level dict for later retrieval) and Python's ``random`` module.

    Parameters
    ----------
    worker_id : int
        The worker ID assigned by PyTorch's DataLoader.

    See Also
    --------
    get_worker_rng : Retrieve the seeded numpy Generator for the current worker.

    Example
    -------
    >>> import torch
    >>> from torch.utils.data import DataLoader, TensorDataset
    >>> from alphanovo.utils.io import seed_worker
    >>> dataset = TensorDataset(torch.arange(8))
    >>> loader = DataLoader(dataset, worker_init_fn=seed_worker, num_workers=0)
    >>> isinstance(loader, DataLoader)
    True
    """
    worker_seed = torch.initial_seed() % 2**32
    _numpy_generators[worker_id] = np.random.default_rng(worker_seed)
    random.seed(worker_seed)


def get_worker_rng() -> np.random.Generator:
    """Retrieve the seeded numpy Generator for the current DataLoader worker.

    This function returns the numpy random Generator that was initialized
    by :func:`seed_worker` for the current worker process. If called from
    the main process (i.e., outside a DataLoader worker), it returns the
    generator for worker ID 0.

    Returns
    -------
    np.random.Generator
        The seeded numpy random Generator for the current worker.

    Raises
    ------
    RuntimeError
        If called from a DataLoader worker whose ``worker_init_fn`` was not
        set to :func:`seed_worker`.

    See Also
    --------
    seed_worker : Initialize the random generators for a worker.

    Example
    -------
    >>> import numpy as np
    >>> from alphanovo.utils.io import get_worker_rng
    >>> rng = get_worker_rng()
    >>> isinstance(rng, np.random.Generator)
    True
    >>> rng.random(3).shape
    (3,)
    """
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None:
        wid = worker_info.id
        if wid not in _numpy_generators:
            raise RuntimeError(f"No RNG for worker {wid}. Pass worker_init_fn=seed_worker to your DataLoader.")
        return _numpy_generators[wid]
    if 0 not in _numpy_generators:
        _numpy_generators[0] = np.random.default_rng(torch.initial_seed() % 2**32)
    return _numpy_generators[0]


def retrieve_first_n_files(directory: str, n: int) -> list[str]:
    """Get the first n files in a directory.

    Parameters
    ----------
    directory : str
        The path of the directory to scan.
    n : int
        The number of files to retrieve.

    Returns
    -------
    list[str]
        A list containing the names of the first n files in the directory.
    """
    file_names = []
    with os.scandir(directory) as it:
        for entry in it:
            if entry.is_file():
                file_names.append(entry.name)
                if len(file_names) >= n:
                    break
    return file_names


def retry(func: Any, max_retries: int = 3, delay: int = 2) -> Any:
    """A retry decorator to fix I/O issues."""

    def wrapper(*args, **kwargs) -> Any:
        for i in range(max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Failure {i + 1}: {e!s}")
                time.sleep(delay)
        raise Exception(f"Still failed after {max_retries} attempts.")  # noqa: TRY002

    return wrapper


def concatenate_files(paths: Iterable[Path], destination: Path) -> None:
    """Copy files one after another into a new file, ending each with a newline.

    The newline keeps a FASTA without a final line break from merging its last sequence with
    the next file's first header.

    Parameters
    ----------
    paths : iterable of pathlib.Path
        Files to copy, in order.
    destination : pathlib.Path
        File to create.

    Example
    -------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from alphanovo.utils.io import concatenate_files
    >>> directory = Path(tempfile.mkdtemp())
    >>> _ = (directory / "a.fasta").write_text(">a\\nPEPTIDEK")
    >>> _ = (directory / "b.fasta").write_text(">b\\nACDEK\\n")
    >>> concatenate_files([directory / "a.fasta", directory / "b.fasta"], directory / "ab.fasta")
    >>> print((directory / "ab.fasta").read_text(), end="")
    >a
    PEPTIDEK
    >b
    ACDEK
    <BLANKLINE>
    """
    with destination.open("xb") as output:
        for path in paths:
            with path.open("rb") as source:
                shutil.copyfileobj(source, output, 8 * 1024 * 1024)
            output.write(b"\n")


def dict2json(data: dict, file_path: str) -> None:
    """Write a Python dictionary to a JSON file.

    Parameters
    ----------
    data : dict
        The Python dictionary to be written.
    file_path : str
        The file path where the JSON data will be saved.
    """
    with open(file_path, "w") as f:
        json.dump(data, f)


def json2dict(file_path: str) -> dict:
    """Read a JSON file and return a Python dictionary.

    Parameters
    ----------
    file_path : str
        The file path of the JSON file to be read.

    Returns
    -------
    dict
        A Python dictionary with the data from the JSON file.
    """
    with open(file_path) as f:
        return json.load(f)


def read_fasta(
    file_path: str,
    total_lines: int | None = None,
) -> Generator[tuple[str, str]]:
    """Read a FASTA file and yield sequences with progress tracking.

    Parameters
    ----------
    file_path : str
        The path to the FASTA file.
    total_lines : int, optional
        The total number of lines in the file for progress tracking.

    Yields
    ------
    tuple[str, str]
        A tuple of (sequence_identifier, sequence).
    """
    if not total_lines:
        total_lines = sum(1 for _ in track(open(file_path), description="[green]Getting total..."))  # noqa: SIM115
    with Progress() as progress:
        task = progress.add_task("[green]Reading...", total=total_lines)

        with open(file_path) as f:
            seq_id, seq_data = None, []
            for line_ in f:
                progress.update(task, advance=1)
                line = line_.strip()

                if line.startswith(">"):
                    if seq_id:
                        yield seq_id, "".join(seq_data)
                    seq_id, seq_data = line[1:], []
                else:
                    seq_data.append(line)

            if seq_id:
                yield seq_id, "".join(seq_data)


def make_dir(
    directory: str | Path,
) -> None:
    """Create a directory idempotently, ignoring if it already exists.

    Parameters
    ----------
    directory : str or Path
        Directory path to be created.
    """
    try:
        if isinstance(directory, str):
            directory = Path(directory)

        directory.mkdir(parents=True)
    except OSError:
        msg = f"Creation of the directory {directory} failed, probably already exists"

        logger.warning(msg)

    else:
        msg = f"Successfully created the directory {directory}"

        logger.success(msg)


def save_obj(path: Path, obj: Any) -> None:
    make_dir(path.parent)

    if path is None:
        raise ValueError("Path is None")
    if not path.suffix == ".pkl":
        raise ValueError(f"File {path} is not a pickle file")
    if not os.path.exists(path):
        msg = f"Folder {path.parent} does not exist, creating..."
        make_dir(path.parent)
        logger.info(msg)

    logger.info(f"Saving object to {path}")

    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_obj(
    path: Path,
) -> Any:
    """Load a pickle object from path.

    Parameters
    ----------
    path : Path
        Path to the pickle file.

    Returns
    -------
    Any
        The loaded object.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    NotADirectoryError
        If the path is not a file.
    ValueError
        If the file is not a pickle file (.pkl extension).

    Warning
    -------
    Pickle loading can execute arbitrary code. Only load files from trusted sources.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File {path} does not exist")
    if not os.path.isfile(path):
        raise NotADirectoryError(f"File {path} is not a file")
    if not path.suffix == ".pkl":
        raise ValueError(f"File {path} is not a pickle file")
    logger.info(f"Loading object from {path}")
    with open(path, "rb") as f:
        return pickle.load(f)  # noqa: S301


def calculate_and_create_subdirs(
    base_dir: str,
    num_files: int,
    files_per_dir: int,
    subdir_prefix: str = "subdir_",
) -> None:
    """Calculate the number of subdirectories needed and create them.

    Parameters
    ----------
    base_dir : str
        The directory where subdirectories will be created.
    num_files : int
        Known number of files.
    files_per_dir : int
        Maximum number of files each directory can hold.
    subdir_prefix : str, default="subdir_"
        Prefix for naming subdirectories.
    """
    # Calculate the number of subdirectories needed using ceiling division
    num_subdirs = -(-num_files // files_per_dir)  # Equivalent to math.ceil(num_files / files_per_dir)

    # Create the subdirectories
    for i in range(num_subdirs):
        os.makedirs(os.path.join(base_dir, f"{subdir_prefix}{i + 1}"), exist_ok=True)


def save_file_to_subdir(
    dest_dir: str,
    file_index: int,
    files_per_dir: int,
    subdir_prefix: str = "subdir_",
) -> str:
    """Determine subdirectory for a file based on its index.

    Parameters
    ----------
    dest_dir : str
        Destination directory path.
    file_index : int
        Index of the file in the list of files.
    files_per_dir : int
        Maximum number of files per subdirectory.
    subdir_prefix : str, default="subdir_"
        Prefix for naming subdirectories.

    Returns
    -------
    str
        Path to the subdirectory where the file should be saved.
    """
    # Determine the subdirectory the file should go into
    subdir_index = file_index // files_per_dir + 1
    dest_subdir = os.path.join(dest_dir, f"{subdir_prefix}{subdir_index}")

    # Make sure the destination subdirectory exists
    os.makedirs(dest_subdir, exist_ok=True)

    return dest_subdir


def locate_file_by_index(
    file_index: int,
    files_per_dir: int,
    parent_dir: str,
) -> str:
    """Locate a file based on its index."""
    # Calculate the subdirectory index based on the file index
    subdir_index, file_name = divmod(file_index, files_per_dir)
    return os.path.join(parent_dir, f"{subdir_index}/{file_name}.pt")


def import_from_path(name: str, path: str) -> Any:
    """Import a module from the given file path.

    Parameters
    ----------
    name : str
        The name of the module.
    path : str
        The path to the Python file to import.

    Returns
    -------
    Any
        The loaded module.

    Warning
    -------
    Dynamic imports execute arbitrary code. Only import files from trusted sources.
    """
    # Create a module spec from the file location
    spec = importlib.util.spec_from_file_location(name, path)

    assert spec is not None

    # Create a new module based on the spec
    module = importlib.util.module_from_spec(spec)

    # Execute the module, making its contents available
    spec.loader.exec_module(module)

    return module
