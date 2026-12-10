"""io.py.

I/O utilities.
"""

import gzip
import importlib.util
import json
import os
import pickle
import secrets
import shutil
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TextIO

import pandas as pd
from loguru import logger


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


def dict2json(data: dict, file_path: str | Path) -> None:
    """Write a dictionary to a new JSON file with sorted keys and two-space indentation.

    The JSON is written to a hidden sibling and renamed into place once complete, so a job killed
    mid-write leaves no partial file. An existing file is never overwritten.

    Parameters
    ----------
    data : dict
        Record to write, without NaN or infinite values.
    file_path : str or pathlib.Path
        New JSON file. Its parent directories are created.
    """
    path = Path(file_path)
    if path.exists():
        raise FileExistsError(path)
    with atomic_output_path(path) as temporary:
        temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def json2dict(file_path: str | Path) -> dict:
    """Read a JSON file and return a Python dictionary.

    Parameters
    ----------
    file_path : str or pathlib.Path
        The file path of the JSON file to be read.

    Returns
    -------
    dict
        A Python dictionary with the data from the JSON file.
    """
    with open(file_path) as f:
        return json.load(f)


def write_tsv_atomic(frame: pd.DataFrame, path: Path) -> None:
    """Atomically replace a tab-separated table with column headers.

    Parameters
    ----------
    frame : pandas.DataFrame
        Table to write without its index.
    path : pathlib.Path
        Destination file.
    """
    with atomic_output_path(path) as temporary:
        frame.to_csv(temporary, sep="\t", index=False)


@contextmanager
def atomic_output_path(path: Path) -> Iterator[Path]:
    """Yield a hidden sibling path, then rename it over ``path`` once the block succeeds.

    The caller creates the file at that path, so it gets the permissions and default ACLs of a
    file written directly to ``path``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{secrets.token_hex(8)}")
    try:
        yield temporary_path
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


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


def open_fasta(fasta_path: Path) -> TextIO:
    """Open a plain or gzip-compressed FASTA for reading text.

    Parameters
    ----------
    fasta_path : pathlib.Path
        FASTA file; ``*.gz`` files are decompressed while reading.

    Returns
    -------
    typing.TextIO
        Text handle to the file.
    """
    if str(fasta_path).lower().endswith(".gz"):
        return gzip.open(fasta_path, "rt", encoding="utf-8")
    return open(fasta_path, encoding="utf-8")


def read_fasta_records(fasta_path: str | Path) -> Iterator[tuple[str, str]]:
    """Stream the records of a plain or gzip-compressed FASTA.

    Parameters
    ----------
    fasta_path : str | pathlib.Path
        FASTA file; ``*.gz`` files are decompressed while reading.

    Yields
    ------
    tuple of (str, str)
        The full header without its leading ``>`` and the concatenated sequence.

    Example
    -------
    >>> from pyprojroot import here
    >>> from alphanovo.utils.io import read_fasta_records
    >>> next(read_fasta_records(here() / "tests/test_data/toy_proteome.fasta"))
    ('TOY_PROT_ALPHA', 'ACDEFGHIKLM')
    """
    header: str | None = None
    sequence: list[str] = []
    with open_fasta(Path(fasta_path)) as handle:
        for line in handle:
            line = line.strip()  # noqa: PLW2901
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(sequence)
                header, sequence = line[1:], []
            else:
                sequence.append(line)
    if header is not None:
        yield header, "".join(sequence)


def write_fasta_records(fasta_path: Path, records: Iterable[tuple[str, str]]) -> None:
    """Write FASTA records with each sequence on one line, replacing any existing file.

    Parameters
    ----------
    fasta_path : pathlib.Path
        Destination FASTA.
    records : Iterable[tuple[str, str]]
        Headers without their leading ``>`` and sequences, as :func:`read_fasta_records` yields them.

    Example
    -------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from alphanovo.utils.io import read_fasta_records, write_fasta_records
    >>> path = Path(tempfile.mkdtemp()) / "proteins.fasta"
    >>> write_fasta_records(path, [("sp|P1|REF", "PEPTIDEK"), ("a|entrap_1|entrap_1", "KEDITPEP")])
    >>> path.read_text()
    '>sp|P1|REF\\nPEPTIDEK\\n>a|entrap_1|entrap_1\\nKEDITPEP\\n'
    """
    with fasta_path.open("w", encoding="utf-8") as handle:
        handle.writelines(f">{header}\n{sequence}\n" for header, sequence in records)


def resolve_peak_paths(peak_path: str | Path) -> tuple[list[Path], str]:
    """Resolve spectrum inputs from HDF files, HDF directories, or Arrow split directories.

    Parameters
    ----------
    peak_path : str | pathlib.Path
        Single HDF file, directory of HDF files, Arrow split directory containing
        ``data-*-of-*.arrow`` shards, or parent directory containing a ``validation``,
        ``test``, or ``train`` Arrow split.

    Returns
    -------
    tuple[list[pathlib.Path], str]
        Resolved list of input paths and stem name derived from ``peak_path``.
    """
    path = Path(peak_path)
    if path.is_dir():
        hdf_files = sorted(path.glob("*.hdf"))
        if hdf_files:
            return hdf_files, path.stem

        arrow_shards = sorted(path.glob("data-*-of-*.arrow"))
        if arrow_shards:
            return [path], path.stem

        for split_name in ("validation", "test", "train"):
            split_dir = path / split_name
            split_arrows = sorted(split_dir.glob("data-*-of-*.arrow"))
            if split_arrows:
                return [split_dir], path.stem

        raise FileNotFoundError(f"No HDF files or Arrow shards found in {path}")

    return [path], path.stem
