# -*- coding: utf-8 -*-
"""io.py

I/O utilities.
"""

import importlib.util
import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Tuple, Union
import torch
from rich.progress import Progress, track
import numpy as np
import random
from loguru import logger

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def retrieve_first_n_files(directory: str, n: int) -> List[str]:
    """
    Get the first n files in a directory.

    Args:
        directory (str): The path of the directory to scan.
        n (int): The number of files to retrieve.

    Returns:
        List[str]: A list containing the names of the first n files in the directory.
    """
    file_names = []
    with os.scandir(directory) as it:
        for entry in it:
            if entry.is_file():
                file_names.append(entry.name)
                if len(file_names) >= n:
                    break
    return file_names


def retry(func, max_retries=3, delay=2):
    """A retry decorator to fix I/O issues."""

    def wrapper(*args, **kwargs):
        for i in range(max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                logger.warning(f"Failure {i+1}: {str(e)}")
                time.sleep(delay)
        raise Exception(f"Still failed after {max_retries} attempts.")

    return wrapper


def dict2json(data: Dict, file_path: str) -> None:
    """
    Writes a Python dictionary to a JSON file.

    Args:
        data (Dict): The Python dictionary to be written.
        file_path (str): The file path where the JSON data will be saved.

    Returns:
        None
    """
    with open(file_path, "w") as f:
        json.dump(data, f)


def json2dict(file_path) -> Dict:
    """
    Reads a JSON file and returns a Python dictionary.

    Args:
        file_path (str): The file path of the JSON file to be read.

    Returns:
        Dict: A Python dictionary with the data from the JSON file.
    """
    with open(file_path, "r") as f:
        data = json.load(f)
    return data


def read_fasta(
    file_path: str,
    only_seq_id: bool = False,
    total_lines: Union[int, None] = None,
) -> Generator[Union[str, Tuple[str, str]], None, None]:
    """Read a FASTA file, and optionally yield only sequence identifier while tracking
        progress.

    Args:
        file_path (str): The path to the FASTA file.
        only_seq_id (bool, optional): If True, yields only the sequence identifier.
            Otherwise, yields a tuple of sequence identifier and sequence.
            Defaults to False.
        total_lines (Union[int, None], optional): The total number of lines in the file.

    Yields:
        Union[str, Tuple[str, str]]: Either the sequence identifier or a tuple of
            sequence identifier and sequence.
    """
    if not total_lines:
        total_lines = sum(
            1
            for _ in track(
                open(file_path), description="[green]Getting total..."
            )
        )
    with Progress() as progress:
        task = progress.add_task("[green]Reading...", total=total_lines)

        with open(file_path, "r") as f:
            seq_id, seq_data = None, []
            for line in f:
                progress.update(task, advance=1)
                line = line.strip()

                if line.startswith(">"):
                    if seq_id:
                        yield seq_id, "".join(seq_data)
                    seq_id, seq_data = line[1:], []
                else:
                    seq_data.append(line)

            if seq_id:
                yield seq_id, "".join(seq_data)


def make_dir(
    directory: Union[str, Path],
    verbose: bool = True,
    temporary: bool = False,
) -> None:
    """Idempotent function making directory and does not stop if it is already
    created.

    Args:
        directory (str): directory to be created
        temporary (bool): whether or not the output should stay in the stdout.
    """

    try:
        if isinstance(directory, str):
            directory = Path(directory)

        directory.mkdir(parents=True)  # type: ignore
    except OSError:
        msg = f"Creation of the directory {directory} failed, probably already exists"

        logger.warning(msg)

    else:
        msg = f"Successfully created the directory {directory}"

        logger.success(msg)



def save_obj(
    path: Path, obj
) -> None:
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
    """Loads pickle object from path.

    Args:
        path (Path): path to pickle file

    Raises:
        FileNotFoundError: if file does not exist
        NotADirectoryError: if file is not a file
        ValueError: if file is not a pickle file

    Returns:
        Any: loaded object
    """

    if not os.path.exists(path):
        raise FileNotFoundError(f"File {path} does not exist")
    if not os.path.isfile(path):
        raise NotADirectoryError(f"File {path} is not a file")
    if not path.suffix == ".pkl":
        raise ValueError(f"File {path} is not a pickle file")
    logger.info(f"Loading object from {path}")
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return obj


def calculate_and_create_subdirs(
    base_dir: str,
    num_files: int,
    files_per_dir: int,
    subdir_prefix: str = "subdir_",
):
    """Calculate the number of subdirectories needed and create them.

    Args:
        base_dir (str): The directory where subdirectories will be created.
        num_files (int): Known number of files.
        files_per_dir (int): Maximum number of files each directory can hold.
        subdir_prefix (str, optional): Prefix for naming subdirectories. Defaults to "subdir_".
    """
    # Calculate the number of subdirectories needed using ceiling division
    num_subdirs = -(
        -num_files // files_per_dir
    )  # Equivalent to math.ceil(num_files / files_per_dir)

    # Create the subdirectories
    for i in range(num_subdirs):
        os.makedirs(
            os.path.join(base_dir, f"{subdir_prefix}{i+1}"), exist_ok=True
        )


def save_file_to_subdir(
    dest_dir: str,
    file_index: int,
    files_per_dir: int,
    subdir_prefix: str = "subdir_",
):
    """Save a file to a specific subdirectory based on its index.

    Args:
        file_name (str): The name of the file to be moved.
        source_dir (str): Source directory path.
        dest_dir (str): Destination directory path.
        file_index (int): Index of the file in the list of files.
        files_per_dir (int): Maximum number of files per subdirectory.
        subdir_prefix (str, optional): Prefix for naming subdirectories. Defaults to "subdir_".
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
) -> Tuple[str, str]:
    """Locate a file based on its index."""
    # Calculate the subdirectory index based on the file index
    subdir_index, file_name = divmod(file_index, files_per_dir)
    return os.path.join(parent_dir, f"{subdir_index}/{file_name}.pt")


def import_from_path(name: str, path: str):
    """Import a module from the given file path.

    Args:
        name: The name of the module.
        path: The path to the Python file to import.

    Returns:
        The loaded module.
    """
    # Create a module spec from the file location
    spec = importlib.util.spec_from_file_location(name, path)

    # Create a new module based on the spec
    module = importlib.util.module_from_spec(spec)

    # Execute the module, making its contents available
    spec.loader.exec_module(module)

    return module
