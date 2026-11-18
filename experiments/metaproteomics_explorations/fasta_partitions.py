"""Read a protein FASTA in fixed-size byte partitions.

A protein FASTA is cut into fixed-size byte ranges. Each range holds the
complete protein records whose header line starts inside it, so a file always
yields the same partitions, whatever the number of workers reading them.
"""

import math
from collections.abc import Callable, Iterator
from pathlib import Path

from alphanovo.utils.fasta_mapping import scan_protein_slices

PARTITION_BYTES = 64 * 1024**2


def partition_count(path: Path, partition_bytes: int = PARTITION_BYTES) -> int:
    """Return the number of byte partitions of a FASTA file, at least one.

    Parameters
    ----------
    path : Path
        Uncompressed FASTA file.
    partition_bytes : int
        Bytes per partition.

    Returns
    -------
    int
        Number of partitions.
    """
    return max(1, math.ceil(Path(path).stat().st_size / partition_bytes))


def read_fasta_partition(
    path: Path, partition: int, partition_bytes: int = PARTITION_BYTES
) -> Iterator[tuple[str, str]]:
    """Yield the complete FASTA records whose header starts in one byte range.

    Parameters
    ----------
    path : Path
        Uncompressed FASTA file.
    partition : int
        Zero-based partition index covering bytes
        ``[partition * partition_bytes, (partition + 1) * partition_bytes)``.
    partition_bytes : int
        Bytes per partition.

    Yields
    ------
    tuple[str, str]
        Header without ``>`` and the concatenated sequence.

    Example
    -------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from experiments.metaproteomics_explorations.fasta_partitions import read_fasta_partition
    >>> with TemporaryDirectory(dir=".") as directory:
    ...     fasta = Path(directory) / "toy.fasta"
    ...     _ = fasta.write_text(">a\\nPEP\\nTIDE\\n>b\\nKK\\n")
    ...     [list(read_fasta_partition(fasta, partition, 8)) for partition in range(3)]
    [[('a', 'PEPTIDE')], [('b', 'KK')], []]
    """
    start, end = partition * partition_bytes, (partition + 1) * partition_bytes
    with Path(path).open("rb") as handle:
        if start:
            handle.seek(start - 1)
            handle.readline()
        header: str | None = None
        chunks: list[str] = []
        while header is not None or handle.tell() < end:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            if line.startswith(b">"):
                if header is not None:
                    yield header, "".join(chunks)
                if offset >= end:
                    return
                header = line[1:].decode("utf-8").rstrip("\r\n")
                chunks = []
            elif header is not None:
                chunks.append(line.decode("utf-8").strip())
        if header is not None:
            yield header, "".join(chunks)


def scan_partitions[Result](
    fastas: dict[str, Path],
    scan_partition: Callable[[tuple[str, Path, int]], Result],
    workers: int,
    partition_bytes: int = PARTITION_BYTES,
) -> dict[str, list[Result]]:
    """Apply a scan to every byte partition of each FASTA in forked worker processes.

    Parameters
    ----------
    fastas : dict of str to Path
        Uncompressed FASTA file per name.
    scan_partition : Callable[[tuple[str, Path, int]], Result]
        Called with the name, the FASTA and the partition index of one task; a closure over
        large read-only state such as a peptide automaton is shared with the workers.
    workers : int
        Worker processes, see :func:`alphanovo.utils.fasta_mapping.scan_protein_slices`.
    partition_bytes : int
        Bytes per partition.

    Returns
    -------
    dict of str to list
        The results of each FASTA in partition order.

    Example
    -------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from experiments.metaproteomics_explorations.fasta_partitions import read_fasta_partition, scan_partitions
    >>> with TemporaryDirectory(dir=".") as directory:
    ...     fasta = Path(directory) / "toy.fasta"
    ...     _ = fasta.write_text(">a\\nPEP\\nTIDE\\n>b\\nKK\\n")
    ...     scan_partitions({"toy": fasta}, lambda task: len(list(read_fasta_partition(*task[1:], 8))), 1, 8)
    {'toy': [1, 1, 0]}
    """
    tasks = [
        (name, Path(path), partition)
        for name, path in fastas.items()
        for partition in range(partition_count(Path(path), partition_bytes))
    ]

    def scan_tasks(selected: list[tuple[str, Path, int]]) -> list[Result]:
        return [scan_partition(task) for task in selected]

    results = [result for part in scan_protein_slices(scan_tasks, tasks, workers) for result in part]
    return {
        name: [result for (task_name, _, _), result in zip(tasks, results, strict=True) if task_name == name]
        for name in fastas
    }
