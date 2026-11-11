"""Read a protein FASTA in fixed-size byte partitions.

A protein FASTA is cut into fixed-size byte ranges. Each range holds the
complete protein records whose header line starts inside it, so a file always
yields the same partitions, whatever the number of workers reading them.
"""

import math
from collections.abc import Iterator
from pathlib import Path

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
