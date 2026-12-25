"""Disk-backed exact peptide search with a sampled six-residue index."""

import json
import mmap
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np

from alphanovo.utils.peptides import normalize_peptide_sequence

INDEX_VERSION = 1  # Bump when the format or bundled reference recipe changes.
MIN_PEPTIDE_LENGTH = 6
SEED = 6
STRIDE = 5
SHARD_RESIDUES = 128_000_000


class Protein(NamedTuple):
    source: str
    header: str
    sequence: str
    variant_site: int = 0  # one-based, or zero for an unmodified record


def _write_shard(directory: Path, proteins: dict[str, list[tuple[str, str, int]]]) -> None:
    """Store each sequence once per shard, retaining every source and original spelling."""
    directory.mkdir()
    starts = []
    with (directory / "headers").open("wb") as headers, (directory / "sequences").open("wb") as sequences:
        for sequence, annotations in proteins.items():
            starts.append((sequences.tell(), headers.tell()))
            headers.write(json.dumps(annotations).encode() + b"\n")
            sequences.write(sequence.encode("ascii") + b"\0")
    np.save(directory / "starts", np.array(starts, dtype=np.int64))
    text = (directory / "sequences").read_bytes().replace(b"L", b"I")
    count = max(0, (len(text) - SEED) // STRIDE + 1)
    seeds = np.ndarray(count, dtype=f"S{SEED}", buffer=text, strides=(STRIDE,))
    order = np.argsort(seeds)
    np.save(directory / "seeds", seeds[order])
    np.save(directory / "positions", (order * STRIDE).astype(np.int32))


def build_index(output: Path, records: Iterable[Protein], sources: dict[str, str]) -> None:
    """Publish an immutable directory only after all shards have been written."""
    if output.exists():
        raise FileExistsError(f"Choose a new directory for the index. Already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        # Only the staging area should inherit TemporaryDirectory's owner-only permissions.
        directory = Path(temp) / "index"
        directory.mkdir()
        proteins = {}
        residues = shards = 0
        for source, header, raw_sequence, site in records:
            sequence = raw_sequence.upper().removesuffix("*")
            if not header.strip() or not sequence or not sequence.isascii() or not sequence.replace("*", "X").isalpha():
                raise ValueError(f"Invalid FASTA record in {source}: {header}")
            if residues >= SHARD_RESIDUES:
                _write_shard(directory / str(shards), proteins)
                proteins.clear()
                residues = 0
                shards += 1
            if sequence not in proteins:
                residues += len(sequence) + 1
                proteins[sequence] = []
            proteins[sequence].append((source, header, site))
        if not proteins:
            raise ValueError("No proteins to index")
        _write_shard(directory / str(shards), proteins)
        manifest = {"format": INDEX_VERSION, "shards": shards + 1, "sources": sources}
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
        directory.rename(output)


def _search_shard(directory: Path, peptides: list[str]) -> Iterator[tuple[str, Protein, int]]:
    """Search the sampled seeds, then verify every residue of the full peptide."""
    seeds = np.load(directory / "seeds.npy", mmap_mode="r")
    positions = np.load(directory / "positions.npy", mmap_mode="r")
    starts, headers = np.load(directory / "starts.npy", mmap_mode="r").T
    queries = [peptide.encode("ascii") for peptide in peptides]
    probes = [query[i : i + SEED] for query in queries for i in range(STRIDE)]
    left = np.searchsorted(seeds, probes)
    # A probe can end before the seed does. Include the whole prefix range.
    right = np.searchsorted(seeds, [p.ljust(SEED, b"\xff") for p in probes], side="right")
    with (
        (directory / "sequences").open("rb") as file,
        mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as text,
        (directory / "headers").open("rb") as annotations,
    ):
        # The final partial seed was too short to store in the index.
        last = len(seeds) * STRIDE
        tail = text[last:].replace(b"L", b"I")
        for i, (probe, begin, end) in enumerate(zip(probes, left, right, strict=True)):
            index, offset = divmod(i, STRIDE)
            query = queries[index]
            candidates = positions[begin:end]
            if tail.startswith(probe):
                candidates = np.append(candidates, last)
            for position in candidates:
                start = int(position) - offset
                if start < 0 or text[start : start + len(query)].replace(b"L", b"I") != query:
                    continue
                protein = starts.searchsorted(start, side="right") - 1
                first = int(starts[protein])
                sequence = text[first : text.find(b"\0", first)].decode()
                annotations.seek(headers[protein])
                for source, header, site in json.loads(annotations.readline()):
                    if not site or start - first < site <= start - first + len(query):
                        yield peptides[index], Protein(source, header, sequence, site), start - first + 1


def read_manifest(directory: Path) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["format"] != INDEX_VERSION:
        raise ValueError(f"Rebuild incompatible index {directory}")
    return manifest


def search_index(directory: Path, peptides: Iterable[str]) -> Iterator[tuple[str, Protein, int]]:
    """Yield annotations and one-based positions for peptides of at least six residues."""
    manifest = read_manifest(directory)
    queries = sorted({normalize_peptide_sequence(p) for p in peptides if p.strip()})
    if any(len(query) < MIN_PEPTIDE_LENGTH for query in queries):
        raise ValueError(f"Discovery libraries require peptides of at least {MIN_PEPTIDE_LENGTH} residues.")
    if queries:
        for number in range(manifest["shards"]):
            yield from _search_shard(directory / str(number), queries)
