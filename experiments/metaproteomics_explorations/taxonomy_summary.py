"""Exact bounded summaries of distinct raw TaxID evidence."""

import struct
import sys
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Self

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from experiments.metaproteomics_explorations import file_relations as files
from experiments.metaproteomics_explorations.isobaric_taxonomy import _common_ancestor, _Taxonomy
from outputs.anchor_mapping_runner import _taxonomy_sources

RAW_SCHEMA = pa.schema([("raw_taxid", pa.int64())])
RANK_SCHEMA = pa.schema([("raw_taxid", pa.int64()), ("rank", pa.int64())])


class _Lineages:
    def __init__(self, taxonomy: _Taxonomy, budget: int) -> None:
        self.taxonomy = taxonomy
        self.budget = budget
        self.size = 0
        self.cached = OrderedDict()

    def __call__(self, taxid: int) -> tuple[int, ...] | None:
        if taxid in self.cached:
            path, _ = self.cached[taxid]
            self.cached.move_to_end(taxid)
            return path
        path = self.taxonomy.lineage(taxid)
        size = 256 + sys.getsizeof(taxid) + sys.getsizeof(path)
        if path is not None:
            size += sum(sys.getsizeof(value) for value in path)
        if size <= self.budget:
            while self.cached and self.size + size > self.budget:
                _, (_, removed) = self.cached.popitem(last=False)
                self.size -= removed
            self.cached[taxid] = (path, size)
            self.size += size
        return path


class TaxonomySummary:
    """Map raw TaxIDs to lineage ranks without retaining hit populations in RAM.

    Parameters
    ----------
    preparation : dict
        Frozen nodes, scientific names, merged TaxIDs and deleted TaxIDs.
    taxa_paths : list of pathlib.Path
        Exhaustive typed evidence files containing a non-null int64 ``taxid``.
    directory : pathlib.Path
        Parent of private temporary processing storage.
    memory_bytes : int
        Bounds sort runs and additional lineage caching. The existing taxonomy
        metadata representation is loaded once, as in the scalar oracle.

    Notes
    -----
    Lexicographically smallest and largest valid root-to-node lineages have the
    same common ancestor as the entire lineage population. Invalid counts may
    be summed only over globally distinct ``(entity, raw TaxID)`` evidence; a
    union of overlapping intermediate summaries cannot sum those counts.
    """

    def __init__(self, preparation: dict, taxa_paths: list[Path], directory: Path, memory_bytes: int) -> None:
        if memory_bytes < 1024:
            raise ValueError("Taxonomy summary memory budget is too small")
        self.memory_bytes = memory_bytes
        self.temporary = TemporaryDirectory(prefix="taxonomy-summary-", dir=directory)
        self.work = Path(self.temporary.name)
        self._maps = []
        self._taxonomy_loaded = False
        self.closed = False
        try:
            self.taxonomy, aliases, deleted = _taxonomy_sources(preparation)
            self.lineage = _Lineages(self.taxonomy, memory_bytes // 16)
            self._taxonomy_loaded = True
            self.path_width = max(8, (max(self.taxonomy.parent, default=1).bit_length() + 7) // 8)
            self.path_schema = pa.schema(
                [("raw_taxid", pa.int64()), ("taxid", pa.binary(self.path_width)), ("path", pa.binary())]
            )
            self._build(taxa_paths, aliases, deleted)
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close numeric mappings and remove private intermediate files."""
        if not self.closed:
            for mapping in self._maps:
                mapping._mmap.close()
            self._maps.clear()
            if self._taxonomy_loaded:
                self.lineage.cached.clear()
                self.taxonomy.parent.clear()
                self.taxonomy.name.clear()
                self.taxonomy.rank.clear()
            self.temporary.cleanup()
            self.closed = True

    def _encode(self, path: tuple[int, ...]) -> bytes:
        if self.path_width == 8:
            return struct.pack(f">{len(path)}Q", *path)
        return b"".join(value.to_bytes(self.path_width, "big") for value in path)

    def _resolved(self, raw: int, aliases: dict[int, int], deleted: set[int]) -> tuple[int, tuple[int, ...] | None]:
        current, seen = raw, set()
        while current in aliases:
            if current in seen:
                return 0, None
            seen.add(current)
            current = aliases[current]
        if current in deleted or current not in self.taxonomy.parent:
            return 0, None
        path = self.lineage(current)
        return (current, path) if path is not None else (0, None)

    def _raw_batches(self, taxa_paths: list[Path]) -> Iterator[pa.RecordBatch]:
        for batch in files.scan_batches(taxa_paths, columns=["taxid"]):
            values = batch.column(0)
            if values.type != pa.int64() or values.null_count:
                raise ValueError("Taxonomy evidence requires non-null int64 raw TaxIDs")
            yield pa.RecordBatch.from_arrays([pc.unique(values)], schema=RAW_SCHEMA)

    def _resolved_batches(self, path: Path, aliases: dict[int, int], deleted: set[int]) -> Iterator[pa.RecordBatch]:
        pending, size = [], 0
        budget = self.memory_bytes // 8
        self.valid_count = 0
        for batch in files.scan_batches(path):
            for value in batch.column(0).to_numpy(zero_copy_only=True):
                raw = int(value)
                taxid, lineage = self._resolved(raw, aliases, deleted)
                encoded = self._encode(lineage) if lineage is not None else None
                row_size = 320 + (len(encoded) if encoded is not None else 0)
                if row_size > budget:
                    raise MemoryError("A taxonomy lineage exceeds the summary memory budget")
                if pending and (size + row_size > budget or len(pending) >= 65536):
                    yield pa.RecordBatch.from_pylist(pending, schema=self.path_schema)
                    pending.clear()
                    size = 0
                pending.append({"raw_taxid": raw, "taxid": taxid.to_bytes(self.path_width, "big"), "path": encoded})
                size += row_size
                self.valid_count += lineage is not None
        if pending:
            yield pa.RecordBatch.from_pylist(pending, schema=self.path_schema)

    def _numbered_batches(self, ordered: Path, canonical: np.memmap) -> Iterator[pa.RecordBatch]:
        offset = 0
        for batch in files.scan_batches(ordered):
            valid = pc.is_valid(batch.column("path")).to_numpy(zero_copy_only=False)
            count = int(valid.sum())
            ranks = np.full(len(batch), -1, dtype=np.int64)
            ranks[valid] = np.arange(offset, offset + count, dtype=np.int64)
            taxids = batch.column("taxid")
            encoded = np.frombuffer(
                taxids.buffers()[1],
                dtype=f"V{self.path_width}",
                count=len(taxids),
                offset=taxids.offset * self.path_width,
            )
            canonical[offset : offset + count] = encoded[valid]
            offset += count
            yield pa.RecordBatch.from_arrays([batch.column("raw_taxid"), pa.array(ranks)], schema=RANK_SCHEMA)
        if offset != self.valid_count:
            raise ValueError("Taxonomy rank construction lost valid raw TaxIDs")

    def _build(self, taxa_paths: list[Path], aliases: dict[int, int], deleted: set[int]) -> None:
        raw = files.sort_relation(
            self._raw_batches(taxa_paths),
            RAW_SCHEMA,
            ("raw_taxid",),
            self.work / "raw.parquet",
            memory_bytes=self.memory_bytes,
            unique=True,
        )
        resolved = self.work / "resolved.parquet"
        files.write_batches(resolved, self.path_schema, self._resolved_batches(raw.paths[0], aliases, deleted))
        ordered = self.work / "ordered.parquet"
        files.external_sort(resolved, ordered, ("path", "raw_taxid"), memory_bytes=self.memory_bytes)
        canonical_path = self.work / "canonical.npy"
        canonical = np.lib.format.open_memmap(
            canonical_path, mode="w+", dtype=f"V{self.path_width}", shape=(self.valid_count,)
        )
        try:
            numbered = self.work / "numbered.parquet"
            files.write_batches(numbered, RANK_SCHEMA, self._numbered_batches(ordered, canonical))
            canonical.flush()
        finally:
            canonical._mmap.close()
        ranks = self.work / "ranks.parquet"
        files.external_sort(numbered, ranks, ("raw_taxid",), memory_bytes=self.memory_bytes)
        rank_path, key_path = self.work / "ranks.npy", self.work / "keys.npy"
        mappings = []
        try:
            mappings.extend(
                np.lib.format.open_memmap(path, mode="w+", dtype=np.int64, shape=(raw.rows,))
                for path in (key_path, rank_path)
            )
            offset = 0
            for batch in files.scan_batches(ranks):
                for index, name in enumerate(RANK_SCHEMA.names):
                    mappings[index][offset : offset + len(batch)] = batch.column(name).to_numpy(zero_copy_only=True)
                offset += len(batch)
            if offset != raw.rows:
                raise ValueError("Taxonomy rank lookup lost raw TaxIDs")
            for mapping in mappings:
                mapping.flush()
        finally:
            for mapping in mappings:
                mapping._mmap.close()
        for path in (key_path, rank_path, canonical_path):
            self._maps.append(np.load(path, mmap_mode="r", allow_pickle=False))
        self._keys, self._ranks, self._canonical = self._maps
        for path in self.work.glob("*.parquet"):
            path.unlink()

    def ranks(self, raw_taxids: pa.Array) -> pa.Array:
        """Return nullable lineage ranks for a bounded raw TaxID batch.

        Parameters
        ----------
        raw_taxids : pyarrow.Array
            Non-null int64 values from the constructor's bound evidence files.

        Returns
        -------
        pyarrow.Array
            Int64 lineage ranks, with NULL for unresolved taxonomy. An unseen
            raw ID or exhausted batch budget raises instead of claiming absence.
        """
        if self.closed:
            raise ValueError("Taxonomy summary is closed")
        if raw_taxids.type != pa.int64() or raw_taxids.null_count:
            raise ValueError("Taxonomy evidence requires non-null int64 raw TaxIDs")
        if len(raw_taxids) * 32 > self.memory_bytes // 4:
            raise MemoryError("Taxonomy rank batch exceeds the configured lookup memory budget")
        values = raw_taxids.to_numpy(zero_copy_only=True)
        if not len(values):
            return pa.array([], type=pa.int64())
        if not len(self._keys):
            raise ValueError("Raw TaxID is outside the bound taxonomy evidence")
        positions = np.searchsorted(self._keys, values)
        if np.any(positions == len(self._keys)) or np.any(self._keys[positions] != values):
            raise ValueError("Raw TaxID is outside the bound taxonomy evidence")
        ranks = self._ranks[positions]
        return pa.array(ranks, mask=ranks < 0, type=pa.int64())

    def assessment(self, min_rank: int | None, max_rank: int | None, invalid_count: int, hit_count: int) -> dict:
        """Assess one entity's exact distinct raw TaxID summary.

        Parameters
        ----------
        min_rank, max_rank : int or None
            Valid lineage-rank extrema, both None when every hit is invalid.
        invalid_count : int
            Number of distinct unresolved raw TaxIDs for this entity.
        hit_count : int
            Number of distinct raw TaxIDs, including valid aliases.

        Returns
        -------
        dict
            Known LCA, its name and rank, taxonomy completeness, exact invalid
            count and UniRef hit flag. Search completeness is assessed separately.
        """
        if self.closed:
            raise ValueError("Taxonomy summary is closed")
        if type(invalid_count) is not int or type(hit_count) is not int or not 0 <= invalid_count <= hit_count:
            raise ValueError("Taxonomy summary counts must be exact nonnegative integers")
        valid_count = hit_count - invalid_count
        if ((min_rank is None) != (max_rank is None)) or ((min_rank is None) != (valid_count == 0)):
            raise ValueError("Taxonomy summary rank bounds disagree with valid evidence")
        known_lca = None
        if min_rank is not None:
            if (
                type(min_rank) is not int
                or type(max_rank) is not int
                or not 0 <= min_rank <= max_rank < len(self._canonical)
            ):
                raise ValueError("Taxonomy summary rank lies outside the bound evidence")
            lower = self.lineage(int.from_bytes(self._canonical[min_rank].tobytes(), "big"))
            upper = self.lineage(int.from_bytes(self._canonical[max_rank].tobytes(), "big"))
            if lower is None or upper is None:
                raise ValueError("A previously valid taxonomy lineage changed")
            known_lca = _common_ancestor(lower, upper)
        return {
            "known_hit_lca": known_lca,
            "known_hit_name": self.taxonomy.name.get(known_lca) if known_lca is not None else None,
            "known_hit_rank": self.taxonomy.rank.get(known_lca, "root" if known_lca == 1 else None)
            if known_lca is not None
            else None,
            "taxonomy_complete": invalid_count == 0,
            "invalid_taxid_count": invalid_count,
            "uniref_hit": hit_count > 0,
        }
