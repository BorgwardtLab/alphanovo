"""NCBI taxonomy lookups for UniRef100 peptide matches.

UniRef100's ``TaxID`` describes the cluster, not its representative organism.
Merged TaxIDs follow ``merged.dmp`` to their current node; deleted TaxIDs and
nodes whose ancestry or ranked scientific name is missing cannot be placed and
count as unresolved taxonomy.
"""

import re
from dataclasses import dataclass
from pathlib import Path

TAXONOMY_RANKS = ["domain", "phylum", "class", "order", "family", "genus", "species"]
HUMAN_TAXID = 9606
_TAXONOMY_ID_PATTERN = re.compile(r"(?<!\S)TaxID=(\d+)")
# Precedence matters: host, plants and fungi are also eukaryotes.
SOURCE_GROUP_ROOTS = (
    (HUMAN_TAXID, "human"),
    (33090, "plants"),
    (4751, "fungi"),
    (2, "microbial"),
    (2157, "microbial"),
    (10239, "viral"),
    (2759, "eukaryota"),
)


@dataclass
class Taxonomy:
    """NCBI parent links, the seven reported ranks and their scientific names.

    Attributes
    ----------
    parent : dict[int, int]
        Parent TaxID of every node.
    rank : dict[int, str]
        Reported rank of nodes at one of ``TAXONOMY_RANKS``.
    name : dict[int, str]
        Scientific names of the ranked nodes.
    merged : dict[int, int]
        Retired TaxIDs mapped to their replacement.
    deleted : set[int]
        Deleted TaxIDs.
    """

    parent: dict[int, int]
    rank: dict[int, str]
    name: dict[int, str]
    merged: dict[int, int]
    deleted: set[int]

    def lineage(self, taxid: int) -> tuple[int, ...] | None:
        """Return the root-first lineage of a current TaxID.

        Parameters
        ----------
        taxid : int
            NCBI TaxID.

        Returns
        -------
        tuple of int or None
            TaxIDs from the root to ``taxid``, or None when a parent or a ranked
            node's scientific name is missing, or the parent links loop.
        """
        path: list[int] = []
        visited: set[int] = set()
        while taxid not in visited:
            parent = self.parent.get(taxid)
            if parent is None or (taxid in self.rank and taxid not in self.name):
                return None
            path.append(taxid)
            if taxid == 1:
                return tuple(reversed(path)) if parent == 1 else None
            visited.add(taxid)
            taxid = parent
        return None

    def resolved_lineage(self, taxid: int) -> tuple[int, ...] | None:
        """Return the lineage of a TaxID as written in a reference header.

        Parameters
        ----------
        taxid : int
            Possibly retired NCBI TaxID.

        Returns
        -------
        tuple of int or None
            Lineage of its current node, or None for deleted or unplaceable TaxIDs.
        """
        seen = set()
        while taxid in self.merged and taxid not in seen:
            seen.add(taxid)
            taxid = self.merged[taxid]
        if taxid in self.deleted or taxid in self.merged:
            return None
        return self.lineage(taxid)

    def reported_rank(self, taxid: int) -> str:
        """Return ``root``, a reported rank, or ``unranked`` for other nodes.

        Parameters
        ----------
        taxid : int
            Current NCBI TaxID.

        Returns
        -------
        str
            Rank label of the node.
        """
        return "root" if taxid == 1 else self.rank.get(taxid, "unranked")

    def source_group(self, taxid: int) -> str:
        """Name the source group whose root lies in a TaxID's lineage.

        Parameters
        ----------
        taxid : int
            Current NCBI TaxID.

        Returns
        -------
        str
            First matching group in ``SOURCE_GROUP_ROOTS`` order, or ``unresolved``.
        """
        lineage = self.lineage(taxid) or ()
        return next((group for root, group in SOURCE_GROUP_ROOTS if root in lineage), "unresolved")


def _dump_rows(path: Path, fields: int) -> list[list[str]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [[value.strip() for value in line.split("|", fields)[:fields]] for line in handle]


def load_taxonomy(nodes: Path, names: Path, merged: Path, deleted: Path) -> Taxonomy:
    """Read the NCBI ``nodes``, ``names``, ``merged`` and ``delnodes`` dumps.

    Parameters
    ----------
    nodes, names, merged, deleted : Path
        NCBI taxonomy dump files.

    Returns
    -------
    Taxonomy
        Parent links, reported ranks (``superkingdom`` reported as ``domain``),
        scientific names, merged and deleted TaxIDs.
    """
    parent, rank = {}, {}
    for taxid, parent_taxid, ncbi_rank in _dump_rows(nodes, 3):
        parent[int(taxid)] = int(parent_taxid)
        reported = "domain" if ncbi_rank == "superkingdom" else ncbi_rank
        if reported in TAXONOMY_RANKS:
            rank[int(taxid)] = reported
    name = {
        int(taxid): text
        for taxid, text, _, kind in _dump_rows(names, 4)
        if kind == "scientific name" and int(taxid) in rank
    }
    retired = {int(old): int(new) for old, new in _dump_rows(merged, 2)}
    removed = {int(taxid) for (taxid,) in _dump_rows(deleted, 1)}
    return Taxonomy(parent, rank, name, retired, removed)


def uniref_taxonomy_id(header: str) -> int:
    """Read the cluster TaxID of a UniRef100 header.

    Parameters
    ----------
    header : str
        FASTA header without ``>``.

    Returns
    -------
    int
        The ``TaxID=`` value.

    Example
    -------
    >>> from experiments.metaproteomics_explorations.ncbi_taxonomy import uniref_taxonomy_id
    >>> uniref_taxonomy_id("UniRef100_P69905 Hemoglobin subunit alpha n=1 Tax=Homo sapiens TaxID=9606 RepID=HBA_HUMAN")
    9606
    """
    (value,) = _TAXONOMY_ID_PATTERN.findall(header)
    return int(value)


def common_ancestor(first: tuple[int, ...], second: tuple[int, ...]) -> int:
    """Return the deepest TaxID shared by two root-first lineages.

    Parameters
    ----------
    first, second : tuple of int
        Root-first lineages.

    Returns
    -------
    int
        Last TaxID of the common prefix, or the root ``1``.
    """
    common = 1
    for current, matched in zip(first, second, strict=False):
        if current != matched:
            break
        common = current
    return common
