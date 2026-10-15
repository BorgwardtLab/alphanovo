"""Presence of the pooled appended entries in references the search does not index.

The pooled ``uhgp90`` search indexes UHGP-90 + human + cRAP plus the appended entries. Panel
d attributes the accepted appended entries a step further, to references that exceed what
MSFragger indexes at this scale or that lie outside the gut catalogue: UHGP-100 (the same
catalogue at finer clustering, whose entries carry MGYG genome ids), the GPD phage
proteome, the diet and fungal proteomes, and UniRef100 with its ``Tax=`` organism. Each
reference is scanned once for exact I/L-normalized presence with one Aho-Corasick automaton
over the appended set; the catalogue is scanned a second time for deamidated forms
(D read for N, E for Q, at up to two positions), the one equivalence the search cannot apply
because the workflow carries no deamidation variable modification.

The appended set is fixed before the search, so every scan runs alongside it; the analysis
later restricts the hit tables to the entries the search accepted.

Commands:

  scan   one reference FASTA (or one chunk of it) against the appended set
"""

import itertools
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import ahocorasick
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import file_relations
from experiments.metaproteomics_explorations.cli import DEFAULT_OUTPUT_ROOT, source_attribution
from experiments.metaproteomics_explorations.dda_verification import (
    _appended_peptides,
    _fasta_for,
    _read_fasta_entries,
)

MAX_DEAMIDATION_SITES = 2
DEAMIDATION_READ_AS = {"D": "N", "E": "Q"}

app = typer.Typer(add_completion=False, help=__doc__)


@app.callback()
def _group() -> None:
    """Keep ``scan`` a named subcommand so further scans can join it."""


def deamidated_forms(peptide: str) -> set[str]:
    """Reference spellings that read as ``peptide`` after deamidation at up to two sites.

    Example
    -------
    >>> from experiments.metaproteomics_explorations.attribution import deamidated_forms
    >>> sorted(deamidated_forms("ADEK"))
    ['ADQK', 'ANEK', 'ANQK']
    """
    sites = [index for index, residue in enumerate(peptide) if residue in DEAMIDATION_READ_AS]
    forms: set[str] = set()
    for count in range(1, MAX_DEAMIDATION_SITES + 1):
        for chosen in itertools.combinations(sites, count):
            residues = list(peptide)
            for index in chosen:
                residues[index] = DEAMIDATION_READ_AS[residues[index]]
            forms.add("".join(residues))
    return forms


def _automaton(peptides: list[str], *, deamidation: bool) -> ahocorasick.Automaton:
    """Patterns carry ``(peptide index, reversed, deamidated sites)``; exact presence is zero sites.

    The reversed peptide is the control for every family: same composition, same number
    of deamidation-capable sites, so its hit rate is the chance rate of the family.
    """
    items: dict[str, list[tuple[int, bool, int]]] = {}
    for index, peptide in enumerate(peptides):
        directions = [(False, peptide)]
        if peptide[::-1] != peptide:
            directions.append((True, peptide[::-1]))
        for reversed_, sequence in directions:
            items.setdefault(sequence, []).append((index, reversed_, 0))
            if deamidation:
                for form in deamidated_forms(sequence):
                    sites = sum(a != b for a, b in zip(sequence, form, strict=True))
                    items.setdefault(form, []).append((index, reversed_, sites))
    automaton = ahocorasick.Automaton()
    for pattern, owners in items.items():
        automaton.add_word(pattern, owners)
    automaton.make_automaton()
    logger.info(f"{len(items):,} patterns for {len(peptides):,} peptides")
    return automaton


def scan_reference(peptides: list[str], fasta: Path, *, deamidation: bool) -> pd.DataFrame:
    """One pass over ``fasta``; per peptide and direction, the fewest deamidated sites reached and the entry."""
    automaton = _automaton(peptides, deamidation=deamidation)
    best: dict[tuple[int, bool], tuple[int, str]] = {}
    for scanned, (header, sequence) in enumerate(_read_fasta_entries(fasta), start=1):
        for _, owners in automaton.iter(normalize_peptide_sequence(sequence)):
            for index, reversed_, sites in owners:
                current = best.get((index, reversed_))
                if current is None or sites < current[0]:
                    best[(index, reversed_)] = (sites, header)
        if scanned % 1_000_000 == 0:
            forward = sum(not reversed_ for _, reversed_ in best)
            logger.info(f"{scanned:,} entries scanned, {forward:,} peptides reached")
    rows = [
        {"peptide": peptides[index], "reversed": reversed_, "deamidated_sites": sites, "header": header}
        for (index, reversed_), (sites, header) in sorted(best.items())
    ]
    return pd.DataFrame(rows, columns=["peptide", "reversed", "deamidated_sites", "header"])


@app.command()
def scan(
    fasta: Path = typer.Option(..., help="Reference FASTA, or one chunk of a reference split into files."),
    label: str = typer.Option(
        ..., help="Reference name; hit tables collect under reference_extra/attribution/<label>/."
    ),
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    space: str = typer.Option("uhgp90", help="Search space whose pooled appended entries are looked up."),
    deamidation: bool = typer.Option(  # noqa: FBT001
        default=False,
        help="Also match deamidated reference spellings (D for N, E for Q, up to two sites).",
    ),
) -> None:
    """Record which appended entries occur in one reference FASTA, and where."""
    if not fasta.is_file():
        raise typer.BadParameter(f"reference FASTA missing: {fasta}")
    pooled = _fasta_for(output_root, space)
    if not pooled.is_file():
        raise typer.BadParameter(f"pooled FASTA missing, run build-fasta first: {pooled}")
    destination = output_root / "reference_extra" / "attribution" / label / f"{fasta.stem}.parquet"
    destination.parent.mkdir(parents=True, exist_ok=True)
    configure_logging(destination.with_suffix(".log"))
    peptides = _appended_peptides(pooled)
    table = scan_reference(peptides, fasta, deamidation=deamidation)
    table["reference"] = label
    table["source_file"] = str(fasta)
    with TemporaryDirectory(prefix="metaproteomics-attribution-") as directory:
        temporary = Path(directory) / destination.name
        table.to_parquet(temporary)
        file_relations._publish(temporary, destination)
    forward = int((~table["reversed"]).sum())
    control = int(table["reversed"].sum())
    logger.info(
        f"Wrote {destination}: {forward:,} of {len(peptides):,} appended peptides present in {fasta.name} "
        f"(reversed control {control:,})"
    )


_TAXID = re.compile(r"\bTaxID=(\d+)")
SUPERKINGDOMS = {2: "bacteria", 2157: "archaea", 2759: "eukaryota", 10239: "viruses"}
# A row takes the first tier that reaches it: the searched catalogue by source (exact,
# anchor-bag, mass-equivalent and deamidated matches alike), then the references the search
# does not index, then UniRef100 by superkingdom.
TIERS = (
    ("microbial", "UHGP-90"),
    ("human", "Human"),
    ("shared", "UHGP-90 and human"),
    ("contaminant", "cRAP"),
    ("uhgp100", "UHGP-100"),
    ("gpd", "GPD phage"),
    ("diet", "Diet proteomes"),
    ("fungi", "Fungal proteomes"),
    ("uniref100_bacteria", "UniRef100 Bacteria"),
    ("uniref100_archaea", "UniRef100 Archaea"),
    ("uniref100_eukaryota", "UniRef100 Eukaryota"),
    ("uniref100_viruses", "UniRef100 Viruses"),
    ("uniref100_unclassified", "UniRef100 unclassified"),
    ("uniref100_several", "UniRef100, several superkingdoms"),
    ("unmatched", "Unmatched"),
)
REFERENCE_TIERS = ("uhgp100", "gpd", "diet", "fungi")
# Panel d folds the tiers by origin. A row shared between UHGP-90 and human is microbial: a
# microbial protein explains it. UniRef100 matches spanning several superkingdoms, or
# without one, are counted as microbial by convention; the tier table keeps them apart.
GROUPS = (
    ("microbial", "Microbial"),
    ("phage", "Phage / viral"),
    ("human", "Human"),
    ("diet", "Diet"),
    ("fungi", "Fungal"),
    ("eukaryota", "Other eukaryotic"),
    ("contaminant", "cRAP"),
    ("unmatched", "Unmatched"),
)
TIER_GROUP = {
    "microbial": "microbial",
    "human": "human",
    "shared": "microbial",
    "contaminant": "contaminant",
    "uhgp100": "microbial",
    "gpd": "phage",
    "diet": "diet",
    "fungi": "fungi",
    "uniref100_bacteria": "microbial",
    "uniref100_archaea": "microbial",
    "uniref100_eukaryota": "eukaryota",
    "uniref100_viruses": "phage",
    "uniref100_unclassified": "microbial",
    "uniref100_several": "microbial",
    "unmatched": "unmatched",
}
assert set(TIER_GROUP) == {key for key, _ in TIERS}
assert set(TIER_GROUP.values()) == {key for key, _ in GROUPS}


def catalogue_source(header: str) -> str:
    """Name the catalogue partition a header belongs to.

    UHGP-90 entries carry MGYG genome ids, human entries UniProt accessions, cRAP entries a
    bare entry name.

    Example
    -------
    >>> from experiments.metaproteomics_explorations.attribution import catalogue_source
    >>> catalogue_source("MGYG000063764_02214 50S ribosomal protein L3")
    'microbial'
    >>> catalogue_source("sp|O43451|MGA_HUMAN Maltase-glucoamylase OS=Homo sapiens")
    'human'
    >>> catalogue_source("KKA1_ECOLX")
    'contaminant'
    """
    if header.startswith("MGYG"):
        return "microbial"
    if header.startswith(("sp|", "tr|")):
        return "human"
    return "contaminant"


def tier_table(tier: pd.Series) -> pd.DataFrame:
    """Rows and share per tier, every tier listed so the table states the whole partition."""
    counts = tier.value_counts()
    rows = [int(counts.get(key, 0)) for key, _ in TIERS]
    total = sum(rows)
    return pd.DataFrame(
        {
            "tier": [key for key, _ in TIERS],
            "label": [label for _, label in TIERS],
            "group": [TIER_GROUP[key] for key, _ in TIERS],
            "rows": rows,
            "share": [count / total for count in rows],
        }
    )


def _hit_tables(output_root: Path, label: str) -> pd.DataFrame:
    directory = output_root / "reference_extra" / "attribution" / label
    paths = sorted(directory.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no attribution scan tables under {directory}")
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def _superkingdom_lookup(nodes: Path) -> dict[int, str]:
    """Map every taxid of an NCBI ``nodes.dmp`` to its superkingdom, or ``unclassified``."""
    parent: dict[int, int] = {}
    with nodes.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.split("\t|\t")
            parent[int(fields[0])] = int(fields[1])
    resolved: dict[int, str] = {}
    for taxid in parent:
        chain = []
        current = taxid
        while current not in resolved and current not in SUPERKINGDOMS and parent[current] != current:
            chain.append(current)
            current = parent[current]
        label = SUPERKINGDOMS.get(current) or resolved.get(current, "unclassified")
        for node in chain:
            resolved[node] = label
    return resolved


def _uniref_superkingdoms(hits: pd.DataFrame, nodes: Path) -> dict[str, set[str]]:
    lookup = _superkingdom_lookup(nodes)
    taxids = hits["header"].str.extract(_TAXID)[0]
    if taxids.isna().any():
        raise ValueError(f"{int(taxids.isna().sum()):,} UniRef100 headers carry no TaxID")
    kingdoms = taxids.astype(int).map(lambda taxid: lookup.get(taxid, "unclassified"))
    return hits.assign(kingdom=kingdoms).groupby("peptide")["kingdom"].agg(set).to_dict()


@dataclass(frozen=True)
class ReferenceHits:
    """What each reference scan reached.

    Forward and reversed-control peptides per scan, the superkingdoms of each UniRef100 hit,
    and the catalogue partitions each deamidated reading comes from.
    """

    forward: dict[str, set[str]]
    reversed: dict[str, set[str]]
    uniref_kingdoms: dict[str, set[str]]
    deamidated_sources: dict[str, set[str]]


def load_reference_hits(output_root: Path) -> ReferenceHits:
    forward: dict[str, set[str]] = {}
    reversed_: dict[str, set[str]] = {}
    uniref_kingdoms: dict[str, set[str]] = {}
    deamidated_sources: dict[str, set[str]] = {}
    for label in ("catalogue_deamidation", *REFERENCE_TIERS, "uniref100"):
        hits = _hit_tables(output_root, label)
        if label == "catalogue_deamidation":
            hits = hits.loc[hits["deamidated_sites"] > 0]
            deamidated = hits.loc[~hits["reversed"]]
            deamidated_sources = (
                deamidated.groupby("peptide")["header"].agg(lambda h: set(map(catalogue_source, h))).to_dict()
            )
        forward[label] = set(hits.loc[~hits["reversed"], "peptide"])
        reversed_[label] = set(hits.loc[hits["reversed"], "peptide"])
        if label == "uniref100":
            nodes = output_root / "reference_extra" / "ncbi_taxonomy" / "nodes.dmp"
            uniref_kingdoms = _uniref_superkingdoms(hits.loc[~hits["reversed"]], nodes)
    return ReferenceHits(forward, reversed_, uniref_kingdoms, deamidated_sources)


def _single_or(options: set[str], several: str) -> str:
    return next(iter(options)) if len(options) == 1 else several


def attribute_rows(pm: pd.DataFrame, hits: ReferenceHits) -> pd.Series:
    """Assign every row to the first tier of :data:`TIERS` that reaches it.

    Exact, anchor-bag and mass-equivalent matches keep the producer's source partition; a
    deamidated reading takes the partition of the catalogue entries it reads; the rest go to
    the references in precedence order.
    """
    tier = source_attribution(pm).rename("tier")
    matched = pm["matched_by"].isin(["exact", "bag", "mass"])
    assert (tier.loc[matched] != "unmatched").all(), "a producer match must carry a catalogue source"
    tier.loc[~matched] = "unmatched"
    unmatched = tier.eq("unmatched")
    norm = pm["norm"]
    deamidated = unmatched & norm.isin(hits.forward["catalogue_deamidation"])
    tier.loc[deamidated] = norm.loc[deamidated].map(
        lambda peptide: _single_or(hits.deamidated_sources[peptide], "shared")
    )
    unmatched &= ~deamidated
    for key in REFERENCE_TIERS:
        reached = unmatched & norm.isin(hits.forward[key])
        tier.loc[reached] = key
        unmatched &= ~reached
    uniref = unmatched & norm.isin(hits.forward["uniref100"])
    tier.loc[uniref] = norm.loc[uniref].map(
        lambda peptide: f"uniref100_{_single_or(hits.uniref_kingdoms[peptide], 'several')}"
    )
    assert set(tier) <= {key for key, _ in TIERS}
    return tier


def tier_controls(pm: pd.DataFrame, hits: ReferenceHits) -> pd.DataFrame:
    """Per reference scan, the peptides offered, the peptides reached, and the reversed control.

    The scans are offered the peptides the producer left unmatched, each one those no earlier
    scan reached, so forward and reversed rates share one denominator per scan.
    """
    offered = set(pm.loc[~pm["matched_by"].isin(["exact", "bag", "mass"]), "norm"])
    rows = []
    for key in ("catalogue_deamidation", *REFERENCE_TIERS, "uniref100"):
        reached = offered & hits.forward[key]
        control = offered & hits.reversed[key]
        rows.append({"tier": key, "offered": len(offered), "reached": len(reached), "reversed_reached": len(control)})
        offered -= reached
    return pd.DataFrame(rows)


if __name__ == "__main__":
    app()
