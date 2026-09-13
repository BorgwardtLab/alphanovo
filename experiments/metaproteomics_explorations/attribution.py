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

import ahocorasick
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from alphanovo.utils.peptides import normalize_peptide_sequence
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
    temporary = destination.with_name(f".{destination.name}.tmp")
    table.to_parquet(temporary)
    temporary.replace(destination)
    forward = int((~table["reversed"]).sum())
    control = int(table["reversed"].sum())
    logger.info(
        f"Wrote {destination}: {forward:,} of {len(peptides):,} appended peptides present in {fasta.name} "
        f"(reversed control {control:,})"
    )


if __name__ == "__main__":
    app()


NCBI_NODES = Path("/fs/pool/pool-mann-projects/Lebedev/tools/fragpipe-23.1/tools/metaproteomics/nodes.dmp")
_TAXID = re.compile(r"\bTaxID=(\d+)")
SUPERKINGDOMS = {2: "bacteria", 2157: "archaea", 2759: "eukaryota", 10239: "viruses"}
# Attribution is a precedence: a peptide takes the first tier that reaches it. The searched
# catalogue comes first, split by source the way the producer splits it; an exact, anchor-bag
# or mass-equivalent match is one match and keeps its source, and a deamidated reading of a
# catalogue sequence takes the source of the entries it reads. The references the search does
# not index follow, from the same catalogue at finer clustering outward to UniRef100, whose
# slices are its superkingdoms so that no reference and no kingdom is folded into an "other"
# slice.
CATALOGUE_SOURCES = ("microbial", "human", "shared", "contaminant")
CATALOGUE_LABELS = {
    "microbial": "UHGP-90",
    "human": "Human",
    "shared": "UHGP-90 and human",
    "contaminant": "cRAP",
}
TIERS = (
    *((source, CATALOGUE_LABELS[source]) for source in CATALOGUE_SOURCES),
    *((f"{source}_deamidated", f"{CATALOGUE_LABELS[source]}, deamidated") for source in CATALOGUE_SOURCES),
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
# The ring draws the tiers folded by origin. The catalogue's own sources keep their names
# whatever route reached them, except that a row shared between UHGP-90 and human is drawn
# as microbial: a microbial protein explains it and the human match is the coincidence.
# UHGP-100 and the bacterial, archaeal and unclassified UniRef100 entries join the microbial
# slice, the Gut Phage Database and viral UniRef100 entries form
# the phage slice, and eukaryotic UniRef100 entries that are neither diet nor fungal proteomes
# are their own slice. UniRef100 matches spanning several superkingdoms are a convention:
# they are counted with the microbial slice, and the tier table keeps them apart.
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
    **{source: source for source in CATALOGUE_SOURCES},
    **{f"{source}_deamidated": source for source in CATALOGUE_SOURCES},
    "shared": "microbial",
    "shared_deamidated": "microbial",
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
# Header namespaces of the pooled search catalogue: UHGP-90 entries carry MGYG genome ids,
# human entries UniProt accessions, and cRAP entries a bare UniProt entry name.
_HUMAN_HEADER = re.compile(r"^(sp|tr)\|")
_MICROBIAL_HEADER = re.compile(r"^MGYG")


def catalogue_source(header: str) -> str:
    """Name the catalogue source a header belongs to.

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
    if _MICROBIAL_HEADER.match(header):
        return "microbial"
    if _HUMAN_HEADER.match(header):
        return "human"
    return "contaminant"


def tier_table(tier: pd.Series) -> pd.DataFrame:
    """Rows and share per attribution tier, with the ring group each tier is drawn in.

    Every tier is listed, empty ones included, so the table states the partition the ring
    folds rather than only the tiers that happened to be reached.
    """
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


def _superkingdom_lookup() -> dict[int, str]:
    """Map every NCBI taxid to its superkingdom slice, or ``unclassified`` when it has none."""
    parent: dict[int, int] = {}
    with NCBI_NODES.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.split("\t|\t")
            parent[int(fields[0])] = int(fields[1])
    resolved: dict[int, str] = {}

    def resolve(taxid: int) -> str:
        chain = []
        current = taxid
        while current not in resolved and current not in SUPERKINGDOMS and parent.get(current, current) != current:
            chain.append(current)
            current = parent[current]
        label = SUPERKINGDOMS.get(current) or resolved.get(current, "unclassified")
        for node in chain:
            resolved[node] = label
        return label

    for taxid in parent:
        resolve(taxid)
    return resolved


def _uniref_superkingdoms(hits: pd.DataFrame) -> dict[str, set[str]]:
    lookup = _superkingdom_lookup()
    taxids = hits["header"].str.extract(_TAXID)[0]
    if taxids.isna().any():
        raise ValueError(f"{int(taxids.isna().sum()):,} UniRef100 headers carry no TaxID")
    kingdoms = taxids.astype(int).map(lambda taxid: lookup.get(taxid, "unclassified"))
    return hits.assign(kingdom=kingdoms).groupby("peptide")["kingdom"].agg(set).to_dict()


@dataclass(frozen=True)
class ReferenceHits:
    """What each reference scan reached.

    Forward and reversed-control peptides per reference, the superkingdoms of each UniRef100
    hit, and the catalogue sources each deamidated reading of a catalogue sequence comes from.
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
            uniref_kingdoms = _uniref_superkingdoms(hits.loc[~hits["reversed"]])
    return ReferenceHits(forward, reversed_, uniref_kingdoms, deamidated_sources)


def _deamidated_tier(sources: set[str]) -> str:
    source = next(iter(sources)) if len(sources) == 1 else "shared"
    return f"{source}_deamidated"


def _uniref_tier(kingdoms: set[str]) -> str:
    if len(kingdoms) > 1:
        return "uniref100_several"
    return f"uniref100_{next(iter(kingdoms))}"


def attribute_rows(pm: pd.DataFrame, hits: ReferenceHits) -> pd.Series:
    """Assign every supported prediction row to the first tier of :data:`TIERS` that reaches it.

    The producer's own attribution decides the searched-catalogue tiers: exact, anchor-bag and
    mass-equivalent matches all keep their source partition. Rows the producer left unmatched
    go to the deamidated catalogue reading, then to the references in precedence order.
    """
    tier = source_attribution(pm).rename("tier")
    matched = pm["matched_by"].isin(["exact", "bag", "mass"])
    assert (tier.loc[matched] != "unmatched").all(), "a producer match must carry a catalogue source"
    tier.loc[~matched] = "unmatched"
    unmatched = tier.eq("unmatched")
    norm = pm["norm"]
    deamidated = unmatched & norm.isin(hits.forward["catalogue_deamidation"])
    tier.loc[deamidated] = norm.loc[deamidated].map(lambda peptide: _deamidated_tier(hits.deamidated_sources[peptide]))
    unmatched &= ~deamidated
    for key in REFERENCE_TIERS:
        reached = unmatched & norm.isin(hits.forward[key])
        tier.loc[reached] = key
        unmatched &= ~reached
    uniref = unmatched & norm.isin(hits.forward["uniref100"])
    tier.loc[uniref] = norm.loc[uniref].map(lambda peptide: _uniref_tier(hits.uniref_kingdoms[peptide]))
    assert set(tier) <= {key for key, _ in TIERS}
    return tier


def tier_controls(pm: pd.DataFrame, hits: ReferenceHits) -> pd.DataFrame:
    """Per reference scan, the peptides it was offered, the peptides it reached, and the reversed control.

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
