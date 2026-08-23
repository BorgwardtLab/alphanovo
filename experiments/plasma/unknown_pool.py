"""Measure how far the unexplained plasma peptides are from every searched source.

``personal_origins.py`` assigns every FDR-controlled plasma identification to the first source that
contains it -- the reference proteome, a donor's variant proteome, a donor's antibody repertoire --
or to nothing. That last class, ``unassigned``, is the majority of the accepted cohort, and as one
undifferentiated block it supports no claim: a novel protein product and a misread of albumin are
both "not in the database".

This module splits it with two measurements, each made against every source and each repeated on a
pseudo-reversed copy of the pool that fixes length, composition and the cleavage residue, so a large
database's coincidence rate is measured rather than assumed.

**Presence.** Whether the peptide, or a string one mass-equivalent substitution away, occurs in a
source. The DIA search that produced these identifications matched under mass equivalence, so
explaining its output under a stricter relation would measure the relation rather than the peptides.
The swap table holds no single-to-single pair: Ile/Leu is handled by normalization, and all 880
remaining equivalences rewrite two adjacent residues or change length, which is why presence is an
Aho-Corasick scan over expanded queries and not an alphabet collapse.

**Substitution distance.** The minimum number of differing positions to an equal-length window,
searched from the peptide and from each of its mass-equivalent variants, capped at
``MAX_MISMATCH``. Distance one is the interesting case, because its *mass shift* is measurable: the
DIA library carried Carbamidomethyl@C, Oxidation@M and Acetyl only, so a peptide bearing anything
else had no correct entry to match and its extra mass had to land somewhere -- as a heavier residue.
That shift is read from the peptide itself and never from a variant, which has already spent its
mass difference. A shift is only called a modification when a curated modification of that mass can
occur on the reference residue. Without the residue constraint the whole 2,859-entry UniMod table is
reachable and 1,905 of 1,907 shifts "match" something, which measures nothing.

**Longest exact run.** The longest contiguous stretch the peptide shares with one entry of one
source, over the same expanded queries, so a run reading through a mass-equivalent double is not
truncated. A de novo sequence is often right at both ends and invented in the middle, because a
tandem mass spectrum pins residue order only where consecutive backbone fragments are both observed.

The measurements are marginal and independent, not an ordered cascade. Every peptide carries all
three numbers, and the residue -- further than ``MAX_MISMATCH`` substitutions from every source and
carrying no run of ``ANCHOR_RUN_MIN`` -- is their intersection. The cascade this replaces made each
count conditional on the rungs above it, which is how one figure came to carry two denominators for
the same block.
"""

import json
import os
import re
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Annotated

import ahocorasick
import numpy as np
import pandas as pd
import typer
from alphabase.constants.modification import MOD_DF
from loguru import logger

from alphanovo.utils.mass_equivalent import AA_MASS, build_swap_table, generate_variants
from alphanovo.utils.near_match import ProteinText, build_protein_text, longest_run, nearest
from alphanovo.utils.peptides import normalize_peptide_sequence

app = typer.Typer(add_completion=False)


@app.callback()
def _main() -> None:
    """Distance, presence and exact-run measurements for the unexplained plasma peptides."""


Q_VALUE_MAX = 0.01
MAX_MISMATCH = 3
RUN_PATTERN = re.compile(r"DIA_(?P<prep>Neat|SPEC)_(?P<donor>Ind\d+)_")
UNASSIGNED = "unassigned"
EXACT_NONE = 0
EXACT_IDENTICAL = 1
EXACT_EQUIVALENT = 2
# Run length rather than a coverage fraction, and 10 rather than 8. Both are dominance arguments
# measured against the pseudo-reversed null, not preferences, and the number moved when the queries
# were expanded: a rung has to be one the null cannot reach, and 37 variants per peptide give the
# null 37 more chances to reach it. Measured on this pool, anchored observed against anchored null:
# 8 claims 23,103 against 13,505 (1.7x), 9 claims 18,436 against 2,269 (8.1x), 10 claims 15,043
# against 201 (74.8x), 11 claims 11,719 against 12 (977x). Eight would have the rung firing on half
# the null, which is not an explanation; 10 keeps the null at 0.75%, well inside the 5.8% the
# Ile/Leu-only version tolerated, and claims 3,324 more peptides than 11. Under expansion the null's
# own runs pile up at 7 and 8 -- 45.6% of it reaches exactly 7 -- so the old threshold of 8 sat
# directly on that pile.
ANCHOR_RUN_MIN = 10
# The repertoire FASTAs are germline-dominated, so almost every seed is over-frequent. A low cap
# bounds the extension cost, and skipping an over-frequent seed can only lose a hit, never invent
# one, so a capped distance is a lower bound; both pools carry the identical cap, which is what
# keeps them comparable.
REPERTOIRE_SEED_CAP = 256
# The scan is per-peptide independent, so it fans out over the allocation. Workers are forked so a
# database is indexed once and inherited copy-on-write; pickling a 210 Mres index per worker is not
# affordable. The ceiling is deliberate: the cost is dominated by random reads into that index, so
# past a few dozen readers memory bandwidth, not cores, is the limit.
MAX_WORKERS = 32
MIN_PARALLEL_PEPTIDES = 2048
MOD_TOLERANCE = 0.006
CODON_BASES = "TCAG"
CODON_RESIDUES = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
MIN_TRANSLATED_STRETCH = 7
# Entries are concatenated into one string for the Aho-Corasick pass, so a character outside the
# residue alphabet has to separate them or a hit could span the join between two proteins.
ENTRY_SEPARATOR = "\n"
# Reading order of the distance panel. Presence splits the zero-distance bar in two because the
# instrument cannot tell the two apart: a mass-equivalent hit explains the observation exactly as
# well as a verbatim one, and merging them would hide how much of the pool is the looser relation.
CATEGORIES = ("identical", "mass-equivalent", "1", "2", "3", "> 3")

# Modifications common in a plasma tryptic workflow, either biological or introduced by sample
# handling, fixed before looking at which ones the data prefers.
COMMON_MODIFICATIONS = (
    "Acetyl",
    "Amidated",
    "Carbamidomethyl",
    "Carbamyl",
    "Carboxymethyl",
    "Crotonyl",
    "Cysteinyl",
    "Deamidated",
    "Dimethyl",
    "Dioxidation",
    "Formyl",
    "GG",
    "Gln->pyro-Glu",
    "Glu->pyro-Glu",
    "Malonyl",
    "Methyl",
    "Nitro",
    "Oxidation",
    "Phospho",
    "Succinyl",
    "Sulfo",
    "Trimethyl",
)


@dataclass(frozen=True)
class Ladder:
    """Per-peptide distance and longest exact run against one database."""

    mismatches: np.ndarray
    longest_run: np.ndarray
    entries: list[str]
    sites: list[int]
    reference_residues: list[str]


def read_fasta(path: Path) -> dict[str, str]:
    """Return identifier to sequence for one FASTA file, keeping the first duplicate name."""
    entries: dict[str, str] = {}
    name = ""
    chunks: list[str] = []
    with path.open() as handle:
        for line in handle:
            if line.startswith(">"):
                if name and name not in entries:
                    entries[name] = "".join(chunks)
                name = line[1:].strip()[:120]
                chunks = []
            else:
                chunks.append(line.strip())
    if name and name not in entries:
        entries[name] = "".join(chunks)
    assert entries, f"no entries in {path}"
    return entries


def translate_three_frames(entries: dict[str, str]) -> dict[str, str]:
    """Return every stop-free stretch of all three forward translations.

    The curated immunoglobulin germline sets are distributed as nucleotides with no reading frame
    declared, so all three are translated and split on stop codons. Searching a superset of the
    true reading frame cannot invent a match, and the decoy pool measures what it costs.
    """
    codons = {
        CODON_BASES[index // 16] + CODON_BASES[index // 4 % 4] + CODON_BASES[index % 4]: residue
        for index, residue in enumerate(CODON_RESIDUES)
    }
    out: dict[str, str] = {}
    for name, nucleotides in entries.items():
        upper = nucleotides.upper()
        for frame in range(3):
            protein = "".join(codons.get(upper[start : start + 3], "X") for start in range(frame, len(upper) - 2, 3))
            for part, stretch in enumerate(protein.split("*")):
                if len(stretch) >= MIN_TRANSLATED_STRETCH:
                    out[f"{name}|f{frame}p{part}"] = stretch
    assert out, "translation produced nothing"
    return out


def read_repertoire(path: Path) -> dict[str, str]:
    """Return the distinct V-domain sequences of one repertoire FASTA, keyed by ordinal.

    Headers are content hashes carrying no information a peptide hit can use, and the records are
    heavily redundant, so only distinct sequences are kept -- roughly an eightfold reduction.
    """
    distinct: set[str] = set()
    with path.open() as handle:
        for line in handle:
            if not line.startswith(">"):
                distinct.add(line.strip())
    distinct.discard("")
    assert distinct, f"no sequences in {path}"
    return {str(index): sequence for index, sequence in enumerate(sorted(distinct))}


def pseudo_reverse(peptide: str) -> str:
    """Return the peptide with all but its C-terminal residue reversed.

    The standard decoy for a tryptic peptide: length, composition and the cleavage residue are
    preserved, so a rate measured on it is the coincidence rate for a peptide of this exact shape.

    Example
    -------
    >>> from unknown_pool import pseudo_reverse
    >>> pseudo_reverse("SAMPLERK")
    'RELPMASK'
    """
    assert len(peptide) >= 2, peptide
    return peptide[-2::-1] + peptide[-1]


def read_identifications(search_dir: Path, q_max: float = Q_VALUE_MAX) -> pd.DataFrame:
    """Return accepted precursor rows labelled with donor, preparation and peptide."""
    frames = [
        pd.read_parquet(path, columns=["Run", "Stripped.Sequence", "Precursor.Charge", "Q.Value", "PEP"])
        for path in sorted(search_dir.glob("*.parquet"))
    ]
    assert frames, f"no parquet under {search_dir}"
    table = pd.concat(frames, ignore_index=True)
    table = table.loc[table["Q.Value"] <= q_max].copy()
    labels = table["Run"].str.extract(RUN_PATTERN)
    table["donor"] = labels["donor"]
    table["prep"] = labels["prep"]
    assert not table["donor"].isna().any(), "unparsed run name"
    table["peptide"] = table["Stripped.Sequence"].map(normalize_peptide_sequence)
    return table


def evidence_per_peptide(identifications: pd.DataFrame) -> pd.DataFrame:
    """Return detection breadth and score summaries for every accepted peptide."""
    evidence = identifications.groupby("peptide").agg(
        psms=("Run", "size"),
        donors=("donor", "nunique"),
        preps=("prep", "nunique"),
        best_q=("Q.Value", "min"),
        best_pep=("PEP", "min"),
        max_charge=("Precursor.Charge", "max"),
    )
    return evidence.reset_index()


def curated_modifications() -> pd.DataFrame:
    """Return the residue-specific monoisotopic shifts of :data:`COMMON_MODIFICATIONS`."""
    names = MOD_DF["mod_name"].astype(str)
    table = MOD_DF.loc[names.str.split("@").str[0].isin(COMMON_MODIFICATIONS), ["mod_name", "mass"]].copy()
    table["base"] = table["mod_name"].astype(str).str.split("@").str[0]
    table["target"] = table["mod_name"].astype(str).str.split("@").str[1]
    table = table.loc[table["target"].str.len() == 1]
    assert not table.empty, "curated modification list matched nothing"
    return table


def match_modification(shift: float, residue: str, table: pd.DataFrame) -> str:
    """Return the curated modification explaining one mass shift on one residue.

    Example
    -------
    >>> from unknown_pool import curated_modifications, match_modification
    >>> table = curated_modifications()
    >>> match_modification(0.98402, "N", table)
    'Deamidated'
    >>> match_modification(0.98402, "A", table)
    ''
    >>> match_modification(0.4, "N", table)
    ''
    """
    if residue not in AA_MASS or not np.isfinite(shift):
        return ""
    block = table.loc[table["target"] == residue]
    if block.empty:
        return ""
    delta = (block["mass"] - shift).abs()
    if float(delta.min()) > MOD_TOLERANCE:
        return ""
    return str(block["base"].iloc[int(np.argmin(delta.to_numpy()))])


def expand(peptides: list[str]) -> tuple[list[list[str]], dict[str, set[str]]]:
    """Return each peptide's mass-equivalent variants and the map from search string to peptides.

    Expansion is on the query side so the databases stay untouched and one automaton serves all of
    them, which is the same arrangement ``personal_origins.build_search_index`` uses to carve this
    pool in the first place. The relation is one swap per peptide, so a peptide needing two
    independent mass-equivalent rewrites is not covered here either.

    Parameters
    ----------
    peptides : list of str
        Pool to expand, already Ile/Leu normalized.

    Returns
    -------
    tuple
        Per-peptide variant lists in pool order, and the search string to peptides index.

    Example
    -------
    >>> from unknown_pool import expand
    >>> variants, index = expand(["PEPTN"])
    >>> "PEPTGG" in variants[0]
    True
    >>> sorted(index["PEPTGG"])
    ['PEPTN']
    """
    swaps = build_swap_table()
    variants: list[list[str]] = []
    index: dict[str, set[str]] = {}
    for peptide in peptides:
        index.setdefault(peptide, set()).add(peptide)
        found = sorted(
            {
                normalized
                for variant in generate_variants(peptide, swaps)
                if (normalized := normalize_peptide_sequence(variant)) != peptide
            }
        )
        variants.append(found)
        for variant in found:
            index.setdefault(variant, set()).add(peptide)
    return variants, index


def build_automaton(keys: Iterable[str]) -> ahocorasick.Automaton:
    """Return an Aho-Corasick automaton whose payload is the matched search string."""
    automaton = ahocorasick.Automaton()
    for key in keys:
        automaton.add_word(key, key)
    automaton.make_automaton()
    return automaton


def presence_text(sequences: Iterable[str]) -> str:
    """Return one database as a single normalized string the automaton can scan."""
    return ENTRY_SEPARATOR.join(normalize_peptide_sequence(sequence) for sequence in sequences)


def exact_presence(text: str, automaton: ahocorasick.Automaton, index: dict[str, set[str]]) -> dict[str, int]:
    """Return, per peptide found, whether the database spells it verbatim or mass-equivalently.

    Unlike the seeded distance scan this pass carries no cap and is exhaustive, so a peptide absent
    here is absent from the database. Verbatim outranks mass-equivalent when both occur.
    """
    found: dict[str, int] = {}
    for _, key in automaton.iter(text):
        for peptide in index[key]:
            if key == peptide:
                found[peptide] = EXACT_IDENTICAL
            elif peptide not in found:
                found[peptide] = EXACT_EQUIVALENT
    return found


def run_ladder(
    text: ProteinText,
    peptides: list[str],
    variants: list[list[str]] | None = None,
    *,
    max_mismatch: int = MAX_MISMATCH,
    seed_cap: int | None = None,
) -> Ladder:
    """Return the distance and longest exact run of every peptide against one database.

    ``variants`` widens the query from the peptide to every string one mass-equivalent substitution
    away. It is left off for the repertoires: their germline framework regions force
    ``REPERTOIRE_SEED_CAP``, so those distances are already lower bounds, and expanding 26,830
    queries into some 37 each against 18 databases of 20-80 Mres would cost hours to loosen a bound
    that :func:`exact_presence` -- which is exhaustive and does run over the variants -- already
    covers at the only distance where mass equivalence has a definite meaning.
    """
    bounds = _chunk(len(peptides), workers=_worker_count())
    if len(bounds) == 1:
        return _scan(peptides, variants, text, max_mismatch, seed_cap)
    global _WORKER_TEXT  # noqa: PLW0603
    _WORKER_TEXT = text
    try:
        with ProcessPoolExecutor(max_workers=len(bounds), mp_context=get_context("fork")) as pool:
            parts = list(
                pool.map(
                    _scan_chunk,
                    [
                        (
                            peptides[first:last],
                            None if variants is None else variants[first:last],
                            max_mismatch,
                            seed_cap,
                        )
                        for first, last in bounds
                    ],
                )
            )
    finally:
        _WORKER_TEXT = None
    return Ladder(
        mismatches=np.concatenate([part.mismatches for part in parts]),
        longest_run=np.concatenate([part.longest_run for part in parts]),
        entries=[value for part in parts for value in part.entries],
        sites=[value for part in parts for value in part.sites],
        reference_residues=[value for part in parts for value in part.reference_residues],
    )


_WORKER_TEXT: ProteinText | None = None


def _worker_count() -> int:
    """Return the process count to fan out over, from the SLURM allocation when there is one."""
    allocated = os.environ.get("SLURM_CPUS_PER_TASK")
    requested = int(allocated) if allocated else (os.cpu_count() or 1)
    return max(1, min(requested, MAX_WORKERS))


def _chunk(count: int, *, workers: int) -> list[tuple[int, int]]:
    """Split the pool into one contiguous block per worker, or a single block if serial."""
    if workers <= 1 or count < MIN_PARALLEL_PEPTIDES:
        return [(0, count)]
    size = -(-count // workers)
    return [(start, min(start + size, count)) for start in range(0, count, size)]


def _scan_chunk(args: tuple[list[str], list[list[str]] | None, int, int | None]) -> Ladder:
    """Scan one chunk in a forked worker against the inherited protein text."""
    peptides, variants, max_mismatch, seed_cap = args
    assert _WORKER_TEXT is not None, "worker did not inherit the protein text"
    return _scan(peptides, variants, _WORKER_TEXT, max_mismatch, seed_cap)


def _scan(
    peptides: list[str],
    variants: list[list[str]] | None,
    text: ProteinText,
    max_mismatch: int,
    seed_cap: int | None,
) -> Ladder:
    """Return the measurement of one contiguous block of peptides."""
    count = len(peptides)
    mismatches = np.full(count, -1, dtype=np.int8)
    longest = np.zeros(count, dtype=np.int16)
    entries = [""] * count
    sites = [-1] * count
    residues = [""] * count
    kwargs = {"seed_cap": seed_cap} if seed_cap is not None else {}
    for index, peptide in enumerate(peptides):
        queries = [peptide] if variants is None else [peptide, *variants[index]]
        best = -1
        for position, query in enumerate(queries):
            run = longest_run(text, query, **kwargs)
            if run.length > longest[index]:
                longest[index] = run.length
                entries[index] = run.entry
            hit = nearest(text, query, max_mismatch=max_mismatch, **kwargs)
            if hit is None:
                continue
            if best < 0 or hit.mismatches < best:
                best = hit.mismatches
            # Only from the peptide itself: a variant has already spent its mass difference, so a
            # shift measured on one is the difference of two rewrites and matches nothing curated.
            if position == 0 and hit.mismatches == 1:
                sites[index] = hit.sites[0]
                residues[index] = hit.reference[hit.sites[0]]
            if best == 0:
                break
        mismatches[index] = best
    return Ladder(mismatches, longest, entries, sites, residues)


def ladder_frame(peptides: list[str], ladder: Ladder, prefix: str, presence: dict[str, int]) -> pd.DataFrame:
    """Return one database's measurement as a frame, annotating the distance-one substitution.

    ``{prefix}_entry`` names the entry carrying the longest exact run, which is what a census of the
    proteins the pool derives from needs; it is empty when the run came from a capped seed.
    """
    table = curated_modifications()
    shifts: list[float] = []
    observed: list[str] = []
    modifications: list[str] = []
    for peptide, site, residue in zip(peptides, ladder.sites, ladder.reference_residues, strict=True):
        if site < 0 or residue not in AA_MASS:
            shifts.append(np.nan)
            observed.append("")
            modifications.append("")
            continue
        seen = peptide[site]
        shift = AA_MASS[seen] - AA_MASS[residue]
        shifts.append(shift)
        observed.append(seen)
        modifications.append(match_modification(shift, residue, table))
    return pd.DataFrame(
        {
            "peptide": peptides,
            f"{prefix}_mismatches": ladder.mismatches,
            f"{prefix}_longest_run": ladder.longest_run,
            f"{prefix}_entry": ladder.entries,
            f"{prefix}_exact": np.array([presence.get(peptide, EXACT_NONE) for peptide in peptides], dtype=np.int8),
            f"{prefix}_site": ladder.sites,
            f"{prefix}_site_residue": ladder.reference_residues,
            f"{prefix}_observed_residue": observed,
            f"{prefix}_mass_shift": shifts,
            f"{prefix}_modification": modifications,
        }
    )


def repertoire_ladder(
    manifest: pd.DataFrame,
    pools: dict[str, list[str]],
    indices: dict[str, dict[str, set[str]]],
    automata: dict[str, ahocorasick.Automaton],
) -> dict[str, pd.DataFrame]:
    """Return the best repertoire measurement of every pool, loading each donor's records once.

    Both pools are scanned inside the donor loop because the repertoire FASTAs total 1.1 GB;
    indexing them twice to keep the passes separate would double the run for no gain.
    """
    best = {label: np.full(len(peptides), 99, dtype=np.int8) for label, peptides in pools.items()}
    runs = {label: np.zeros(len(peptides), dtype=np.int16) for label, peptides in pools.items()}
    donors = {label: [""] * len(peptides) for label, peptides in pools.items()}
    exact = {label: np.full(len(peptides), EXACT_NONE, dtype=np.int8) for label, peptides in pools.items()}
    exact_donors = {label: [""] * len(peptides) for label, peptides in pools.items()}
    for row in manifest.itertuples():
        entries = read_repertoire(Path(row.ig_fasta))
        scanned = presence_text(entries.values())
        for label, peptides in pools.items():
            presence = exact_presence(scanned, automata[label], indices[label])
            for position, peptide in enumerate(peptides):
                kind = presence.get(peptide, EXACT_NONE)
                if kind == EXACT_NONE:
                    continue
                if exact[label][position] == EXACT_NONE or kind < exact[label][position]:
                    exact[label][position] = kind
                    exact_donors[label][position] = row.donor
        del scanned
        text = build_protein_text(entries)
        counts = {}
        for label, peptides in pools.items():
            ladder = run_ladder(text, peptides, seed_cap=REPERTOIRE_SEED_CAP)
            improved = (ladder.mismatches >= 0) & (ladder.mismatches < best[label])
            for index in np.flatnonzero(improved):
                donors[label][int(index)] = row.donor
            best[label] = np.where(improved, ladder.mismatches, best[label])
            runs[label] = np.maximum(runs[label], ladder.longest_run)
            counts[label] = [int((ladder.mismatches == distance).sum()) for distance in (1, 2, 3)]
        logger.info("{}: {} residues, d1/d2/d3 {}", row.donor, text.residues, counts)
        del text
    return {
        label: pd.DataFrame(
            {
                "peptide": peptides,
                "repertoire_mismatches": np.where(best[label] == 99, -1, best[label]),
                "repertoire_longest_run": runs[label],
                "repertoire_donor": donors[label],
                "repertoire_exact": exact[label],
                "repertoire_exact_donor": exact_donors[label],
            }
        )
        for label, peptides in pools.items()
    }


def longest_run_across_sources(frame: pd.DataFrame) -> pd.Series:
    """Longest contiguous exact run against any searched source, per peptide.

    Parameters
    ----------
    frame : pandas.DataFrame
        Ladder table carrying one ``*_longest_run`` column per searched source.

    Returns
    -------
    pandas.Series
        Row-wise maximum run length.
    """
    columns = [column for column in frame.columns if column.endswith("_longest_run")]
    if not columns:
        raise ValueError("ladder table carries no longest-run columns")
    return frame[columns].max(axis=1)


def reduce_sources(frame: pd.DataFrame) -> pd.DataFrame:
    """Reduce the per-source measurements to one presence, one distance and one run per peptide."""
    exact_columns = [column for column in frame.columns if column.endswith("_exact")]
    labels = [column.removesuffix("_exact") for column in exact_columns]
    # Ranked rather than maximised: the codes are 0 absent, 1 verbatim and 2 mass-equivalent, and
    # verbatim has to win against mass-equivalent, so absence is pushed above both and the minimum
    # taken.
    ranked = frame[exact_columns].to_numpy().copy()
    ranked[ranked == EXACT_NONE] = 3
    choice = ranked.argmin(axis=1)
    best = ranked[np.arange(len(frame)), choice]
    exact = np.where(best == 3, EXACT_NONE, best).astype(np.int8)
    frame["exact"] = exact
    frame["exact_source"] = [
        "" if kind == EXACT_NONE else labels[column] for kind, column in zip(exact, choice, strict=True)
    ]
    distances = frame[[f"{label}_mismatches" for label in labels]].replace(-1, 99).min(axis=1).to_numpy()
    frame["distance"] = np.where(exact != EXACT_NONE, 0, np.where(distances > MAX_MISMATCH, -1, distances)).astype(
        np.int8
    )
    frame["longest_run"] = longest_run_across_sources(frame).astype(np.int16)
    return frame


def categorise(frame: pd.DataFrame) -> pd.Series:
    """Return the peptide count of every distance category, in reading order."""
    counts = {
        "identical": int((frame["exact"] == EXACT_IDENTICAL).sum()),
        "mass-equivalent": int((frame["exact"] == EXACT_EQUIVALENT).sum()),
        "1": int((frame["distance"] == 1).sum()),
        "2": int((frame["distance"] == 2).sum()),
        "3": int((frame["distance"] == 3).sum()),
        "> 3": int((frame["distance"] < 0).sum()),
    }
    return pd.Series(counts).reindex(list(CATEGORIES))


def residue_mask(frame: pd.DataFrame) -> pd.Series:
    """True for peptides no source comes within ``MAX_MISMATCH`` of and no source anchors."""
    return (frame["distance"] < 0) & (frame["longest_run"] < ANCHOR_RUN_MIN)


# The source classes the origin donut's outer ring may name, in the priority
# `personal_origins.py` already assigns by: the canonical proteome first, then a donor's antibody
# repertoire. Priority rather than the closest source, because `nearest` is k-mer seeded and skips
# over-frequent seeds, so a distance is a lower bound whose tightness falls as the index grows --
# taking the argmax over sources would let index size pick the label. Members of one class are
# interchangeable here, so their order within a tuple carries no meaning.
#
# Four databases the ladder measures are deliberately absent. A class earns a wedge only by beating
# the pseudo-reversed null on its own, and by holding enough of the pool that a wedge is a fair way
# to draw it:
#   - `contaminant_uniprot` and `ncorf_nuorfdb` are whole-proteome-scale indexes whose coincidence
#     rate is a few-fold rather than orders of magnitude, so a wedge would mostly draw chance.
#   - `contaminant_curated` beats the null by a wide margin but almost everything it reaches the
#     reference or a repertoire reaches first, leaving a residue too small to draw as a wedge at
#     any width this figure has. `report` prints the count; the caption carries it.
#   - `observed_plasma` is a peptide list, not a source of protein. That another laboratory has
#     published the same sequence is independent evidence the peptide is real, not a statement
#     about where it came from, so it cannot sit in an origin ring without changing what the ring
#     means.
REASSIGNMENT_SOURCES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("the reference proteome", ("reference", "isoform_chess")),
    ("a donor antibody repertoire", ("repertoire", "ig_germline")),
)
CLAIM_UNRESOLVED = "Unresolved"
REASSIGNMENT_CLASSES: tuple[str, ...] = (
    *(f"Misread of {name}" for name, _ in REASSIGNMENT_SOURCES),
    CLAIM_UNRESOLVED,
)


def source_explains(frame: pd.DataFrame, sources: tuple[str, ...]) -> pd.Series:
    """True where any of the named sources reaches the peptide at a rung the null cannot follow.

    The two rungs are a window at no more than one substitution and a contiguous exact run of
    ``ANCHOR_RUN_MIN`` residues. Both are read per source rather than from the reduced pool-level
    columns, so the class that claims a peptide is the class that can actually reach it. The rungs
    `categorise` also reports and this predicate refuses -- an unanchored mass-equivalent variant,
    and an unanchored two- or three-substitution window -- are the ones a scrambled peptide reaches
    nearly as often as a real one, so asserting them would print coincidence as explanation.

    Parameters
    ----------
    frame : pandas.DataFrame
        Ladder table carrying ``<source>_mismatches`` and ``<source>_longest_run`` per source.
    sources : tuple[str, ...]
        Source keys to test, as written by :func:`run_ladder`.

    Returns
    -------
    pandas.Series
        Boolean mask indexed like ``frame``.

    Raises
    ------
    ValueError
        If a named source has no measurement columns in ``frame``.
    """
    missing = [
        source for source in sources if f"{source}_mismatches" not in frame or f"{source}_longest_run" not in frame
    ]
    if missing:
        raise ValueError(f"ladder frame carries no measurements for {missing}; it was built on other databases")
    reached = np.zeros(len(frame), dtype=bool)
    for source in sources:
        mismatches = frame[f"{source}_mismatches"].to_numpy()
        runs = frame[f"{source}_longest_run"].to_numpy()
        reached |= ((mismatches >= 0) & (mismatches <= 1)) | (runs >= ANCHOR_RUN_MIN)
    return pd.Series(reached, index=frame.index)


def reassign(frame: pd.DataFrame) -> pd.Series:
    """Name the source class that accounts for each unexplained peptide.

    Parameters
    ----------
    frame : pandas.DataFrame
        Ladder table carrying its per-source measurement columns.

    Returns
    -------
    pandas.Series
        Categorical over :data:`REASSIGNMENT_CLASSES`, indexed like ``frame``. A peptide no class
        reaches is :data:`CLAIM_UNRESOLVED`, which is a measured class of its own and not a
        fallback: the pseudo-reversed null lands there almost entirely.
    """
    labels = pd.Series(CLAIM_UNRESOLVED, index=frame.index, dtype=object)
    free = np.ones(len(frame), dtype=bool)
    for name, sources in REASSIGNMENT_SOURCES:
        takes = free & source_explains(frame, sources).to_numpy()
        labels[takes] = f"Misread of {name}"
        free &= ~takes
    return pd.Series(
        pd.Categorical(labels, categories=list(REASSIGNMENT_CLASSES), ordered=True),
        index=frame.index,
    )


def reassignment_counts(frame: pd.DataFrame) -> pd.Series:
    """Return the peptide count of every reassignment class, in reading order."""
    return reassign(frame).value_counts().reindex(list(REASSIGNMENT_CLASSES))


def build(  # noqa: PLR0913
    peptides: list[str],
    reference_fasta: Path,
    ig_manifest: Path,
    extra: dict[str, Path],
    nucleotide: set[str],
    search_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the observed and decoy measurement tables for one peptide pool."""
    pools = {"observed": peptides, "decoy": [pseudo_reverse(peptide) for peptide in peptides]}
    expanded = {label: expand(pool) for label, pool in pools.items()}
    variants = {label: pair[0] for label, pair in expanded.items()}
    indices = {label: pair[1] for label, pair in expanded.items()}
    automata = {label: build_automaton(sorted(index)) for label, index in indices.items()}
    for label, index in indices.items():
        logger.info("{}: {} search strings for {} peptides", label, len(index), len(pools[label]))

    frames: dict[str, pd.DataFrame] = {}
    dropped = ("_site", "_site_residue", "_observed_residue", "_mass_shift", "_modification")
    for label, path in [("reference", reference_fasta), *extra.items()]:
        entries = read_fasta(path)
        if label in nucleotide:
            entries = translate_three_frames(entries)
        scanned = presence_text(entries.values())
        text = build_protein_text(entries)
        logger.info("{}: {} residues", label, text.residues)
        for pool_label, pool in pools.items():
            presence = exact_presence(scanned, automata[pool_label], indices[pool_label])
            rung = ladder_frame(pool, run_ladder(text, pool, variants[pool_label]), label, presence)
            if label != "reference":
                rung = rung.drop(columns=[column for column in rung.columns if column.endswith(dropped)])
            frames[pool_label] = rung if pool_label not in frames else frames[pool_label].merge(rung, on="peptide")
        del text, scanned

    repertoire = repertoire_ladder(pd.read_csv(ig_manifest, sep="\t"), pools, indices, automata)
    evidence = evidence_per_peptide(read_identifications(search_dir))
    for pool_label in pools:
        frame = frames[pool_label].merge(repertoire[pool_label], on="peptide")
        frame["length"] = frame["peptide"].str.len()
        if pool_label == "observed":
            frame = frame.merge(evidence, on="peptide", how="left")
        frames[pool_label] = reduce_sources(frame)
    return frames["observed"], frames["decoy"]


@app.command("ladder")
def ladder_cmd(  # noqa: PLR0913
    origins: Annotated[Path, typer.Option(help="peptide_origins.tsv from personal_origins.")],
    search_dir: Annotated[Path, typer.Option(help="DIA-NN output directory with per-run Parquet.")],
    reference_fasta: Annotated[Path, typer.Option(help="Canonical reference proteome.")],
    ig_manifest: Annotated[Path, typer.Option(help="ig_fasta_manifest.tsv from airr_to_fasta.")],
    out_dir: Annotated[Path, typer.Option(help="Destination directory.")],
    source: Annotated[
        list[str] | None,
        typer.Option(help="Extra database as label=path; repeatable. Suffix the label with :nt to translate."),
    ] = None,
    origin: Annotated[str, typer.Option(help="Origin class to stratify.")] = UNASSIGNED,
) -> None:
    """Measure every peptide of one origin class against every searched source."""
    pool = pd.read_csv(origins, sep="\t")
    peptides = sorted(pool.loc[pool["origin"] == origin, "peptide"])
    assert peptides, f"no peptides with origin {origin}"
    logger.info("{} {} peptides", len(peptides), origin)

    extra: dict[str, Path] = {}
    nucleotide: set[str] = set()
    for item in source or []:
        label, _, path = item.partition("=")
        assert path, f"expected label=path, got {item}"
        if label.endswith(":nt"):
            label = label.removesuffix(":nt")
            nucleotide.add(label)
        extra[label] = Path(path)

    observed, decoy = build(peptides, reference_fasta, ig_manifest, extra, nucleotide, search_dir)
    for name, frame in (("observed", observed), ("decoy", decoy)):
        # The automaton is exhaustive where the seeded scan is capped, so a zero distance without a
        # presence would mean the two disagree about an exact match, which no cap can explain.
        stranded = int(((frame["distance"] == 0) & (frame["exact"] == EXACT_NONE)).sum())
        assert stranded == 0, f"{name}: {stranded} peptides at distance zero with no exact hit"
    out_dir.mkdir(parents=True, exist_ok=True)
    observed.to_parquet(out_dir / "unknown_ladder.parquet", index=False)
    decoy.to_parquet(out_dir / "unknown_ladder_decoy.parquet", index=False)
    summary = {
        "origin": origin,
        "peptides": len(peptides),
        "reference_fasta": str(reference_fasta),
        "ig_manifest": str(ig_manifest),
        "extra_sources": {label: str(path) for label, path in extra.items()},
        "translated_sources": sorted(nucleotide),
        "max_mismatch": MAX_MISMATCH,
        "anchor_run_min": ANCHOR_RUN_MIN,
        "mass_equivalent_swaps": len(build_swap_table()),
        "modification_tolerance_da": MOD_TOLERANCE,
        "curated_modifications": list(COMMON_MODIFICATIONS),
        "categories": {name: int(value) for name, value in categorise(observed).items()},
        "categories_decoy": {name: int(value) for name, value in categorise(decoy).items()},
        "residue": int(residue_mask(observed).sum()),
        "residue_decoy": int(residue_mask(decoy).sum()),
    }
    (out_dir / "unknown_ladder_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("categories:\n{}", categorise(observed).to_string())
    logger.info("residue: {} observed, {} decoy", summary["residue"], summary["residue_decoy"])


@app.command("summarise")
def summarise_cmd(
    in_dir: Annotated[Path, typer.Option(help="Directory written by the ladder command.")],
) -> None:
    """Rewrite the summary's derived counts from the saved tables, without repeating the scan.

    Every measurement the categories and the residue read -- presence, distance, longest run -- is
    already stored per peptide, so moving ``ANCHOR_RUN_MIN`` only requires replaying
    :func:`residue_mask`. The scan itself takes an allocation and a quarter of an hour; this takes a
    second, which is what makes a threshold reviewable rather than frozen. Provenance already in the
    file is preserved: only the derived fields and the threshold that produced them are replaced.
    """
    observed = pd.read_parquet(in_dir / "unknown_ladder.parquet")
    decoy = pd.read_parquet(in_dir / "unknown_ladder_decoy.parquet")
    path = in_dir / "unknown_ladder_summary.json"
    summary = json.loads(path.read_text())
    before = summary["residue"]
    summary["anchor_run_min"] = ANCHOR_RUN_MIN
    summary["categories"] = {name: int(value) for name, value in categorise(observed).items()}
    summary["categories_decoy"] = {name: int(value) for name, value in categorise(decoy).items()}
    summary["residue"] = int(residue_mask(observed).sum())
    summary["residue_decoy"] = int(residue_mask(decoy).sum())
    path.write_text(json.dumps(summary, indent=2) + "\n")
    logger.info(
        "run >= {}: residue {} -> {} observed, {} decoy",
        ANCHOR_RUN_MIN,
        before,
        summary["residue"],
        summary["residue_decoy"],
    )


def _enrichment(observed: pd.Series, decoy: pd.Series, total: int) -> pd.DataFrame:
    """Return counts, shares and the observed-over-decoy ratio of two aligned count series."""
    table = pd.DataFrame({"observed": observed, "decoy": decoy}).fillna(0).astype(int)
    table["obs_pct"] = (100 * table["observed"] / total).round(2)
    table["decoy_pct"] = (100 * table["decoy"] / total).round(2)
    table["enrichment"] = (table["observed"] / table["decoy"].clip(lower=1)).round(1)
    return table


@app.command("report")
def report_cmd(
    in_dir: Annotated[Path, typer.Option(help="Directory written by the ladder command.")],
) -> None:
    """Print every measurement of the pool beside its decoy null."""
    observed = pd.read_parquet(in_dir / "unknown_ladder.parquet")
    decoy = pd.read_parquet(in_dir / "unknown_ladder_decoy.parquet")
    total = len(observed)
    typer.echo(f"{total} peptides\n")

    typer.echo("=== distance to the nearest searched source ===")
    typer.echo(_enrichment(categorise(observed), categorise(decoy), total).to_string())

    typer.echo("\n=== exact presence by source ===")
    sources = [column.removesuffix("_exact") for column in observed.columns if column.endswith("_exact")]
    typer.echo(
        _enrichment(
            pd.Series({source: int((observed[f"{source}_exact"] != EXACT_NONE).sum()) for source in sources}),
            pd.Series({source: int((decoy[f"{source}_exact"] != EXACT_NONE).sum()) for source in sources}),
            total,
        ).to_string()
    )

    typer.echo("\n=== substitution distance by source ===")
    for source in sources:
        column = f"{source}_mismatches"
        typer.echo(f"\n-- {source}")
        typer.echo(
            _enrichment(
                observed[column].value_counts().sort_index(),
                decoy[column].value_counts().sort_index(),
                total,
            ).to_string()
        )

    typer.echo("\n=== longest exact run against any source ===")
    bins = [0, 7, 8, 11, 100]
    typer.echo(
        _enrichment(
            pd.cut(observed["longest_run"], bins, right=False).value_counts().sort_index(),
            pd.cut(decoy["longest_run"], bins, right=False).value_counts().sort_index(),
            total,
        ).to_string()
    )

    hits = observed.loc[observed["reference_mismatches"] == 1]
    nulls = decoy.loc[decoy["reference_mismatches"] == 1]
    typer.echo(f"\n=== curated modification census of the {len(hits)} distance-one peptides ===")
    census = _enrichment(
        hits.loc[hits["reference_modification"] != "", "reference_modification"].value_counts(),
        nulls.loc[nulls["reference_modification"] != "", "reference_modification"].value_counts(),
        total,
    )
    census["median_shift"] = [
        round(float(hits.loc[hits["reference_modification"] == name, "reference_mass_shift"].median()), 4)
        for name in census.index
    ]
    typer.echo(census.sort_values("observed", ascending=False).to_string())

    residual = observed.loc[residue_mask(observed)]
    null_residual = decoy.loc[residue_mask(decoy)]
    typer.echo(f"\n=== the {len(residual)} residue peptides, against {len(null_residual)} in the null ===")
    typer.echo(f"  in five or more donors: {int((residual['donors'] >= 5).sum())}")
    typer.echo(
        residual.loc[residual["donors"] >= 5]
        .sort_values(["donors", "psms"], ascending=False)
        .head(20)[["peptide", "length", "psms", "donors", "preps", "longest_run"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    app()
