"""Classify the cross-species panels' non-reference identifications by their nearest proteome neighbour.

For each target species, the appended candidates the DIA search accepts (Q.Value and PEP at most
1%, 9-30 residues, no reference protein) are compared with the target proteome, the other panel
proteomes and the contaminant databases. Unaccepted candidates, shuffled controls and foreign
entrapment peptides are classified the same way as comparison groups. Each arm (shuffled and
foreign panel) is a separate search of the same candidates and is reported separately.

A neighbour is an I/L-normalized protein substring one substitution, inserted or deleted residue
away from the peptide (Aho-Corasick over every edited spelling) or two substitutions away
(pigeonhole index over three disjoint blocks, target proteome only). The mass difference between
peptide and neighbour separates spellings that keep the neighbour's precursor mass (an error of the
neighbour's sequence), differences equal to a common modification of the neighbour (or an isobaric
substitution: sequence alone cannot tell them apart) and other amino-acid differences.
Neighbours with two edits that include an inserted or deleted residue are not searched.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import ahocorasick
import numpy as np
import pandas as pd
import typer
from alphabase.constants.modification import MOD_DF
from loguru import logger

from alphanovo.entrapment.estimators import classify_entrapment_proteins, flag_entrapment_hits, panel_sides
from alphanovo.entrapment.panels import SEARCHABLE_MAX_LENGTH
from alphanovo.utils.io import read_fasta_records
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_equivalent import AA_MASS
from alphanovo.utils.peptides import normalize_peptide_sequence

app = typer.Typer(add_completion=False, no_args_is_help=True)

PANEL_ROOT = Path("/fs/pool/pool-mann-projects/Lebedev/paper_rerun_20261203/jbmr")
PROTEOME_DIR = Path("/fs/pool/pool-mann-projects/Lebedev/dark/databases/proteomes/jbmr")
SPECIES = (
    "D_radiodurans",
    "D_rerio",
    "Drosophila",
    "E_coli",
    "G_gallus",
    "G_tundricola",
    "Halobacterium_sp",
    "O_cuniculus",
    "P_tricornutum",
)
MIN_LENGTH = 9
ACCEPT_Q = 0.01
ACCEPT_PEP = 0.01
REPORT_COLUMNS = ["Stripped.Sequence", "Protein.Ids", "Q.Value", "PEP", "RT", "Precursor.Charge", "Precursor.Mz"]
ALPHABET = "ACDEFGHIKMNPQRSTVWY"
MODIFICATION_TOL_DA = 0.02
# Precursor-preserving errors: K/Q (0.036 Da) and F/oxidised M (0.033 Da) are the closest
# non-identical residue readings; I/L is already normalized away.
ISOBARIC_TOL_DA = 0.05
RESIDUE_MASS = {aa: AA_MASS[aa] for aa in ALPHABET} | {"C": AA_MASS["C"] + MOD_DF.loc["Carbamidomethyl@C", "mass"]}
# Modifications of tryptic peptides from sample handling or common biology. Carbamidomethyl
# of C is fixed in every search; DIA-NN also searches N-terminal acetylation and M oxidation.
COMMON_MODIFICATIONS = [
    "Oxidation@M",
    "Oxidation@W",
    "Oxidation@H",
    "Oxidation@P",
    "Oxidation@K",
    "Oxidation@Y",
    "Oxidation@F",
    "Oxidation@C",
    "Dioxidation@M",
    "Dioxidation@W",
    "Trioxidation@C",
    "Trp->Kynurenin@W",
    "Deamidated@N",
    "Deamidated@Q",
    "Deamidated@R",
    "Methyl@K",
    "Methyl@R",
    "Methyl@H",
    "Methyl@E",
    "Methyl@D",
    "Methyl@C",
    "Methyl@S",
    "Methyl@T",
    "Methyl@N",
    "Methyl@Q",
    "Methyl@Any_N-term",
    "Methyl@Any_C-term",
    "Dimethyl@K",
    "Dimethyl@R",
    "Dimethyl@Any_N-term",
    "Trimethyl@K",
    "Acetyl@K",
    "Acetyl@S",
    "Acetyl@T",
    "Acetyl@Y",
    "Acetyl@Any_N-term",
    "Formyl@K",
    "Formyl@S",
    "Formyl@T",
    "Formyl@Any_N-term",
    "Carbamyl@K",
    "Carbamyl@R",
    "Carbamyl@C",
    "Carbamyl@Any_N-term",
    "Carbamidomethyl@K",
    "Carbamidomethyl@H",
    "Carbamidomethyl@D",
    "Carbamidomethyl@E",
    "Carbamidomethyl@S",
    "Carbamidomethyl@T",
    "Carbamidomethyl@Y",
    "Carbamidomethyl@Any_N-term",
    "Phospho@S",
    "Phospho@T",
    "Phospho@Y",
    "Gln->pyro-Glu@Q^Any_N-term",
    "Glu->pyro-Glu@E^Any_N-term",
    "Amidated@Any_C-term",
    "Cation:Na@D",
    "Cation:Na@E",
    "Cation:Na@Any_C-term",
    "Cation:K@D",
    "Cation:K@E",
    "Cation:K@Any_C-term",
    "Dehydrated@S",
    "Dehydrated@T",
    "Dehydrated@D",
    "Ammonia-loss@N",
    "Nitro@Y",
    "Hex@K",
    "Hex@Any_N-term",
    "Sulfo@Y",
    "Cysteinyl@C",
    "Pyro-carbamidomethyl@C^Any_N-term",
]


@dataclass(frozen=True)
class Modification:
    name: str
    mass: float
    residue: str
    terminus: str


def common_modifications() -> list[Modification]:
    """Unimod masses and sites of :data:`COMMON_MODIFICATIONS` from alphabase."""
    missing = sorted(set(COMMON_MODIFICATIONS) - set(MOD_DF.index))
    assert not missing, f"Modifications absent from alphabase: {missing}"
    result = []
    for name in COMMON_MODIFICATIONS:
        site = name.split("@", 1)[1]
        residue, _, terminus = site.partition("^")
        if residue.startswith("Any_"):
            residue, terminus = "", residue
        result.append(Modification(name, float(MOD_DF.loc[name, "mass"]), residue, terminus))
    return result


def peptide_mass(sequence: str) -> float:
    """Residue mass sum with carbamidomethylated cysteine."""
    return sum(RESIDUE_MASS[residue] for residue in sequence)


def single_edits(peptide: str) -> list[tuple[str, str, int, str, str]]:
    """Every spelling one edit from a peptide, read as a candidate neighbour.

    Returns
    -------
    list of tuple
        ``(neighbour, kind, position, peptide_residue, neighbour_residue)``. ``kind`` is the
        peptide's difference from the neighbour: ``substitution``, ``extra_residue`` (the
        neighbour lacks the peptide residue at ``position``) or ``missing_residue`` (the
        neighbour has a residue before peptide ``position`` that the peptide lacks).
    """
    edits = []
    for pos, residue in enumerate(peptide):
        edits.append((peptide[:pos] + peptide[pos + 1 :], "extra_residue", pos, residue, ""))
        edits.extend(
            (peptide[:pos] + other + peptide[pos + 1 :], "substitution", pos, residue, other)
            for other in ALPHABET
            if other != residue
        )
    for pos in range(len(peptide) + 1):
        edits.extend((peptide[:pos] + other + peptide[pos:], "missing_residue", pos, "", other) for other in ALPHABET)
    return edits


def edit_neighbours(peptides: list[str], sources: dict[str, list[str]], min_length: int = 7) -> pd.DataFrame:
    """Exact and one-edit protein substrings of each peptide in every source.

    Parameters
    ----------
    peptides : list of str
        I/L-normalized peptides.
    sources : dict of str to list of str
        I/L-normalized protein sequences of each named source.
    min_length : int
        Shortest edited spelling searched.

    Returns
    -------
    pandas.DataFrame
        One row per peptide, source and neighbour spelling found, with ``kind`` ``exact`` or the
        edit of :func:`single_edits` and the number of proteins containing the neighbour.
    """
    readings: dict[str, list[tuple]] = defaultdict(list)
    for peptide in peptides:
        readings[peptide].append((peptide, "exact", -1, "", ""))
        for spelling, kind, pos, before, after in single_edits(peptide):
            if len(spelling) >= min_length and spelling != peptide:
                readings[spelling].append((peptide, kind, pos, before, after))
    automaton = ahocorasick.Automaton()
    for spelling in readings:
        automaton.add_word(spelling, spelling)
    automaton.make_automaton()
    logger.info("{} peptides, {} spellings", len(peptides), len(readings))
    rows = []
    for source, proteins in sources.items():
        counts: dict[str, int] = defaultdict(int)
        for sequence in proteins:
            for spelling in {found for _, found in automaton.iter(sequence)}:
                counts[spelling] += 1
        for spelling, n_proteins in counts.items():
            for peptide, kind, pos, before, after in readings[spelling]:
                rows.append((peptide, source, spelling, kind, pos, before, after, n_proteins))
        logger.info("{}: {} spellings found", source, len(counts))
    columns = ["peptide", "source", "neighbour", "kind", "position", "peptide_residue", "neighbour_residue"]
    return pd.DataFrame(rows, columns=[*columns, "n_proteins"])


class BlockIndex:
    """Sorted k-mer positions of concatenated proteins for pigeonhole Hamming search."""

    def __init__(self, proteins: list[str]):
        lookup = np.zeros(256, dtype=np.uint8)
        lookup[np.frombuffer(ALPHABET.encode(), dtype=np.uint8)] = np.arange(1, len(ALPHABET) + 1)
        # Code 0 separates proteins and marks residues outside the alphabet, so no window crosses it.
        joined = "\0".join(proteins).encode()
        self.codes = lookup[np.frombuffer(joined, dtype=np.uint8)]
        self.lookup = lookup
        self.blocked = np.concatenate([[0], np.cumsum(self.codes == 0)])
        self._sorted: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def encode(self, peptide: str) -> np.ndarray:
        return self.lookup[np.frombuffer(peptide.encode(), dtype=np.uint8)]

    def _kmers(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        if k not in self._sorted:
            n = len(self.codes) - k + 1
            keys = np.zeros(n, dtype=np.int64)
            for offset in range(k):
                keys = (keys << 5) | self.codes[offset : offset + n]
            keys[self.blocked[k : k + n] - self.blocked[:n] > 0] = -1
            order = np.argsort(keys, kind="stable")
            self._sorted[k] = (keys[order], order)
        return self._sorted[k]

    def neighbours(self, peptide: str, max_mismatches: int) -> list[tuple[str, int]]:
        """Distinct substrings of the same length at most ``max_mismatches`` substitutions away.

        With ``max_mismatches + 1`` disjoint blocks, a window within the bound matches at least
        one block exactly, so verifying every exact block hit finds all of them.
        """
        length, n_blocks = len(peptide), max_mismatches + 1
        k = length // n_blocks
        assert 1 <= k <= 12, f"Block length {k} outside the 64-bit key range for {peptide}"
        sorted_keys, order = self._kmers(k)
        encoded = self.encode(peptide)
        starts = []
        for block in range(n_blocks):
            key = 0
            for code in encoded[block * k : (block + 1) * k]:
                key = (key << 5) | int(code)
            lo, hi = np.searchsorted(sorted_keys, [key, key + 1])
            starts.append(order[lo:hi] - block * k)
        starts = np.unique(np.concatenate(starts))
        starts = starts[(starts >= 0) & (starts + length <= len(self.codes))]
        starts = starts[self.blocked[starts + length] == self.blocked[starts]]
        windows = self.codes[starts[:, None] + np.arange(length)]
        mismatches = (windows != encoded).sum(axis=1)
        keep = mismatches <= max_mismatches
        found = {}
        for window, count in zip(windows[keep], mismatches[keep], strict=True):
            found[window.tobytes()] = int(count)
        decode = np.frombuffer(b"\0" + ALPHABET.encode(), dtype=np.uint8)
        return sorted(
            (decode[np.frombuffer(key, dtype=np.uint8)].tobytes().decode(), count) for key, count in found.items()
        )


def hamming_neighbours(peptides: list[str], index: BlockIndex, max_mismatches: int = 2) -> pd.DataFrame:
    """Same-length neighbours with one to ``max_mismatches`` substitutions, one row per neighbour."""
    rows = []
    for peptide in peptides:
        for neighbour, count in index.neighbours(peptide, max_mismatches):
            if count:
                positions = [i for i, (a, b) in enumerate(zip(peptide, neighbour, strict=True)) if a != b]
                rows.append((peptide, neighbour, count, positions))
    return pd.DataFrame(rows, columns=["peptide", "neighbour", "substitutions", "positions"])


def modification_readings(
    delta: float, sites: set[str], modifications: list[Modification], tol: float = MODIFICATION_TOL_DA
) -> list[str]:
    """Modifications whose mass equals ``delta`` and whose site is among ``sites``.

    ``sites`` holds neighbour residues and ``Any_N-term``/``Any_C-term`` when the difference
    touches a terminus; a terminus-restricted residue modification needs both.
    """
    names = []
    for mod in modifications:
        if abs(mod.mass - delta) > tol:
            continue
        if mod.residue and mod.residue not in sites:
            continue
        if mod.terminus and mod.terminus not in sites:
            continue
        names.append(mod.name)
    return names


def difference_sites(neighbour: str, positions: list[int], kind: str) -> set[str]:
    """Neighbour residues and termini a modification could occupy to explain the difference."""
    last = len(neighbour) - 1
    if kind in {"missing_residue", "extra_residue"}:
        # The difference sits between neighbour residues position - 1 and position.
        (pos,) = positions
        adjacent = [i for i in (pos - 1, pos) if 0 <= i <= last]
        sites = {neighbour[i] for i in adjacent}
        if pos == 0:
            sites.add("Any_N-term")
        if pos >= last + (kind == "extra_residue"):
            sites.add("Any_C-term")
        return sites
    sites = {neighbour[i] for i in positions}
    if 0 in positions:
        sites.add("Any_N-term")
    if last in positions:
        sites.add("Any_C-term")
    return sites


def read_difference(peptide: str, neighbour: str, positions: list[int], kind: str, mods: list[Modification]) -> dict:
    """Mass difference of a peptide from its neighbour and the class it supports."""
    delta = peptide_mass(peptide) - peptide_mass(neighbour)
    at_site = modification_readings(delta, difference_sites(neighbour, positions, kind), mods)
    anywhere = modification_readings(delta, set(neighbour) | {"Any_N-term", "Any_C-term"}, mods)
    if abs(delta) <= ISOBARIC_TOL_DA:
        reading = "precursor_preserving"
    elif at_site:
        reading = "modification_at_site"
    elif anywhere:
        reading = "modification_elsewhere"
    else:
        reading = "amino_acid_difference"
    terminal = min(positions) == 0 or max(positions) >= len(peptide) - 1
    return {
        "delta_da": round(delta, 4),
        "reading": reading,
        "modification": ";".join(at_site or anywhere),
        "terminal": terminal,
    }


READING_ORDER = ("precursor_preserving", "modification_at_site", "modification_elsewhere", "amino_acid_difference")


def best_reference_neighbour(
    peptide: str, edits: pd.DataFrame, hamming: pd.DataFrame, mods: list[Modification]
) -> dict | None:
    """Closest target-proteome neighbour, preferring one edit, then the most specific reading."""
    candidates = [(1, row.kind, row.neighbour, [row.position]) for row in edits.itertuples()]
    candidates.extend(
        (2, "two_substitutions", row.neighbour, list(row.positions))
        for row in hamming.itertuples()
        if row.substitutions == 2
    )
    if not candidates:
        return None
    scored = []
    for distance, kind, neighbour, positions in candidates:
        read = read_difference(peptide, neighbour, positions, kind, mods)
        scored.append((distance, READING_ORDER.index(read["reading"]), neighbour, kind, positions, read))
    distance, _, neighbour, kind, positions, read = min(scored, key=lambda item: item[:3])
    return {"distance": distance, "neighbour": neighbour, "edit": kind, "positions": positions, **read}


def load_proteins(path: Path) -> list[str]:
    return [normalize_peptide_sequence(sequence) for _, sequence in read_fasta_records(path)]


def proteome_path(species: str) -> Path:
    (path,) = PROTEOME_DIR.glob(f"{species}_UP*.fasta")
    return path


def panel_dirs(species_root: Path) -> dict[str, Path]:
    dirs = sorted(path for path in species_root.glob("intact_screened_*") if path.is_dir())
    shuffled = [path for path in dirs if path.name == "intact_screened_shuffled"]
    foreign = [path for path in dirs if path.name != "intact_screened_shuffled"]
    (shuffled_panel,) = shuffled
    (foreign_panel,) = foreign
    return {"shuffled": shuffled_panel, "foreign": foreign_panel}


def _report(panel: Path) -> pd.DataFrame:
    (path,) = panel.glob("search_*_diann/report.parquet")
    return pd.read_parquet(path, columns=REPORT_COLUMNS)


def panel_groups(panel: Path, max_length: int) -> tuple[dict, dict[str, set[str]], pd.DataFrame, pd.DataFrame]:
    """Receipt, peptide groups, accepted appended rows and accepted reference rows of one panel."""
    receipt = json.loads((panel / "entrapment_sets.json").read_text())
    report = _report(panel)
    accepted = report[(report["Q.Value"] <= ACCEPT_Q) & (report["PEP"] <= ACCEPT_PEP)]
    hits = flag_entrapment_hits(accepted, accepted["Protein.Ids"], accepted["Stripped.Sequence"], MIN_LENGTH)
    targets, entrap = panel_sides(receipt, MIN_LENGTH, max_length)
    accepted_targets = set(hits.loc[hits.is_novel & ~hits.is_entrap, "peptide"]) & targets
    accepted_entrap = set(hits.loc[hits.is_entrap & ~hits.is_novel, "peptide"]) & entrap
    is_reference = accepted["Protein.Ids"].map(lambda ids: classify_entrapment_proteins(ids)[2])
    reference = accepted[is_reference].assign(peptide=lambda f: f["Stripped.Sequence"].map(normalize_peptide_sequence))
    groups = {
        "accepted_candidates": accepted_targets,
        "unaccepted_candidates": targets - accepted_targets,
        "controls": entrap,
        "accepted_controls": accepted_entrap,
    }
    return receipt, groups, hits, reference


def co_identification(peptide_rows: pd.DataFrame, reference: pd.DataFrame, peptide: str, neighbour: str) -> dict:
    """Whether the neighbour is an accepted reference precursor of the same run, and the RT and m/z offsets."""
    own = peptide_rows[peptide_rows["peptide"] == peptide]
    other = reference[reference["peptide"] == neighbour]
    if own.empty or other.empty:
        return {"neighbour_identified": not other.empty, "delta_rt_min": np.nan, "same_precursor_feature": False}
    pairs = own[["RT", "Precursor.Charge", "Precursor.Mz"]].merge(
        other[["RT", "Precursor.Charge", "Precursor.Mz"]], how="cross", suffixes=("", "_neighbour")
    )
    pairs["drt"] = pairs["RT"] - pairs["RT_neighbour"]
    closest = pairs.loc[pairs["drt"].abs().idxmin()]
    same_charge = pairs[pairs["Precursor.Charge"] == pairs["Precursor.Charge_neighbour"]]
    same_feature = bool(
        (
            (same_charge["drt"].abs() <= 0.1)
            & ((same_charge["Precursor.Mz"] - same_charge["Precursor.Mz_neighbour"]).abs() <= 0.02)
        ).any()
    )
    return {
        "neighbour_identified": True,
        "delta_rt_min": round(float(closest["drt"]), 3),
        "same_precursor_feature": same_feature,
    }


def classify_species(species: str, panel_root: Path, max_length: int, sample: int | None, seed: int) -> pd.DataFrame:
    """Per-peptide neighbour classes of every group of one target species."""
    panels = panel_dirs(panel_root / species)
    groups, evidence = {}, {}
    contaminants = []
    for arm, panel in panels.items():
        receipt, arm_groups, hits, reference = panel_groups(panel, max_length)
        contaminants = [Path(path) for path in receipt["inputs"]["contaminant_fastas"]]
        assert Path(receipt["inputs"]["target_proteome"]).name == proteome_path(species).name
        evidence[arm] = (hits, reference)
        for name, members in arm_groups.items():
            suffix = arm if name in ("controls", "accepted_controls") else f"{arm}_arm"
            groups[f"{name}_{suffix}"] = members
        logger.info("{} {}: {}", species, arm, {name: len(members) for name, members in arm_groups.items()})
    rng = np.random.default_rng(seed)
    for name in ("controls_shuffled", "controls_foreign"):
        if sample is not None and len(groups[name]) > sample:
            groups[name] = set(rng.choice(sorted(groups[name]), size=sample, replace=False))
    peptides = sorted(set().union(*groups.values()))

    target = load_proteins(proteome_path(species))
    sources = {"target": target}
    for other in sorted({path.name.split("_UP")[0] for path in PROTEOME_DIR.glob("*_UP*.fasta")} - {species}):
        sources[f"species:{other}"] = load_proteins(proteome_path(other))
    sources["contaminants"] = [sequence for path in contaminants for sequence in load_proteins(path)]
    edits = edit_neighbours(peptides, sources)
    hamming = hamming_neighbours(peptides, BlockIndex(target))
    logger.info("{}: {} edit rows, {} two-substitution rows", species, len(edits), len(hamming))
    mods = common_modifications()

    target_edits = dict(iter(edits[edits.source.eq("target")].groupby("peptide")))
    hamming_by_peptide = dict(iter(hamming.groupby("peptide")))
    empty_edits, empty_hamming = edits.iloc[:0], hamming.iloc[:0]
    exact = edits[edits.kind.eq("exact")].groupby("peptide")["source"].agg(lambda s: ";".join(sorted(s)))
    other_edit = (
        edits[~edits.kind.eq("exact") & ~edits.source.eq("target")]
        .groupby("peptide")["source"]
        .agg(lambda s: ";".join(sorted(set(s))))
    )
    rows = []
    for peptide in peptides:
        exact_sources = exact.get(peptide, "")
        best = best_reference_neighbour(
            peptide,
            target_edits.get(peptide, empty_edits).query("kind != 'exact'"),
            hamming_by_peptide.get(peptide, empty_hamming),
            mods,
        )
        row = {
            "species": species,
            "peptide": peptide,
            "length": len(peptide),
            "exact_sources": exact_sources,
            "one_edit_other_sources": other_edit.get(peptide, ""),
        }
        if best is not None:
            row |= {
                key: best[key]
                for key in ("distance", "neighbour", "edit", "delta_da", "reading", "modification", "terminal")
            }
            row["positions"] = ",".join(map(str, best["positions"]))
        rows.append(row)
    table = pd.DataFrame(rows)
    table["category"] = table.apply(category, axis=1)

    long = []
    for name, members in groups.items():
        arm = "shuffled" if "shuffled" in name else "foreign"
        hits, reference = evidence[arm]
        subset = table[table.peptide.isin(members)].assign(group=name)
        if name.startswith("accepted_candidates"):
            extra = [
                co_identification(hits, reference, row.peptide, row.neighbour) if isinstance(row.neighbour, str) else {}
                for row in subset.itertuples()
            ]
            subset = pd.concat([subset.reset_index(drop=True), pd.DataFrame(extra)], axis=1)
        long.append(subset)
    return pd.concat(long, ignore_index=True)


CATEGORY_ORDER = (
    "target_exact",
    "other_species_exact",
    "contaminant_exact",
    "target_precursor_preserving",
    "target_modification_at_site",
    "target_one_edit_amino_acid",
    "target_modification_elsewhere",
    "target_two_substitutions_amino_acid",
    "other_source_one_edit",
    "no_neighbour",
)


def category(row: pd.Series) -> str:  # noqa: PLR0911
    """Hierarchical class: exact matches first, then target neighbours by reading, then other sources."""
    exact = row["exact_sources"].split(";") if row["exact_sources"] else []
    if "target" in exact:
        return "target_exact"
    if any(source.startswith("species:") for source in exact):
        return "other_species_exact"
    if "contaminants" in exact:
        return "contaminant_exact"
    reading = row.get("reading")
    if isinstance(reading, str):
        if reading in ("precursor_preserving", "modification_at_site"):
            return f"target_{reading}"
        if reading == "amino_acid_difference":
            return "target_one_edit_amino_acid" if row["distance"] == 1 else "target_two_substitutions_amino_acid"
        return "target_modification_elsewhere"
    if row["one_edit_other_sources"]:
        return "other_source_one_edit"
    return "no_neighbour"


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    counts = pd.crosstab([table["species"], table["group"]], table["category"])
    counts = counts.reindex(columns=list(CATEGORY_ORDER), fill_value=0)
    counts.insert(0, "n", counts.sum(axis=1))
    return counts.reset_index()


@app.command()
def classify(  # noqa: PLR0913
    output: Annotated[Path, typer.Option(help="New directory for the per-species tables.")],
    species: Annotated[list[str] | None, typer.Option(help="Target species; all nine by default.")] = None,
    panel_root: Annotated[Path, typer.Option(help="Root of the per-species intact panels.")] = PANEL_ROOT,
    max_length: Annotated[int, typer.Option(help="Longest counted peptide.")] = SEARCHABLE_MAX_LENGTH,
    control_sample: Annotated[int | None, typer.Option(help="Classify at most this many controls per arm.")] = None,
    seed: Annotated[int, typer.Option()] = 20261210,
) -> None:
    """Write per-peptide neighbour classes and group summaries for each species."""
    output.mkdir(parents=True, exist_ok=True)
    configure_logging(output / "classify.log")
    for name in species or SPECIES:
        destination = output / f"{name}.tsv"
        if destination.exists():
            logger.info("{} exists; skipping", destination)
            continue
        table = classify_species(name, panel_root, max_length, control_sample, seed)
        table.to_csv(destination, sep="\t", index=False)
        summarize(table).to_csv(output / f"{name}.summary.tsv", sep="\t", index=False)
        logger.info("Wrote {}", destination)


@app.command()
def report(output: Annotated[Path, typer.Option(help="Directory written by classify.")]) -> None:
    """Combine per-species tables into one summary and the recurring mass differences."""
    paths = [output / f"{name}.tsv" for name in SPECIES if (output / f"{name}.tsv").exists()]
    table = pd.concat(
        [pd.read_csv(path, sep="\t", keep_default_na=False, na_values=[""]) for path in paths], ignore_index=True
    )
    summary = summarize(table)
    summary.to_csv(output / "summary.tsv", sep="\t", index=False)
    near = table[table["delta_da"].notna()]
    deltas = (
        near.assign(delta=near["delta_da"].round(2))
        .groupby(["group", "delta", "reading"])
        .agg(
            peptides=("peptide", "size"),
            modification=("modification", lambda s: s.mode().iloc[0] if s.notna().any() else ""),
        )
        .reset_index()
        .sort_values(["group", "peptides"], ascending=[True, False])
    )
    deltas.to_csv(output / "deltas.tsv", sep="\t", index=False)
    logger.info("\n{}", summary.to_string())


if __name__ == "__main__":
    app()
