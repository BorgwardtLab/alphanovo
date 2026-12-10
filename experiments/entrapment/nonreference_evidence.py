"""Evidence on what the accepted non-reference identifications of the cross-species panels are.

Three commands add to the neighbour classes of :mod:`experiments.entrapment.nonreference_neighbours`:

``same-mass`` tests for a wrong sequence assigned to a reference precursor. Each accepted candidate
of the shuffled panel and its paired shuffled control (an anagram, so of the same mass) is compared
with the reference peptide forms within the precursor tolerance: tryptic peptides with at most one
missed cleavage, with protein N-terminal Met excision, unmodified, with one oxidised M or with a
protein N-terminal acetyl. The score is the fraction of the peptide's b and y ion masses that the
best such form shares. Entrapment cannot detect this error because a shuffled control does not
share the fragments of any peptide in the sample; the paired controls give its chance rate.

``swissprot`` finds every classified peptide that occurs exactly in a UniProtKB/Swiss-Prot FASTA.

``summary`` combines the three into per-peptide and per-species tables, and counts the accepted
candidates of each search that occur in another panel proteome, including the foreign panel's donor.
"""

import functools
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Annotated

import ahocorasick
import numpy as np
import pandas as pd
import typer
from alphabase.constants.modification import MOD_DF
from loguru import logger

from alphanovo.entrapment.estimators import panel_pairs
from alphanovo.entrapment.panels import SEARCHABLE_MAX_LENGTH
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.entrapment.nonreference_neighbours import (
    CATEGORY_ORDER,
    MIN_LENGTH,
    PANEL_ROOT,
    RESIDUE_MASS,
    SPECIES,
    load_proteins,
    panel_dirs,
    panel_groups,
    proteome_path,
)

app = typer.Typer(add_completion=False, no_args_is_help=True)

PRECURSOR_PPM = 10.0
FRAGMENT_TOL_DA = 0.02
DIGEST_MIN_LENGTH = 7
DIGEST_MAX_LENGTH = 30
MISSED_CLEAVAGES = 1
OXIDATION = float(MOD_DF.loc["Oxidation@M", "mass"])
ACETYL = float(MOD_DF.loc["Acetyl@Protein_N-term", "mass"])
SHARE_CUTOFFS = (0.5, 0.7, 0.9)
# Coarse classes of the summary tables, in the order of their columns.
FOUND_ELSEWHERE = "found_elsewhere"
REFERENCE_NEIGHBOUR = "reference_neighbour"
OTHER_SOURCE_NEIGHBOUR = "other_source_neighbour"
UNEXPLAINED = "unexplained"
COARSE_ORDER = (FOUND_ELSEWHERE, REFERENCE_NEIGHBOUR, OTHER_SOURCE_NEIGHBOUR, UNEXPLAINED)
ACCEPTED = "accepted_candidates_shuffled_arm"
CONTROLS = "controls_shuffled"

TARGET_NEIGHBOUR_CATEGORIES = tuple(
    name for name in CATEGORY_ORDER if name.startswith("target_") and name != "target_exact"
)

Form = tuple[str, tuple[tuple[int, float], ...]]


def tryptic_peptides(protein: str) -> set[tuple[str, bool]]:
    """Tryptic peptides (cut after K/R) with whether each starts the protein, after optional Met excision."""
    cuts = [0, *(match.end() for match in re.finditer(r"[KR](?=.)", protein)), len(protein)]
    peptides = set()
    for i in range(len(cuts) - 1):
        for j in range(i + 1, min(i + 2 + MISSED_CLEAVAGES, len(cuts))):
            peptides.add((protein[cuts[i] : cuts[j]], i == 0))
            if i == 0 and protein.startswith("M"):
                peptides.add((protein[1 : cuts[j]], True))
    return {
        (peptide, protein_start)
        for peptide, protein_start in peptides
        if DIGEST_MIN_LENGTH <= len(peptide) <= DIGEST_MAX_LENGTH and set(peptide) <= set(RESIDUE_MASS)
    }


def reference_forms(proteins: list[str]) -> list[Form]:
    """Distinct searched forms of the proteins' tryptic peptides: unmodified, one oxidised M, N-terminal acetyl."""
    forms: set[Form] = set()
    for protein in proteins:
        for peptide, protein_start in tryptic_peptides(protein):
            forms.add((peptide, ()))
            forms.update((peptide, ((i, OXIDATION),)) for i, residue in enumerate(peptide) if residue == "M")
            if protein_start:
                forms.add((peptide, ((0, ACETYL),)))
    return sorted(forms)


def residue_masses(form: Form) -> np.ndarray:
    peptide, modifications = form
    masses = np.array([RESIDUE_MASS[residue] for residue in peptide])
    for position, mass in modifications:
        masses[position] += mass
    return masses


def fragment_ladders(masses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Residue mass sums of the b and y ions (constant ion offsets cancel within a series)."""
    return np.cumsum(masses)[:-1], np.cumsum(masses[::-1])[:-1]


def fragment_share(peptide: Form, other: Form) -> float:
    """Fraction of the peptide's b and y ion masses matched by the other form's same-series ions."""
    shared = 0
    for own, theirs in zip(
        fragment_ladders(residue_masses(peptide)), fragment_ladders(residue_masses(other)), strict=True
    ):
        shared += int((np.abs(own[:, None] - theirs[None, :]) <= FRAGMENT_TOL_DA).any(axis=1).sum())
    return shared / (2 * (len(peptide[0]) - 1))


def describe_form(form: Form) -> str:
    peptide, modifications = form
    return peptide + "".join(f"[{position}:+{mass:.3f}]" for position, mass in modifications)


class SameMassIndex:
    """Reference forms sorted by mass, queried for the form sharing most fragments with a peptide."""

    def __init__(self, forms: list[Form]):
        masses = np.array([residue_masses(form).sum() for form in forms])
        order = np.argsort(masses, kind="stable")
        self.masses = masses[order]
        self.forms = [forms[i] for i in order]

    def best(self, peptide: str) -> tuple[float, str, int]:
        """Best fragment share, the form reaching it and the number of same-mass forms other than the peptide."""
        query: Form = (peptide, ())
        mass = residue_masses(query).sum()
        tolerance = mass * PRECURSOR_PPM * 1e-6
        lo, hi = np.searchsorted(self.masses, [mass - tolerance, mass + tolerance])
        best_share, best_form, considered = 0.0, "", 0
        for form in self.forms[lo:hi]:
            if form == query:
                continue
            considered += 1
            share = fragment_share(query, form)
            if share > best_share:
                best_share, best_form = share, describe_form(form)
        return best_share, best_form, considered


def same_mass_table(species: str, panel_root: Path, max_length: int, extra_species: list[str]) -> pd.DataFrame:
    """Best same-mass reference form of each accepted candidate of the shuffled panel and of its control."""
    panel = panel_dirs(panel_root / species)["shuffled"]
    receipt, groups, _, _ = panel_groups(panel, max_length)
    pairs = dict(panel_pairs(receipt, MIN_LENGTH, max_length))
    candidates = sorted(groups["accepted_candidates"] & set(pairs))
    assert len(candidates) == len(groups["accepted_candidates"]), "Accepted candidates without a paired control"
    indexes = {"": SameMassIndex(reference_forms(load_proteins(proteome_path(species))))}
    if extra_species:
        proteins = [protein for name in [species, *extra_species] for protein in load_proteins(proteome_path(name))]
        indexes["_with_extra"] = SameMassIndex(reference_forms(proteins))
    logger.info(
        "{}: {} candidates, {} reference forms", species, len(candidates), {k: len(v.forms) for k, v in indexes.items()}
    )
    rows = []
    for peptide in candidates:
        row = {"species": species, "peptide": peptide, "control": pairs[peptide]}
        for suffix, index in indexes.items():
            share, form, considered = index.best(peptide)
            control_share, control_form, _ = index.best(pairs[peptide])
            row |= {
                f"n_same_mass_reference{suffix}": considered,
                f"fragment_share{suffix}": round(share, 3),
                f"best_reference{suffix}": form,
                f"control_fragment_share{suffix}": round(control_share, 3),
                f"control_best_reference{suffix}": control_form,
            }
        rows.append(row)
    return pd.DataFrame(rows).assign(extra_proteomes=";".join(extra_species))


def swissprot_matches(peptides: list[str], fasta: Path) -> pd.DataFrame:
    """Organisms and accessions of the Swiss-Prot entries that contain each peptide after I/L normalization."""
    automaton = ahocorasick.Automaton()
    for peptide in peptides:
        automaton.add_word(peptide, peptide)
    automaton.make_automaton()
    organisms: dict[str, set[str]] = defaultdict(set)
    accessions: dict[str, set[str]] = defaultdict(set)

    def scan(header: str, sequence: str) -> None:
        found = {peptide for _, peptide in automaton.iter(normalize_peptide_sequence(sequence))}
        if found:
            organism = re.search(r" OS=(.*?) OX=", header)
            for peptide in found:
                organisms[peptide].add(organism.group(1) if organism else "?")
                accessions[peptide].add(header[1:].split(maxsplit=1)[0])

    header, chunks = "", []
    opener = gzip.open if fasta.suffix == ".gz" else open
    with opener(fasta, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                if header:
                    scan(header, "".join(chunks))
                header, chunks = line.rstrip(), []
            else:
                chunks.append(line.strip())
    if header:
        scan(header, "".join(chunks))
    return pd.DataFrame(
        [
            {
                "peptide": peptide,
                "n_organisms": len(organisms[peptide]),
                "organisms": ";".join(sorted(organisms[peptide])),
                "accessions": ";".join(sorted(accessions[peptide])),
            }
            for peptide in sorted(organisms)
        ],
        columns=["peptide", "n_organisms", "organisms", "accessions"],
    )


def coarse_class(category: str, *, swissprot_exact: bool) -> str:
    """Summary class of a peptide outside the target proteome.

    Swiss-Prot explains only peptides without any close neighbour, so the classes stay disjoint and
    a neighbour of the target proteome is never counted as found elsewhere.
    """
    if category in ("other_species_exact", "contaminant_exact"):
        return FOUND_ELSEWHERE
    if category == "other_source_one_edit":
        return OTHER_SOURCE_NEIGHBOUR
    if category == "no_neighbour":
        return FOUND_ELSEWHERE if swissprot_exact else UNEXPLAINED
    assert category in TARGET_NEIGHBOUR_CATEGORIES, category
    return REFERENCE_NEIGHBOUR


def with_totals(counts: pd.DataFrame, exclude: str) -> pd.DataFrame:
    """Per-species counts with rows for all species and for all but one."""
    counts = counts.copy()
    total = counts.sum()
    counts.loc["all"] = total
    counts.loc[f"all_but_{exclude}"] = total - counts.loc[exclude]
    return counts


def class_counts(table: pd.DataFrame, exclude: str) -> pd.DataFrame:
    rows = []
    for group in (ACCEPTED, CONTROLS):
        subset = table[table.group == group]
        counts = pd.crosstab(subset["species"], subset["coarse"]).reindex(columns=list(COARSE_ORDER), fill_value=0)
        counts.insert(0, "n", counts.sum(axis=1))
        rows.append(with_totals(counts, exclude).rename_axis("species").reset_index().assign(group=group))
    return pd.concat(rows, ignore_index=True)[["group", "species", "n", *COARSE_ORDER]]


def same_mass_counts(table: pd.DataFrame, exclude: str) -> pd.DataFrame:
    """Candidates and paired controls at each fragment-share cutoff, per reference set."""
    rows = []
    for suffix, reference in (("", "target"), ("_with_extra", "target_and_extra_where_given")):
        share = table[f"fragment_share{suffix}"].fillna(table["fragment_share"])
        control = table[f"control_fragment_share{suffix}"].fillna(table["control_fragment_share"])
        for cutoff in SHARE_CUTOFFS:
            counts = (
                pd.DataFrame(
                    {"n": 1, "candidates": share >= cutoff, "controls": control >= cutoff, "species": table["species"]}
                )
                .groupby("species")
                .sum()
            )
            rows.append(
                with_totals(counts, exclude)
                .rename_axis("species")
                .reset_index()
                .assign(reference=reference, cutoff=cutoff)
            )
    return pd.concat(rows, ignore_index=True)[["reference", "cutoff", "species", "n", "candidates", "controls"]]


@functools.cache
def accepted_reference_peptides(panel_root: Path, species: str, max_length: int) -> set[str]:
    """Reference peptides the species' own shuffled-panel search accepts."""
    _, _, _, reference = panel_groups(panel_dirs(panel_root / species)["shuffled"], max_length)
    return set(reference["peptide"])


def cross_species_counts(classified: pd.DataFrame, panel_root: Path, max_length: int) -> pd.DataFrame:
    """Accepted candidates of each search that occur exactly in another panel proteome.

    ``is_donor`` marks the species whose predictions are the foreign panel's entrapments: its
    material in the target run would make foreign entrapments real peptides.
    """
    rows = []
    for species in SPECIES:
        donor = panel_dirs(panel_root / species)["foreign"].name.removeprefix("intact_screened_")
        for arm in ("shuffled", "foreign"):
            subset = classified[
                (classified.species == species) & (classified.group == f"accepted_candidates_{arm}_arm")
            ]
            sources = subset.set_index("peptide")["exact_sources"].fillna("").str.split(";").explode()
            sources = sources[sources.str.startswith("species:")].str.removeprefix("species:")
            for source, peptides in sources.groupby(sources).groups.items():
                row = {"species": species, "arm": arm, "n_accepted": len(subset), "source_species": source}
                row |= {"n_exact": len(peptides), "is_donor": source == donor}
                if source in SPECIES:
                    row["n_accepted_in_source_run"] = len(
                        set(peptides) & accepted_reference_peptides(panel_root, source, max_length)
                    )
                rows.append(row)
            if arm == "foreign" and donor not in set(sources):
                rows.append(
                    {
                        "species": species,
                        "arm": arm,
                        "n_accepted": len(subset),
                        "source_species": donor,
                        "n_exact": 0,
                        "is_donor": True,
                    }
                )
    return pd.DataFrame(rows).sort_values(["arm", "species", "n_exact"], ascending=[False, True, False])


@app.command("same-mass")
def same_mass(
    output: Annotated[Path, typer.Option(help="Directory for the per-species tables.")],
    species: Annotated[list[str] | None, typer.Option(help="Target species; all nine by default.")] = None,
    extra_proteome: Annotated[
        list[str] | None, typer.Option(help="Panel species whose proteome joins a second reference set.")
    ] = None,
    panel_root: Annotated[Path, typer.Option(help="Root of the per-species intact panels.")] = PANEL_ROOT,
    max_length: Annotated[int, typer.Option(help="Longest counted peptide.")] = SEARCHABLE_MAX_LENGTH,
) -> None:
    """Write the best same-mass reference form of every accepted candidate and of its paired control."""
    output.mkdir(parents=True, exist_ok=True)
    configure_logging(output / "same_mass.log")
    for name in species or SPECIES:
        destination = output / f"{name}.tsv"
        assert not destination.exists(), f"{destination} exists"
        same_mass_table(name, panel_root, max_length, extra_proteome or []).to_csv(destination, sep="\t", index=False)
        logger.info("Wrote {}", destination)


@app.command()
def swissprot(
    classified: Annotated[Path, typer.Option(help="Directory written by nonreference_neighbours classify.")],
    fasta: Annotated[Path, typer.Option(help="UniProtKB/Swiss-Prot FASTA, plain or gzip-compressed.")],
    output: Annotated[Path, typer.Option(help="Table of matching peptides.")],
) -> None:
    """Write the Swiss-Prot organisms of every classified peptide that occurs there exactly."""
    assert not output.exists(), f"{output} exists"
    tables = [pd.read_csv(classified / f"{name}.tsv", sep="\t", usecols=["peptide"]) for name in SPECIES]
    peptides = sorted(set(pd.concat(tables)["peptide"]))
    matches = swissprot_matches(peptides, fasta)
    matches.to_csv(output, sep="\t", index=False)
    logger.info("{} of {} peptides occur in {}", len(matches), len(peptides), fasta)


@app.command()
def summary(  # noqa: PLR0913
    classified: Annotated[Path, typer.Option(help="Directory written by nonreference_neighbours classify.")],
    same_mass_dir: Annotated[Path, typer.Option(help="Directory written by same-mass.")],
    swissprot_table: Annotated[Path, typer.Option(help="Table written by swissprot.")],
    output: Annotated[Path, typer.Option(help="Directory for the summary tables.")],
    exclude: Annotated[str, typer.Option(help="Species left out of the second total row.")] = "O_cuniculus",
    panel_root: Annotated[Path, typer.Option(help="Root of the per-species intact panels.")] = PANEL_ROOT,
    max_length: Annotated[int, typer.Option(help="Longest counted peptide.")] = SEARCHABLE_MAX_LENGTH,
) -> None:
    """Write per-peptide evidence, class counts, same-mass counts and cross-species counts."""
    output.mkdir(parents=True, exist_ok=True)
    classes = pd.concat(
        [
            pd.read_csv(classified / f"{name}.tsv", sep="\t", keep_default_na=False, na_values=[""], low_memory=False)
            for name in SPECIES
        ],
        ignore_index=True,
    )
    matches = pd.read_csv(swissprot_table, sep="\t").rename(
        columns={"organisms": "swissprot_organisms", "accessions": "swissprot_accessions"}
    )
    table = classes[classes.group.isin([ACCEPTED, CONTROLS])].merge(
        matches[["peptide", "swissprot_organisms", "swissprot_accessions"]], on="peptide", how="left"
    )
    table["swissprot_exact"] = table["swissprot_organisms"].notna()
    table["coarse"] = [
        coarse_class(c, swissprot_exact=s) for c, s in zip(table["category"], table["swissprot_exact"], strict=True)
    ]
    fragments = pd.concat([pd.read_csv(same_mass_dir / f"{name}.tsv", sep="\t") for name in SPECIES], ignore_index=True)
    accepted = table[table.group == ACCEPTED]
    assert set(zip(accepted.species, accepted.peptide, strict=True)) == set(
        zip(fragments.species, fragments.peptide, strict=True)
    )
    table = table.merge(fragments.assign(group=ACCEPTED), on=["species", "peptide", "group"], how="left")
    table.to_csv(output / "per_peptide.tsv", sep="\t", index=False)
    counts = class_counts(table, exclude)
    counts.to_csv(output / "class_counts.tsv", sep="\t", index=False)
    shares = same_mass_counts(fragments, exclude)
    shares.to_csv(output / "same_mass_counts.tsv", sep="\t", index=False)
    cross = cross_species_counts(classes, panel_root, max_length)
    cross.to_csv(output / "cross_species_counts.tsv", sep="\t", index=False)
    (output / "summary_inputs.json").write_text(
        json.dumps(
            {
                "classified": str(classified),
                "same_mass": str(same_mass_dir),
                "swissprot": str(swissprot_table),
                "panel_root": str(panel_root),
            },
            indent=2,
        )
    )
    logger.info("\n{}\n{}\n{}", counts.to_string(), shares.to_string(), cross.to_string())


if __name__ == "__main__":
    app()
