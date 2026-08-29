"""Match DIA-confirmed candidates to donor AIRR repertoires.

Each candidate carries the modified sequence and unresolved-region pattern selected by stage 03.
Those fields reproduce the exact, mass-equivalent, and unresolved-region matches used when the DIA
search FASTA was built. The stage scans all donor repertoires, maps donor-specific peptides back to
the AIRR records that spell them, removes exact matches to the required contaminant FASTA, and
publishes the retained table.
"""

import json
import multiprocessing
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.fasta_mapping import parse_fasta, peptide_search
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.airr_to_fasta import donor_label, record_path
from experiments.plasma.fasta_match import (
    MATCH_LAYERS,
    QuerySet,
    Witness,
    anchored_positions,
    combine_owner_queries,
    match,
    match_entries,
)
from experiments.plasma.mass_equivalent import (
    FRAGMENT_RESIDUES_MAX,
    SUBSTITUTIONS_MAX,
    build_swap_table,
    unsubstituted_residues,
)
from experiments.plasma.plasma_config import DONORS

app = typer.Typer(add_completion=False)

DEFAULT_FIGURE_DIR = Path("/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr")
DEFAULT_RESULTS_DIR = DEFAULT_FIGURE_DIR / "results_dia_confirmed_jbd_epoch08"
DEFAULT_CANDIDATES = DEFAULT_RESULTS_DIR / "dia_confirmed_candidates.parquet"
DEFAULT_IG_FASTA_DIR = DEFAULT_FIGURE_DIR / "ig_fasta_fulldepth" / "sequence_aa" / "current"
# Repertoires searched at once, one forked child each. A child holds one donor's repertoire text
# and the variant strings of every donor's candidates, so the ceiling is the allocation's memory
# rather than its core count.
DEFAULT_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
CANDIDATE_COLUMNS = ("individual", "peptide", "peptide_il", "peptide_mod", "sequence_with_bags")
# Carbamidomethylated cysteine is expanded into its equal-mass CG/GC spellings, using the
# predictions' notation.
CARBAMIDOMETHYL = "[Carbamidomethyl@C]"
# A bag pattern absent from a prediction can round-trip through parquet as either of these.
ABSENT_BAGS = ("", "nan", "None")
# No amino acid is a newline, so joining the repertoire on one lets a whole donor be searched as a
# single reference entry without a hit ever spanning two records.
ENTRY_SEPARATOR = "\n"
CROSS_FIELDS = ("peptide_owner", "peptide", "n_other_individuals_with_hit")
FINAL_TABLE_NAME = "donor_specific_peptides.tsv"
CONTAMINANT_EXCLUSIONS_NAME = "contaminant_exclusions.tsv"


@dataclass(frozen=True)
class Population:
    """The candidates every stage of this analysis starts from.

    Attributes
    ----------
    queries : dict[str, QuerySet]
        Donor to the peptides its plasma yielded, with the unresolved-region and modified-sequence
        inputs needed for matching.
    spellings : dict[str, dict[str, set[str]]]
        Donor to each normalized peptide's original spellings. The I/L collapse is what makes two
        predictions one query, and the tables report what the search actually called, so both
        sides have to survive to the end.
    """

    queries: dict[str, QuerySet]
    spellings: dict[str, dict[str, set[str]]]


def load_population(candidates: Path) -> Population:
    """Build repertoire queries from the candidate table selected by stage 03."""
    frame = pd.read_parquet(candidates, columns=list(CANDIDATE_COLUMNS))
    if frame.empty:
        raise ValueError(f"{candidates} contains no candidate")
    if frame.duplicated(["individual", "peptide"]).any():
        raise ValueError(f"{candidates} repeats donor-peptide rows")

    peptides: dict[str, set[str]] = defaultdict(set)
    bags: dict[str, dict[str, str]] = defaultdict(dict)
    modified: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    spellings: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for individual, original, peptide, peptide_mod, bag in zip(
        frame["individual"],
        frame["peptide"].astype(str),
        frame["peptide_il"].astype(str),
        frame["peptide_mod"].astype(str).str.strip(),
        frame["sequence_with_bags"].astype(str).str.strip(),
        strict=True,
    ):
        donor = donor_label(f"sample_S{int(individual):02d}")
        peptides[donor].add(peptide)
        spellings[donor][peptide].add(original)
        if bag not in ABSENT_BAGS and "[" in bag:
            bags[donor][peptide] = bag
        if CARBAMIDOMETHYL in peptide_mod:
            modified[donor][peptide].add(peptide_mod)

    queries = {
        donor: QuerySet(peptides=donor_peptides, bags=bags[donor], modified=dict(modified[donor]))
        for donor, donor_peptides in sorted(peptides.items(), key=lambda item: int(item[0].removeprefix("Ind")))
    }
    logger.info(
        "{:,} (donor, peptide) candidate pairs over {} donors; {:,} distinct peptides",
        sum(len(query.peptides) for query in queries.values()),
        len(queries),
        len({peptide for query in queries.values() for peptide in query.peptides}),
    )
    return Population(queries=queries, spellings={donor: dict(spellings[donor]) for donor in queries})


def repertoire(ig_fasta_dir: Path, donor: str) -> dict[str, str]:
    """Return one donor's repertoire as the single searchable entry the matchers take.

    Exact and mass-equivalent matching normalize the reference internally, so the sequences are
    passed as written.

    Parameters
    ----------
    ig_fasta_dir : pathlib.Path
        Directory of ``<donor>.ig.fasta`` files from ``airr_to_fasta build-cohort``.
    donor : str
        Donor label, such as ``Ind7``.

    Returns
    -------
    dict[str, str]
        Single-entry mapping from the donor label to its whole repertoire.

    Raises
    ------
    FileNotFoundError
        If that donor has no repertoire FASTA.
    """
    path = ig_fasta_dir / f"{donor}.ig.fasta"
    if not path.is_file():
        raise FileNotFoundError(f"missing repertoire FASTA: {path}")
    entries = parse_fasta(path)
    assert entries, f"no records in {path}"
    text = ENTRY_SEPARATOR.join(entries.values())
    logger.info("repertoire {}: {:,} records, {:,} residues", donor, len(entries), len(text) - len(entries) + 1)
    return {donor: text}


def sequence_field(ig_fasta_dir: Path) -> str:
    """Return the AIRR column the FASTAs in a directory were built from.

    Raises
    ------
    ValueError
        If the manifest is missing or its donors disagree, because a grid assembled from two
        FASTA generations would mix two different questions in one number.
    """
    manifest = ig_fasta_dir / "ig_fasta_manifest.tsv"
    if not manifest.is_file():
        raise ValueError(f"missing {manifest}; rebuild with airr_to_fasta build-cohort")
    fields = set(pd.read_csv(manifest, sep="\t")["sequence_field"])
    if len(fields) != 1:
        raise ValueError(f"{manifest} mixes sequence fields {sorted(fields)}")
    return fields.pop()


_SHARED: dict[str, object] = {}


def _scan_one(donor: str) -> dict[str, set[str]]:
    """Peptides one repertoire explains, per plasma donor. Runs in a forked child."""
    combined = _SHARED["combined"]
    owners = _SHARED["owners"]
    ig_fasta_dir = _SHARED["ig_fasta_dir"]
    assert isinstance(combined, QuerySet), "the union query was emptied before its workers ran"
    assert isinstance(owners, dict), "the ownership map was emptied before its workers ran"
    assert isinstance(ig_fasta_dir, Path), "the scan's FASTA directory was emptied before its workers ran"
    found = match(combined, repertoire(ig_fasta_dir, donor)).found
    by_owner = {owner: set() for owner in _SHARED["query_donors"]}
    for peptide in found:
        for owner in owners[peptide]:
            by_owner[owner].add(peptide)
    logger.info("{}: explains {:,} (donor, peptide) pairs", donor, sum(len(hit) for hit in by_owner.values()))
    return by_owner


def relation_hits(queries: dict[str, QuerySet], ig_fasta_dir: Path, workers: int) -> dict[str, dict[str, set[str]]]:
    """Scan each of the fixed 18 repertoires once for the union of owner queries."""
    assert workers >= 1, "a scan needs at least one worker"
    unexpected = set(queries) - set(DONORS)
    if unexpected:
        raise ValueError(f"candidate owners outside the cohort roster: {sorted(unexpected)}")
    combined, owners = combine_owner_queries(queries)
    query_donors = tuple(donor for donor in DONORS if donor in queries)
    _SHARED.update(
        combined=combined,
        owners=owners,
        query_donors=query_donors,
        ig_fasta_dir=ig_fasta_dir,
    )
    try:
        if workers == 1:
            per_repertoire = [_scan_one(donor) for donor in DONORS]
        else:
            with multiprocessing.get_context("fork").Pool(min(workers, len(DONORS))) as children:
                per_repertoire = children.map(_scan_one, DONORS, chunksize=1)
    finally:
        _SHARED.clear()

    hits: dict[str, dict[str, set[str]]] = {owner: {} for owner in query_donors}
    for repertoire_donor, found in zip(DONORS, per_repertoire, strict=True):
        for owner, peptides in found.items():
            hits[owner][repertoire_donor] = peptides
    return hits


def specificity(
    hits: dict[str, dict[str, set[str]]], population: Population
) -> tuple[pd.DataFrame, list[dict], dict[str, set[str]]]:
    """Return the per-donor rollup and the cross-donor rows.

    A peptide is individual-specific when its owner's repertoire explains it and no other
    repertoire does. Specificity is a statement about the 18 sequenced repertoires, not about the
    population.
    """
    rollup = []
    cross_rows = []
    specific: dict[str, set[str]] = {}
    for donor in sorted(population.queries, key=lambda name: int(name.removeprefix("Ind"))):
        owned = population.queries[donor].peptides
        by_repertoire = hits[donor]
        own = {peptide for peptide in owned if peptide in by_repertoire[donor]}
        cross = {
            peptide
            for peptide in own
            if any(peptide in found for other, found in by_repertoire.items() if other != donor)
        }
        specific[donor] = own - cross
        rollup.append(
            {
                "individual": int(donor.removeprefix("Ind")),
                "n_candidate_peptides": len(owned),
                "n_with_self_BCR_hit": len(own),
                "n_also_in_other_individuals": len(cross),
                "n_individual_specific_BCR_hit": len(specific[donor]),
            }
        )
        for peptide in sorted(cross):
            n_other = sum(1 for other, found in by_repertoire.items() if other != donor and peptide in found)
            cross_rows.extend(
                {
                    "peptide_owner": int(donor.removeprefix("Ind")),
                    "peptide": spelling,
                    "n_other_individuals_with_hit": n_other,
                }
                for spelling in sorted(population.spellings[donor][peptide])
            )
    return pd.DataFrame(rollup), cross_rows, specific


def spelled_positions(peptide: str, witness: Witness, queries: QuerySet, swap_table: dict[str, tuple[str, ...]]) -> int:
    """How many of the peptide's positions the matched entry states as sequence.

    It is the whole peptide only for an exact match. An equal-mass rewrite and an unresolved region
    both leave part of the peptide carrying mass without fixing its sequence, and coordinate
    placement needs that distinction.
    """
    if witness.layer == "exact":
        return len(peptide)
    if witness.layer == "anchor_bag":
        return anchored_positions(peptide, witness.spelling)
    stated = unsubstituted_residues(
        peptide,
        witness.spelling,
        swap_table=swap_table,
        modified=queries.modified.get(peptide, ()),
    )
    assert stated is not None, f"{witness.spelling} explains {peptide} but no configured rewrite produces it"
    return stated


def matched_records(
    donor: str,
    specific: set[str],
    population: Population,
    ig_fasta_dir: Path,
) -> list[dict]:
    """Map one donor's individual-specific peptides back to the records that explain them.

    The FASTA holds one entry per distinct sequence, so a hit lands on a sequence; the record
    table names every read carrying it. A clonally expanded sequence therefore yields one row per
    read, which is what makes the row count a count of evidence rather than of peptides.
    """
    if not specific:
        return []
    entries = parse_fasta(ig_fasta_dir / f"{donor}.ig.fasta")
    witnesses = match_entries(population.queries[donor].restricted_to(specific), entries)
    named = {witness.entry for found in witnesses.values() for witness in found}
    if not named:
        return []

    records = pd.read_parquet(
        record_path(ig_fasta_dir / f"{donor}.ig.fasta"),
        columns=["name", "sequence_id", "locus", "v_call", "j_call", "cdr3_aa"],
        filters=[("name", "in", sorted(named))],
    )
    by_entry: dict[str, list[dict]] = defaultdict(list)
    for row in records.to_dict("records"):
        by_entry[row["name"]].append(row)

    swap_table = build_swap_table()
    individual = int(donor.removeprefix("Ind"))
    rows = []
    for peptide, found in witnesses.items():
        for witness in found:
            stated = spelled_positions(peptide, witness, population.queries[donor], swap_table)
            for record in by_entry[witness.entry]:
                rows.extend(
                    {
                        "individual": individual,
                        "peptide": spelling,
                        "peptide_il": peptide,
                        "matched_spelling": witness.spelling,
                        "match_layer": witness.layer,
                        "spelled_positions": stated,
                        "sequence_id": record["sequence_id"],
                        "locus": record["locus"],
                        "v_call": record["v_call"],
                        "j_call": record["j_call"],
                        "cdr3_aa": record["cdr3_aa"],
                    }
                    for spelling in sorted(population.spellings[donor][peptide])
                )
    return rows


def exclude_exact_contaminants(candidates: pd.DataFrame, contaminant_fasta: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partition donor-specific candidates by exact occurrence in a contaminant FASTA."""
    required = {"peptide", "peptide_il"}
    missing = sorted(required - set(candidates.columns))
    if missing:
        raise ValueError(f"donor-specific candidates lack required columns: {missing}")
    if not contaminant_fasta.is_file() or contaminant_fasta.stat().st_size <= 0:
        raise ValueError(f"contaminant FASTA is not a non-empty file: {contaminant_fasta}")
    contaminants = parse_fasta(contaminant_fasta)
    if not contaminants:
        raise ValueError(f"contaminant FASTA has no records: {contaminant_fasta}")

    peptides = candidates["peptide"].astype(str).unique().tolist()
    _not_found, entries_by_peptide, _peptides_by_entry = peptide_search(
        peptides,
        contaminants,
        normalizer=normalize_peptide_sequence,
    )
    excluded_mask = candidates["peptide"].isin(entries_by_peptide)
    excluded = candidates.loc[excluded_mask].copy()
    excluded["contaminant_entries"] = excluded["peptide"].map(
        lambda peptide: ";".join(sorted(entries_by_peptide[str(peptide)]))
    )
    retained = candidates.loc[~excluded_mask].copy()
    assert len(retained) + len(excluded) == len(candidates), "contaminant screen must partition candidates"
    assert not set(retained.index) & set(excluded.index), "a candidate cannot be both retained and excluded"
    return retained.reset_index(drop=True), excluded.reset_index(drop=True)


def repertoire_summary(ig_fasta_dir: Path, donors: list[str]) -> pd.DataFrame:
    """Return the per-donor repertoire rollup."""
    rows = []
    for donor in donors:
        records = pd.read_parquet(
            record_path(ig_fasta_dir / f"{donor}.ig.fasta"), columns=["sequence", "locus", "v_call"]
        )
        rows.append(
            {
                "individual": int(donor.removeprefix("Ind")),
                "n_productive": len(records),
                "aa_chars": int(records["sequence"].str.len().sum()),
                "n_unique_v": records["v_call"].nunique(),
                "loci": "/".join(f"{k}:{v}" for k, v in records["locus"].value_counts().to_dict().items()),
            }
        )
    return pd.DataFrame(rows)


@app.command()
def main(
    candidates: Path = typer.Option(DEFAULT_CANDIDATES, help="DIA-confirmed candidates from stage 03."),
    ig_fasta_dir: Path = typer.Option(DEFAULT_IG_FASTA_DIR, help="Immunoglobulin repertoire FASTAs and records."),
    contaminant_fasta: Path = typer.Option(..., help="Required contaminant protein FASTA."),
    results_dir: Path = typer.Option(DEFAULT_RESULTS_DIR, help="Results directory."),
    out_dir: Path = typer.Option(None, help="Match tables; defaults to <results-dir>/04_match_repertoires."),
    workers: int = typer.Option(DEFAULT_WORKERS, min=1, help="Immunoglobulin repertoires searched at once."),
) -> None:
    """Match donor candidates to AIRR repertoires and remove exact contaminants."""
    field = sequence_field(ig_fasta_dir)
    out_dir = out_dir or results_dir / "04_match_repertoires"
    out_dir.mkdir(parents=True, exist_ok=True)

    population = load_population(candidates)
    donors = sorted(population.queries, key=lambda donor: int(donor.removeprefix("Ind")))
    repertoire_summary(ig_fasta_dir, donors).to_csv(out_dir / "repertoire_summary.tsv", sep="\t", index=False)

    hits = relation_hits(population.queries, ig_fasta_dir, workers)
    rollup, cross_rows, specific = specificity(hits, population)
    rollup.to_csv(out_dir / "peptide_match_summary.tsv", sep="\t", index=False)
    pd.DataFrame(cross_rows, columns=CROSS_FIELDS).to_csv(out_dir / "cross_individual_hits.tsv", sep="\t", index=False)

    (out_dir / "matching_relation.json").write_text(
        json.dumps(
            {
                "matching": "extend_fasta",
                "layers": list(MATCH_LAYERS),
                "sequence_field": field,
                "fragment_residues_max": FRAGMENT_RESIDUES_MAX,
                "max_substitutions": SUBSTITUTIONS_MAX,
                "contaminant_fasta": str(contaminant_fasta.resolve(strict=True)),
                "contaminant_matching": "exact",
            },
            indent=2,
        )
        + "\n"
    )

    rows = [row for donor in donors for row in matched_records(donor, specific[donor], population, ig_fasta_dir)]
    if not rows:
        raise ValueError("no donor-specific peptide could be named to an AIRR record")
    matches = pd.DataFrame(rows).drop_duplicates(["individual", "peptide", "sequence_id"])
    matches.to_csv(out_dir / "peptide_matches.tsv", sep="\t", index=False)

    donor_specific = matches.drop_duplicates(["individual", "peptide"]).reset_index(drop=True)
    retained, excluded = exclude_exact_contaminants(donor_specific, contaminant_fasta)
    retained = retained.sort_values(["individual", "peptide"]).reset_index(drop=True)
    excluded = excluded.sort_values(["individual", "peptide"]).reset_index(drop=True)
    retained.to_csv(results_dir / FINAL_TABLE_NAME, sep="\t", index=False)
    excluded.to_csv(out_dir / CONTAMINANT_EXCLUSIONS_NAME, sep="\t", index=False)
    logger.info(
        "Wrote {:,} donor-specific peptides and {:,} exact contaminant exclusions to {}",
        len(retained),
        len(excluded),
        out_dir,
    )


if __name__ == "__main__":
    app()
