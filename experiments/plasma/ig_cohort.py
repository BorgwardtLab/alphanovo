"""Cross-donor entrapment and prevalence for the IG (``Extra``) track.

The permutation null in ``ig_permutation_null`` answers one question: could this sequence
have arisen from shuffled antibody residues? It cannot answer the question a reader will
actually ask, which is whether the sequence says anything about *this donor*. PRISM found
it by searching that donor's own repertoire, so its presence there is guaranteed by
construction and carries no evidence at all.

The evidence is in the other seventeen. Antibody repertoires from unrelated people share
their V and J frameworks, so a framework-derived peptide is in everybody's repertoire and
tells you nothing; a junctional or hypermutated peptide is in one person's and tells you a
great deal. This module scans every donor's accepted IG sequences against every donor's
repertoire and reports the split, which is both the donor-specificity claim and the
entrapment estimate: the rate at which a sequence lands in a repertoire that did not
produce it bounds how often "matches an antibody" happens by coincidence.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from fasta_match import QuerySet, match
from ig_permutation_null import MIN_LENGTH, extra_targets, read_repertoire_fasta
from loguru import logger

app = typer.Typer(add_completion=False)


@app.callback()
def _main() -> None:
    """Cross-donor entrapment and prevalence for the IG track."""


@dataclass(frozen=True)
class Donor:
    """One donor's de novo input, PRISM output and repertoire."""

    name: str
    peaks_csv: Path
    pep: Path
    ig_fasta: Path


def read_manifest(manifest: Path, out_tag: str) -> list[Donor]:
    """Return the donors named by a run manifest, with their PRISM output paths.

    The PSM table is derived from the PEAKS path rather than listed separately, for the
    same reason the launcher derives it: a hand-written pairing is a chance to
    cross-check one donor's peptides against another donor's repertoire by accident,
    which is precisely the error this module exists to measure.

    Parameters
    ----------
    manifest : pathlib.Path
        ``manifest_ig.tsv`` with columns ``donor``, ``peaks_csv``, ``ig_fasta``.
    out_tag : str
        Suffix of the PRISM output directory, e.g. ``_ig``.

    Returns
    -------
    list[Donor]
        One entry per manifest row.

    Raises
    ------
    FileNotFoundError
        If a donor's PRISM output or repertoire is missing.
    """
    rows = pd.read_csv(manifest, sep="\t")
    assert not rows.empty, "a cohort manifest names at least one donor"
    donors = []
    for row in rows.itertuples():
        peaks = Path(row.peaks_csv)
        pep = peaks.parent / f"prism_out{out_tag}" / f"{peaks.name}.pep.csv.gz"
        ig_fasta = Path(row.ig_fasta)
        if not pep.is_file():
            raise FileNotFoundError(f"{row.donor}: no PRISM output at {pep}")
        if not ig_fasta.is_file():
            raise FileNotFoundError(f"{row.donor}: no repertoire at {ig_fasta}")
        donors.append(Donor(name=row.donor, peaks_csv=peaks, pep=pep, ig_fasta=ig_fasta))
    assert len({donor.name for donor in donors}) == len(donors), "donor names must be unique"
    return donors


def detected_sequences(donors: list[Donor], min_length: int) -> dict[str, pd.DataFrame]:
    """Return each donor's IG target sequences as reported by PRISM."""
    detected = {}
    for donor in donors:
        targets = extra_targets(pd.read_csv(donor.pep), min_length=min_length)
        detected[donor.name] = targets
        logger.info("{}: {} IG sequences at length >= {}", donor.name, len(targets), min_length)
    return detected


def repertoire_presence(donors: list[Donor], sequences: list[str]) -> dict[str, set[str]]:
    """Return, per donor, which of ``sequences`` that donor's repertoire explains.

    The relation is the one the FASTA extension used to admit these peptides in the first place
    (:mod:`experiments.plasma.fasta_match`), so a sequence counted as explained here is explained
    the same way in every other panel. PRISM reports carry no ``sequence_with_bags`` column, so
    the anchor-bag layer has nothing to search and the relation reduces to the exact and
    mass-equivalent layers for this input.

    Each repertoire is loaded, scanned and released in turn, so peak memory is one repertoire
    rather than eighteen.
    """
    assert sequences, "presence needs at least one sequence to look for"
    queries = QuerySet(peptides=set(sequences), bags={}, modified={})
    presence = {}
    for donor in donors:
        repertoire = read_repertoire_fasta(donor.ig_fasta)
        text = {donor.ig_fasta.name: repertoire.packed.tobytes().decode("ascii")}
        presence[donor.name] = match(queries, text).found
        logger.info(
            "{}: repertoire holds {} of {} cohort IG sequences",
            donor.name,
            len(presence[donor.name]),
            len(sequences),
        )
    return presence


def build_prevalence(detected: dict[str, pd.DataFrame], presence: dict[str, set[str]]) -> pd.DataFrame:
    """Return one row per distinct IG sequence with its detection and repertoire spread.

    Parameters
    ----------
    detected : dict[str, pandas.DataFrame]
        Per donor, the IG sequences PRISM reported.
    presence : dict[str, set[str]]
        Per donor, which sequences occur in that donor's repertoire.

    Returns
    -------
    pandas.DataFrame
        Columns ``peptide``, ``length``, ``n_donors_detected``, ``n_donors_repertoire``,
        ``donors_detected``, ``repertoire_private``.
    """
    lengths: dict[str, int] = {}
    detected_by: dict[str, list[str]] = {}
    for donor, targets in detected.items():
        for peptide, length in zip(targets["peptide"], targets["length"], strict=True):
            lengths[peptide] = length
            detected_by.setdefault(peptide, []).append(donor)
    rows = []
    for peptide, length in sorted(lengths.items()):
        carriers = sorted(donor for donor, found in presence.items() if peptide in found)
        assert carriers, f"{peptide} was reported but is in no repertoire"
        rows.append(
            {
                "peptide": peptide,
                "length": length,
                "n_donors_detected": len(detected_by[peptide]),
                "n_donors_repertoire": len(carriers),
                "donors_detected": ";".join(sorted(detected_by[peptide])),
                "repertoire_private": len(carriers) == 1,
            }
        )
    return pd.DataFrame(rows)


def build_entrapment(detected: dict[str, pd.DataFrame], presence: dict[str, set[str]]) -> pd.DataFrame:
    """Return the per-donor entrapment split.

    For each donor, every IG sequence it detected is classified by whether it also occurs
    in at least one repertoire that did not produce it. ``foreign_rate`` is the entrapment
    estimate: the share of a donor's IG calls that another person's repertoire could have
    explained just as well.
    """
    rows = []
    for donor, targets in detected.items():
        others = [name for name in presence if name != donor]
        assert others, "entrapment needs at least one other donor"
        foreign = sum(any(peptide in presence[name] for name in others) for peptide in targets["peptide"])
        detected_n = len(targets)
        rows.append(
            {
                "donor": donor,
                "ig_sequences": detected_n,
                "in_foreign_repertoire": foreign,
                "own_repertoire_only": detected_n - foreign,
                "foreign_rate": foreign / detected_n if detected_n else float("nan"),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("donor", key=lambda s: s.str.removeprefix("Ind").astype(int))
        .reset_index(drop=True)
    )


def read_denovo_peptides(donors: list[Donor], min_length: int) -> dict[str, set[str]]:
    """Return each donor's full de novo peptide list, I/L-collapsed.

    The PEAKS input, not the PRISM output: this list is what the mass spectrometer and
    the sequencing model produced, before any repertoire was consulted. That
    independence is what makes the tests below non-circular.
    """
    peptides = {}
    for donor in donors:
        calls = pd.read_csv(donor.peaks_csv, usecols=["Peptide"])["Peptide"].astype(str)
        collapsed = calls.str.upper().str.replace("L", "I", regex=False)
        peptides[donor.name] = set(collapsed[collapsed.str.len() >= min_length])
    return peptides


def build_donor_specificity(denovo: dict[str, set[str]], presence: dict[str, set[str]]) -> pd.DataFrame:
    """Ask whether a donor's peptides prefer their own repertoire to a stranger's.

    Each donor's whole de novo peptide list is matched against all eighteen repertoires.
    If plasma carried donor-specific antibody, the donor's own repertoire would explain
    more of their peptides than anyone else's; ``enrichment`` is that ratio, and one
    means no preference at all. This is the claim a reader will test first, and it is the
    one PRISM's per-donor design cannot answer on its own, because it only ever searches
    a donor against themselves.
    """
    assert len(denovo) > 1, "donor specificity needs a cohort, not one donor"
    rows = []
    for donor, mine in denovo.items():
        foreign = np.array([len(mine & present) for name, present in presence.items() if name != donor], dtype=float)
        own = len(mine & presence[donor])
        rows.append(
            {
                "donor": donor,
                "denovo_peptides": len(mine),
                "own_repertoire_matches": own,
                "foreign_matches_mean": float(foreign.mean()),
                "foreign_matches_max": int(foreign.max()),
                "enrichment": own / foreign.mean() if foreign.mean() else float("nan"),
                "beats_every_foreign": bool(own > foreign.max()),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("donor", key=lambda s: s.str.removeprefix("Ind").astype(int))
        .reset_index(drop=True)
    )


def build_private_concordance(prevalence: pd.DataFrame, denovo: dict[str, set[str]]) -> pd.DataFrame:
    """Ask who sequenced each repertoire-private peptide, independently of who owns it.

    A sequence carried by exactly one repertoire is the only place a donor-specific
    antibody claim can live. Which donors *called* it is independent of which repertoire
    was searched, so agreement between caller and owner is evidence rather than
    bookkeeping. A shared contaminant gives itself away here by being called by many
    donors while sitting in one repertoire.
    """
    assert not prevalence.empty, "concordance needs a prevalence table"
    private = prevalence.loc[prevalence["repertoire_private"]]
    rows = []
    for row in private.itertuples():
        callers = sorted(donor for donor, calls in denovo.items() if row.peptide in calls)
        rows.append(
            {
                "peptide": row.peptide,
                "length": row.length,
                "repertoire_owner": row.donors_detected,
                "n_donors_called": len(callers),
                "callers": ";".join(callers),
                "called_only_by_owner": callers == [row.donors_detected],
            }
        )
    return pd.DataFrame(rows)


@app.command("run")
def run_cmd(
    manifest: Path = typer.Option(..., help="manifest_ig.tsv the -extra search used."),
    out_dir: Path = typer.Option(..., help="Destination directory."),
    out_tag: str = typer.Option("_ig", help="Suffix of the PRISM output directory."),
    min_length: int = typer.Option(MIN_LENGTH, help="Shortest sequence to consider."),
) -> None:
    """Measure how far each donor's IG sequences travel across the cohort's repertoires."""
    donors = read_manifest(manifest, out_tag)
    detected = detected_sequences(donors, min_length)
    sequences = sorted({peptide for targets in detected.values() for peptide in targets["peptide"]})
    denovo = read_denovo_peptides(donors, min_length)
    # One automaton over every de novo call plus every reported IG sequence, so a single
    # pass per repertoire answers both the prevalence and the specificity question.
    queried = sorted(set(sequences) | set().union(*denovo.values()))
    presence = repertoire_presence(donors, queried)
    prevalence = build_prevalence(detected, presence)
    entrapment = build_entrapment(detected, presence)
    specificity = build_donor_specificity(denovo, presence)
    concordance = build_private_concordance(prevalence, denovo)
    out_dir.mkdir(parents=True, exist_ok=True)
    prevalence.to_csv(out_dir / "ig_sequence_prevalence.tsv", sep="\t", index=False)
    entrapment.to_csv(out_dir / "ig_entrapment.tsv", sep="\t", index=False)
    specificity.to_csv(out_dir / "ig_donor_specificity.tsv", sep="\t", index=False)
    concordance.to_csv(out_dir / "ig_private_concordance.tsv", sep="\t", index=False)
    total = len(prevalence)
    private = int(prevalence["repertoire_private"].sum())
    called_once = concordance.loc[concordance["n_donors_called"] == 1]
    summary = {
        "manifest": str(manifest),
        "donors": len(donors),
        "min_length": min_length,
        "distinct_ig_sequences": total,
        "repertoire_private": private,
        "repertoire_private_fraction": private / total if total else float("nan"),
        "cohort_foreign_rate": float(entrapment["in_foreign_repertoire"].sum() / entrapment["ig_sequences"].sum()),
        "specificity_enrichment_median": float(specificity["enrichment"].median()),
        "donors_beating_every_foreign": int(specificity["beats_every_foreign"].sum()),
        "private_called_once": len(called_once),
        "private_called_once_by_owner": int(called_once["called_only_by_owner"].sum()),
    }
    (out_dir / "ig_cohort_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info(
        "{} IG sequences, {} repertoire-private ({:.1%}); foreign rate {:.1%}; "
        "own/foreign enrichment {:.3f}; {}/{} singly-called private sequences match their owner",
        total,
        private,
        summary["repertoire_private_fraction"],
        summary["cohort_foreign_rate"],
        summary["specificity_enrichment_median"],
        summary["private_called_once_by_owner"],
        summary["private_called_once"],
    )


if __name__ == "__main__":
    app()
