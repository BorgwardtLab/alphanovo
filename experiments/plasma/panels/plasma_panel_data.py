"""Validated table contracts shared by the plasma plotting commands."""

from pathlib import Path
from typing import NamedTuple

import pandas as pd

from experiments.plasma.panels.panel_style import (
    CANONICAL_COLOR,
    IG_PRIVATE_COLOR,
    IG_PUBLIC_COLOR,
    UNEXPLAINED_COLOR,
    VARIANT_COLOR,
)

# Same root as experiments/plasma/bcr/plasma_bcr_data.DEFAULT_DIA_CONFIRMED_ROOT, which gates
# the BCR candidate population: the flat bcr scripts cannot import this package and it cannot
# import them, so the two literals must be moved together.
DEFAULT_DATA_ROOT = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dia_search/lab_cohort_holdout_per_run_mass_equiv"
)
DEFAULT_BCR_RESULTS_DIR = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/results_dia_confirmed_no_pxd006939_ptm_holdout_mass_equiv"
)
DEFAULT_BCR_POOLS_DIR = DEFAULT_BCR_RESULTS_DIR.parent / "pools_fulldepth"
DONORS = tuple(f"Ind{index}" for index in range(1, 19))
N_DONORS = len(DONORS)

# Each child names the ``origin/sharing`` keys summed into it. The two coding-variant keys are one
# child: they are 18 and 2 peptides, and a two-peptide stratum drawn as its own wedge with its own
# colour spends a hue on the smallest quantity in the figure and invites the reader to over-read
# it. The exact split stays in the pie command's log line.
OriginGroup = tuple[str, str, list[tuple[str, int, str]]]
OriginGroupSpec = tuple[str, str, tuple[tuple[str, tuple[str, ...], str], ...]]
ORIGIN_GROUPS: tuple[OriginGroupSpec, ...] = (
    (
        "Coding sequence",
        CANONICAL_COLOR,
        (
            ("SwissProt", ("CDS/shared_reference",), CANONICAL_COLOR),
            ("CDS variant", ("CDS_variant/public", "CDS_variant/private"), VARIANT_COLOR),
        ),
    ),
    (
        "Immunoglobulin",
        IG_PUBLIC_COLOR,
        (("public", ("IG/public",), IG_PUBLIC_COLOR), ("private", ("IG/private",), IG_PRIVATE_COLOR)),
    ),
    ("Unknown", UNEXPLAINED_COLOR, ()),
)


def load_grouped_origins(data_root: Path) -> tuple[list[OriginGroup], int]:
    """Load search-validated peptides as origin groups.

    Counts come from ``personal_origins/peptide_origins.tsv``, one row per peptide accepted
    at 1% identification FDR, rather than from the prediction set: a prediction is a claim,
    an accepted peptide is a measurement.

    ``Unknown`` is every peptide no searched database explains. It is not subdivided: a
    genome search could in principle place some of these, but the one run available for this
    cohort produced about nine decoy PSMs per donor, too few to fit its own error model, so
    its categories are not reported here.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data root.

    Returns
    -------
    tuple[list[OriginGroup], int]
        Groups as ``(label, hex, [(child_label, count, hex), ...])`` and the accepted total.
    """
    # Only the two grouping columns: the peptide sequences are the wide part of this file and
    # nothing here reads them. Matches load_alphanovo_flow, which already narrows its read.
    origins = pd.read_csv(
        data_root / "personal_origins" / "peptide_origins.tsv", sep="\t", usecols=["origin", "sharing"]
    )
    total = len(origins)
    counts = {
        f"{origin}/{sharing}": int(count)
        for (origin, sharing), count in origins.groupby(["origin", "sharing"]).size().items()
    }
    counts["unexplained"] = counts.get("unassigned/none", 0)

    groups: list[OriginGroup] = []
    for label, colour, children in ORIGIN_GROUPS:
        if not children:
            groups.append((label, colour, [(label, counts["unexplained"], colour)]))
            continue
        resolved = [
            (name, sum(counts.get(key, 0) for key in keys), child_colour) for name, keys, child_colour in children
        ]
        # Drop absent strata: several were never searched, so zero-width ribbons would mislead.
        resolved = [child for child in resolved if child[1] > 0]
        if resolved:
            groups.append((label, colour, resolved))
    return groups, total


def load_private_ig(data_root: Path) -> pd.DataFrame:
    """Load validated private-IG peptide detections.

    Parameters
    ----------
    data_root : Path
        Cohort figure-data directory containing ``personal_origins``.

    Returns
    -------
    pandas.DataFrame
        Private IG rows with validated repertoire owners and detector counts.
    """
    directory = data_root / "personal_origins"
    if not directory.is_dir():
        raise FileNotFoundError(f"personal-origins directory not found: {directory}")
    path = directory / "private_concordance.tsv"
    columns = [
        "peptide",
        "origin",
        "origin_donors",
        "sharing",
        "detected_by",
        "n_donors_detected",
        "owner_detected",
    ]
    table = pd.read_csv(path, sep="\t", usecols=columns)
    private = table[(table["origin"] == "IG") & (table["sharing"] == "private")].copy()
    if private.empty:
        raise ValueError(f"no private IG peptides in {path}")
    if private[["origin_donors", "detected_by", "n_donors_detected"]].isna().any().any():
        raise ValueError(f"private IG rows lack owner, detector, or detector-count values in {path}")
    detectors = private["detected_by"].str.split(";")
    unexpected = (set(private["origin_donors"]) | set(detectors.explode())) - set(DONORS)
    if unexpected:
        raise ValueError(f"unexpected donor labels in {path}: {sorted(unexpected)}")
    observed_detector_counts = detectors.str.len()
    if not observed_detector_counts.equals(private["n_donors_detected"]):
        raise ValueError(f"private IG detector labels disagree with n_donors_detected in {path}")
    return private


UNEXPLAINED_STRATUM = "unexplained (no searched database)"


class Stratum(NamedTuple):
    """One node of the division: the TSV strata it sums, its label and its colour."""

    keys: tuple[str, ...]
    label: str
    color: str


# Explained strata in waterfall (assignment-priority) order, top to bottom. Paul Tol's bright
# palette is extended with shared neutrals so canonical strata retain one colour identity across
# the plasma panels.
#
# The two germline-variant strata are 18 and 2 peptides, together under 0.05% of the cohort, so
# they are one node rather than two. Two peptides cannot carry a node of their own: at that share
# the ribbon is a hairline whose callout costs more panel width than the number is worth, and
# giving the smaller half its own colour spent a hue on the smallest quantity in the figure. The
# split stays in the pie command's log line and in the narrative's panel note.
CANONICAL_STRATUM = "human canonical (SwissProt reference)"
# Named once because three places need exactly these two keys: the node that sums them, the donut
# merge that swallows them, and the pie command's log line that still has to report the split.
CDS_VARIANT_STRATA = ("human variant - public", "human variant - private")
STRATA: tuple[Stratum, ...] = (
    Stratum((CANONICAL_STRATUM,), "Canonical\nSwissProt reference", CANONICAL_COLOR),
    Stratum(CDS_VARIANT_STRATA, "CDS variant", VARIANT_COLOR),
    Stratum(("IG public",), "IG public", IG_PUBLIC_COLOR),
    Stratum(("IG private",), "IG private", IG_PRIVATE_COLOR),
)
# Keyed on TSV stratum names rather than display labels so a relabelling cannot silently change
# what the donut merges.
CODING_SEQUENCE_STRATA = frozenset({CANONICAL_STRATUM, *CDS_VARIANT_STRATA})


def stratum_counts(tsv: Path) -> dict[str, int]:
    """Read and validate the raw ``stratum -> peptides`` map of ``cohort_division.tsv``.

    Exposed rather than kept inside :func:`load_division` because a caller can need a count the
    drawn nodes no longer carry: the coding-variant node sums two strata, and the pie command
    still has to disclose the split it folded.

    Parameters
    ----------
    tsv : pathlib.Path
        Path to ``cohort_division.tsv`` (columns ``stratum``, ``peptides``, ``%``).

    Returns
    -------
    dict of str to int
        Peptides per stratum, including :data:`UNEXPLAINED_STRATUM`.

    Raises
    ------
    ValueError
        If the file is empty, repeats a stratum, carries a negative count, or names a stratum no
        panel depicts.
    KeyError
        If the file lacks a stratum the panel depicts, which would silently drop peptides from a
        figure whose whole point is that the parts sum to the whole.
    """
    df = pd.read_csv(tsv, sep="\t")
    if df.empty:
        raise ValueError(f"{tsv} is empty")
    normalized_strata = df["stratum"].astype(str).str.strip()
    if normalized_strata.duplicated().any():
        duplicates = sorted(normalized_strata[normalized_strata.duplicated(keep=False)].unique())
        raise ValueError(f"{tsv} repeats strata: {duplicates}")
    if (df["peptides"] < 0).any():
        raise ValueError(f"{tsv} contains negative peptide counts")
    counts = {key: int(value) for key, value in zip(normalized_strata, df["peptides"], strict=True)}
    expected = [key for stratum in STRATA for key in stratum.keys] + [UNEXPLAINED_STRATUM]
    unexpected = sorted(set(counts) - set(expected))
    if unexpected:
        raise ValueError(f"{tsv} contains unexpected strata: {unexpected}")
    missing = [key for key in expected if key not in counts]
    if missing:
        raise KeyError(f"{tsv} is missing stratum/strata {missing}")
    return counts


def load_division(tsv: Path) -> tuple[list[tuple[str, int, str]], int]:
    """Read ``cohort_division.tsv`` into the drawn strata and the unexplained count.

    Parameters
    ----------
    tsv : pathlib.Path
        Path to ``cohort_division.tsv``.

    Returns
    -------
    strata : list of (str, int, str)
        ``(display label, peptides, hex colour)`` per drawn node, in assignment-priority order.
    unexplained : int
        Peptides no searched database explains.
    """
    counts = stratum_counts(tsv)
    strata = [(stratum.label, sum(counts[key] for key in stratum.keys), stratum.color) for stratum in STRATA]
    return strata, counts[UNEXPLAINED_STRATUM]


def load_coding_merged_division(tsv: Path) -> tuple[list[tuple[str, int, str]], int]:
    """Read the cohort division with the germline-variant strata folded into coding sequence.

    Parameters
    ----------
    tsv : pathlib.Path
        Path to ``cohort_division.tsv``.

    Returns
    -------
    strata : list of (str, int, str)
        ``(display label, peptides, hex colour)``, coding sequence first, then the IG strata.
    unexplained : int
        Peptides no searched database explains.
    """
    strata, unexplained = load_division(tsv)
    coding = {stratum.label for stratum in STRATA if CODING_SEQUENCE_STRATA.issuperset(stratum.keys)}
    coding_total = sum(count for label, count, _ in strata if label in coding)
    assert coding_total > 0, "the coding-sequence wedge cannot be empty"
    merged = [("Coding\nsequence", coding_total, CANONICAL_COLOR)]
    merged += [entry for entry in strata if entry[0] not in coding]
    assert len(merged) == len(STRATA) - len(coding) + 1, "merge must collapse exactly the named strata"
    return merged, unexplained
