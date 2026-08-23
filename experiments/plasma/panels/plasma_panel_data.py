"""Validated table contracts shared by the plasma plotting commands."""

from pathlib import Path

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
    "/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/results_dia_confirmed_peptdeep_retrained_2pp_mass_equiv"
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
