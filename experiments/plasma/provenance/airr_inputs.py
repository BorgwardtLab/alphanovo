"""Read plasma donor identities from acquisition names and AIRR FASTA filenames."""

import re
from pathlib import Path

DONORS = tuple(f"Ind{index}" for index in range(1, 19))


def donor_sort_key(donor: str) -> int:
    """Return the cohort donor number."""
    return int(donor.removeprefix("Ind"))


def donor_from_run(run: str) -> str:
    """Return the single Ind1-Ind18 donor recorded in a plasma acquisition name.

    Parameters
    ----------
    run : str
        DDA or DIA acquisition name containing the donor and plate position.

    Returns
    -------
    str
        Validated donor label.
    """
    matches = re.findall(r"_(Ind\d+)_([A-H](?:[1-9]|1[0-2]))(?=_|$)", run)
    if len(matches) != 1 or matches[0][0] not in DONORS:
        raise ValueError(f"Plasma run must identify exactly one Ind1..Ind18 donor: {run!r}")
    return matches[0][0]


def donor_from_path(path: Path) -> str:
    """Return the validated donor encoded by an AIRR FASTA filename."""
    donor_match = re.fullmatch(r"(Ind\d+)\.ig\.fasta", path.name)
    if donor_match is None:
        raise ValueError(f"AIRR FASTA filename does not identify a donor: {path}")
    return donor_match.group(1)
