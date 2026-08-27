"""Shared estimators and classification helpers for entrapment analyses."""


def classify_entrapment_proteins(
    protein_ids: str,
    target_marker: str = "alphanovo",
    entrapment_marker: str = "entrap",
) -> tuple[bool, bool, bool]:
    """Classify a semicolon-delimited protein assignment.

    Parameters
    ----------
    protein_ids : str
        Protein identifiers assigned to one discovery.
    target_marker : str, optional
        Substring identifying an appended target record.
    entrapment_marker : str, optional
        Substring identifying an entrapment record.

    Returns
    -------
    tuple[bool, bool, bool]
        Whether the assignment contains an entrapment, appended target, and
        original-reference protein, respectively.
    """
    accessions = str(protein_ids).split(";")
    return (
        any(entrapment_marker in accession for accession in accessions),
        any(target_marker in accession for accession in accessions),
        any(
            accession and entrapment_marker not in accession and target_marker not in accession
            for accession in accessions
        ),
    )


def lower_bound_fdp(n_target: int, n_entrapment: int) -> float:
    """Calculate the entrapment lower bound on FDP as a percentage.

    This is equation 2 of Wen et al., Nature Methods 22, 1454--1463
    (2025), doi:10.1038/s41592-025-02719-x. It can demonstrate failure
    to control FDR but cannot demonstrate successful control.

    Parameters
    ----------
    n_target : int
        Original-target discoveries.
    n_entrapment : int
        Entrapment discoveries.

    Returns
    -------
    float
        Estimated lower bound in percent.
    """
    total = n_target + n_entrapment
    return n_entrapment / total * 100 if total else 0.0


def combined_fdp(n_target: int, n_entrapment: int, entrapment_ratio: float) -> float:
    """Calculate the combined entrapment FDP upper bound as a percentage.

    This is equation 1 of Wen et al., Nature Methods 22, 1454--1463
    (2025), doi:10.1038/s41592-025-02719-x. It estimates FDP in the
    combined original-target and entrapment discovery list.

    Parameters
    ----------
    n_target : int
        Original-target discoveries.
    n_entrapment : int
        Entrapment discoveries.
    entrapment_ratio : float
        Effective entrapment-to-original-target database-size ratio.

    Returns
    -------
    float
        Estimated upper bound in percent.

    Raises
    ------
    ValueError
        If ``entrapment_ratio`` is not positive.

    Example
    -------
    >>> from alphanovo.utils.entrapment import combined_fdp
    >>> round(combined_fdp(99, 1, 1.0), 3)
    2.0
    """
    if entrapment_ratio <= 0:
        raise ValueError(f"entrapment_ratio must be positive, got {entrapment_ratio}")
    total = n_target + n_entrapment
    return n_entrapment * (1 + 1 / entrapment_ratio) / total * 100 if total else 0.0


def paired_fdp(
    n_target: int,
    n_entrapment: int,
    n_entrapment_without_target: int,
    n_entrapment_over_target: int,
) -> float:
    """Calculate the paired entrapment FDP upper bound as a percentage.

    This is equation 4 of Wen et al., Nature Methods 22, 1454--1463
    (2025), doi:10.1038/s41592-025-02719-x. It requires a one-to-one
    pairing between original targets and shuffled or reversed entrapments.

    Parameters
    ----------
    n_target : int
        Original-target discoveries.
    n_entrapment : int
        Entrapment discoveries.
    n_entrapment_without_target : int
        Discovered entrapments whose paired target was not discovered.
    n_entrapment_over_target : int
        Discovered entrapments scoring above their discovered paired target.

    Returns
    -------
    float
        Estimated paired upper bound in percent.
    """
    total = n_target + n_entrapment
    numerator = n_entrapment + n_entrapment_without_target + 2 * n_entrapment_over_target
    return numerator / total * 100 if total else 0.0
