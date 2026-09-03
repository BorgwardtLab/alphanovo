"""Per-cell HDF/MGF correspondence guard for the benchmark suite."""

from __future__ import annotations

from pathlib import Path

from experiments.benchmark.registry import DatasetCell
from experiments.benchmark.staging import normalize_species


def _mgf_spectrum_counts(mgf_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for mgf_path in mgf_dir.glob("*.mgf"):
        species = normalize_species(mgf_path.name)
        with mgf_path.open() as fh:
            n = sum(1 for line in fh if line.strip() == "BEGIN IONS")
        counts[species] = counts.get(species, 0) + n
    return counts


def check_cell(cell: DatasetCell) -> dict:
    """Report species coverage and MGF spectrum counts for a benchmark cell.

    Compares the normalized species present in ``cell.hdf_dir`` (``*.hdf``
    stems) against those in ``cell.mgf_dir`` (``*.mgf`` stems), and counts
    the number of spectra per species in the MGF files by scanning for
    ``BEGIN IONS`` lines.

    When ``cell.hdf_dir`` is ``None`` (preprocessing-pending cell), the HDF
    side of the report is marked as unavailable: ``species_hdf``, ``common``,
    ``only_hdf``, and ``only_mgf`` are all ``None``.

    Parameters
    ----------
    cell : DatasetCell
        Benchmark cell to inspect.

    Returns
    -------
    dict
        Dictionary with the following keys:

        - ``species_hdf`` : set[str] or None — normalized species in hdf_dir,
          or None when hdf_dir is None.
        - ``species_mgf`` : set[str] — normalized species in mgf_dir.
        - ``common`` : set[str] or None — intersection of both sets, or None
          when hdf_dir is None.
        - ``only_hdf`` : set[str] or None — species only in hdf_dir, or None
          when hdf_dir is None.
        - ``only_mgf`` : set[str] or None — species only in mgf_dir, or None
          when hdf_dir is None.
        - ``mgf_counts`` : dict[str, int] — per-species spectrum count (number
          of ``BEGIN IONS`` occurrences) in the MGF files.
    """
    species_mgf = {normalize_species(p.name) for p in cell.mgf_dir.glob("*.mgf")}
    mgf_counts = _mgf_spectrum_counts(cell.mgf_dir)

    if cell.hdf_dir is None:
        return {
            "species_hdf": None,
            "species_mgf": species_mgf,
            "common": None,
            "only_hdf": None,
            "only_mgf": None,
            "mgf_counts": mgf_counts,
        }

    species_hdf = {normalize_species(p.name) for p in cell.hdf_dir.glob("*.hdf")}
    return {
        "species_hdf": species_hdf,
        "species_mgf": species_mgf,
        "common": species_hdf & species_mgf,
        "only_hdf": species_hdf - species_mgf,
        "only_mgf": species_mgf - species_hdf,
        "mgf_counts": mgf_counts,
    }


def assert_aligned(cell: DatasetCell) -> None:
    """Raise if the HDF and MGF species sets for a cell do not match.

    A fairness guard: AlphaNovo scores a cell's HDFs while competitors score
    the matching MGFs, so both sides must cover exactly the same species.
    Cells whose ``hdf_dir`` is ``None`` (preprocessing-pending) are skipped.

    Parameters
    ----------
    cell : DatasetCell
        Benchmark cell to validate.

    Raises
    ------
    ValueError
        If ``cell.hdf_dir`` is not ``None`` and the normalized species sets
        differ (i.e. the symmetric difference is non-empty).
    """
    if cell.hdf_dir is None:
        return

    report = check_cell(cell)
    sym_diff = report["only_hdf"] | report["only_mgf"]
    if sym_diff:
        raise ValueError(
            f"Cell '{cell.key}' species mismatch — only_hdf={report['only_hdf']!r}, only_mgf={report['only_mgf']!r}"
        )
