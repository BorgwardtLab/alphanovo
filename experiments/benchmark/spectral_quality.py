"""Per-species spectral-quality analysis for the benchmark MGFs.

Motivation: some species (notably *H. sapiens*) score a low peptide recall that
is nearly identical across every model. When every model plateaus at the same
low value, the ceiling is set by the spectra, not the network. This module
measures that ceiling directly from the ground-truth annotation in each MGF:

- **Backbone cleavage coverage** — fraction of the ``n-1`` backbone bonds for
  which at least one flanking singly- or doubly-charged b/y ion is observed. A
  spectrum a de novo model cannot possibly sequence has low coverage here,
  because the evidence for the missing residues is simply absent.
- **Annotated-intensity fraction** — share of total peak intensity explained by
  theoretical b/y ions. The complement is unannotated signal (chemical noise,
  co-isolation, unexplained fragments); a low fraction means a noisy spectrum.
- **Peak count and precursor charge** — coarse descriptors; very high charge and
  very sparse peak lists both make de novo sequencing harder.

Coverage/annotation are computed against the *deposited* peptide, so they are an
upper bound on what any model could recover — independent of the models.

Run
---
``uv run python -m experiments.benchmark.spectral_quality --help``
"""

import random
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from alphabase.constants.atom import MASS_H2O, MASS_PROTON
from loguru import logger

from alphanovo.utils.converters.modification_parser import (
    ModificationConfig,
    ModificationParser,
    _literal_mass_shift,
)
from alphanovo.utils.mass_equivalent import AA_MASS

# One residue = a base amino acid letter optionally followed by a signed mass
# delta, e.g. ``C+57.021`` or ``N+0.984`` or ``E-18.011``. This is the inline
# format the nine-species MassIVE MGFs use in their ``SEQ=`` field.
_RESIDUE = re.compile(r"([A-Z])([+-]\d+\.?\d*)?")
_N_TERM_DELTA = re.compile(r"^([+-]\d+\.?\d*)")
_NAMED_DELTAS = {mod.name: mod.mass_shift for mod in ModificationConfig.ALLOWED_MODIFICATIONS}


# Monoisotopic mass of a phosphorylation (HPO3). Present inline as ``S+79.966``.
PHOSPHO_DELTA = 79.96633
PHOSPHO_TOL = 0.05
SEQUENCE_COVERAGE_COLUMNS = (
    "species",
    "spectrum_index",
    "sequence_coverage",
    "is_tryptic",
    "is_phospho",
)


@dataclass(frozen=True)
class QualityStats:
    """Aggregate spectral-quality and digest descriptors for one species."""

    species: str
    n_spectra: int
    cleavage_coverage: float
    annotated_intensity: float
    median_peaks: float
    frac_charge_ge3: float
    frac_tryptic: float
    frac_phospho: float


def _tagged_residues(peptide: str) -> list[tuple[str, float]] | None:
    try:
        sequence, modifications, sites, n_residues = ModificationParser.parse_modifications(peptide)
    except ValueError:
        return None
    if not sequence or any(residue not in AA_MASS for residue in sequence):
        return None
    assert n_residues == len(sequence)
    deltas = [0.0] * len(sequence)
    for name, site in zip(modifications, sites, strict=True):
        delta = _literal_mass_shift(name)
        if delta is None:
            delta = _NAMED_DELTAS[name]
        index = 0 if site == 0 else (-1 if site == -1 else site - 1)
        deltas[index] += delta
    return list(zip(sequence, deltas, strict=True))


def parse_residues(peptide: str) -> list[tuple[str, float]] | None:
    """Split numeric or named annotations into residue-local mass deltas.

    Parameters
    ----------
    peptide : str
        Peptide with inline numeric shifts or bracketed modification names.

    Returns
    -------
    list[tuple[str, float]] or None
        One base residue and delta per amino acid. Terminal shifts fold into
        the first or last residue. Invalid annotations return ``None``.

    Example
    -------
    >>> from experiments.benchmark.spectral_quality import parse_residues
    >>> parse_residues("S+79.966R")
    [('S', 79.966), ('R', 0.0)]
    """
    if "[" in peptide:
        return _tagged_residues(peptide)
    n_term_match = _N_TERM_DELTA.match(peptide)
    n_term_delta = float(n_term_match.group(1)) if n_term_match else 0.0
    sequence = peptide[n_term_match.end() :] if n_term_match else peptide
    matches = list(_RESIDUE.finditer(sequence))
    if not matches or "".join(match.group(0) for match in matches) != sequence:
        return None
    out: list[tuple[str, float]] = []
    for index, match in enumerate(matches):
        base, delta = match.groups()
        if base not in AA_MASS:
            return None
        mass_delta = float(delta) if delta else 0.0
        out.append((base, mass_delta + n_term_delta if index == 0 else mass_delta))
    return out


def is_tryptic(residues: list[tuple[str, float]]) -> bool:
    """True if the peptide ends in K or R (a fully tryptic C-terminus)."""
    return residues[-1][0] in {"K", "R"}


def is_phospho(residues: list[tuple[str, float]]) -> bool:
    """True if any residue carries a phosphorylation-sized mass delta."""
    return any(abs(delta - PHOSPHO_DELTA) <= PHOSPHO_TOL for _, delta in residues)


def residue_masses(peptide: str) -> list[float] | None:
    """Monoisotopic residue masses for an inline-modified peptide string.

    Parameters
    ----------
    peptide : str
        Peptide with optional inline mass deltas, e.g. ``"HNSYTC+57.021EATHK"``.

    Returns
    -------
    list[float] | None
        One mass in Da per residue, or ``None`` if the annotation cannot be parsed
        using the twenty standard amino acids.

    Example
    -------
    >>> from experiments.benchmark.spectral_quality import residue_masses
    >>> masses = residue_masses("GC+57.021G")
    >>> [round(m, 3) for m in masses]
    [57.021, 160.03, 57.021]
    """
    residues = parse_residues(peptide)
    if residues is None:
        return None
    return [AA_MASS[base] + delta for base, delta in residues]


def theoretical_by_ions(masses: list[float], max_charge: int) -> np.ndarray:
    """Theoretical b/y ion m/z for charges 1..clamp(precursor-1, 1, 2).

    Parameters
    ----------
    masses : list[float]
        Per-residue masses from :func:`residue_masses`.
    max_charge : int
        Precursor charge; fragment charges above ``max_charge - 1`` are dropped
        because a fragment cannot carry more charge than its precursor minus the
        complementary fragment.

    Returns
    -------
    np.ndarray
        Sorted unique fragment m/z values.
    """
    prefix = np.cumsum(masses[:-1])  # b_1..b_{n-1} neutral
    suffix = np.cumsum(masses[::-1][:-1])  # y_1..y_{n-1} neutral (without water)
    b_neutral = prefix
    y_neutral = suffix + MASS_H2O
    ions: list[np.ndarray] = []
    for z in range(1, min(2, max(1, max_charge - 1)) + 1):
        ions.append((b_neutral + z * MASS_PROTON) / z)
        ions.append((y_neutral + z * MASS_PROTON) / z)
    return np.unique(np.concatenate(ions))


def spectrum_quality(
    masses: list[float],
    mz: np.ndarray,
    intensity: np.ndarray,
    charge: int,
    tol: float,
) -> tuple[float, float]:
    """Cleavage coverage and annotated-intensity fraction for one spectrum.

    Parameters
    ----------
    masses : list[float]
        Per-residue masses of the deposited peptide.
    mz, intensity : np.ndarray
        Observed peak m/z and intensity.
    charge : int
        Precursor charge.
    tol : float
        Match tolerance in Da (absolute).

    Returns
    -------
    tuple[float, float]
        ``(cleavage_coverage, annotated_intensity_fraction)``.
    """
    n = len(masses)
    if n < 2 or mz.size == 0:
        return 0.0, 0.0
    prefix = np.cumsum(masses[:-1])
    suffix = np.cumsum(masses[::-1][:-1])
    b_neutral, y_neutral = prefix, suffix + MASS_H2O

    order = np.argsort(mz)
    mz_sorted, int_sorted = mz[order], intensity[order]

    def matched(neutral: np.ndarray) -> np.ndarray:
        hit = np.zeros(neutral.size, dtype=bool)
        for z in range(1, min(2, max(1, charge - 1)) + 1):
            frag = (neutral + z * MASS_PROTON) / z
            idx = np.searchsorted(mz_sorted, frag)
            for k, target in enumerate(frag):
                for j in (idx[k] - 1, idx[k]):
                    if 0 <= j < mz_sorted.size and abs(mz_sorted[j] - target) <= tol:
                        hit[k] = True
                        break
        return hit

    b_hit = matched(b_neutral)
    y_hit = matched(y_neutral)
    # Bond i (1..n-1) is covered if its b_i or the complementary y_{n-i} is seen.
    covered = b_hit | y_hit[::-1]
    coverage = float(covered.mean())

    all_frag = theoretical_by_ions(masses, charge)
    idx = np.searchsorted(mz_sorted, all_frag)
    annotated = np.zeros(mz_sorted.size, dtype=bool)
    for k, target in enumerate(all_frag):
        for j in (idx[k] - 1, idx[k]):
            if 0 <= j < mz_sorted.size and abs(mz_sorted[j] - target) <= tol:
                annotated[j] = True
    total = int_sorted.sum()
    ann_frac = float(int_sorted[annotated].sum() / total) if total > 0 else 0.0
    return coverage, ann_frac


def iter_spectrum_records(path: Path) -> Iterator[tuple[str | None, int, np.ndarray, np.ndarray]]:
    """Yield every completed MGF spectrum, including records without ``SEQ``."""
    seq: str | None = None
    charge = 0
    mzs: list[float] = []
    ints: list[float] = []
    with path.open() as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line == "BEGIN IONS":
                seq, charge, mzs, ints = None, 0, [], []
            elif line == "END IONS":
                yield seq, charge, np.asarray(mzs), np.asarray(ints)
            elif line.startswith("SEQ="):
                seq = line[4:]
            elif line.startswith("CHARGE="):
                charge = int(re.sub(r"[^0-9]", "", line) or 0)
            elif line[0].isdigit():
                parts = line.split()
                mzs.append(float(parts[0]))
                ints.append(float(parts[1]) if len(parts) > 1 else 0.0)


def iter_spectra(path: Path) -> Iterator[tuple[str, int, np.ndarray, np.ndarray]]:
    """Yield ``(seq, charge, mz, intensity)`` for each spectrum in an MGF.

    Streams the file so multi-GB species do not have to be read into memory.
    """
    for seq, charge, mz, intensity in iter_spectrum_records(path):
        if seq is not None:
            yield seq, charge, mz, intensity


def analyse_sequence_coverage(path: Path, tol: float) -> tuple[pd.DataFrame, dict[str, object]]:
    """Score every scorable annotated spectrum in one MGF.

    Unparseable or missing annotations are counted as skipped and excluded from
    the returned rows. They are never represented as zero coverage.
    """
    rows: list[dict[str, object]] = []
    total = 0
    for spectrum_index, (seq, charge, mz, intensity) in enumerate(iter_spectrum_records(path), start=1):
        total += 1
        residues = parse_residues(seq) if seq is not None else None
        if residues is None or len(residues) < 2:
            continue
        masses = [AA_MASS[base] + delta for base, delta in residues]
        coverage, _ = spectrum_quality(masses, mz, intensity, charge, tol)
        rows.append(
            {
                "species": path.stem,
                "spectrum_index": spectrum_index,
                "sequence_coverage": coverage,
                "is_tryptic": is_tryptic(residues),
                "is_phospho": is_phospho(residues),
            }
        )
    frame = pd.DataFrame(rows, columns=SEQUENCE_COVERAGE_COLUMNS)
    scorable = len(frame)
    counts: dict[str, object] = {
        "species": path.stem,
        "total": total,
        "scorable": scorable,
        "skipped": total - scorable,
    }
    return frame, counts


def materialize_sequence_coverage(
    mgf_dir: Path,
    out: Path,
    *,
    tol: float = 0.05,
) -> dict[str, int]:
    """Write per-spectrum coverage and return total, scorable, and skipped counts."""
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("fragment tolerance must be positive and finite")
    paths = sorted(mgf_dir.glob("*.mgf"))
    if not paths:
        raise ValueError(f"no MGF files found in {mgf_dir}")
    frames = []
    totals = dict.fromkeys(("total", "scorable", "skipped"), 0)
    for path in paths:
        logger.info("Scoring sequence coverage for {}", path.stem)
        frame, counts = analyse_sequence_coverage(path, tol)
        frames.append(frame)
        for key in totals:
            totals[key] += int(counts[key])
    distribution = pd.concat(frames, ignore_index=True)
    assert len(distribution) == totals["scorable"]
    assert totals["total"] == totals["scorable"] + totals["skipped"]
    out.parent.mkdir(parents=True, exist_ok=True)
    distribution.to_csv(out, index=False, float_format="%.17g")
    return totals


def analyse_species(path: Path, sample: int, tol: float, seed: int, max_read: int) -> QualityStats:
    """Summarize spectral quality for a reservoir sample of up to ``sample`` spectra.

    Read at most ``max_read`` annotated spectra from the MGF. If that limit is
    reached, the sample represents only the file's leading spectra. Skip sampled
    peptides whose annotations cannot be parsed.
    """
    rng = random.Random(seed)  # noqa: S311  sampling only, not cryptographic
    reservoir: list[tuple[str, int, np.ndarray, np.ndarray]] = []
    capped = False
    for i, spec in enumerate(iter_spectra(path)):
        if i >= max_read:
            capped = True
            break
        if len(reservoir) < sample:
            reservoir.append(spec)
        else:
            j = rng.randint(0, i)
            if j < sample:
                reservoir[j] = spec
    if capped:
        logger.warning(f"{path.stem}: capped at {max_read} spectra read (leading-prefix sample)")

    coverages, annotations, peak_counts, charges, tryptic, phospho = [], [], [], [], [], []
    skipped = 0
    for seq, charge, mz, intensity in reservoir:
        residues = parse_residues(seq)
        if residues is None:
            skipped += 1
            continue
        masses = [AA_MASS[b] + d for b, d in residues]
        cov, ann = spectrum_quality(masses, mz, intensity, charge, tol)
        coverages.append(cov)
        annotations.append(ann)
        peak_counts.append(mz.size)
        charges.append(charge)
        tryptic.append(is_tryptic(residues))
        phospho.append(is_phospho(residues))
    if skipped:
        logger.warning(f"{path.stem}: skipped {skipped} unparseable peptides")
    if not coverages:
        raise ValueError(f"no scorable spectra in {path}")
    charges_arr = np.asarray(charges)
    return QualityStats(
        species=path.stem,
        n_spectra=len(coverages),
        cleavage_coverage=float(np.mean(coverages)),
        annotated_intensity=float(np.mean(annotations)),
        median_peaks=float(np.median(peak_counts)),
        frac_charge_ge3=float(np.mean(charges_arr >= 3)),
        frac_tryptic=float(np.mean(tryptic)),
        frac_phospho=float(np.mean(phospho)),
    )


def main(  # noqa: PLR0913
    mgf_dir: Path,
    out: Path = Path("outputs/spectral_quality.csv"),
    sample: int = 2000,
    tol: float = 0.05,
    seed: int = 0,
    max_read: int = 50000,
) -> None:
    """Score every ``*.mgf`` in ``mgf_dir`` and write a per-species quality CSV.

    Parameters
    ----------
    mgf_dir : Path
        Directory of per-species MGFs with ``SEQ=`` annotations.
    out : Path
        Destination CSV.
    sample : int
        Max spectra per species (reservoir-sampled).
    tol : float
        Fragment match tolerance in Da.
    seed : int
        RNG seed for the reservoir sample.
    max_read : int
        Max spectra streamed per species before stopping (bounds cost on the
        multi-GB reference MGFs).
    """
    if sample <= 0 or max_read <= 0 or not np.isfinite(tol) or tol <= 0:
        raise typer.BadParameter("sample, maximum reads, and fragment tolerance must be positive")

    rows = []
    for path in sorted(mgf_dir.glob("*.mgf")):
        logger.info(f"scoring {path.stem} ...")
        stats = analyse_species(path, sample, tol, seed, max_read)
        rows.append(vars(stats))
        logger.info(
            f"{stats.species}: n={stats.n_spectra} coverage={stats.cleavage_coverage:.3f} "
            f"annotated_int={stats.annotated_intensity:.3f} median_peaks={stats.median_peaks:.0f} "
            f"charge>=3={stats.frac_charge_ge3:.2f} tryptic={stats.frac_tryptic:.2f} phospho={stats.frac_phospho:.2f}"
        )
    frame = pd.DataFrame(rows).sort_values("cleavage_coverage").reset_index(drop=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    typer.echo(frame.to_string(index=False))
    typer.echo(f"\nwrote {out}")


if __name__ == "__main__":
    typer.run(main)
