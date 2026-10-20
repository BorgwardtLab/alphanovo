"""Per-species PTM and C-terminal profiles for the cross-species benchmark.

The validation-excluded benchmark mixes sample-preparation regimes: one
phospho-enriched species (N. crassa), one fully tryptic species
(Phaeodactylum), and the remaining non-tryptic digests. This module characterises each
species directly from the ground-truth ``SEQ=`` annotations of its MGF:

- the fraction of peptides carrying each named modification (phospho,
  oxidation, ...), which quantifies PTM enrichment, and
- the C-terminal residue distribution, which fingerprints the protease without
  needing an enzyme name recorded anywhere in the data.

The output CSV carries source paths and configuration in a provenance sidecar.
Scientific schema checks match the spectral-quality artifact; refresh explicitly
after replacing source data.
"""

import random
from collections import Counter
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.benchmark.registry import CFG, load_datasets
from experiments.benchmark.spectral_quality import (
    iter_spectra,
    parse_residues,
    write_quality_metadata,
)

# Named modifications by monoisotopic mass delta (Da). Any non-zero delta that
# matches none of these within MOD_TOL is bucketed as "Other" so nothing is
# silently dropped.
MOD_DELTAS: tuple[tuple[str, float], ...] = (
    ("Phospho", 79.96633),
    ("Carbamidomethyl", 57.02146),
    ("Oxidation", 15.99491),
    ("Acetyl", 42.01057),
    ("Deamidation", 0.98402),
    ("Pyro-Glu (E)", -18.01056),
    ("Pyro-Glu (Q)", -17.02655),
)
MOD_TOL = 0.01
UNMODIFIED = "Unmodified"
OTHER = "Other"

DIGEST_PROFILE_COLUMNS = ("species", "kind", "label", "fraction", "count", "n_peptides")


def classify_delta(delta: float) -> str | None:
    """Name the modification for a residue mass delta, or ``None`` if unmodified.

    Parameters
    ----------
    delta : float
        Signed residue mass delta in Da.

    Returns
    -------
    str | None
        The modification name, ``"Other"`` for an unrecognised non-zero delta,
        or ``None`` when the residue is unmodified.

    Example
    -------
    >>> from experiments.benchmark.digest_profile import classify_delta
    >>> classify_delta(79.96633)
    'Phospho'
    >>> classify_delta(0.0) is None
    True
    """
    if abs(delta) < MOD_TOL:
        return None
    for name, mass in MOD_DELTAS:
        if abs(delta - mass) <= MOD_TOL:
            return name
    return OTHER


def _sample_peptides(path: Path, sample: int, seed: int, max_read: int) -> list[list[tuple[str, float]]]:
    rng = random.Random(seed)  # noqa: S311 - sampling only, not cryptographic
    reservoir: list[str] = []
    capped = False
    for index, (seq, _charge, _mz, _intensity) in enumerate(iter_spectra(path)):
        if index >= max_read:
            capped = True
            break
        if len(reservoir) < sample:
            reservoir.append(seq)
        else:
            slot = rng.randint(0, index)
            if slot < sample:
                reservoir[slot] = seq
    if capped:
        logger.warning(f"{path.stem}: capped at {max_read} spectra read (leading-prefix sample)")
    peptides = []
    for seq in reservoir:
        residues = parse_residues(seq)
        if residues is None:
            raise ValueError(f"Unparseable reference peptide in digest profile: {path}: {seq!r}")
        peptides.append(residues)
    if not peptides:
        raise ValueError(f"no parseable annotated peptides in {path}")
    assert len(peptides) == len(reservoir), "digest profiles must retain every sampled reference peptide"
    return peptides


def analyse_digest_profile(path: Path, sample: int, seed: int, max_read: int) -> list[dict[str, object]]:
    """Compute the PTM and C-terminal digest profile for one species MGF.

    Parameters
    ----------
    path : Path
        Per-species MGF with inline-modified ``SEQ=`` annotations.
    sample : int
        Maximum peptides reservoir-sampled from the file.
    seed : int
        Reservoir-sampling seed.
    max_read : int
        Maximum spectra streamed before stopping.

    Returns
    -------
    list[dict[str, object]]
        Long-format rows with ``species``, ``kind`` (``"ptm"`` or ``"cterm"``),
        ``label``, ``fraction``, ``count``, and ``n_peptides``.
    """
    peptides = _sample_peptides(path, sample, seed, max_read)
    n = len(peptides)
    mod_counts: Counter[str] = Counter()
    cterm_counts: Counter[str] = Counter()
    for residues in peptides:
        mods = {name for _, delta in residues if (name := classify_delta(delta)) is not None}
        if mods:
            mod_counts.update(mods)
        else:
            mod_counts[UNMODIFIED] += 1
        cterm_counts[residues[-1][0]] += 1

    species = path.stem
    rows: list[dict[str, object]] = []
    for label, count in mod_counts.most_common():
        rows.append(
            {"species": species, "kind": "ptm", "label": label, "fraction": count / n, "count": count, "n_peptides": n}
        )
    for label, count in cterm_counts.most_common():
        rows.append(
            {
                "species": species,
                "kind": "cterm",
                "label": label,
                "fraction": count / n,
                "count": count,
                "n_peptides": n,
            }
        )
    return rows


def main(
    cell: str = "five_deleaked",
    out: Path = Path("docs/digest_profile_five_deleaked.csv"),
    sample: int = 5000,
    seed: int = 0,
    max_read: int = 100000,
) -> None:
    """Materialize per-species PTM and C-terminal digest profiles for one cell.

    Parameters
    ----------
    cell : str
        Benchmark cell whose configured MGF directory is profiled.
    out : Path
        Destination CSV; a ``.metadata.json`` provenance sidecar is written beside it.
    sample : int
        Maximum peptides reservoir-sampled per species.
    seed : int
        Reservoir-sampling seed recorded in the sidecar.
    max_read : int
        Maximum spectra streamed per species before stopping.
    """
    mgf_dir = load_datasets(CFG / "datasets.yaml")[cell].mgf_dir
    paths = sorted(mgf_dir.glob("*.mgf"))
    if not paths:
        raise typer.BadParameter(f"no .mgf files found in {mgf_dir}")

    rows: list[dict[str, object]] = []
    for path in paths:
        logger.info(f"profiling {path.stem} ...")
        species_rows = analyse_digest_profile(path, sample, seed, max_read)
        rows.extend(species_rows)
        phospho = next((r["fraction"] for r in species_rows if r["kind"] == "ptm" and r["label"] == "Phospho"), 0.0)
        top_cterm = max((r for r in species_rows if r["kind"] == "cterm"), key=lambda r: r["fraction"], default=None)
        top = f"{top_cterm['label']} {top_cterm['fraction']:.0%}" if top_cterm else "n/a"
        logger.info(f"{path.stem}: phospho={phospho:.0%} top C-term={top}")

    frame = pd.DataFrame(rows, columns=list(DIGEST_PROFILE_COLUMNS))
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    metadata_path = write_quality_metadata(
        out, mgf_dir, cell=cell, sample=sample, tol=0.0, seed=seed, max_read=max_read
    )
    typer.echo(f"wrote {out} ({len(frame)} rows) and {metadata_path}")


if __name__ == "__main__":
    typer.run(main)
