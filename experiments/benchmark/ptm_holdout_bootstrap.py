"""Paired I/L-normalized backbone-cluster intervals for PTM-holdout metrics.

Primary estimates weight PSMs equally. Estimates that weight peptide
backbones equally are reported separately as a sensitivity analysis. Every compared model and
every overlapping stratum receives the same backbone multiplicity. Entry
resampling is an explicitly conditional diagnostic, not independence evidence.
Constant bootstrap distributions and those containing undefined estimates
have NaN interval bounds.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger
from numpy.typing import ArrayLike

from experiments.benchmark.bootstrap_metrics import (
    PeptideGroup,
    PeptideGroups,
    bootstrap_peptide_groups,
)
from experiments.benchmark.evaluation import ENTRY_KEYS, SPECTRUM_KEYS, read_table
from experiments.benchmark.registry import DEFAULT_RUNTAG
from experiments.benchmark.staging import bench_root, temporary_sibling

app = typer.Typer(add_completion=False, help=__doc__)
METRICS = ("pep_recall", "pep_precision")


def _boolean(values: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or not np.isin(array, [False, True]).all():
        raise ValueError(f"{name} must be a non-null boolean emission/correctness mask")
    return array.astype(bool)


def _prepare(correct: ArrayLike, predicted: ArrayLike, backbones: ArrayLike) -> PeptideGroup:
    correct, predicted = _boolean(correct, "correct"), _boolean(predicted, "emitted")
    backbones = np.asarray(backbones, dtype=str)
    if correct.shape != predicted.shape or backbones.shape != correct.shape or not correct.size:
        raise ValueError("correct, emitted and backbone identities must have the same nonzero PSM count")
    if np.any(correct & ~predicted):
        raise ValueError("spectra are marked correct with no prediction")
    if any(not value or any(letter not in "ACDEFGHKLMNPQRSTVWY" for letter in value) for value in backbones):
        raise ValueError("backbone_id must be an authoritative nonempty I/L-normalized reference sequence")
    return correct, predicted, backbones


def _load_groups(psm_dir: Path, cell: str) -> tuple[PeptideGroups, dict[tuple[str, str], int]]:
    groups, identities, spectra = {}, {}, {}
    paths = sorted(Path(psm_dir).glob(f"*_{cell}.csv"))
    for path in paths:
        model = path.name.removesuffix(f"_{cell}.csv")
        frame = read_table(path)
        required = {*ENTRY_KEYS, *SPECTRUM_KEYS, "backbone_id", "is_correct", "emitted"}
        if not required.issubset(frame):
            raise ValueError(
                f"{path}: missing authoritative PSM fields {sorted(required.difference(frame))}; rebuild exports"
            )
        if frame[list(required)].isna().any().any() or frame.duplicated(ENTRY_KEYS).any():
            raise ValueError(f"{path}: null or duplicate reference identities")
        for stratum, unsorted_group in frame.groupby("species", sort=True):
            group = unsorted_group.sort_values(ENTRY_KEYS, kind="stable")
            ids = group[ENTRY_KEYS].to_numpy(dtype=str)
            if stratum in identities and not np.array_equal(ids, identities[stratum]):
                raise ValueError(f"model reference entry alignment differs for {stratum}")
            identities[stratum] = ids
            groups[(model, str(stratum))] = _prepare(group["is_correct"], group["emitted"], group["backbone_id"])
            spectra[(model, str(stratum))] = len(group.drop_duplicates(SPECTRUM_KEYS))
    if not groups:
        raise ValueError(f"no PSM tables matched *_{cell}.csv under {psm_dir}")
    return groups, spectra


def bootstrap_cell(
    psm_dir: Path, cell: str, replicates: int, seed: int, *, resampling_unit: str = "backbone"
) -> pd.DataFrame:
    """Bootstrap all models/strata on one shared cluster stream, using emission masks."""
    groups, spectra = _load_groups(psm_dir, cell)
    result = bootstrap_peptide_groups(groups, replicates, np.random.default_rng(seed), resampling_unit)
    result["seed"] = seed
    result["n_spectra"] = [spectra[(row.model, row.stratum)] for row in result.itertuples(index=False)]
    return result


def write_bootstrap_cell(  # noqa: PLR0913 - explicit population and sampling controls
    destination: Path, psm_dir: Path, cell: str, replicates: int, seed: int, *, resampling_unit: str = "backbone"
) -> pd.DataFrame:
    """Write bootstrap points and intervals from configured PSM inputs."""
    frame = bootstrap_cell(psm_dir, cell, replicates, seed, resampling_unit=resampling_unit)
    temporary = temporary_sibling(destination)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return frame


def validate_bootstrap_cell(path: Path) -> pd.DataFrame:  # noqa: C901 - check independent statistical table invariants
    """Read saved points and check their statistical table schema."""
    frame = pd.read_parquet(path)
    required = {"model", "stratum", "num_replicates", "seed", "resampling_unit"}
    for metric in METRICS:
        required.update({metric, f"{metric}_lo", f"{metric}_hi", f"{metric}_interval_status"})
    if not required <= set(frame):
        raise ValueError(f"PTM bootstrap missing columns: {sorted(required - set(frame))}")
    if frame.empty or frame.duplicated(["model", "stratum"]).any():
        raise ValueError("PTM bootstrap requires one estimate per model and stratum")
    for name in ("num_replicates", "seed", "resampling_unit"):
        if not frame[name].eq(frame[name].iloc[0]).all():
            raise ValueError(f"PTM bootstrap has inconsistent {name}")
    if not frame["num_replicates"].gt(0).all() or not frame["resampling_unit"].isin(["backbone", "entry"]).all():
        raise ValueError("PTM bootstrap has invalid resampling settings")
    for row in frame.to_dict("records"):
        for metric in METRICS:
            point = float(row[metric])
            if np.isinf(point) or (np.isfinite(point) and not 0 <= point <= 1):
                raise ValueError("PTM bootstrap point is outside [0, 1]")
            bounds = np.asarray([row[f"{metric}_lo"], row[f"{metric}_hi"]], dtype=float)
            status = row[f"{metric}_interval_status"]
            if status == "estimable":
                if not np.isfinite(bounds).all() or bounds[0] > bounds[1] or bounds[0] < 0 or bounds[1] > 1:
                    raise ValueError("estimable PTM interval has invalid bounds")
            elif (
                status not in {"insufficient_units", "degenerate", "incomplete_support", "undefined_point"}
                or not np.isnan(bounds).all()
            ):
                raise ValueError("non-estimable PTM interval must have explicit status and NaN bounds")
    return frame


@app.command()
def main(  # noqa: PLR0913 - CLI options stay explicit
    runtag: str = typer.Option(DEFAULT_RUNTAG, help="Suite run tag"),
    cell: str = typer.Option("ptm_holdout", help="Dataset cell key"),
    replicates: int = typer.Option(5000, help="Paired cluster bootstrap replicate count"),
    seed: int = typer.Option(20260821, help="Shared cluster RNG seed"),
    out_path: Path = typer.Option(None, help="Parquet destination; defaults under the suite root"),
    resampling_unit: str = typer.Option("backbone", help="backbone, or entry conditional diagnostic"),
) -> None:
    """Write PTM estimates and bootstrap intervals from validated scored PSMs."""
    root = bench_root(runtag)
    destination = out_path or root / "metrics" / f"{cell}_bootstrap.parquet"
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = write_bootstrap_cell(destination, root / "psm", cell, replicates, seed, resampling_unit=resampling_unit)
    logger.info(f"{len(frame)} (model, stratum) intervals, {replicates} replicates -> {destination}")


if __name__ == "__main__":
    app()
