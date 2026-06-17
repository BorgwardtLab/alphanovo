"""Build per-condition PEAKS CSVs for A375 from the AlphaNovo-enhanced DIA-NN
immunopeptidome (Elledge Plate1), to drive Peptide-PRISM dark-proteome
categorization split by IFN-gamma treatment.

The Plate1 DIA-NN search used an AlphaNovo-enhanced library (canonical proteome +
AlphaNovo de novo peptides tagged ``alphanovo_*``). This emits one PEAKS CSV per
condition (``baseline`` / ``treated``) holding the A375 identified peptides, scored
by ``Quantity.Quality`` rescaled to an integer ALC via the same percentile anchoring
used for the de novo adapter. Those CSVs feed ``run_prism.sbatch`` exactly like the
de novo cohorts; downstream ``dark_proteome.py`` then produces the two Sankeys.

A375 is one cell line of the 29-line paired plate (1 baseline + 1 treated well,
pooled over technical replicates). Condition + cell line come from the paired
``immunopeptidome_paired.h5ad`` ``obs`` (read via h5py — no scanpy dependency).
"""

from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import typer
from alphanovo_to_peaks import alc_from_score, fit_anchors
from loguru import logger

app = typer.Typer(add_completion=False)

PLATE1 = Path("/fs/pool/pool-mann-projects/Maria_Wahle/Projects/DARK/elledge/Plate1")
H5AD = PLATE1 / "immunopeptidome_paired.h5ad"
PEPTIDE_REPORT = PLATE1 / "pan_ext_all_plate1" / "infered_report.pr_matrix.tsv"
REPORT_PARQUET = PLATE1 / "pan_ext_all_plate1" / "report.parquet"
SCORE_COLUMN = "Quantity.Quality"
WELL_RE = re.compile(r"HumanP1_\d+_([A-H][0-9]{1,2})(?:_|\.|$)")
CONDITIONS = ("baseline", "treated")


def read_obs(path: Path) -> pd.DataFrame:
    """Read an AnnData ``.h5ad`` ``obs`` table via h5py (categoricals decoded).

    Parameters
    ----------
    path : Path
        Path to the ``.h5ad`` file.

    Returns
    -------
    pd.DataFrame
        The ``obs`` columns (e.g. ``well``, ``cell_line``, ``condition``).
    """
    out: dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as f:
        obs = f["obs"]
        for col in obs:
            node = obs[col]
            if isinstance(node, h5py.Group) and "categories" in node and "codes" in node:
                codes = node["codes"][:]
                cats = np.array([x.decode() if isinstance(x, bytes) else x for x in node["categories"][:]])
                out[col] = np.where(codes >= 0, cats[codes.clip(min=0)], "NA")
            elif isinstance(node, h5py.Dataset):
                arr = node[:]
                if arr.dtype.kind in ("S", "O"):
                    arr = np.array([x.decode() if isinstance(x, bytes) else x for x in arr])
                out[col] = arr
    n = max(len(v) for v in out.values() if hasattr(v, "__len__"))
    return pd.DataFrame({k: v for k, v in out.items() if hasattr(v, "__len__") and len(v) == n})


def detected_peptides(cell_line: str) -> pd.DataFrame:
    """Return A375 (or other line) DIA-NN peptides with condition and best score.

    Parameters
    ----------
    cell_line : str
        Cell line to keep (e.g. ``"A375"``).

    Returns
    -------
    pd.DataFrame
        Columns ``peptide, condition, score`` — distinct peptide per condition with
        its max ``Quantity.Quality`` (target PSMs with positive quantity only).
    """
    obs = read_obs(H5AD)
    well_to_line = dict(zip(obs["well"], obs["cell_line"], strict=True))
    well_to_cond = dict(zip(obs["well"], obs["condition"], strict=True))
    rep = pd.read_parquet(
        REPORT_PARQUET, columns=["Run", "Stripped.Sequence", "Decoy", "Precursor.Quantity", SCORE_COLUMN]
    )
    rep["well"] = rep["Run"].map(lambda r: (m.group(1) if (m := WELL_RE.search(str(r))) else None))
    rep = rep[
        (rep["Decoy"] == 0)
        & (rep["Precursor.Quantity"].fillna(0) > 0)
        & rep["Stripped.Sequence"].notna()
        & rep["well"].notna()
    ].copy()
    rep["cell_line"] = rep["well"].map(well_to_line)
    rep["condition"] = rep["well"].map(well_to_cond)
    rep = rep[(rep["cell_line"] == cell_line) & rep["condition"].isin(CONDITIONS)]
    return (
        rep.groupby(["condition", "Stripped.Sequence"], as_index=False)[SCORE_COLUMN]
        .max()
        .rename(columns={"Stripped.Sequence": "peptide", SCORE_COLUMN: "score"})
    )


def to_peaks(per_pep: pd.DataFrame, condition: str, min_len: int, max_len: int) -> pd.DataFrame:
    """Convert one condition's peptides to a PEAKS-format frame for Peptide-PRISM."""
    d = per_pep[per_pep["condition"] == condition].copy()
    d["length"] = d["peptide"].str.len()
    d = d[(d["length"] >= min_len) & (d["length"] <= max_len) & d["score"].notna()].reset_index(drop=True)
    lo, hi = fit_anchors(d["score"])
    return pd.DataFrame(
        {
            "Fraction": condition,
            "Scan": range(len(d)),
            "Peptide": d["peptide"].to_numpy(),
            "ALC (%)": np.asarray(alc_from_score(d["score"], lo, hi)),
            "length": d["length"].to_numpy(),
        }
    )


@app.command()
def build(
    cell_line: str = typer.Option("A375", "--cell-line", help="Cell line to extract from the paired plate."),
    out_dir: Path = typer.Option(
        Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/peptide_prism/peaks_csv/a375_ifng_dia"),
        "--out-dir",
        help="Output dir for the per-condition PEAKS CSVs + manifest.",
    ),
    min_len: int = typer.Option(8, "--min-len"),
    max_len: int = typer.Option(15, "--max-len"),
) -> None:
    """Write one PEAKS CSV per condition + a run_prism manifest."""
    per_pep = detected_peptides(cell_line)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for condition in CONDITIONS:
        frame = to_peaks(per_pep, condition, min_len, max_len)
        path = out_dir / f"{cell_line.lower()}_{condition}.peaks.csv"
        frame.to_csv(path, index=False)
        logger.info("{} {}: {} peptides (len {}-{}) -> {}", cell_line, condition, len(frame), min_len, max_len, path)
        rows.append({"key": f"{cell_line.lower()}_{condition}", "cohort": condition, "peaks_csv": str(path)})
    manifest = out_dir / "manifest.tsv"
    pd.DataFrame(rows).to_csv(manifest, sep="\t", index=False)
    logger.info("Wrote {}", manifest)


if __name__ == "__main__":
    app()
