"""Convert MPNST AlphaNovo predictions to Peptide-PRISM input.

PRISM parses PEAKS ``ALC (%)`` values as integers from 0 to 100. AlphaNovo's
higher-is-better score is therefore anchored to the 0.5th and 99.5th
percentiles across the complete MPNST DDA cohort before each run is converted.
This preserves score ordering and gives every acquisition one calibration.
The cohort command writes two-column ``manifest.tsv`` (``cohort``,
``peaks_csv``) and ``calibration.json`` (``lo``, ``hi``, ``min_len``,
``max_len``) beside the converted CSVs.

"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import prism_data
import typer
from loguru import logger


def fit_anchors(score: pd.Series, p_lo: float = 0.5, p_hi: float = 99.5) -> tuple[float, float]:
    """Return (lo, hi) score anchors at the given percentiles.

    Parameters
    ----------
    score : pd.Series
        AlphaNovo scores for one modality.
    p_lo, p_hi : float
        Percentiles (0-100) mapped to ALC 0 and 100.

    Returns
    -------
    tuple[float, float]
        ``(lo, hi)`` score values; ``hi`` is bumped above ``lo`` if degenerate.

    Raises
    ------
    ValueError
        If ``score`` contains non-finite values (a single NaN would otherwise
        poison ``np.percentile`` and silently produce ``nan`` anchors).

    Example
    -------
    >>> import pandas as pd
    >>> from alphanovo_to_peaks import fit_anchors
    >>> lo, hi = fit_anchors(pd.Series([0.0, 0.5, 1.0]), p_lo=0.0, p_hi=100.0)
    >>> (round(lo, 3), round(hi, 3))
    (0.0, 1.0)
    """
    arr = score.to_numpy()
    if not np.isfinite(arr).all():
        raise ValueError(f"score has {int((~np.isfinite(arr)).sum())} non-finite value(s); cannot fit ALC anchors")
    lo = float(np.percentile(arr, p_lo))
    hi = float(np.percentile(arr, p_hi))
    if hi <= lo:
        hi = lo + 1e-9
    return lo, hi


def alc_from_score(score: pd.Series, lo: float, hi: float) -> pd.Series:
    """Map AlphaNovo score to integer ``ALC (%)`` in [0, 100], monotone in score.

    Parameters
    ----------
    score : pd.Series
        AlphaNovo per-PSM score.
    lo, hi : float
        Score values mapped to 0 and 100 (see :func:`fit_anchors`).

    Returns
    -------
    pd.Series
        Integer ALC (%), clamped to [0, 100].

    Raises
    ------
    ValueError
        If ``score`` contains non-finite values (``astype(int)`` cannot cast NaN).

    Example
    -------
    >>> import pandas as pd
    >>> from alphanovo_to_peaks import alc_from_score
    >>> alc_from_score(pd.Series([0.0, 0.5, 1.0]), lo=0.0, hi=1.0).tolist()
    [0, 50, 100]
    """
    arr = score.to_numpy()
    if not np.isfinite(arr).all():
        raise ValueError(f"score has {int((~np.isfinite(arr)).sum())} non-finite value(s); cannot map to ALC")
    scaled = (score - lo) / (hi - lo)
    return (scaled.clip(0.0, 1.0) * 100).round().astype(int)


def to_peaks_frame(  # noqa: PLR0913
    av: pd.DataFrame,
    source_file: str,
    lo: float,
    hi: float,
    peptide_col: str = "peptide_prediction_detokenized_unmodified",
    min_len: int = 8,
    max_len: int = 15,
) -> pd.DataFrame:
    """Build a PEAKS-style frame for ``gedi -e Prism -in`` from AlphaNovo rows.

    Emits the columns Prism consumes: ``Peptide`` (unmodified; Prism resolves I/L
    against the genome and reports the resolved ``Sequence``), ``ALC (%)`` (integer),
    ``Scan`` and ``Fraction`` (so multiple candidates of one spectrum group together
    for the delta-next filter). ``length`` is kept only as ignored provenance.

    Parameters
    ----------
    av : pd.DataFrame
        AlphaNovo predictions (needs ``score``, ``spec_idx`` and ``peptide_col``).
    source_file : str
        Run name; used for ``Fraction`` and the ``Scan`` prefix.
    lo, hi : float
        Score anchors for :func:`alc_from_score`.
    peptide_col : str
        AlphaNovo peptide column to emit.
    min_len, max_len : int
        Inclusive length bounds (must match Prism's ``-minlen``/``-maxlen``).

    Returns
    -------
    pd.DataFrame
        Columns ``Fraction, Scan, Peptide, ALC (%), length``.
    """
    pep = av[peptide_col].astype(str)
    out = pd.DataFrame(
        {
            "Fraction": source_file,
            "Scan": source_file + ":" + av["spec_idx"].astype(str),
            "Peptide": pep,
            "ALC (%)": alc_from_score(av["score"], lo=lo, hi=hi),
            "length": pep.str.len(),
        }
    )
    return out[(out["length"] >= min_len) & (out["length"] <= max_len)].reset_index(drop=True)


app = typer.Typer(add_completion=False)


@app.command()
def convert(src: Path, dst: Path, lo: float, hi: float, min_len: int = 8, max_len: int = 15) -> None:  # noqa: PLR0913
    """Convert one AlphaNovo predictions CSV to a PEAKS CSV for Prism."""
    av = pd.read_csv(src)
    out = to_peaks_frame(av, source_file=src.stem, lo=lo, hi=hi, min_len=min_len, max_len=max_len)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst, index=False)
    logger.info(
        f"{src.name}: {len(av)} PSMs -> {len(out)} rows ({len(av) - len(out)} dropped by len[{min_len},{max_len}]) -> {dst}"
    )


@app.command("convert-cohort")
def convert_cohort() -> None:
    """Convert the configured MPNST cohort with one shared score calibration."""
    files = prism_data.find_predictions()
    min_len, max_len = prism_data.LENGTH_BOUNDS
    scores: pd.Series = pd.concat(
        [pd.read_csv(path, usecols=["score"])["score"] for path in files],
        ignore_index=True,
    )
    lo, hi = fit_anchors(scores)
    outdir = prism_data.PEAKS_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in files:
        dst = outdir / f"{path.stem}.peaks.csv"
        convert(path, dst, lo=lo, hi=hi, min_len=min_len, max_len=max_len)
        rows.append(
            {
                "cohort": prism_data.COHORT,
                "peaks_csv": str(dst),
            }
        )
    pd.DataFrame(rows).to_csv(outdir / "manifest.tsv", sep="\t", index=False)
    calibration = {
        "lo": lo,
        "hi": hi,
        "min_len": min_len,
        "max_len": max_len,
    }
    (outdir / "calibration.json").write_text(json.dumps(calibration))
    logger.info(
        "{}: {} files, ALC anchors lo={:.3f} hi={:.3f} -> {}",
        prism_data.COHORT,
        len(files),
        lo,
        hi,
        outdir,
    )


if __name__ == "__main__":
    app()
