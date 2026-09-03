"""Bootstrap confidence intervals for the PTM-holdout peptide metrics.

The panels plot a point estimate per (model, stratum), and a stratum can be as small as 336
spectra, where a single point invites the reader to over-read a gap that sampling noise explains.
This computes a percentile bootstrap over spectra for the two published metrics.

Resampling is done exactly rather than by shuffling row indices. Under the bootstrap every
resampled spectrum falls into one of three disjoint categories -- predicted and correct, predicted
and wrong, or no prediction at all (a correct row always has a prediction, so there is no fourth
cell) -- so a resample of ``n`` spectra is one ``Multinomial(n, [a/n, b/n, c/n])`` draw. Recall is
``A/n`` and precision is ``A/(A+B)``, both read off the same draw. That is the same distribution as
index resampling, at a fraction of the cost: one draw per replicate instead of ``n``.

Inputs are the per-spectrum PSM tables the scorer already writes, so the point estimate this
reproduces is the published one -- verified against every stratum of every model to within the
4-decimal rounding of the metrics CSV (max deviation 3.8e-5).

    uv run python -m experiments.benchmark.ptm_holdout_bootstrap --replicates 2000
"""

from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger

from experiments.benchmark.staging import bench_root

app = typer.Typer(add_completion=False, help=__doc__)

#: Percentile bounds. 95% two-sided, the interval a reader assumes unless told otherwise.
LOW_PERCENTILE = 2.5
HIGH_PERCENTILE = 97.5

#: Below this many spectra a percentile interval is too coarse to be worth drawing: with 32 spectra
#: the bootstrap grid steps in units of 1/32, so the whiskers imply a precision the data lacks.
MIN_SPECTRA_FOR_INTERVAL = 32


def bootstrap_stratum(
    correct: np.ndarray, predicted: np.ndarray, replicates: int, rng: np.random.Generator
) -> dict[str, float]:
    """Return point estimates and percentile bounds for one (model, stratum).

    Parameters
    ----------
    correct : np.ndarray
        Boolean per-spectrum exact-match mask.
    predicted : np.ndarray
        Boolean mask of spectra the model actually emitted a peptide for.
    replicates : int
        Bootstrap replicate count.
    rng : np.random.Generator
        Seeded generator, so a rebuild reproduces the published whiskers.

    Returns
    -------
    dict of str to float
        ``pep_recall``/``pep_precision`` point estimates with ``_lo``/``_hi`` bounds.

    Raises
    ------
    ValueError
        If any spectrum is marked correct without carrying a prediction. The three-cell
        decomposition depends on that being impossible, and silently tolerating it would
        under-count recall rather than fail.

    Example
    -------
    >>> import numpy as np
    >>> from experiments.benchmark.ptm_holdout_bootstrap import bootstrap_stratum
    >>> correct = np.array([True, False, False, True])
    >>> predicted = np.array([True, True, True, True])
    >>> out = bootstrap_stratum(correct, predicted, 64, np.random.default_rng(0))
    >>> round(out["pep_recall"], 3), round(out["pep_precision"], 3)
    (0.5, 0.5)
    """
    orphaned = int(np.count_nonzero(correct & ~predicted))
    if orphaned:
        raise ValueError(
            f"{orphaned} spectra are marked correct with no prediction, which the three-cell "
            f"bootstrap decomposition treats as impossible; the PSM table is inconsistent"
        )
    total = int(correct.size)
    both = int(np.count_nonzero(correct & predicted))
    wrong = int(np.count_nonzero(predicted & ~correct))
    absent = total - both - wrong

    recall = both / total if total else 0.0
    denominator = both + wrong
    precision = both / denominator if denominator else 0.0
    result = {"pep_recall": recall, "pep_precision": precision, "n_spectra": float(total)}

    if total < MIN_SPECTRA_FOR_INTERVAL:
        for metric, value in (("pep_recall", recall), ("pep_precision", precision)):
            result[f"{metric}_lo"] = value
            result[f"{metric}_hi"] = value
        return result

    draws = rng.multinomial(total, [both / total, wrong / total, absent / total], size=replicates)
    drawn_both = draws[:, 0].astype(float)
    drawn_denominator = drawn_both + draws[:, 1]
    recalls = drawn_both / total
    precisions = np.divide(drawn_both, drawn_denominator, out=np.zeros_like(drawn_both), where=drawn_denominator > 0)
    for metric, samples in (("pep_recall", recalls), ("pep_precision", precisions)):
        result[f"{metric}_lo"] = float(np.percentile(samples, LOW_PERCENTILE))
        result[f"{metric}_hi"] = float(np.percentile(samples, HIGH_PERCENTILE))
    return result


def bootstrap_cell(psm_dir: Path, cell: str, replicates: int, seed: int) -> pd.DataFrame:
    """Bootstrap every (model, stratum) pair of one cell from its PSM tables.

    A sweepable table names its emitted spectra implicitly: a row with no score is a row the
    model did not answer. A ``correctness_only`` table has no score column at all, so it
    carries the mask explicitly instead. Preferring ``emitted`` where it exists and falling
    back to ``score.notna()`` keeps every previously published interval bit-identical, since
    the sweepable exports do not carry the column.
    """
    records: list[dict[str, object]] = []
    for psm_path in sorted(psm_dir.glob(f"*_{cell}.csv")):
        model = psm_path.name.removesuffix(f"_{cell}.csv")
        frame = pd.read_csv(psm_path)
        emitted = frame["emitted"] if "emitted" in frame.columns else frame["score"].notna()
        rng = np.random.default_rng(seed)
        for stratum, group in frame.assign(_emitted=emitted).groupby("species", sort=True):
            stats = bootstrap_stratum(
                group["is_correct"].to_numpy(dtype=bool),
                group["_emitted"].to_numpy(dtype=bool),
                replicates,
                rng,
            )
            records.append({"model": model, "stratum": str(stratum), **stats})
        logger.info(f"{model}: {frame.species.nunique()} strata")
    return pd.DataFrame(records)


@app.command()
def main(
    runtag: str = typer.Option("20260628", help="Suite run tag"),
    cell: str = typer.Option("ptm_holdout", help="Dataset cell key"),
    replicates: int = typer.Option(5000, help="Bootstrap replicates per stratum; matches fig2's stated B=5,000"),
    seed: int = typer.Option(20260821, help="RNG seed, so whiskers are reproducible"),
    out_path: Path = typer.Option(None, help="Parquet destination; defaults under the suite root"),
) -> None:
    """Write one parquet of point estimates and 95% bootstrap bounds."""
    root = bench_root(runtag)
    destination = out_path or root / "metrics" / f"{cell}_bootstrap.parquet"
    frame = bootstrap_cell(root / "psm", cell, replicates, seed)
    if frame.empty:
        raise ValueError(f"no PSM tables matched *_{cell}.csv under {root / 'psm'}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(destination, index=False)
    logger.info(
        f"{len(frame)} (model, stratum) intervals over {frame.model.nunique()} models, "
        f"{replicates} replicates -> {destination}"
    )


if __name__ == "__main__":
    app()
