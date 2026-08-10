"""Split a multi-candidate prediction CSV into one file per beam rank.

Kaleidoscope is built around one PSM per spectrum and asserts it in four places
(``competition.py`` and ``deliverables.py``), which is the right invariant: its whole
target-versus-decoy accounting is per spectrum. So instead of teaching the pipeline to hold ten
candidates at once, this splits the ten apart and lets the shipped pipeline search each slice
unchanged. Recombining the ten searches gives every candidate a target/decoy verdict, which is what
competing them against each other needs.

Each slice is relabelled ``beam_rank = 0`` because ``_validate_rank_zero_rows`` (cli.py) requires a
rank-zero row for every spectrum. The original rank is preserved in ``source_beam_rank`` so the
recombination can tell the candidates apart.
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

app = typer.Typer(add_completion=False)


@app.command()
def main(
    predictions: Path = typer.Option(..., help="Multi-candidate prediction CSV to split."),
    out_dir: Path = typer.Option(..., help="Directory to write per-rank CSVs into."),
    stem: str = typer.Option(..., help="Run stem; each slice is written as <stem>_predictions.csv."),
) -> None:
    """Write one prediction CSV per beam rank."""
    frame = pd.read_csv(predictions)
    if "beam_rank" not in frame.columns:
        raise ValueError(f"{predictions} has no beam_rank column; nothing to split")
    frame["beam_rank"] = pd.to_numeric(frame["beam_rank"], errors="raise")

    spectra = frame["spec_idx"].nunique()
    ranks = sorted(frame["beam_rank"].unique())
    logger.info(f"{predictions.name}: {len(frame)} rows, {spectra} spectra, ranks {ranks[0]}-{ranks[-1]}")

    for rank in ranks:
        slice_ = frame.loc[frame["beam_rank"].eq(rank)].copy()
        missing = spectra - slice_["spec_idx"].nunique()
        if missing:
            # A rank that does not cover every spectrum cannot be searched as a standalone run, and
            # silently searching a subset would make its accepted count incomparable to the others.
            raise ValueError(f"rank {rank} covers {slice_['spec_idx'].nunique()} of {spectra} spectra")
        if slice_["spec_idx"].duplicated().any():
            raise ValueError(f"rank {rank} has more than one row for some spectrum")
        slice_["source_beam_rank"] = rank
        slice_["beam_rank"] = 0
        destination = out_dir / f"rank{int(rank):02d}"
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / f"{stem}_predictions.csv"
        slice_.to_csv(target, index=False)
        logger.info(f"wrote {target} ({len(slice_)} rows)")


if __name__ == "__main__":
    app()
