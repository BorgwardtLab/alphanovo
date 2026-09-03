"""Convert pi-HelixNovo's denovo output into the CSV the benchmark scorer reads.

pi-HelixNovo ``--mode=denovo`` splitexts ``--output`` and writes a *headerless*
tab-separated ``<stem>_denovo.txt`` with one row per spectrum::

    Index=0,SourceFile=<species>\tALDNLPR\t0.95

It never writes the ``{out}`` CSV itself. This recovers a ``title,prediction,log_probs``
table in file order (which matches MGF row order) for the ``instanovo`` scorer
(``prediction_column: prediction``).

There is no header row: reading this file without ``header=None`` silently consumes
the first spectrum as a column header and drops it from every output CSV.

Runs with the project Python after inference; the pinned Python 3.8 ``helixnovo``
environment intentionally contains only the upstream model dependencies.
"""

import csv
from pathlib import Path

import pandas as pd
import typer

app = typer.Typer(add_completion=False)

COLUMNS = ["title", "prediction", "log_probs"]


def native_path_for(out_csv: Path) -> Path:
    """Return the ``_denovo.txt`` pi-HelixNovo writes for a given ``--output`` path.

    Parameters
    ----------
    out_csv : pathlib.Path
        The ``{out}`` CSV path passed to ``main.py --output``.

    Returns
    -------
    pathlib.Path
        Sibling ``<stem>_denovo.txt`` that pi-HelixNovo actually wrote.

    Example
    -------
    >>> from pathlib import Path
    >>> from experiments.benchmark.helixnovo_to_csv import native_path_for
    >>> native_path_for(Path("/x/Chromera_Velia.csv")).name
    'Chromera_Velia_denovo.txt'
    """
    return out_csv.with_name(out_csv.stem + "_denovo.txt")


#: Below this row count a single repeated score is plausible rather than diagnostic.
_CONSTANT_SCORE_ROW_FLOOR = 32


def reject_decode_corruption(native_path: Path, frame: pd.DataFrame) -> None:
    """Fail when native output carries the sm_90 decode-corruption signature.

    The `helixnovo` env pins torch 1.13.1+cu117, whose gencode list stops at sm_86 and ships no
    PTX. On an sm_90 card the CUB prefix-scan behind `nonzero()`/boolean-mask indexing returns
    garbage rather than raising, so `greedy_decode` emits nothing and the job still exits 0. v1
    usually dies loudly at `pad_sequence` ("received an empty list of sequences"), but not always:
    on one PTM stratum the same corruption made the stop-mask read all-True, the loop broke early,
    and 432 rows of empty prediction were written, converted, and scored as `pep_precision` 1.0 --
    a perfect score manufactured from zero predictions.

    A runner-side preflight now refuses Hopper before inference starts, but a file converted
    outside that runner would still pass silently, so the invariant is enforced here too.

    Parameters
    ----------
    native_path : pathlib.Path
        Native ``_denovo.txt`` the frame was read from, used in the error message.
    frame : pd.DataFrame
        Parsed native rows, carrying at least ``prediction`` and ``log_probs``.

    Raises
    ------
    ValueError
        If every prediction is empty, or a non-trivial file carries one constant score.
    """
    if frame.empty:
        return
    if not frame["prediction"].str.strip().any():
        raise ValueError(
            f"{native_path}: all {len(frame)} predictions are empty, the sm_90 decode-corruption "
            f"signature; re-run on an sm_89 device (L40S, partition p.hpcl93)"
        )
    scores = set(frame["log_probs"])
    if len(frame) >= _CONSTANT_SCORE_ROW_FLOOR and len(scores) == 1:
        raise ValueError(
            f"{native_path}: all {len(frame)} rows carry the single score {scores.pop()!r}, so the "
            f"score column is not a per-spectrum confidence; re-run on an sm_89 device "
            f"(L40S, partition p.hpcl93)"
        )


def convert_helixnovo(native_path: Path, output_path: Path) -> int:
    """Convert a headerless ``_denovo.txt`` into the benchmark CSV contract.

    Parameters
    ----------
    native_path : pathlib.Path
        Headerless tab-separated pi-HelixNovo output (``<stem>_denovo.txt``).
    output_path : pathlib.Path
        Destination for the normalized benchmark CSV.

    Returns
    -------
    int
        Number of prediction rows written. Equals the spectrum count of the source MGF.

    Example
    -------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from experiments.benchmark.helixnovo_to_csv import convert_helixnovo
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     src = Path(tmp) / "x_denovo.txt"
    ...     _ = src.write_text("Index=0,SourceFile=X\\tALDNLPR\\t0.95\\n")
    ...     dst = Path(tmp) / "x.csv"
    ...     convert_helixnovo(src, dst)
    1
    """
    frame = pd.read_csv(
        native_path,
        sep="\t",
        header=None,
        names=COLUMNS,
        dtype=str,
        keep_default_na=False,
        quoting=csv.QUOTE_NONE,
    )
    reject_decode_corruption(native_path, frame)
    frame.to_csv(output_path, index=False)
    return len(frame)


@app.command()
def main(out_csv: Path) -> None:
    """Convert the native file belonging to ``out_csv`` into benchmark CSV.

    Parameters
    ----------
    out_csv : pathlib.Path
        Destination CSV passed to pi-HelixNovo; its sibling native file is read.
    """
    rows = convert_helixnovo(native_path_for(out_csv), out_csv)
    typer.echo(f"{out_csv}: {rows} rows")


if __name__ == "__main__":
    app()
