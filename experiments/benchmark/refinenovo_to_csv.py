"""Convert RefineNovo's denovo append-file into the CSV the benchmark scorer reads.

RefineNovo ``--mode=denovo`` appends one line per spectrum to ``denovo_LAUD.txt``::

    label: <title> prediction: <seq> charge: <c> score: <s>

and its built-in CSV writer is commented out, so ``--output`` produces no CSV. This
recovers a ``title,prediction,charge,score`` table in file order (which matches MGF row
order), so the ``instanovo`` scorer (``prediction_column: prediction``) can read it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import typer

app = typer.Typer(add_completion=False)

_LINE = re.compile(r"label: (.*) prediction: (.*) charge: (\d+) score: (\S+)")


def parse_laud(text: str) -> pd.DataFrame:
    """Parse RefineNovo append-file text into a predictions DataFrame.

    Parameters
    ----------
    text : str
        Full contents of ``denovo_LAUD.txt``. Non-matching lines (logs) are skipped.

    Returns
    -------
    pandas.DataFrame
        Columns ``title``, ``prediction``, ``charge``, ``score`` in file order.
        Empty predictions are preserved as rows (empty ``prediction`` string).
    """
    rows = []
    for line in text.splitlines():
        match = _LINE.match(line.rstrip("\n"))
        if match:
            rows.append(
                {
                    "title": match.group(1),
                    "prediction": match.group(2),
                    "charge": int(match.group(3)),
                    "score": float(match.group(4)),
                }
            )
    return pd.DataFrame(rows, columns=["title", "prediction", "charge", "score"])


@app.command()
def main(laud_path: Path, out_csv: Path) -> None:
    """Convert a RefineNovo append file into benchmark CSV.

    Parameters
    ----------
    laud_path : pathlib.Path
        Source ``denovo_LAUD.txt`` path.
    out_csv : pathlib.Path
        Destination benchmark CSV path.
    """
    parse_laud(laud_path.read_text()).to_csv(out_csv, index=False)


if __name__ == "__main__":
    app()
