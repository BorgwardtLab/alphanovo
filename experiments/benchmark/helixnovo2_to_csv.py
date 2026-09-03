"""Convert native pi-HelixNovo2 output into the benchmark CSV contract."""

import csv
import math
from pathlib import Path

import typer
from loguru import logger

app = typer.Typer(add_completion=False)

# A per-spectrum confidence that never varies is not a confidence. The smallest curated
# input this converter sees is a 336-spectrum ptm_holdout stratum, so a floor of 32 rows
# can only ever be reached by real model output, never by a hand-written fixture.
_CONSTANT_SCORE_ROW_FLOOR = 32


def _reject_decode_corruption(native_path: Path, rows: list[tuple[str, str, float]]) -> None:
    """Fail when native output carries the sm_90 decode-corruption signature.

    Parameters
    ----------
    native_path : pathlib.Path
        Native file the rows were read from, used in the error message.
    rows : list of tuple of (str, str, float)
        Converted ``(title, prediction, score)`` triples.

    Raises
    ------
    ValueError
        If every prediction is empty, or if a non-trivial file carries a single
        constant score.
    """
    if not rows:
        return
    if not any(prediction for _title, prediction, _score in rows):
        raise ValueError(
            f"{native_path}: all {len(rows)} predictions are empty, the sm_90 decode-corruption "
            f"signature; re-run on an sm_89 device (L40S, partition p.hpcl93)"
        )
    scores = {score for _title, _prediction, score in rows}
    if len(rows) >= _CONSTANT_SCORE_ROW_FLOOR and len(scores) == 1:
        raise ValueError(
            f"{native_path}: all {len(rows)} rows carry the single score {scores.pop()}, so the "
            f"score column is not a per-spectrum confidence; re-run on an sm_89 device "
            f"(L40S, partition p.hpcl93)"
        )


def convert_helixnovo2(native_path: Path, output_path: Path) -> int:
    """Convert headerless native output to ``title,prediction,score`` CSV.

    The file-level invariant enforced here is that the native output holds real
    predictions, not that its scores fall in ``[0, 1]``.

    pi-HelixNovo2 runs on the authors' torch 1.13.1+cu117 build, whose gencode list
    ends at sm_86 and ships no PTX. On an sm_90 device (H100, including MIG slices)
    there is neither a matching cubin nor anything to JIT from, and the CUB
    prefix-scan behind ``nonzero()`` and boolean-mask indexing returns garbage
    instead of failing. ``greedy_decode`` then emits no tokens: every prediction
    field is empty and the score column degenerates to one constant per predict
    batch. ``experiments/benchmark/reinference.sbatch:18-30`` documents the same
    hardware fault for pi-HelixNovo v1.

    The score column is sound by construction whenever inference runs on supported
    hardware. It is the mean over decoded positions of the maximum softmax
    probability, so it is confined to ``[1 / vocab, 1]``: ``denovo/model.py:1065-1066``
    and ``:1073-1074`` reduce ``self.softmax(scores)``, built at
    ``denovo/model.py:162`` and applied at ``:340`` and ``:797``. The field is never
    a logit, so this converter applies no normalization to it.

    An earlier version rejected the whole file as soon as one score fell outside
    ``[0, 1]``. That invariant was wrong in both directions. On the 58-stratum
    ``ptm_holdout`` cell it passed 18 of the 29 corrupted files, 6 of which reached
    published CSVs holding 100% empty predictions, which would have scored the model
    at ~0 recall against a correct denominator. And where it did fire it killed a
    whole file for a symptom instead of naming the corruption. Out-of-range scores
    are now counted and logged, and only corruption fails the conversion.

    Parameters
    ----------
    native_path : pathlib.Path
        Headerless native pi-HelixNovo2 TSV with 11 fields per row.
    output_path : pathlib.Path
        Destination for the normalized benchmark CSV.

    Returns
    -------
    int
        Number of prediction rows converted.

    Raises
    ------
    ValueError
        If a native row has the wrong field count, a score is not finite, or the
        file carries the decode-corruption signature.
    """
    rows: list[tuple[str, str, float]] = []
    out_of_range = 0
    with Path(native_path).open(newline="") as handle:
        for line_number, raw in enumerate(csv.reader(handle, delimiter="\t"), start=1):
            if len(raw) != 11:
                raise ValueError(f"line {line_number}: expected 11 tab-separated fields, got {len(raw)}")
            try:
                score = float(raw[10])
            except ValueError as exc:
                raise ValueError(f"line {line_number}: score must be a finite probability") from exc
            if not math.isfinite(score):
                raise ValueError(f"line {line_number}: score must be a finite probability")
            if not 0.0 <= score <= 1.0:
                out_of_range += 1
            rows.append((raw[0], raw[9], score))

    _reject_decode_corruption(Path(native_path), rows)
    if out_of_range:
        logger.warning(
            f"{native_path}: {out_of_range} of {len(rows)} scores fall outside [0, 1] "
            f"({100 * out_of_range / len(rows):.1f}%). The field is a mean max-softmax probability "
            f"upstream, so this file is suspect even though it holds predictions: do not publish it "
            f"on mass_recall_at_fdr or mass_auc without re-running on an sm_89 device."
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("title", "prediction", "score"))
        writer.writerows(rows)
    temporary.replace(output_path)
    return len(rows)


@app.command()
def main(native_path: Path, output_path: Path) -> None:
    """Convert one native pi-HelixNovo2 prediction file.

    Parameters
    ----------
    native_path : pathlib.Path
        Headerless native pi-HelixNovo2 TSV to convert.
    output_path : pathlib.Path
        Destination benchmark CSV path.
    """
    typer.echo(convert_helixnovo2(native_path, output_path))


if __name__ == "__main__":
    app()
