"""Score faithful-RNoVA HLA de novo predictions against the MSFragger DB search.

PXD006939 is real immunopeptidomics data — there is no labelled ground truth, so
"scoring" is agreement of the de novo peptide against the MSFragger/Philosopher
search identifications (``psm.tsv``, already FDR-filtered). For every spectrum the
search identified, we compare RNoVA's de novo call to the search peptide with the
GraphNovo ``match_AA_novor`` metric (I=L, prefix-mass tol 0.5 Da, residue tol 0.1 Da).

Scan alignment
--------------
RNoVA's per-file CSV ``title`` is the 0-based spectrum index we injected as ``SCANS=``
(one per ``BEGIN IONS``), i.e. the MGF spectrum order. The MGF's i-th ``TITLE`` line
(``<stem>.<scan>.<scan>.<charge>``) gives that spectrum's real scan number, which keys
into ``psm.tsv`` (``Spectrum`` = ``<stem>.<scan5>.<scan5>.<charge>``). So:
``title i -> MGF TITLE[i] -> scan -> psm.tsv Peptide``.

Reported per file and micro-averaged overall:
    - n_ident      : search PSMs whose scan is in the MGF (peptide-recall denominator)
    - coverage     : fraction of n_ident for which RNoVA emitted a (non-empty) peptide
    - aa_recall/precision, pep_recall (all matched AND equal length).
"""

from __future__ import annotations

import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import click
import pandas as pd
import typer

REPRO = Path("/fs/pool/pool-mann-borgwardt/alphanovo/rnova_repro")
sys.path.insert(0, str(REPRO))

from score_graphnovo import AA_MASS, parse_rnova, score_pairs  # noqa: E402

app = typer.Typer(add_completion=False)

DEFAULT_MGF = Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD006939/MGF")
DEFAULT_PRED = Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD006939/rnova_subset_predictions")
DEFAULT_PSM = Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD006939/msfragger_search/psm.tsv")
PRED_SUFFIX = "_rnova_denovo_seq.csv"
DEFAULT_MANIFEST_NAME = "expected_predictions.txt"


def _load_expected_stems(manifest: Path) -> list[str]:
    try:
        lines = manifest.read_text().splitlines()
    except OSError as exc:
        raise click.ClickException(f"Cannot read expected-prediction manifest {manifest}: {exc}") from exc
    if not lines:
        raise click.ClickException(f"Expected-prediction manifest is empty: {manifest}")

    malformed = [
        f"line {line_number}: {line!r}"
        for line_number, line in enumerate(lines, start=1)
        if (
            not line
            or line != line.strip()
            or Path(line).name != line
            or "\\" in line
            or line in {".", ".."}
            or line.lower().endswith(".mgf")
            or line.endswith(PRED_SUFFIX)
        )
    ]
    if malformed:
        raise click.ClickException(
            f"Malformed expected-prediction manifest {manifest}; use one bare MGF stem per line: "
            + "; ".join(malformed)
        )

    duplicates = sorted(stem for stem, count in Counter(lines).items() if count > 1)
    if duplicates:
        raise click.ClickException(
            f"Duplicate stems in expected-prediction manifest {manifest}: {', '.join(duplicates)}"
        )
    return lines


def _load_prediction(pred_csv: Path, spectrum_count: int) -> pd.DataFrame:
    try:
        prediction = pd.read_csv(pred_csv)
    except (OSError, UnicodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise click.ClickException(f"Malformed prediction CSV {pred_csv}: {exc}") from exc

    missing_columns = sorted({"title", "sequence"} - set(prediction.columns))
    if missing_columns:
        raise click.ClickException(f"Malformed prediction CSV {pred_csv}: missing columns {', '.join(missing_columns)}")
    if len(prediction) != spectrum_count:
        raise click.ClickException(
            f"Wrong prediction cardinality for {pred_csv}: got {len(prediction)} rows, expected {spectrum_count}"
        )

    try:
        titles = pd.to_numeric(prediction["title"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise click.ClickException(f"Malformed prediction CSV {pred_csv}: title must be an integer") from exc
    if titles.isna().any() or not ((titles % 1) == 0).all():
        raise click.ClickException(f"Malformed prediction CSV {pred_csv}: title must be an integer")
    if sorted(titles.astype(int).tolist()) != list(range(spectrum_count)):
        raise click.ClickException(
            f"Malformed prediction CSV {pred_csv}: title values must contain each index "
            f"from 0 through {spectrum_count - 1} exactly once"
        )
    return prediction


def _load_complete_predictions(
    pred_dir: Path,
    mgf_dir: Path,
    manifest: Path,
) -> dict[Path, tuple[pd.DataFrame, list[int]]]:
    expected_stems = _load_expected_stems(manifest)
    expected_names = {f"{stem}{PRED_SUFFIX}" for stem in expected_stems}
    actual_names = {path.name for path in pred_dir.glob(f"*{PRED_SUFFIX}")}
    missing = sorted(expected_names - actual_names)
    unexpected = sorted(actual_names - expected_names)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing: {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected: {', '.join(unexpected)}")
        raise click.ClickException("Prediction files do not exactly match the manifest (" + "; ".join(details) + ")")

    predictions: dict[Path, tuple[pd.DataFrame, list[int]]] = {}
    for stem in expected_stems:
        mgf = mgf_dir / f"{stem}.mgf"
        if not mgf.is_file():
            raise click.ClickException(f"Manifest MGF is missing: {mgf}")
        try:
            spectrum_count, scan_order = _mgf_index(mgf)
        except (OSError, ValueError, IndexError) as exc:
            raise click.ClickException(f"Malformed manifest MGF {mgf}: {exc}") from exc
        if not spectrum_count:
            raise click.ClickException(f"Manifest MGF has no spectra: {mgf}")
        if len(scan_order) != spectrum_count:
            raise click.ClickException(
                f"Malformed manifest MGF {mgf}: got {len(scan_order)} TITLE records for {spectrum_count} spectra"
            )

        pred_csv = pred_dir / f"{stem}{PRED_SUFFIX}"
        prediction = _load_prediction(pred_csv, spectrum_count)
        predictions[pred_csv] = prediction, scan_order
    return predictions


def peptide_to_masses(peptide: str) -> list[float]:
    """Plain uppercase MSFragger peptide -> residue masses (I and L both 113.08406)."""
    return [AA_MASS[c] for c in peptide if c in AA_MASS]


def load_truth(psm_path: Path) -> dict[tuple[str, int], str]:
    """Map (file stem, scan) -> search peptide from a Philosopher ``psm.tsv``.

    ``Spectrum`` is ``<stem>.<scan>.<scan>.<charge>``; stems carry no dots, so the
    last three dot-fields are scan/scan/charge and the rest is the stem.
    """
    truth: dict[tuple[str, int], str] = {}
    for chunk in pd.read_csv(psm_path, sep="\t", usecols=["Spectrum", "Peptide"], dtype=str, chunksize=200_000):
        parts = chunk["Spectrum"].str.rsplit(".", n=3, expand=True)
        for stem, scan, pep in zip(parts[0], parts[2].astype(int), chunk["Peptide"], strict=True):
            truth.setdefault((stem, scan), pep)
    return truth


def _mgf_index(mgf_path: Path) -> tuple[int, list[int]]:
    """Read one MGF's spectrum count and real scan order in one pass."""
    spectrum_count = 0
    scan_order = []
    with mgf_path.open() as handle:
        for line in handle:
            if line.startswith("BEGIN IONS"):
                spectrum_count += 1
            elif line.startswith("TITLE="):
                scan_order.append(int(line.rstrip("\n").split(".")[-3]))
    return spectrum_count, scan_order


def score_file(
    pred_csv: Path,
    truth: dict[tuple[str, int], str],
    prediction: pd.DataFrame,
    scan_order: list[int],
) -> dict | None:
    """Score one validated RNoVA prediction CSV.

    Parameters
    ----------
    pred_csv : pathlib.Path
        Prediction path used to identify the source-file stem.
    truth : dict[tuple[str, int], str]
        Search identifications keyed by file stem and scan.
    prediction : pandas.DataFrame
        Prediction table already validated for schema, cardinality, and titles.
    scan_order : list[int]
        Real MGF scan numbers in prediction-title order.

    Returns
    -------
    dict or None
        Per-file metrics, or ``None`` when the file has no searchable identifications.
    """
    stem = pred_csv.name[: -len(PRED_SUFFIX)]
    scan_set = set(scan_order)
    ident = {scan: pep for (source_stem, scan), pep in truth.items() if source_stem == stem and scan in scan_set}
    if not ident:
        return None

    pred_by_scan: dict[int, str] = {}
    for title, seq in zip(prediction["title"], prediction["sequence"], strict=True):
        idx = int(title)
        if 0 <= idx < len(scan_order):
            pred_by_scan[scan_order[idx]] = seq if isinstance(seq, str) else ""

    pairs: list[tuple[list[float], list[float]]] = []
    n_pred = 0
    for scan, gt_pep in ident.items():
        seq = pred_by_scan.get(scan, "")
        if not seq:
            continue
        n_pred += 1
        pairs.append((peptide_to_masses(gt_pep), parse_rnova(seq)))

    res = score_pairs(pairs, denominator=len(ident))
    return {
        "file": stem,
        "n_ident": len(ident),
        "n_pred": n_pred,
        "coverage": n_pred / len(ident) if ident else 0.0,
        "aa_recall": res["aa_recall"] * 100,
        "aa_precision": res["aa_precision"] * 100,
        "pep_recall": res["pep_recall"] * 100,
        "correct_pep": res["correct_pep"],
    }


@app.command()
def main(
    pred_dir: Path = typer.Option(DEFAULT_PRED, help="Dir of *_rnova_denovo_seq.csv predictions."),
    mgf_dir: Path = typer.Option(DEFAULT_MGF, help="Dir of source MGFs (for scan mapping)."),
    psm: Path = typer.Option(DEFAULT_PSM, help="MSFragger/Philosopher psm.tsv (ground truth)."),
    manifest: Path | None = typer.Option(
        None,
        help=f"One expected MGF stem per line (default: <pred_dir>/{DEFAULT_MANIFEST_NAME}).",
    ),
    out: Path | None = typer.Option(None, help="Output CSV (default: <pred_dir>/rnova_hla_scores.csv)."),
) -> None:
    """Score an exact, predeclared set of RNoVA HLA predictions."""
    out = out or (pred_dir / "rnova_hla_scores.csv")
    manifest = manifest or (pred_dir / DEFAULT_MANIFEST_NAME)
    predictions = _load_complete_predictions(pred_dir, mgf_dir, manifest)

    typer.echo(f"validated {len(predictions)} complete prediction files from {manifest}")
    typer.echo(f"loading truth from {psm} ...")
    truth = load_truth(psm)
    typer.echo(f"  {len(truth)} identified spectra across all files")

    rows = []
    for pred_csv, (prediction, scan_order) in predictions.items():
        result = score_file(pred_csv, truth, prediction, scan_order)
        if result is None:
            continue
        rows.append(result)
        typer.echo(
            f"{result['file'][:55]:55s} ident={result['n_ident']:6d} cov={result['coverage'] * 100:5.1f}% "
            f"pep_recall={result['pep_recall']:5.2f}% aa_recall={result['aa_recall']:5.2f}%"
        )

    if not rows:
        typer.echo("No scorable prediction files found.", err=True)
        raise typer.Exit(1)

    df = pd.DataFrame(rows)
    n_ident = df["n_ident"].sum()
    n_correct = df["correct_pep"].sum()
    df.loc[len(df)] = {
        "file": "OVERALL",
        "n_ident": n_ident,
        "n_pred": df["n_pred"].sum(),
        "coverage": df["n_pred"].sum() / n_ident if n_ident else 0.0,
        "aa_recall": float("nan"),
        "aa_precision": float("nan"),
        "pep_recall": 100 * n_correct / n_ident if n_ident else 0.0,
        "correct_pep": n_correct,
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        dir=out.parent,
        prefix=f".{out.name}.",
        suffix=".tmp",
        delete=False,
    ) as staged:
        staged_path = Path(staged.name)
    try:
        df.to_csv(staged_path, index=False)
        os.replace(staged_path, out)
    finally:
        staged_path.unlink(missing_ok=True)
    typer.echo(
        f"\nOVERALL: {n_correct}/{n_ident} = {100 * n_correct / n_ident:.2f}% peptide recall "
        f"over {len(rows)} files\nWrote {out}"
    )


if __name__ == "__main__":
    app()
