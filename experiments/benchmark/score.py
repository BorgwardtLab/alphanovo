"""Score configured competitor predictions and reshape metrics to long format."""

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
from loguru import logger

from experiments.benchmark.registry import DatasetCell, ModelSpec
from experiments.benchmark.staging import temporary_sibling
from external_model_evals.reference_evidence import reference_repair_dependencies

LONG_COLS = ["model", "dataset", "species", "metric", "value"]

# Canonical metrics that every complete model/species result must provide.
# Values are the long-table names; keys are the concise names used in reports.
HEADLINE_METRICS = {
    "pep_recall": "test/mass_precision_recall_batched_pep_recall",
    "pep_precision": "test/mass_precision_recall_batched_pep_precision",
    "aa_recall": "test/mass_precision_recall_batched_aa_recall",
    "aa_precision": "test/mass_precision_recall_batched_aa_prec",
}


SEQ_KEY = "library/precursor_df/sequence"


def reference_repair_inputs(manifest: Path | None) -> list[dict[str, object]]:
    """Return the configured repair input paths."""
    if manifest is None:
        return []
    return [{"path": str(path.resolve())} for path in reference_repair_dependencies(manifest)]


def _visible_artifacts(directory: Path, pattern: str) -> list[Path]:
    return [path for path in directory.glob(pattern) if path.is_file() and not path.name.startswith(".")]


def _prediction_files(model: ModelSpec, pred_dir: Path) -> list[Path]:
    if model.kind == "alphanovo":
        return [path for path in pred_dir.glob("*/*_predictions.csv") if path.is_file()]
    extension = {"mztab": "mztab", "csv": "csv", "tsv": "tsv"}[model.output_format]
    return _visible_artifacts(pred_dir, f"*.{extension}")


def metrics_artifact_status(metrics_csv: Path) -> tuple[bool, str]:
    """Check that configured metrics contain per-species values."""
    if not metrics_csv.is_file():
        return False, f"missing metrics CSV: {metrics_csv}"
    try:
        frame = pd.read_csv(metrics_csv)
    except (OSError, ValueError) as error:
        return False, f"invalid metrics CSV {metrics_csv}: {error}"
    if frame.empty or len(frame.columns) < 2:
        return False, f"metrics CSV has no per-species values: {metrics_csv}"
    species = frame["name"] if "name" in frame else frame.iloc[:, 0]
    if species.isna().any() or species.duplicated().any():
        return False, f"metrics CSV has missing or duplicate species: {metrics_csv}"
    return True, f"metrics: {metrics_csv}"


def write_metrics_artifact(temporary_csv: Path, metrics_csv: Path) -> None:
    """Atomically install a complete metrics CSV."""
    assert temporary_csv.resolve() != metrics_csv.resolve(), "staging must not alias the metrics output"
    with temporary_csv.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary_csv, metrics_csv)


_SCALAR_WRAPPER = re.compile(r"(?:tensor|np\.(?:float|int)(?:16|32|64))\(\s*([-+]?(?:[0-9.eE+-]+|inf|nan))\s*\)")


def _coerce_float(raw: object) -> float | None:
    """Coerce a scalar metric value, including serialized tensor/NumPy scalars, to float."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    match = _SCALAR_WRAPPER.search(s)
    if match:
        s = match.group(1)
    try:
        return float(s)
    except ValueError:
        return None


def _parse_metric_dict(raw: str) -> dict[str, object]:
    """Parse metric scalars without executing their serialized expressions."""
    node = ast.parse(_SCALAR_WRAPPER.sub(r"\1", raw), mode="eval").body
    if not isinstance(node, ast.Dict):
        raise TypeError("Expected a metric dictionary")
    values = node.values  # noqa: PD011 -- ast.Dict stores its value nodes here.
    for index, value in enumerate(values):
        operand = value.operand if isinstance(value, ast.UnaryOp) else value
        if isinstance(operand, ast.Name) and operand.id in ("inf", "nan"):
            literal = ast.Constant(value=float(operand.id))
            if isinstance(value, ast.UnaryOp):
                value.operand = literal
            else:
                values[index] = literal
    return ast.literal_eval(node)


def _flatten_metric(metric: str, raw: object) -> dict[str, float]:
    """Flatten one metric cell into ``{flat_name: float}``.

    Composite metrics arrive as dict-valued cells from external_model_evals
    (e.g. ``{'pep_recall': tensor(0.43), ...}``) but pre-flattened
    (e.g. ``mass_precision_recall_pep_recall``) from AlphaNovo's Results.metrics.
    Flattening both with a ``_`` join puts them on identical metric names so
    the master table is apples-to-apples.

    Non-finite scalar values are normalized before safe literal parsing.
    When a cell looks like a dict (starts with ``{``) but cannot be parsed,
    the cell is dropped and a WARNING is emitted via loguru identifying the
    metric name and raw value so data loss is visible.

    Parameters
    ----------
    metric : str
        Column name of the metric (used as the key prefix and in warnings).
    raw : object
        Raw cell value from the metrics CSV.

    Returns
    -------
    dict[str, float]
        Mapping from flat metric name(s) to float value(s). Empty if the cell
        is malformed or yields no coercible floats.
    """
    s = str(raw).strip()
    if s.startswith("{"):
        try:
            parsed = _parse_metric_dict(s)
        except (TypeError, ValueError, SyntaxError):
            logger.warning(f"Dropping unparseable metric cell: metric={metric!r}, value={raw!r}")
            return {}
        out: dict[str, float] = {}
        for key, value in parsed.items():
            fval = _coerce_float(value)
            if fval is not None:
                out[f"{metric}_{key}"] = fval
        return out
    fval = _coerce_float(raw)
    return {metric: fval} if fval is not None else {}


def score_competitor(
    model: ModelSpec,
    cell: DatasetCell,
    pred_dir: Path,
    out_csv: Path,
    *,
    force: bool = False,
) -> None:
    """Score configured competitor predictions and write per-species metrics.

    Existing results are reused unless explicitly forced.
    Rebuild after changing inputs.

    Parameters
    ----------
    model : ModelSpec
        Model specification with score_sub indicating which scoring subcommand to use.
    cell : DatasetCell
        Dataset cell defining MGF directory for scoring.
    pred_dir : pathlib.Path
        Directory containing staged predictions.
    out_csv : pathlib.Path
        Path where scored metrics CSV will be written.
    force : bool, optional
        Explicitly rebuild an existing artifact, by default False.

    Raises
    ------
    ValueError
        If the checkpoint is not applicable to the cell or ``score_sub`` is
        missing.
    RuntimeError
        If scoring does not produce a CSV.
    """
    if not model.applies_to(cell.key):
        raise ValueError(f"{model.name} is not applicable to {cell.key}")
    if model.score_sub is None:
        raise ValueError(f"{model.name} has no score_sub")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not force:
        reusable, reason = metrics_artifact_status(out_csv)
        if reusable:
            logger.info("Reusing {} ({})", out_csv, reason)
            return
        logger.info("Rescoring {}: {}", out_csv, reason)

    temporary_csv = temporary_sibling(out_csv, suffix=".tmp.csv")
    temporary_csv.unlink()
    cmd = [
        sys.executable,
        "-m",
        "external_model_evals",
        model.score_sub,
        str(pred_dir),
        "--mgf-dir",
        str(cell.mgf_dir),
        "--output",
        str(temporary_csv),
    ]
    for option, value in (
        ("--hdf-dir", cell.hdf_dir),
        ("--reference-repair", cell.reference_repair),
        ("--instanovo-column", (model.prediction_column or None) if model.score_sub == "instanovo" else None),
    ):
        if value is not None:
            cmd += [option, str(value)]
    try:
        subprocess.run(cmd, check=True)  # noqa: S603
        if not temporary_csv.is_file():
            raise RuntimeError(f"scorer did not produce metrics CSV: {temporary_csv}")
        write_metrics_artifact(temporary_csv, out_csv)
    finally:
        temporary_csv.unlink(missing_ok=True)
    logger.info("Saved {}", out_csv)


def to_long(metrics_csv: Path, model: ModelSpec, cell: DatasetCell) -> pd.DataFrame:
    """Reshape a per-model metrics CSV into the unified long table.

    Handles both the AlphaNovo Results.metrics CSV (one row per species,
    a "name" column) and the external_model_evals output (one row per species).

    Parameters
    ----------
    metrics_csv : Path
        Path to metrics CSV file.
    model : ModelSpec
        Model specification providing model name.
    cell : DatasetCell
        Dataset cell providing the dataset key.

    Returns
    -------
    pd.DataFrame
        Long-format metrics with columns ["model", "dataset", "species", "metric",
        "value"].
    """
    df = pd.read_csv(metrics_csv)
    species_col = "name" if "name" in df.columns else df.columns[0]
    skip = {species_col, "runtime", "timestamp", "Unnamed: 0"}
    metric_cols = [c for c in df.columns if c not in skip]
    rows: list[dict[str, object]] = []
    for record in df.to_dict("records"):
        species = record[species_col]
        for metric in metric_cols:
            for flat_name, flat_value in _flatten_metric(metric, record[metric]).items():
                rows.append(
                    {
                        "model": model.name,
                        "dataset": cell.key,
                        "species": species,
                        "metric": flat_name,
                        "value": flat_value,
                    }
                )
    return pd.DataFrame(rows, columns=LONG_COLS)
