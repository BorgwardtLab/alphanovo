"""Score competitor predictions with provenance and reshape metrics to long format."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import tempfile
from dataclasses import asdict
from functools import cache
from pathlib import Path

import h5py
import pandas as pd
from loguru import logger

from alphanovo.tokenizers import Alphabet
from experiments.benchmark.registry import DatasetCell, ModelSpec
from experiments.benchmark.staging import normalize_species, temporary_sibling
from external_model_evals._common import (
    FDR_METRIC_NAME,
    published_metric_names,
    publishes_fdr,
)
from external_model_evals.eval_rnova_predictions import CONFIDENCE_POLICY as RNOVA_CONFIDENCE_POLICY
from external_model_evals.peptide import prediction_modification_masses

LONG_COLS = ["model", "dataset", "species", "metric", "value"]

# Canonical metrics that every publishable model/species result must provide.
# Values are the long-table names; keys are the concise names used in reports.
HEADLINE_METRICS = {
    "pep_recall": "test/mass_precision_recall_batched_pep_recall",
    "pep_precision": "test/mass_precision_recall_batched_pep_precision",
    "aa_recall": "test/mass_precision_recall_batched_aa_recall",
    "aa_precision": "test/mass_precision_recall_batched_aa_prec",
    "fdr_recall": "test/mass_recall_at_fdr_recall",
}


def published_headline_metrics(model: ModelSpec) -> dict[str, str]:
    """Return required flattened headline metrics for one model.

    Parameters
    ----------
    model : ModelSpec
        Registered model and its scoring adapter.

    Returns
    -------
    dict[str, str]
        Concise report names mapped to flattened scorer metric names.
    """
    if publishes_fdr(model_name=model.name, score_sub=model.score_sub):
        return HEADLINE_METRICS
    return {name: metric for name, metric in HEADLINE_METRICS.items() if name != "fdr_recall"}


SEQ_KEY = "library/precursor_df/sequence"
METRICS_PROVENANCE_SCHEMA_VERSION = 3
SCORING_SCHEMA_VERSION = "benchmark-metrics-v3"


@cache
def scoring_implementation_identity() -> str:
    """Fingerprint the code and local ontology used to interpret saved peptides.

    Returns
    -------
    str
        SHA-256 of the parser, adapters, token conversion and metric sources,
        including the local named-modification masses.
    """
    root = Path(__file__).resolve().parents[2]
    paths = (
        "experiments/benchmark/aggregate_suite.py",
        "experiments/benchmark/bootstrap_metrics.py",
        "experiments/benchmark/export_psm.py",
        "experiments/benchmark/score.py",
        "experiments/benchmark/score_alphanovo_subset.py",
        "experiments/benchmark/score_cell.py",
        "external_model_evals/peptide.py",
        "external_model_evals/_common.py",
        "external_model_evals/external_model_helpers.py",
        "external_model_evals/eval_casanovo_predictions.py",
        "external_model_evals/eval_instanovo_predictions.py",
        "external_model_evals/eval_piprimenovo_predictions.py",
        "external_model_evals/eval_rnova_predictions.py",
        "alphanovo/utils/converters/modification_parser.py",
        "alphanovo/tokenizers/tokenizers.py",
        "alphanovo/tokenizers/converters.py",
        "alphanovo/utils/metrics.py",
    )
    digest = hashlib.sha256()
    for relative in paths:
        digest.update(relative.encode())
        digest.update((root / relative).read_bytes())
    digest.update(json.dumps(prediction_modification_masses(), sort_keys=True).encode())
    return digest.hexdigest()


def metrics_provenance_path(metrics_csv: Path) -> Path:
    """Return the provenance-sidecar path for a scored metrics CSV.

    Parameters
    ----------
    metrics_csv : pathlib.Path
        Scored metrics artifact.

    Returns
    -------
    pathlib.Path
        Sidecar path ending in ``.provenance.json``.
    """
    return Path(f"{metrics_csv}.provenance.json")


def _file_version(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@cache
def _sha256_snapshot(path: Path, _version: tuple[int, int, int, int, int]) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Provenance re-hashes every prediction and MGF on each run: 19.6 GB for the
# registered cells, 5 min of an aggregate that otherwise only reads CSVs. The
# inputs are immutable artifacts, so the digest is cached on disk under the
# identity the in-process cache already trusts (device, inode, size, mtime,
# ctime). Any change to that identity recomputes.
HASH_CACHE_ENV = "BENCHMARK_HASH_CACHE"


@cache
def _hash_cache_connection() -> sqlite3.Connection | None:
    location = os.environ.get(HASH_CACHE_ENV)
    if not location:
        return None
    path = Path(location)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30.0, isolation_level=None)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS file_digest ("
        "path TEXT PRIMARY KEY, device INTEGER, inode INTEGER, size INTEGER, "
        "mtime_ns INTEGER, ctime_ns INTEGER, sha256 TEXT)"
    )
    return connection


def _cached_digest(path: Path, version: tuple[int, int, int, int, int]) -> str | None:
    connection = _hash_cache_connection()
    if connection is None:
        return None
    row = connection.execute(
        "SELECT device, inode, size, mtime_ns, ctime_ns, sha256 FROM file_digest WHERE path = ?",
        (str(path.resolve()),),
    ).fetchone()
    if row is None:
        return None
    return str(row[5]) if tuple(row[:5]) == version else None


def _store_digest(path: Path, version: tuple[int, int, int, int, int], digest: str) -> None:
    connection = _hash_cache_connection()
    if connection is None:
        return
    connection.execute(
        "INSERT INTO file_digest (path, device, inode, size, mtime_ns, ctime_ns, sha256) "
        "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(path) DO UPDATE SET "
        "device=excluded.device, inode=excluded.inode, size=excluded.size, "
        "mtime_ns=excluded.mtime_ns, ctime_ns=excluded.ctime_ns, sha256=excluded.sha256",
        (str(path.resolve()), *version, digest),
    )


def _sha256(path: Path) -> str:
    while True:
        before = _file_version(path)
        digest = _cached_digest(path, before) or _sha256_snapshot(path, before)
        if _file_version(path) == before:
            _store_digest(path, before, digest)
            return digest


def _file_manifest(paths: list[Path], root: Path) -> list[dict[str, object]]:
    return [
        {
            "path": path.relative_to(root).as_posix(),
            "size": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in sorted(paths)
    ]


def _visible_artifacts(directory: Path, pattern: str) -> list[Path]:
    """List regular, non-hidden artifacts matching one directory-local pattern."""
    return [path for path in directory.glob(pattern) if path.is_file() and not path.name.startswith(".")]


def _prediction_files(model: ModelSpec, pred_dir: Path) -> list[Path]:
    if not pred_dir.is_dir():
        return []
    if model.kind == "alphanovo":
        return [
            path
            for path in pred_dir.glob("*/*.csv")
            if path.is_file()
            and path.name.endswith(("_metrics.csv", "_predictions.csv"))
            and not any(part.startswith(".") for part in path.relative_to(pred_dir).parts)
        ]
    extension = {"mztab": "mztab", "csv": "csv", "tsv": "tsv"}[model.output_format]
    return _visible_artifacts(pred_dir, f"*.{extension}")


def _json_safe(value: object) -> object:
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return value


@cache
def scoring_alphabet_identity() -> str:
    """Fingerprint the token semantics every scored metric depends on.

    Peptide matching resolves tokens through the alphabet's mass table, its
    mass-equivalence classes, its modified-to-unmodified mapping, and its
    single-character encoding. A change to any of them silently changes what
    counts as a correct peptide, so metrics artifacts must be invalidated when
    it happens: input bytes alone cannot detect it.

    Returns
    -------
    str
        SHA-256 over the canonical alphabet maps.

    Example
    -------
    >>> from experiments.benchmark.score import scoring_alphabet_identity
    >>> len(scoring_alphabet_identity())
    64
    """
    alphabet = Alphabet()
    payload = {
        "tokens": list(alphabet.tokens),
        "idx_to_mass": sorted((int(idx), float(mass)) for idx, mass in alphabet.idx_to_mass.items()),
        "mass_equivalences_idx": sorted(
            (int(key), int(value)) for key, value in alphabet.mass_equivalences_idx.items()
        ),
        "mod_to_unmod_idx": sorted((int(key), int(value)) for key, value in alphabet.mod_to_unmod_idx.items()),
        "idx_to_single_char": sorted((int(idx), char) for idx, char in alphabet.idx_to_single_char.items()),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _model_provenance(model: ModelSpec, cell: DatasetCell) -> object:
    payload = asdict(model)
    payload.pop("checkpoint_overrides")
    payload.pop("source_root_overrides")
    payload.pop("source_revision_overrides")
    payload.pop("alphabet_contract_overrides")
    payload.pop("multi_objective_cells")
    payload["checkpoint"] = model.checkpoint_for(cell.key)
    if model.kind == "alphanovo":
        payload["source_root"] = model.source_root_for(cell.key)
        payload["source_revision"] = model.source_revision_for(cell.key)
        contract = model.alphabet_contract_for(cell.key)
        if contract is None:
            raise ValueError(f"{model.name}/{cell.key} requires a saved alphabet contract")
        payload["alphabet_contract"] = contract
        payload["alphabet_contract_sha256"] = _sha256(Path(contract))
        payload["multi_objective"] = model.uses_multi_objective_for(cell.key)
    return _json_safe(payload)


def metrics_inputs(
    model: ModelSpec,
    cell: DatasetCell,
    pred_dir: Path,
    *,
    accept_malformed_pyroglu: bool | None = None,
) -> dict[str, object]:
    """Fingerprint the complete inputs to one scored metrics artifact.

    Parameters
    ----------
    model : ModelSpec
        Current model and scoring configuration.
    cell : DatasetCell
        Current dataset-cell configuration.
    pred_dir : pathlib.Path
        Prediction artifact directory.
    accept_malformed_pyroglu : bool or None, optional
        Explicit competitor parsing policy. When omitted, derive it from the
        cell's HDF-to-MGF cardinality.

    Returns
    -------
    dict[str, object]
        JSON-compatible scoring provenance.
    """
    if model.kind == "alphanovo":
        accept_malformed_pyroglu = None
    elif accept_malformed_pyroglu is None:
        accept_malformed_pyroglu = hdf_keeps_all_spectra(cell)
    mgf_dir = Path(cell.mgf_dir)
    prediction_root = Path(pred_dir)
    mgfs = _visible_artifacts(mgf_dir, "*.mgf")
    hdf_dir = Path(cell.hdf_dir) if cell.hdf_dir is not None else None
    hdfs = _visible_artifacts(hdf_dir, "*.hdf") if hdf_dir is not None else []
    return {
        "schema_version": METRICS_PROVENANCE_SCHEMA_VERSION,
        "scoring_schema_version": SCORING_SCHEMA_VERSION,
        "scoring_alphabet_sha256": scoring_alphabet_identity(),
        "scoring_implementation_sha256": scoring_implementation_identity(),
        "scoring_metric_names": sorted(published_metric_names(model_name=model.name, score_sub=model.score_sub)),
        "model": _model_provenance(model, cell),
        "cell": _json_safe(asdict(cell)),
        "scoring": {
            "subcommand": model.score_sub,
            "prediction_column": model.prediction_column,
            "confidence_policy": RNOVA_CONFIDENCE_POLICY if model.score_sub == "rnova" else None,
            "accept_malformed_pyroglu": accept_malformed_pyroglu,
        },
        "prediction_root": str(prediction_root.resolve()),
        "prediction_files": _file_manifest(_prediction_files(model, prediction_root), prediction_root),
        "target_mgf_root": str(mgf_dir.resolve()),
        "target_mgfs": _file_manifest(mgfs, mgf_dir),
        "target_hdf_root": str(hdf_dir.resolve()) if hdf_dir is not None else None,
        "target_hdfs": _file_manifest(hdfs, hdf_dir) if hdf_dir is not None else [],
    }


def _metrics_identity(metrics_csv: Path, *, byte_source: Path | None = None) -> dict[str, object]:
    source = metrics_csv if byte_source is None else byte_source
    return {
        "path": str(metrics_csv.resolve()),
        "size": source.stat().st_size,
        "sha256": _sha256(source),
    }


def metrics_artifact_status(
    metrics_csv: Path,
    model: ModelSpec,
    cell: DatasetCell,
    pred_dir: Path,
    *,
    inputs: dict[str, object] | None = None,
) -> tuple[bool, str]:
    """Validate metrics against their complete scoring provenance.

    Parameters
    ----------
    metrics_csv : pathlib.Path
        Scored metrics artifact.
    model : ModelSpec
        Current model scoring configuration.
    cell : DatasetCell
        Current dataset-cell scoring configuration.
    pred_dir : pathlib.Path
        Current prediction directory.
    inputs : dict[str, object], optional
        Current input fingerprint when the caller already computed it.

    Returns
    -------
    tuple[bool, str]
        Whether the CSV and sidecar match, plus a concise diagnostic.
    """
    sidecar = metrics_provenance_path(metrics_csv)
    reason = None
    if not metrics_csv.is_file():
        reason = f"missing metrics CSV: {metrics_csv}"
    elif not sidecar.is_file():
        reason = f"missing provenance sidecar: {sidecar}"
    else:
        try:
            recorded = json.loads(sidecar.read_text())
        except (json.JSONDecodeError, OSError, UnicodeError) as error:
            reason = f"invalid provenance sidecar {sidecar}: {error}"
        else:
            if not isinstance(recorded, dict):
                reason = f"invalid provenance sidecar {sidecar}: expected a JSON object"
            else:
                try:
                    current_inputs = metrics_inputs(model, cell, pred_dir) if inputs is None else inputs
                    expected = {
                        **current_inputs,
                        "metrics_csv": _metrics_identity(metrics_csv),
                    }
                except OSError as error:
                    reason = f"cannot fingerprint current scoring inputs: {error}"
                else:
                    if recorded != expected:
                        reason = f"stale provenance: {sidecar}"
    if reason is not None:
        return False, reason
    return True, f"matching provenance: {sidecar}"


def publish_metrics_artifact(
    temporary_csv: Path,
    metrics_csv: Path,
    inputs: dict[str, object],
) -> None:
    """Atomically publish one metrics CSV and its provenance sidecar.

    Parameters
    ----------
    temporary_csv : pathlib.Path
        Complete staged CSV whose bytes will become the final artifact.
    metrics_csv : pathlib.Path
        Final CSV destination.
    inputs : dict[str, object]
        Previously validated scoring provenance.
    """
    with temporary_csv.open("rb") as handle:
        os.fsync(handle.fileno())
    sidecar = metrics_provenance_path(metrics_csv)
    payload = {
        **inputs,
        "metrics_csv": _metrics_identity(metrics_csv, byte_source=temporary_csv),
    }
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{sidecar.name}.", suffix=".tmp", dir=sidecar.parent)
    temporary_sidecar = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_csv, metrics_csv)
        os.replace(temporary_sidecar, sidecar)
    finally:
        temporary_csv.unlink(missing_ok=True)
        temporary_sidecar.unlink(missing_ok=True)


@cache
def hdf_keeps_all_spectra(cell: DatasetCell) -> bool:
    """Whether competitor parsing must retain known malformed pyro-Glu rows.

    AlphaNovo scores the HDF while competitors read the MGF. The evaluator
    aligns every competitor to the exact HDF row subset after parsing. This
    count check controls only the parser's malformed-pyro-Glu opt-in:

    * Equal HDF and MGF counts mean the HDF retained every raw spectrum, so the
      parser must accept the known malformed encodings before alignment.
    * A shorter HDF uses strict parsing first. Exact key-based alignment then
      removes any additional MGF rows that the historical HDF conversion
      rejected for parser or spectrum-validation reasons.

    Parameters
    ----------
    cell : DatasetCell
        The cell being scored; ``cell.hdf_dir`` is AlphaNovo's HDF source.

    Returns
    -------
    bool
        True only if every species' HDF row count equals its MGF spectrum count.
    """
    if cell.hdf_dir is None:
        return False
    hdf_dir, mgf_dir = Path(cell.hdf_dir), Path(cell.mgf_dir)
    if not hdf_dir.is_dir():
        raise FileNotFoundError(f"Cell {cell.key!r} hdf_dir is configured but missing: {hdf_dir}")
    hdfs = {normalize_species(p.stem): p for p in hdf_dir.glob("*.hdf")}
    mgfs = {normalize_species(p.stem): p for p in mgf_dir.glob("*.mgf")}
    common = hdfs.keys() & mgfs.keys()
    if not common:
        return False
    # An MGF species with no matching HDF was never scored via HDF, so we cannot
    # claim the HDF kept its spectra — treat that as a shortfall (strict), never
    # crediting competitors on a species AlphaNovo's HDF never covered.
    if mgfs.keys() - hdfs.keys():
        return False
    # Scan the smallest MGFs first so a deleaked cell (every species HDF < MGF)
    # short-circuits on a cheap file instead of counting a millions-of-spectra
    # one like Bacillus.
    for species in sorted(common, key=lambda s: mgfs[s].stat().st_size):
        with h5py.File(hdfs[species], "r") as handle:
            n_hdf = handle[SEQ_KEY].shape[0]
        with mgfs[species].open() as handle:
            n_mgf = sum(1 for line in handle if line.startswith("BEGIN IONS"))
        if n_hdf != n_mgf:
            return False
    return True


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
    """Score competitor predictions and publish provenance-attested metrics.

    A matching CSV/sidecar pair is reused. Missing or stale provenance causes a
    rescore into a temporary CSV; the CSV and sidecar are then replaced so an
    aggregator can never accept a mixed old/new pair.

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
        Skip the reuse check because the caller has already established that
        the artifact is stale, by default False.

    Raises
    ------
    ValueError
        If the checkpoint is not applicable to the cell or ``score_sub`` is
        missing.
    RuntimeError
        If scoring does not produce a CSV or inputs change during scoring.
    """
    if not model.applies_to(cell.key):
        raise ValueError(f"{model.name} is not applicable to {cell.key}")
    if model.score_sub is None:
        raise ValueError(f"{model.name} has no score_sub")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    accept_malformed_pyroglu = hdf_keeps_all_spectra(cell)
    inputs = metrics_inputs(
        model,
        cell,
        pred_dir,
        accept_malformed_pyroglu=accept_malformed_pyroglu,
    )
    if not force:
        reusable, reason = metrics_artifact_status(
            out_csv,
            model,
            cell,
            pred_dir,
            inputs=inputs,
        )
        if reusable:
            logger.info("Reusing {} ({})", out_csv, reason)
            return
        logger.info("Rescoring {}: {}", out_csv, reason)

    temporary_csv = temporary_sibling(out_csv, suffix=".tmp.csv")
    temporary_csv.unlink()
    cmd = [
        "uv",
        "run",
        "python",
        "-m",
        "external_model_evals",
        model.score_sub,
        str(pred_dir),
        "--mgf-dir",
        str(cell.mgf_dir),
        "--output",
        str(temporary_csv),
    ]
    if cell.hdf_dir is not None:
        cmd += ["--hdf-dir", str(cell.hdf_dir)]
    if model.score_sub == "instanovo" and model.prediction_column:
        cmd += ["--instanovo-column", model.prediction_column]
    if accept_malformed_pyroglu:
        cmd.append("--accept-malformed-pyroglu")
    try:
        subprocess.run(cmd, check=True)  # noqa: S603
        if not temporary_csv.is_file():
            raise RuntimeError(f"scorer did not produce metrics CSV: {temporary_csv}")
        current_inputs = metrics_inputs(
            model,
            cell,
            pred_dir,
            accept_malformed_pyroglu=accept_malformed_pyroglu,
        )
        if current_inputs != inputs:
            raise RuntimeError(f"scoring inputs changed while producing {out_csv}; refusing to publish stale metrics")
        publish_metrics_artifact(temporary_csv, out_csv, inputs)
    finally:
        temporary_csv.unlink(missing_ok=True)
    logger.info("Published {} and {}", out_csv, metrics_provenance_path(out_csv))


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
            if metric == FDR_METRIC_NAME and not publishes_fdr(
                model_name=model.name,
                score_sub=model.score_sub,
            ):
                continue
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
