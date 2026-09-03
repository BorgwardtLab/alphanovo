"""Export per-PSM ``(species, is_correct, score)`` tables for the PR curves.

The peptide-level bar charts only need one number per species, but a
precision-recall curve needs every PSM's correctness and confidence so the
confidence threshold can be swept.

Correctness always comes from the same matching logic that produced the master
table — ``external_model_evals`` for competitors, and the identical
``Alphabet`` mass-equivalent decode for AlphaNovo — so the curves cannot drift
away from the bars they sit next to.

Explicit invocations always rebuild via sibling temporary files. Completion
sidecars bind the published CSV to every prediction, scoring input, and the
effective AlphaNovo alphabet; consumers reject missing or stale provenance.
"""

import ast
import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
import typer
from loguru import logger

from alphanovo.tokenizers.tokenizers import Alphabet
from alphanovo.utils.metrics import mass_peptide_match
from experiments.benchmark.registry import DatasetCell, ModelSpec, load_datasets, load_models
from experiments.benchmark.score import hdf_keeps_all_spectra, metrics_inputs
from experiments.benchmark.score_alphanovo_subset import load_alphabet_contract
from experiments.benchmark.staging import bench_root, normalize_species, prediction_dir

CFG = Path("experiments/benchmark/config")

PSM_COLS = ["species", "is_correct", "score"]
#: Column set for a model with no peptide-level confidence. It cannot be swept to an FDR
#: threshold, so it carries no PR curve, but ``emitted`` still names the precision
#: denominator per spectrum, which is all an interval estimate needs.
PSM_CORRECTNESS_COLS = ["species", "is_correct", "emitted"]
#: ``observed`` sweeps; ``correctness_only`` cannot be curved but is still resampleable;
#: ``unsweepable`` has no artifact at all and predates the correctness export.
PSM_STATUSES = frozenset({"observed", "correctness_only", "unsweepable"})
PSM_STATUSES_WITH_ARTIFACT = frozenset({"observed", "correctness_only"})
PSM_PROVENANCE_SCHEMA_VERSION = 1

_EXT = {"mztab": ".mztab", "csv": ".csv", "tsv": ".tsv"}


@dataclass(frozen=True)
class _PsmStatusPayload:
    status: str
    detail: str
    inputs: dict[str, object]
    out_csv: Path | None


@dataclass(frozen=True)
class _PsmStatusContext:
    sidecar: Path
    out_csv: Path
    model: ModelSpec
    cell: DatasetCell
    pred_dir: Path


def psm_path(root: Path, model: str, cell: str) -> Path:
    """Location of the per-PSM export for one (model, cell) pair."""
    return root / "psm" / f"{model}_{cell}.csv"


def psm_status_path(root: Path, model: str, cell: str) -> Path:
    """Location of the export-status sidecar for one model and dataset cell."""
    return root / "psm" / f"{model}_{cell}.status.json"


def _sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_identity(path: Path, *, byte_source: Path | None = None) -> dict[str, object]:
    """Describe a file by its resolved path, size, and content digest."""
    source = path if byte_source is None else byte_source
    return {
        "path": str(path.resolve()),
        "size": source.stat().st_size,
        "sha256": _sha256(source),
    }


def _alphabet_identity(model: ModelSpec, cell: DatasetCell) -> dict[str, object] | None:
    """Fingerprint the exact AlphaNovo alphabet used to decode token IDs."""
    if model.kind != "alphanovo":
        return None
    contract = model.alphabet_contract_for(cell.key)
    contract_path = None if contract is None else Path(contract)
    alphabet = Alphabet() if contract_path is None else load_alphabet_contract(contract_path)
    effective_contract = {
        "tokens": alphabet.tokens,
        "tok_to_idx": alphabet.tok_to_idx,
        "idx_to_mass": {str(index): float(mass) for index, mass in sorted(alphabet.idx_to_mass.items())},
    }
    encoded = json.dumps(effective_contract, sort_keys=True, separators=(",", ":")).encode()
    return {
        "contract_file": None if contract_path is None else _file_identity(contract_path),
        "effective_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def psm_inputs(model: ModelSpec, cell: DatasetCell, pred_dir: Path) -> dict[str, object]:
    """Fingerprint every input that determines a per-PSM export.

    Parameters
    ----------
    model : ModelSpec
        Model and scoring configuration.
    cell : DatasetCell
        Dataset cell and target MGF configuration.
    pred_dir : Path
        Directory containing the prediction artifacts.

    Returns
    -------
    dict[str, object]
        JSON-compatible provenance, including prediction and alphabet hashes.
    """
    return {
        "scoring_inputs": metrics_inputs(model, cell, pred_dir),
        "alphabet": _alphabet_identity(model, cell),
    }


def _write_status_payload(
    root: Path,
    model: ModelSpec,
    cell: DatasetCell,
    status_payload: _PsmStatusPayload,
) -> None:
    path = psm_status_path(root, model.name, cell.key)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": PSM_PROVENANCE_SCHEMA_VERSION,
        "status": status_payload.status,
        "model": model.name,
        "cell": cell.key,
        "detail": status_payload.detail,
        "inputs": status_payload.inputs,
        "artifact": None if status_payload.out_csv is None else _file_identity(status_payload.out_csv),
    }
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_status(  # noqa: PLR0913 - Compatibility boundary for scalar status fields.
    root: Path,
    model: ModelSpec,
    cell: DatasetCell,
    status: str,
    detail: str,
    inputs: dict[str, object],
    out_csv: Path | None,
) -> None:
    _write_status_payload(
        root,
        model,
        cell,
        _PsmStatusPayload(status=status, detail=detail, inputs=inputs, out_csv=out_csv),
    )


def _status_metadata_error(payload: dict[str, object], context: _PsmStatusContext) -> str | None:
    sidecar = context.sidecar
    status = payload.get("status")
    if payload.get("schema_version") != PSM_PROVENANCE_SCHEMA_VERSION:
        return f"invalid provenance schema: {sidecar}"
    if payload.get("model") != context.model.name or payload.get("cell") != context.cell.key:
        return f"provenance model/cell mismatch: {sidecar}"
    if status not in PSM_STATUSES:
        return f"invalid export status {status!r}: {sidecar}"
    if payload.get("inputs") != psm_inputs(context.model, context.cell, context.pred_dir):
        return f"stale input provenance: {sidecar}"
    return None


def _status_artifact_error(payload: dict[str, object], context: _PsmStatusContext) -> str | None:
    status = payload.get("status")
    if status in PSM_STATUSES_WITH_ARTIFACT and not context.out_csv.is_file():
        return f"missing PSM export: {context.out_csv}"
    if status in PSM_STATUSES_WITH_ARTIFACT and payload.get("artifact") != _file_identity(context.out_csv):
        return f"stale PSM artifact provenance: {context.sidecar}"
    if status == "unsweepable" and (context.out_csv.exists() or payload.get("artifact") is not None):
        return f"unsweepable status has a PSM artifact: {context.sidecar}"
    return None


def psm_artifact_status(
    root: Path,
    model: ModelSpec,
    cell: DatasetCell,
    pred_dir: Path,
) -> tuple[bool, str]:
    """Validate a PSM export status against current inputs and output bytes.

    Parameters
    ----------
    root : Path
        Benchmark suite root.
    model : ModelSpec
        Current model configuration.
    cell : DatasetCell
        Current dataset-cell configuration.
    pred_dir : Path
        Current prediction directory.

    Returns
    -------
    tuple[bool, str]
        Whether the CSV and sidecar are current, plus a diagnostic.
    """
    context = _PsmStatusContext(
        sidecar=psm_status_path(root, model.name, cell.key),
        out_csv=psm_path(root, model.name, cell.key),
        model=model,
        cell=cell,
        pred_dir=pred_dir,
    )
    if not context.sidecar.is_file():
        return False, f"missing provenance sidecar: {context.sidecar}"
    try:
        payload = json.loads(context.sidecar.read_text())
        if not isinstance(payload, dict):
            return False, f"invalid provenance sidecar object: {context.sidecar}"
        error = _status_metadata_error(payload, context)
        if error is None:
            error = _status_artifact_error(payload, context)
    except (json.JSONDecodeError, KeyError, OSError, TypeError, ValueError) as caught:
        return False, f"invalid provenance sidecar {context.sidecar}: {caught}"
    if error is not None:
        return False, error
    return True, f"{payload.get('status')}: {payload.get('detail', '')}"


def _write_psm(frame: pd.DataFrame, path: Path, columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            frame[columns or PSM_COLS].to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def publish_psm_frame(
    model: ModelSpec,
    cell: DatasetCell,
    root: Path,
    frame: pd.DataFrame,
    inputs: dict[str, object],
) -> Path | None:
    """Publish one prepared per-PSM table with its status sidecar.

    Shared by the per-model exporter and the one-pass cell scorer so both write
    the same artifact through the same atomic path.

    Parameters
    ----------
    model, cell : ModelSpec, DatasetCell
        Registered pair the table belongs to.
    root : Path
        Suite root receiving ``psm/<Model>_<cell>.csv``.
    frame : pandas.DataFrame
        Per-PSM rows carrying at least ``species`` and ``is_correct``.
    inputs : dict
        Provenance recorded on the sidecar, from :func:`psm_inputs`.

    Returns
    -------
    Path or None
        The published CSV. A model with no peptide-level confidence still publishes, as a
        ``correctness_only`` table, because per-spectrum correctness is enough to resample
        even though it is not enough to sweep. None only when the frame carries neither a
        score nor an ``emitted`` mask, which leaves no way to name the precision denominator.
    """
    assert "species" in frame.columns
    assert "is_correct" in frame.columns

    out_csv = psm_path(root, model.name, cell.key)
    published = frame.assign(species=frame["species"].map(normalize_species))
    if "score" not in frame.columns:
        if "emitted" not in frame.columns:
            logger.warning(
                f"{model.name}: no peptide-level confidence and no emitted mask, so neither a PR "
                f"curve nor an interval is possible. Skipping rather than inventing an aggregation."
            )
            out_csv.unlink(missing_ok=True)
            _write_status(root, model, cell, "unsweepable", "no peptide-level confidence", inputs, None)
            return None
        # No PR curve: a sweep needs a confidence to rank by, and inventing one from
        # per-token scores would be an aggregation the scorer deliberately refuses. The
        # whiskers need no ranking though -- only which spectra were answered and which of
        # those were right -- so the table is still worth publishing.
        logger.warning(
            f"{model.name}: no peptide-level confidence, so no PR curve is possible. "
            f"Publishing per-spectrum correctness so interval estimation still has a denominator."
        )
        _write_psm(published, out_csv, PSM_CORRECTNESS_COLS)
        _write_status(
            root,
            model,
            cell,
            "correctness_only",
            "no peptide-level confidence; per-spectrum correctness exported for interval estimation",
            inputs,
            out_csv,
        )
        return out_csv

    _write_psm(published, out_csv)
    _write_status(root, model, cell, "observed", "per-PSM confidence export written", inputs, out_csv)
    return out_csv


def _token_masses(alphabet: Alphabet, tokens: list[int]) -> list[float]:
    """Decode a token-index list to amino-acid masses."""
    tensor = torch.tensor(tokens, dtype=torch.long)
    processed = alphabet.remove_special_tokens(tensor)
    return [alphabet.idx_to_mass[int(idx.item())] for idx in processed]


def export_alphanovo(pred_dir: Path, out_csv: Path, alphabet: Alphabet | None = None) -> None:
    """Build the per-PSM table for AlphaNovo's own prediction CSVs.

    AlphaNovo writes ``truth`` and ``peptide_prediction`` as token-index lists
    plus a ``score``, so correctness is recomputed here with the same NOVOR
    mass-matching primitive as the headline peptide metric.

    Only the best beam is kept. Inference emits one row per beam, so counting
    every row would inflate the PSM count ``n_beams``-fold and average
    correctness over runner-up beams that the metrics never scored.

    Parameters
    ----------
    pred_dir : Path
        Directory holding one subdirectory per species.
    out_csv : Path
        Destination CSV with columns ``species``, ``is_correct``, and ``score``.
    alphabet : alphanovo.tokenizers.Alphabet, optional
        Ordered alphabet that encoded the saved token IDs. Defaults to the
        historical AlphaNovo alphabet.
    """
    alphabet = Alphabet() if alphabet is None else alphabet
    rows: list[pd.DataFrame] = []
    for sub in sorted(p for p in pred_dir.iterdir() if p.is_dir()):
        csv = sub / f"{sub.name}_predictions.csv"
        if not csv.exists():
            logger.warning(f"AlphaNovo: no predictions CSV in {sub}")
            continue
        frame = pd.read_csv(csv)
        if "beam_rank" in frame.columns:
            n_before = len(frame)
            frame = frame[frame["beam_rank"] == 0].reset_index(drop=True)
            if n_before != len(frame):
                logger.info(f"{sub.name}: kept {len(frame)} best-beam rows of {n_before}")
        frame = frame[["truth", "peptide_prediction", "score"]]
        correct = [
            mass_peptide_match(
                _token_masses(alphabet, ast.literal_eval(r.truth)),
                _token_masses(alphabet, ast.literal_eval(r.peptide_prediction)),
            )
            for r in frame.itertuples()
        ]
        rows.append(
            pd.DataFrame(
                {
                    "species": normalize_species(sub.name),
                    "is_correct": correct,
                    "score": frame["score"].to_numpy(),
                }
            )
        )
    if not rows:
        raise ValueError(f"no AlphaNovo predictions under {pred_dir}")
    combined = pd.concat(rows, ignore_index=True)
    _write_psm(combined, out_csv)


def export_competitor(model: ModelSpec, cell: DatasetCell, pred_dir: Path, out_csv: Path) -> str:
    """Export a competitor's per-PSM table via ``external_model_evals``.

    Runs the scorer's ``--export-tokenized-only`` path in a subprocess, then
    trims its wide output down to :data:`PSM_COLS`, or to
    :data:`PSM_CORRECTNESS_COLS` when the model carries no peptide confidence.

    Parameters
    ----------
    model : ModelSpec
        Model spec supplying the scoring subcommand and prediction column.
    cell : DatasetCell
        Dataset cell supplying the ground-truth MGF directory.
    pred_dir : Path
        Directory of staged predictions.
    out_csv : Path
        Destination CSV.

    Returns
    -------
    str
        ``observed`` when a swept table was written. ``correctness_only`` when the model has
        no peptide-level confidence and therefore cannot be curved — RNoVA is the known case:
        it emits semicolon-delimited per-token scores, which ``external_model_evals``
        deliberately refuses to treat as a peptide confidence. That is an upstream decision,
        not a gap to paper over with an invented aggregation, so the curve is skipped while
        the per-spectrum correctness it *can* support is still written. ``unsweepable`` when
        even that is unavailable.

    Raises
    ------
    ValueError
        If the model defines no scoring subcommand.
    """
    if model.score_sub is None:
        raise ValueError(f"{model.name} has no score_sub")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    raw = out_csv.with_suffix(".raw.csv")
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
        str(out_csv.with_suffix(".metrics.csv")),
        "--export-tokenized-only",
        "--output-tokenized",
        str(raw),
    ]
    if cell.hdf_dir is not None:
        cmd += ["--hdf-dir", str(cell.hdf_dir)]
    if model.score_sub == "instanovo" and model.prediction_column:
        cmd += ["--instanovo-column", model.prediction_column]
    if hdf_keeps_all_spectra(cell):
        # Same per-cell gate as score_competitor: a cell whose HDF keeps the
        # malformed-pyro-Glu spectra needs them parsed so the exported per-PSM
        # rows (and thus the PR curve's denominator) match AlphaNovo's full set.
        cmd.append("--accept-malformed-pyroglu")
    subprocess.run(cmd, check=True)  # noqa: S603

    if not raw.exists():
        raise FileNotFoundError(
            f"{model.name} x {cell.key}: scorer wrote no tokenized export to {raw}. "
            f"The prediction dir {pred_dir} exists but yielded no scorable rows "
            f"(empty or wrong file extension)."
        )
    frame = pd.read_csv(raw, usecols=lambda c: c in {"species", "is_correct", "score", "emitted"})
    raw.unlink()
    frame["species"] = frame["species"].map(normalize_species)
    if "score" not in frame.columns:
        if "emitted" not in frame.columns:
            logger.warning(
                f"{model.name}: no peptide-level confidence and no emitted mask, so neither a PR "
                f"curve nor an interval is possible. Skipping rather than inventing an aggregation."
            )
            return "unsweepable"
        logger.warning(
            f"{model.name}: no peptide-level confidence, so no PR curve is possible. "
            f"Publishing per-spectrum correctness so interval estimation still has a denominator."
        )
        _write_psm(frame, out_csv, PSM_CORRECTNESS_COLS)
        return "correctness_only"
    _write_psm(frame, out_csv)
    return "observed"


def main(model_name: str, cell_key: str, runtag: str = "20260628") -> None:
    """Regenerate the per-PSM table for one model and dataset cell.

    Parameters
    ----------
    model_name : str
        Model name as it appears in ``models.yaml``.
    cell_key : str
        Dataset cell key as it appears in ``datasets.yaml``.
    runtag : str
        Suite run tag selecting the bench root.
    """
    root = bench_root(runtag)
    out_csv = psm_path(root, model_name, cell_key)
    status_path = psm_status_path(root, model_name, cell_key)
    status_path.unlink(missing_ok=True)

    models = load_models(CFG / "models.yaml")
    cells = load_datasets(CFG / "datasets.yaml")
    model, cell = models[model_name], cells[cell_key]
    if not model.applies_to(cell.key):
        raise ValueError(f"{model.name} is not applicable to {cell.key}")

    pred_dir = prediction_dir(root, model.name, cell.key)
    if not pred_dir.exists():
        raise FileNotFoundError(f"no predictions for {model.name} x {cell.key}: {pred_dir}")
    inputs_before = psm_inputs(model, cell, pred_dir)

    status = "observed"
    if model.kind == "alphanovo":
        contract = model.alphabet_contract_for(cell.key)
        alphabet = load_alphabet_contract(Path(contract)) if contract is not None else None
        export_alphanovo(pred_dir, out_csv, alphabet)
    else:
        status = export_competitor(model, cell, pred_dir, out_csv)

    inputs_after = psm_inputs(model, cell, pred_dir)
    if inputs_after != inputs_before:
        raise RuntimeError(f"PSM inputs changed while exporting {model.name} x {cell.key}")
    if status == "unsweepable":
        detail = "no peptide-level confidence"
        out_csv.unlink(missing_ok=True)
        _write_status(root, model, cell, "unsweepable", detail, inputs_after, None)
        typer.echo(f"skipped {model.name} x {cell.key}: {detail}")
        return

    frame = pd.read_csv(out_csv)
    detail = (
        "per-PSM confidence export written"
        if status == "observed"
        else "no peptide-level confidence; per-spectrum correctness exported for interval estimation"
    )
    _write_status(root, model, cell, status, detail, inputs_after, out_csv)
    typer.echo(f"{out_csv}: {len(frame)} PSMs, {frame['is_correct'].mean():.4f} correct ({status})")


if __name__ == "__main__":
    typer.run(main)
