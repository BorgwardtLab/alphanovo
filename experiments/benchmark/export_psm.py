"""Export per-PSM correctness, confidence, emission, and resampling identities.

The peptide-level bar charts only need one number per species, but a
precision-recall curve needs every PSM's correctness and confidence so the
confidence threshold can be swept.
Backbone and spectrum IDs survive both observed and correctness-only exports so
paired cluster resampling uses the same reference units across models and strata.

Correctness always comes from the same matching logic that produced the master
table — ``external_model_evals`` for competitors, and the identical
``Alphabet`` mass-equivalent decode for AlphaNovo — so the curves cannot drift
away from the bars they sit next to.

Explicit invocations rebuild via sibling temporary files. Optional status
notes describe exports that lack confidence scores or emission information.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.tokenizers.tokenizers import Alphabet
from experiments.benchmark.registry import CFG, DatasetCell, ModelSpec, load_datasets, load_models
from experiments.benchmark.score_alphanovo_subset import prepare_alphanovo_pair
from experiments.benchmark.staging import bench_root, normalize_species, prediction_dir
from external_model_evals.alphanovo import load_alphabet_contract
from external_model_evals.external_model_helpers import psm_rows

PSM_COLS = ["species", "is_correct", "score", "emitted", "backbone_id", "spectrum_id"]
#: Column set for a model with no peptide-level confidence. It cannot be swept to an FDR
#: threshold, so it carries no PR curve, but ``emitted`` still names the precision
#: denominator per spectrum, which is all an interval estimate needs.
PSM_CORRECTNESS_COLS = ["species", "is_correct", "emitted", "backbone_id", "spectrum_id"]
#: ``observed`` sweeps; ``correctness_only`` cannot be curved but is still resampleable;
#: ``unsweepable`` has no artifact at all and predates the correctness export.
PSM_STATUSES = frozenset({"observed", "correctness_only", "unsweepable"})
PSM_STATUSES_WITH_ARTIFACT = frozenset({"observed", "correctness_only"})

_EXT = {"mztab": ".mztab", "csv": ".csv", "tsv": ".tsv"}


def psm_path(root: Path, model: str, cell: str) -> Path:
    """Location of the per-PSM export for one (model, cell) pair."""
    return root / "psm" / f"{model}_{cell}.csv"


def psm_status_path(root: Path, model: str, cell: str) -> Path:
    """Location of the export-status sidecar for one model and dataset cell."""
    return root / "psm" / f"{model}_{cell}.status.json"


def _write_status(root: Path, model: ModelSpec, cell: DatasetCell, status: str, detail: str) -> None:
    """Write descriptive confidence availability for an export."""
    assert status in PSM_STATUSES
    path = psm_status_path(root, model.name, cell.key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(json.dumps({"status": status, "detail": detail}, indent=2) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def psm_artifact_status(root: Path, model: ModelSpec, cell: DatasetCell) -> tuple[bool, str]:
    """Check the configured PSM table, without requiring an input certificate."""
    path = psm_path(root, model.name, cell.key)
    if not path.is_file():
        status = psm_status_path(root, model.name, cell.key)
        if status.is_file() and json.loads(status.read_text())["status"] == "unsweepable":
            return True, "unsweepable: no confidence or emission mask"
        return False, f"missing PSM export: {path}"
    try:
        columns = set(pd.read_csv(path, nrows=0).columns)
    except (OSError, ValueError) as error:
        return False, f"invalid PSM export {path}: {error}"
    required = set(PSM_CORRECTNESS_COLS)
    if not required <= columns:
        return False, f"PSM export missing columns: {sorted(required - columns)}"
    return True, "observed" if "score" in columns else "correctness_only"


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


def write_psm_frame(
    model: ModelSpec,
    cell: DatasetCell,
    root: Path,
    frame: pd.DataFrame,
) -> Path | None:
    """Write one prepared per-PSM table and an optional descriptive status note.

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

    Returns
    -------
    Path or None
        The output CSV. A model with no peptide-level confidence still writes a
        ``correctness_only`` table, because per-spectrum correctness is enough to resample
        even though it is not enough to sweep. None only when the frame carries neither a
        score nor an ``emitted`` mask, which leaves no way to name the precision denominator.
    """
    assert "species" in frame.columns
    assert "is_correct" in frame.columns

    out_csv = psm_path(root, model.name, cell.key)
    output_frame = frame.assign(species=frame["species"].map(normalize_species))
    if "score" not in frame.columns:
        if "emitted" not in frame.columns:
            logger.warning(
                f"{model.name}: no peptide-level confidence and no emitted mask, so neither a PR "
                f"curve nor an interval is possible. Skipping rather than inventing an aggregation."
            )
            out_csv.unlink(missing_ok=True)
            _write_status(root, model, cell, "unsweepable", "no peptide-level confidence")
            return None
        # No PR curve: a sweep needs a confidence to rank by, and inventing one from
        # per-token scores would be an aggregation the scorer deliberately refuses. The
        # whiskers need no ranking though -- only which spectra were answered and which of
        # those were right -- so the table is still worth writing.
        logger.warning(
            f"{model.name}: no peptide-level confidence, so no PR curve is possible. "
            f"Writing per-spectrum correctness so interval estimation still has a denominator."
        )
        _write_psm(output_frame, out_csv, PSM_CORRECTNESS_COLS)
        _write_status(
            root,
            model,
            cell,
            "correctness_only",
            "no peptide-level confidence; per-spectrum correctness exported for interval estimation",
        )
        return out_csv

    _write_psm(output_frame, out_csv)
    _write_status(root, model, cell, "observed", "per-PSM confidence export written")
    return out_csv


def _alphanovo_target_hdf(hdf_dir: Path, species_name: str) -> Path:
    matches = [
        path for path in hdf_dir.glob("*.hdf") if normalize_species(path.name) == normalize_species(species_name)
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one AlphaNovo target HDF for {species_name!r}, found {len(matches)}")
    return matches[0]


def export_alphanovo(
    pred_dir: Path,
    hdf_dir: Path,
    out_csv: Path,
    alphabet: Alphabet,
) -> None:
    """Build the per-PSM table for AlphaNovo's own prediction CSVs.

    AlphaNovo writes ``peptide_prediction`` as token-index lists plus a score.
    The paired references come from the original HDF annotations, never the
    lossy saved ``truth`` token IDs.

    Only the best beam is kept. Inference emits one row per beam, so counting
    every row would inflate the PSM count ``n_beams``-fold and average
    correctness over runner-up beams that the metrics never scored.

    Parameters
    ----------
    pred_dir : Path
        Directory holding one subdirectory per species.
    hdf_dir : Path
        Directory holding the authoritative reference HDF for each species.
    out_csv : Path
        Destination CSV retaining correctness, score, emission, backbone and spectrum IDs.
    alphabet : alphanovo.tokenizers.Alphabet
        Ordered alphabet that encoded the saved token IDs.
    """
    rows: list[pd.DataFrame] = []
    for sub in sorted(p for p in pred_dir.iterdir() if p.is_dir()):
        csv = sub / f"{sub.name}_predictions.csv"
        if not csv.exists():
            logger.warning(f"AlphaNovo: no predictions CSV in {sub}")
            continue
        pair = prepare_alphanovo_pair(
            csv,
            _alphanovo_target_hdf(Path(hdf_dir), sub.name),
            alphabet,
        )
        rows.append(
            pd.DataFrame(
                psm_rows(
                    normalize_species(sub.name),
                    pair.predictions,
                    pair.targets,
                    pair.confidence,
                    pair.alphabet,
                    pair.backbone_ids,
                )
            )[[*PSM_COLS]]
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
        no usable ranking score: the curve is skipped while per-spectrum correctness
        is still written. RNoVA's dedicated adapter supplies summed native Q-scores.
        ``unsweepable`` when even correctness is unavailable.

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
        sys.executable,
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
    if cell.reference_repair is not None:
        cmd += ["--reference-repair", str(cell.reference_repair)]
    if model.score_sub == "instanovo" and model.prediction_column:
        cmd += ["--instanovo-column", model.prediction_column]
    subprocess.run(cmd, check=True)  # noqa: S603

    if not raw.exists():
        raise FileNotFoundError(
            f"{model.name} x {cell.key}: scorer wrote no tokenized export to {raw}. "
            f"The prediction dir {pred_dir} exists but yielded no scorable rows "
            f"(empty or wrong file extension)."
        )
    frame = pd.read_csv(raw, usecols=lambda c: c in PSM_COLS)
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
            f"Writing per-spectrum correctness so interval estimation still has a denominator."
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

    status = "observed"
    if model.kind == "alphanovo":
        if cell.hdf_dir is None:
            raise ValueError(f"{model.name} x {cell.key} requires HDF references for PSM export")
        contract = model.alphabet_contract_for(cell.key)
        if contract is None:
            raise ValueError(f"{model.name}/{cell.key} requires a saved alphabet contract")
        alphabet = load_alphabet_contract(Path(contract))
        export_alphanovo(pred_dir, Path(cell.hdf_dir), out_csv, alphabet)
    else:
        status = export_competitor(model, cell, pred_dir, out_csv)

    if status == "unsweepable":
        detail = "no peptide-level confidence"
        out_csv.unlink(missing_ok=True)
        _write_status(root, model, cell, "unsweepable", detail)
        typer.echo(f"skipped {model.name} x {cell.key}: {detail}")
        return

    frame = pd.read_csv(out_csv)
    detail = (
        "per-PSM confidence export written"
        if status == "observed"
        else "no peptide-level confidence; per-spectrum correctness exported for interval estimation"
    )
    _write_status(root, model, cell, status, detail)
    typer.echo(f"{out_csv}: {len(frame)} PSMs, {frame['is_correct'].mean():.4f} correct ({status})")


if __name__ == "__main__":
    typer.run(main)
