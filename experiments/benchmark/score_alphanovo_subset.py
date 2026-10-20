"""Score saved AlphaNovo predictions against a benchmark cell's labelled HDFs.

The target HDFs define which spectra belong to the evaluated cohort. For a
deleaked cohort, upstream preparation removes spectra whose reference peptides
match the exclusion sequences. ``subset_predictions`` then selects the
corresponding saved predictions using a manifest of retained spectra.

This scorer accepts those filtered CSVs or fresh predictions for the cohort,
selects beam rank zero, and aligns predictions to the HDF spectrum order.
Spectra with unknown acquisition charge remain in the scoring denominator with
empty predictions.
"""

import json
import os
from collections.abc import Collection
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import typer
from torch.nn.utils.rnn import pad_sequence

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import Results
from alphanovo.utils.data_tensors import coerce_token_sequences
from experiments.benchmark.score import SCORING_SCHEMA_VERSION, reference_repair_inputs
from experiments.benchmark.staging import normalize_species, temporary_sibling
from external_model_evals import alphanovo
from external_model_evals._common import REPORTED_METRIC_NAMES
from external_model_evals.external_model_helpers import (
    PreparedFilePair,
    PreparedGroundTruth,
    calculate_metrics,
    encode_reference_annotations,
    prepare_hdf_ground_truth,
    source_backbone_id,
)

REQUIRED_COLUMNS = {
    "peptide_prediction",
    "score",
    "spec_idx",
    "beam_rank",
}

SAVED_TRUTH_MASS_ATOL = 1e-5


def _to_float(value: object) -> float:
    item = getattr(value, "item", None)
    return float(item()) if callable(item) else float(value)


def _flatten_metrics(metrics: dict[str, object]) -> dict[str, float]:
    flattened: dict[str, float] = {}
    for name, value in metrics.items():
        if isinstance(value, dict):
            flattened.update({f"{name}_{key}": _to_float(item) for key, item in value.items()})
        else:
            flattened[name] = _to_float(value)
    return flattened


def _file_identity(path: Path) -> dict[str, object]:
    return {"path": str(path.resolve()), "size": path.stat().st_size}


def _prediction_alphabet_record(alphabet: Alphabet) -> dict[str, object]:
    return {
        "tokens": list(alphabet.tokens),
        "tok_to_idx": alphabet.tok_to_idx,
        "idx_to_mass": {str(index): float(mass) for index, mass in sorted(alphabet.idx_to_mass.items())},
    }


def _species_metrics_path(species_dir: Path) -> Path:
    return species_dir / f"{species_dir.name}_metrics.csv"


def _species_provenance_path(species_dir: Path) -> Path:
    return Path(f"{_species_metrics_path(species_dir)}.provenance.json")


def _species_metrics_inputs(
    species_dir: Path,
    target_hdf: Path,
    alphabet: Alphabet,
    reference_repair: Path | None = None,
) -> dict[str, object]:
    prediction_path = species_dir / f"{species_dir.name}_predictions.csv"
    return {
        "prediction": _file_identity(prediction_path),
        "target_hdf": _file_identity(Path(target_hdf)),
        "prediction_alphabet": _prediction_alphabet_record(alphabet),
        "scoring_metric_names": list(REPORTED_METRIC_NAMES),
        "scoring_schema_version": SCORING_SCHEMA_VERSION,
        "reference_repair_inputs": reference_repair_inputs(reference_repair),
    }


def species_metrics_artifact_status(  # noqa: PLR0911 - report each independent stale artifact contract
    species_dir: Path,
    target_hdf: Path,
    alphabet: Alphabet,
    *,
    reference_repair: Path | None = None,
) -> tuple[bool, str]:
    """Check the species metrics record and prediction alphabet semantics."""
    species_dir = Path(species_dir)
    metrics_path = _species_metrics_path(species_dir)
    provenance_path = _species_provenance_path(species_dir)
    for label, path in (("metrics", metrics_path), ("metrics provenance", provenance_path)):
        if not path.is_file():
            return False, f"missing species {label}: {path}"
    try:
        recorded = json.loads(provenance_path.read_text())
        if not isinstance(recorded, dict):
            return False, f"invalid species metrics record object: {provenance_path}"
        if recorded.get("scoring_schema_version") != SCORING_SCHEMA_VERSION:
            return False, f"invalid species metrics scoring schema: {provenance_path}"
        if recorded.get("scoring_metric_names") != list(REPORTED_METRIC_NAMES):
            return False, f"invalid species metrics record metric selection: {provenance_path}"
        if recorded.get("prediction_alphabet") != _prediction_alphabet_record(alphabet):
            return False, f"species metrics alphabet mismatch: {provenance_path}"
    except (ValueError, OSError, UnicodeError) as error:
        return False, f"invalid species metrics provenance {provenance_path}: {error}"
    return True, f"recorded species metrics: {provenance_path}"


def _write_species_provenance(
    species_dir: Path,
    inputs: dict[str, object],
) -> None:
    metrics_path = _species_metrics_path(species_dir)
    path = _species_provenance_path(species_dir)
    temporary = temporary_sibling(path)
    try:
        temporary.write_text(
            json.dumps({**inputs, "metrics": _file_identity(metrics_path)}, indent=2, sort_keys=True) + "\n"
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _hdf_spec_indices(target_hdf: Path) -> np.ndarray:
    dataset_path = "library/precursor_df/spec_idx"
    with h5py.File(target_hdf, "r") as handle:
        if dataset_path not in handle:
            raise ValueError(f"AlphaNovo target HDF is missing {dataset_path}: {target_hdf}")
        return np.asarray(handle[dataset_path][:], dtype=np.int64)


def _read_best_beam_predictions(prediction_path: Path) -> pd.DataFrame:
    """Select rank-zero predictions with unique native spectrum indices."""
    frame = pd.read_csv(prediction_path)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"AlphaNovo prediction is missing columns: {sorted(missing)}")
    best = frame.loc[frame["beam_rank"].astype(int).eq(0)].copy()
    if best["spec_idx"].duplicated().any():
        raise ValueError("AlphaNovo prediction must contain one best-beam row per spectrum")
    return best


def _full_hdf_target_positions(
    prediction_spec_idx: np.ndarray,
    hdf_spec_idx: np.ndarray,
    target_hdf: Path,
) -> np.ndarray:
    """Map original spectrum IDs, or legacy all-zero HDF ordinals, to HDF positions."""
    assert prediction_spec_idx.ndim == 1
    assert hdf_spec_idx.ndim == 1
    if len(prediction_spec_idx) == 0 or len(prediction_spec_idx) != len(hdf_spec_idx):
        raise ValueError("AlphaNovo prediction must contain one best-beam prediction per HDF spectrum")
    if np.all(hdf_spec_idx == 0):
        expected = np.arange(len(hdf_spec_idx), dtype=np.int64)
        if not np.array_equal(np.sort(prediction_spec_idx), expected):
            raise ValueError(
                "AlphaNovo target HDF uses legacy all-zero spec_idx values, "
                f"but predictions are not indexed as contiguous HDF rows: {target_hdf}"
            )
        return prediction_spec_idx
    positions = {int(spec_idx): row for row, spec_idx in enumerate(hdf_spec_idx)}
    if len(positions) != len(hdf_spec_idx):
        raise ValueError(f"AlphaNovo target HDF has duplicate spec_idx values: {target_hdf}")
    if set(map(int, prediction_spec_idx)) != set(positions):
        raise ValueError("AlphaNovo prediction must contain one best-beam prediction per HDF spectrum")
    target_positions = np.asarray([positions[int(spec_idx)] for spec_idx in prediction_spec_idx], dtype=np.int64)
    assert np.array_equal(np.sort(target_positions), np.arange(len(hdf_spec_idx)))
    return target_positions


def _restore_unavailable_spectra(
    best: pd.DataFrame,
    prediction_spec_idx: np.ndarray,
    usable_positions: np.ndarray,
    reference_charge: np.ndarray,
    hdf_spectrum_count: int,
) -> pd.DataFrame:
    """Map dense usable-spectrum ordinals to full HDF positions and fill charge-zero gaps."""
    assert prediction_spec_idx.ndim == usable_positions.ndim == reference_charge.ndim == 1
    assert len(reference_charge) == hdf_spectrum_count
    assert np.array_equal(usable_positions, np.flatnonzero(reference_charge > 0))
    if not np.array_equal(np.sort(prediction_spec_idx), np.arange(len(usable_positions))):
        raise ValueError("AlphaNovo prediction must contain one dense best-beam row per usable HDF spectrum")
    best["_target_row"] = usable_positions[prediction_spec_idx]
    best = best.set_index("_target_row").reindex(range(hdf_spectrum_count))
    unavailable = reference_charge == 0
    best.loc[unavailable, "peptide_prediction"] = "[]"
    best.loc[unavailable, "score"] = np.nan
    restored_indices = best.loc[usable_positions, "spec_idx"].to_numpy(dtype=np.int64)
    assert np.array_equal(restored_indices, np.arange(len(usable_positions)))
    assert not best.loc[unavailable, "spec_idx"].notna().any()
    return best.reset_index()


def _aligned_best_frame(prediction_path: Path, target_hdf: Path, authoritative: PreparedGroundTruth) -> pd.DataFrame:
    """Return best-beam predictions in HDF order, retaining unavailable spectrum opportunities."""
    assert authoritative.charge.ndim == 1
    best = _read_best_beam_predictions(prediction_path)
    hdf_spec_idx = _hdf_spec_indices(target_hdf)
    assert len(hdf_spec_idx) == len(authoritative.sequence) == len(authoritative.charge)
    prediction_spec_idx = pd.to_numeric(best["spec_idx"], errors="raise").to_numpy(dtype=np.int64)
    usable_positions = torch.where(authoritative.charge > 0)[0].numpy()
    if len(usable_positions) != len(hdf_spec_idx):
        best = _restore_unavailable_spectra(
            best,
            prediction_spec_idx,
            usable_positions,
            authoritative.charge.numpy(),
            len(hdf_spec_idx),
        )
    else:
        best["_target_row"] = _full_hdf_target_positions(prediction_spec_idx, hdf_spec_idx, target_hdf)
        best = best.sort_values("_target_row", kind="stable")
    assert np.array_equal(best["_target_row"].to_numpy(), np.arange(len(hdf_spec_idx)))
    return best


def _remap_prediction_rows(
    rows: list[list[tuple[str, str | None]]],
    evaluation_alphabet: Alphabet,
) -> torch.Tensor:
    remapped: list[torch.Tensor] = []
    for row in rows:
        token_ids: list[int] = []
        for residue, annotation in row:
            if residue == "?":
                token_ids.append(evaluation_alphabet.unk_idx)
                continue
            token = residue if annotation is None else f"[{annotation}]"
            if token not in evaluation_alphabet.tok_to_idx:
                raise ValueError(f"AlphaNovo prediction token is absent from the evaluation alphabet: {token}")
            token_ids.append(evaluation_alphabet.tok_to_idx[token])
        remapped.append(torch.tensor(token_ids, dtype=torch.long))
    assert len(remapped) == len(rows)
    return pad_sequence(remapped, batch_first=True, padding_value=evaluation_alphabet.padding_idx)


def _matches_hdf_reference(
    prepared: PreparedGroundTruth,
    authoritative: PreparedGroundTruth,
) -> bool:
    return (
        prepared.sequence == authoritative.sequence
        and prepared.mods == authoritative.mods
        and prepared.mod_sites == authoritative.mod_sites
        and torch.equal(prepared.charge, authoritative.charge)
        and torch.equal(prepared.precursor_mz, authoritative.precursor_mz)
    )


def _diagnostic_truth_rows(rows: list[torch.Tensor], alphabet: Alphabet) -> list[list[int]]:
    canonical_rows: list[list[int]] = []
    # Unknowns retain their position in historical truth but provide no mass evidence.
    framing_indices = alphabet.special_indices - {alphabet.unk_idx}
    for row_index, row in enumerate(rows):
        canonical: list[int] = []
        for token_id in map(int, row.tolist()):
            if token_id not in alphabet.idx_to_tok:
                raise ValueError(
                    f"AlphaNovo saved truth row {row_index} contains token {token_id} outside its saved alphabet"
                )
            if token_id not in framing_indices:
                canonical.append(alphabet.mass_equivalences_idx.get(token_id, token_id))
        canonical_rows.append(canonical)
    return canonical_rows


def _saved_truth_masses_match(
    saved_row: torch.Tensor,
    reference_row: torch.Tensor,
    prediction_alphabet: Alphabet,
    reference_alphabet: Alphabet,
) -> bool:
    saved_tokens = list(map(int, saved_row.tolist()))
    reference_tokens = list(map(int, reference_row.tolist()))
    assert all(token in prediction_alphabet.idx_to_tok for token in saved_tokens)
    assert reference_alphabet.unk_idx not in reference_tokens
    if prediction_alphabet.unk_idx in saved_tokens:
        return False
    saved_masses = [
        prediction_alphabet.idx_to_mass[token]
        for token in saved_tokens
        if token not in prediction_alphabet.special_indices
    ]
    reference_masses = [
        reference_alphabet.idx_to_mass[token]
        for token in reference_tokens
        if token not in reference_alphabet.special_indices
    ]
    if len(saved_masses) != len(reference_masses):
        return False
    # Numeric annotation roundoff is distinct from the reported peptide-matching tolerance.
    return bool(np.allclose(saved_masses, reference_masses, rtol=0, atol=SAVED_TRUTH_MASS_ATOL))


def _validate_saved_truth_consistency(
    best: pd.DataFrame,
    authoritative: PreparedGroundTruth,
    prediction_alphabet: Alphabet,
) -> None:
    if "truth" not in best:
        return
    values = best["truth"].fillna("").tolist()
    saved_rows = coerce_token_sequences([value if str(value).strip() else [] for value in values])
    saved_canonical = _diagnostic_truth_rows(saved_rows, prediction_alphabet)
    if not any(saved_canonical):
        return
    hdf_rows = [
        torch.tensor(prediction_alphabet.encode(sequence, mods, mod_sites), dtype=torch.long)
        for sequence, mods, mod_sites in zip(
            authoritative.sequence,
            authoritative.mods,
            authoritative.mod_sites,
            strict=True,
        )
    ]
    hdf_canonical = _diagnostic_truth_rows(hdf_rows, prediction_alphabet)
    mismatches = [
        row_index
        for row_index, (saved, hdf) in enumerate(zip(saved_canonical, hdf_canonical, strict=True))
        if saved and saved != hdf
    ]
    if mismatches:
        reference_rows, reference_alphabet = encode_reference_annotations(authoritative)
        mismatches = [
            row_index
            for row_index in mismatches
            if not _saved_truth_masses_match(
                saved_rows[row_index], reference_rows[row_index], prediction_alphabet, reference_alphabet
            )
        ]
    if mismatches:
        raise ValueError(
            "AlphaNovo saved truth is inconsistent with HDF references under its saved alphabet "
            f"on rows {mismatches[:10]}"
        )


def prepare_alphanovo_pair(
    prediction_path: Path,
    target_hdf: Path,
    prediction_alphabet: Alphabet,
    prepared: PreparedGroundTruth | None = None,
) -> PreparedFilePair:
    """Prepare saved AlphaNovo predictions against authoritative HDF references."""
    prediction_path = Path(prediction_path)
    target_hdf = Path(target_hdf)
    authoritative = prepare_hdf_ground_truth(target_hdf)
    best = _aligned_best_frame(prediction_path, target_hdf, authoritative)
    _validate_saved_truth_consistency(best, authoritative, prediction_alphabet)
    if prepared is None or not _matches_hdf_reference(prepared, authoritative):
        prepared = authoritative
    if len(prepared.sequence) != len(best):
        raise ValueError("Prepared HDF references and AlphaNovo predictions differ in row count")

    native_rows = coerce_token_sequences(best["peptide_prediction"].tolist())
    prediction_rows = [
        list(alphanovo._iter_prediction_residues_and_annotations(row.tolist(), prediction_alphabet))
        for row in native_rows
    ]
    prediction_mods = [
        ";".join(annotation for _residue, annotation in row if annotation is not None) for row in prediction_rows
    ]
    backbone_ids = tuple(source_backbone_id(sequence) for sequence in prepared.sequence)
    targets, alphabet = encode_reference_annotations(prepared, prediction_mods)
    predictions = _remap_prediction_rows(prediction_rows, alphabet)
    confidence = torch.as_tensor(pd.to_numeric(best["score"], errors="raise").to_numpy())
    assert len(predictions) == len(targets)
    assert confidence.shape == (len(targets),)
    return PreparedFilePair(
        predictions=predictions,
        targets=targets,
        precursor_mz=prepared.precursor_mz,
        charge=prepared.charge,
        confidence=confidence,
        alphabet=alphabet,
        backbone_ids=backbone_ids,
    )


def compute_prediction_metrics(
    pair: PreparedFilePair,
    metric_names: Collection[str] = REPORTED_METRIC_NAMES,
) -> dict[str, float]:
    """Compute the benchmark metric set from an HDF-aligned prediction pair.

    ``metric_names`` defaults to :data:`REPORTED_METRIC_NAMES`, the metrics the
    suite reports. The full set is dominated by ``test/mass_auc``, which
    re-derives every peptide match at twenty curve points and is read by
    nothing.
    """
    values = calculate_metrics(
        pair.predictions,
        pair.targets,
        pair.alphabet,
        pair.precursor_mz,
        pair.charge,
        pair.confidence,
        metric_names=metric_names,
    )
    return _flatten_metrics(values)


def score_prediction_species(
    species_dir: Path,
    target_hdf: Path,
    alphabet: Alphabet,
    *,
    reference_repair: Path | None = None,
) -> int:
    """Recompute and write metrics for one saved AlphaNovo species prediction."""
    species_dir = Path(species_dir)
    target_hdf = Path(target_hdf)
    prediction_path = species_dir / f"{species_dir.name}_predictions.csv"
    if not prediction_path.is_file():
        raise FileNotFoundError(f"missing AlphaNovo prediction file: {prediction_path}")
    provenance_path = _species_provenance_path(species_dir)
    provenance_path.unlink(missing_ok=True)
    inputs = _species_metrics_inputs(species_dir, target_hdf, alphabet, reference_repair)
    pair = prepare_alphanovo_pair(prediction_path, target_hdf, alphabet)
    metrics = compute_prediction_metrics(pair)
    Results(metrics=metrics, name=species_dir.name).save_metrics(species_dir)
    _write_species_provenance(species_dir, inputs)
    return len(pair.targets)


def _species_hdf(hdf_dir: Path, species_name: str) -> Path:
    matches = [
        path for path in hdf_dir.glob("*.hdf") if normalize_species(path.name) == normalize_species(species_name)
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one target HDF for {species_name!r}, found {len(matches)}")
    return matches[0]


def score_prediction_directory(
    prediction_dir: Path,
    hdf_dir: Path,
    alphabet: Alphabet,
    *,
    reference_repair: Path | None = None,
) -> dict[str, int]:
    """Recompute and write per-species metrics below an AlphaNovo cell directory."""
    prediction_dir = Path(prediction_dir)
    hdf_dir = Path(hdf_dir)
    summary: dict[str, int] = {}
    for species_dir in sorted(path for path in prediction_dir.iterdir() if path.is_dir()):
        summary[species_dir.name] = score_prediction_species(
            species_dir,
            _species_hdf(hdf_dir, species_dir.name),
            alphabet,
            reference_repair=reference_repair,
        )
    if not summary:
        raise ValueError(f"no AlphaNovo species directories under {prediction_dir}")
    return summary


def main(
    prediction_dir: Path,
    hdf_dir: Path,
    species: str | None = None,
    alphabet_contract: Path = typer.Option(..., "--alphabet-contract"),
    reference_repair: Path | None = None,
) -> None:
    """Recompute AlphaNovo metrics from saved benchmark predictions."""
    alphabet = alphanovo.load_alphabet_contract(alphabet_contract)
    if species is not None:
        count = score_prediction_species(
            prediction_dir / species, _species_hdf(hdf_dir, species), alphabet, reference_repair=reference_repair
        )
        typer.echo(f"scored {count} retained spectra for {species}")
        return
    summary = score_prediction_directory(prediction_dir, hdf_dir, alphabet, reference_repair=reference_repair)
    typer.echo(f"scored {sum(summary.values())} retained spectra across {len(summary)} species")


if __name__ == "__main__":
    typer.run(main)
