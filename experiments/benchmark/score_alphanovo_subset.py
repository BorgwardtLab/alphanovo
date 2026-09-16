"""Recompute AlphaNovo metrics from subsetted prediction CSVs."""

import hashlib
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
from experiments.benchmark.score import scoring_implementation_identity
from experiments.benchmark.staging import normalize_species, temporary_sibling
from external_model_evals._common import PUBLISHED_METRIC_NAMES
from external_model_evals.external_model_helpers import (
    PreparedFilePair,
    PreparedGroundTruth,
    calculate_metrics,
    encode_reference_annotations,
    prepare_hdf_ground_truth,
)
from external_model_evals.peptide import UNRESOLVED_MODIFICATION

REQUIRED_COLUMNS = {
    "peptide_prediction",
    "truth",
    "score",
    "spec_idx",
    "beam_rank",
}

ALPHABET_CONTRACT_SCHEMA_VERSION = 1
SPECIES_METRICS_PROVENANCE_SCHEMA_VERSION = 1
SAVED_TRUTH_MASS_ATOL = 1e-5


def load_alphabet_contract(path: Path) -> Alphabet:
    """Load and validate the alphabet used to encode saved predictions.

    Parameters
    ----------
    path : pathlib.Path
        JSON contract containing ordered amino acids, modifications, token names,
        and SMILES equivalences.

    Returns
    -------
    Alphabet
        Alphabet whose token indices match the saved prediction CSVs.
    """
    payload = json.loads(Path(path).read_text())
    if payload.get("schema_version") != ALPHABET_CONTRACT_SCHEMA_VERSION:
        raise ValueError(f"unsupported alphabet contract schema: {payload.get('schema_version')!r}")
    required = {"amino_acids", "modifications", "smiles_equivalences", "tokens"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"alphabet contract is missing fields: {sorted(missing)}")
    alphabet = Alphabet(
        amino_acids=payload["amino_acids"],
        modifications=payload["modifications"],
        smiles_equivalences=payload["smiles_equivalences"],
    )
    if alphabet.tokens != payload["tokens"]:
        raise ValueError("alphabet contract tokens do not match its ordered inputs")
    return alphabet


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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_identity(path: Path) -> dict[str, object]:
    return {"path": str(path.resolve()), "size": path.stat().st_size, "sha256": _sha256(path)}


def _prediction_alphabet_identity(alphabet: Alphabet) -> str:
    payload = {
        "tokens": alphabet.tokens,
        "tok_to_idx": alphabet.tok_to_idx,
        "idx_to_mass": {str(index): float(mass) for index, mass in sorted(alphabet.idx_to_mass.items())},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _species_metrics_path(species_dir: Path) -> Path:
    return species_dir / f"{species_dir.name}_metrics.csv"


def _species_provenance_path(species_dir: Path) -> Path:
    return Path(f"{_species_metrics_path(species_dir)}.provenance.json")


def _species_metrics_inputs(
    species_dir: Path,
    target_hdf: Path,
    alphabet: Alphabet,
) -> dict[str, object]:
    prediction_path = species_dir / f"{species_dir.name}_predictions.csv"
    return {
        "schema_version": SPECIES_METRICS_PROVENANCE_SCHEMA_VERSION,
        "scoring_implementation_sha256": scoring_implementation_identity(),
        "prediction": _file_identity(prediction_path),
        "target_hdf": _file_identity(Path(target_hdf)),
        "prediction_alphabet_sha256": _prediction_alphabet_identity(alphabet),
    }


def species_metrics_artifact_status(
    species_dir: Path,
    target_hdf: Path,
    alphabet: Alphabet,
) -> tuple[bool, str]:
    """Validate one AlphaNovo species metric against scoring inputs and bytes."""
    species_dir = Path(species_dir)
    metrics_path = _species_metrics_path(species_dir)
    provenance_path = _species_provenance_path(species_dir)
    if not metrics_path.is_file():
        return False, f"missing species metrics: {metrics_path}"
    if not provenance_path.is_file():
        return False, f"missing species metrics provenance: {provenance_path}"
    try:
        recorded = json.loads(provenance_path.read_text())
        current = {
            **_species_metrics_inputs(species_dir, target_hdf, alphabet),
            "metrics": _file_identity(metrics_path),
        }
    except (json.JSONDecodeError, OSError, UnicodeError) as error:
        return False, f"invalid species metrics provenance {provenance_path}: {error}"
    if recorded != current:
        return False, f"stale species metrics provenance: {provenance_path}"
    return True, f"matching species metrics provenance: {provenance_path}"


def _publish_species_provenance(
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


def _aligned_best_frame(prediction_path: Path, target_hdf: Path) -> pd.DataFrame:
    frame = pd.read_csv(prediction_path)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"AlphaNovo prediction is missing columns: {sorted(missing)}")
    best = frame.loc[frame["beam_rank"].astype(int).eq(0)].copy()
    if best.empty or best["spec_idx"].duplicated().any():
        raise ValueError("AlphaNovo prediction must contain one best-beam row per spectrum")

    hdf_spec_idx = _hdf_spec_indices(target_hdf)
    prediction_spec_idx = pd.to_numeric(best["spec_idx"], errors="raise").to_numpy(dtype=np.int64)
    if len(prediction_spec_idx) != len(hdf_spec_idx):
        raise ValueError("AlphaNovo prediction must contain one best-beam prediction per HDF spectrum")

    if np.all(hdf_spec_idx == 0):
        expected = np.arange(len(hdf_spec_idx), dtype=np.int64)
        if not np.array_equal(np.sort(prediction_spec_idx), expected):
            raise ValueError(
                "AlphaNovo target HDF uses legacy all-zero spec_idx values, "
                f"but predictions are not indexed as contiguous HDF rows: {target_hdf}"
            )
        best["_target_row"] = prediction_spec_idx
    else:
        positions = {int(spec_idx): row for row, spec_idx in enumerate(hdf_spec_idx)}
        if len(positions) != len(hdf_spec_idx):
            raise ValueError(f"AlphaNovo target HDF has duplicate spec_idx values: {target_hdf}")
        if set(map(int, prediction_spec_idx)) != set(positions):
            raise ValueError("AlphaNovo prediction must contain one best-beam prediction per HDF spectrum")
        best["_target_row"] = [positions[int(spec_idx)] for spec_idx in prediction_spec_idx]
    return best.sort_values("_target_row", kind="stable")


def _numeric_modification_annotation(token_id: int, alphabet: Alphabet) -> str:
    token = alphabet.idx_to_tok[token_id]
    location = token[1:-1].rsplit("@", 1)[1]
    shift = float(alphabet.idx_to_mass[token_id])
    residue = location.split("^", 1)[0]
    if len(residue) == 1:
        if residue not in alphabet.tok_to_idx:
            raise ValueError(f"AlphaNovo alphabet modification references unknown residue: {token}")
        shift -= float(alphabet.idx_to_mass[alphabet.tok_to_idx[residue]])
    return f"MassShift:{shift:+.6f}@{location}"


def _prediction_annotation(token_id: int, alphabet: Alphabet, default_alphabet: Alphabet) -> str | None:
    if token_id == alphabet.unk_idx:
        return UNRESOLVED_MODIFICATION
    if token_id not in alphabet.idx_to_tok:
        raise ValueError(f"AlphaNovo prediction token index is outside its saved alphabet: {token_id}")
    token = alphabet.idx_to_tok[token_id]
    if "@" not in token:
        return None
    if token in default_alphabet.tok_to_idx:
        expected_mass = float(default_alphabet.idx_to_mass[default_alphabet.tok_to_idx[token]])
        observed_mass = float(alphabet.idx_to_mass[token_id])
        if observed_mass != expected_mass:
            raise ValueError(
                f"AlphaNovo prediction token {token} mass differs from the evaluation ontology: "
                f"{observed_mass} != {expected_mass}"
            )
        return token[1:-1]
    return _numeric_modification_annotation(token_id, alphabet)


def _prediction_annotations(rows: list[torch.Tensor], alphabet: Alphabet) -> list[str]:
    default_alphabet = Alphabet()
    annotations: list[str] = []
    for row in rows:
        row_annotations = [
            annotation
            for token_id in map(int, row.tolist())
            if (annotation := _prediction_annotation(token_id, alphabet, default_alphabet)) is not None
        ]
        annotations.append(";".join(row_annotations))
    assert len(annotations) == len(rows)
    return annotations


def _remap_prediction_rows(
    rows: list[torch.Tensor],
    prediction_alphabet: Alphabet,
    evaluation_alphabet: Alphabet,
) -> torch.Tensor:
    default_alphabet = Alphabet()
    remapped: list[torch.Tensor] = []
    for row in rows:
        token_ids: list[int] = []
        for token_id in map(int, row.tolist()):
            annotation = _prediction_annotation(token_id, prediction_alphabet, default_alphabet)
            if annotation is None:
                token = prediction_alphabet.idx_to_tok[token_id]
            else:
                token = f"[{annotation}]"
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
    # Numeric annotation roundoff is distinct from the published peptide-matching tolerance.
    return bool(np.allclose(saved_masses, reference_masses, rtol=0, atol=SAVED_TRUTH_MASS_ATOL))


def _validate_saved_truth_consistency(
    best: pd.DataFrame,
    authoritative: PreparedGroundTruth,
    prediction_alphabet: Alphabet,
) -> None:
    saved_rows = coerce_token_sequences(best["truth"].tolist())
    hdf_rows = [
        torch.tensor(prediction_alphabet.encode(sequence, mods, mod_sites), dtype=torch.long)
        for sequence, mods, mod_sites in zip(
            authoritative.sequence,
            authoritative.mods,
            authoritative.mod_sites,
            strict=True,
        )
    ]
    saved_canonical = _diagnostic_truth_rows(saved_rows, prediction_alphabet)
    hdf_canonical = _diagnostic_truth_rows(hdf_rows, prediction_alphabet)
    mismatches = [
        row_index
        for row_index, (saved, hdf) in enumerate(zip(saved_canonical, hdf_canonical, strict=True))
        if saved != hdf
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
    best = _aligned_best_frame(prediction_path, target_hdf)
    authoritative = prepare_hdf_ground_truth(target_hdf)
    _validate_saved_truth_consistency(best, authoritative, prediction_alphabet)
    if prepared is None or not _matches_hdf_reference(prepared, authoritative):
        prepared = authoritative
    if len(prepared.sequence) != len(best):
        raise ValueError("Prepared HDF references and AlphaNovo predictions differ in row count")

    native_rows = coerce_token_sequences(best["peptide_prediction"].tolist())
    prediction_mods = _prediction_annotations(native_rows, prediction_alphabet)
    targets, alphabet = encode_reference_annotations(prepared, prediction_mods)
    predictions = _remap_prediction_rows(native_rows, prediction_alphabet, alphabet)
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
    )


def compute_prediction_metrics(
    pair: PreparedFilePair,
    metric_names: Collection[str] = PUBLISHED_METRIC_NAMES,
) -> dict[str, float]:
    """Compute the published metric set from an HDF-aligned prediction pair.

    ``metric_names`` defaults to :data:`PUBLISHED_METRIC_NAMES`, the metrics the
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


def score_prediction_species(species_dir: Path, target_hdf: Path, alphabet: Alphabet) -> int:
    """Recompute and write metrics for one saved AlphaNovo species prediction."""
    species_dir = Path(species_dir)
    target_hdf = Path(target_hdf)
    prediction_path = species_dir / f"{species_dir.name}_predictions.csv"
    if not prediction_path.is_file():
        raise FileNotFoundError(f"missing AlphaNovo prediction file: {prediction_path}")
    provenance_path = _species_provenance_path(species_dir)
    provenance_path.unlink(missing_ok=True)
    inputs = _species_metrics_inputs(species_dir, target_hdf, alphabet)
    pair = prepare_alphanovo_pair(prediction_path, target_hdf, alphabet)
    metrics = compute_prediction_metrics(pair)
    Results(metrics=metrics, name=species_dir.name).save_metrics(species_dir)
    if inputs != _species_metrics_inputs(species_dir, target_hdf, alphabet):
        raise RuntimeError(f"AlphaNovo scoring inputs changed while producing {_species_metrics_path(species_dir)}")
    _publish_species_provenance(species_dir, inputs)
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
        )
    if not summary:
        raise ValueError(f"no AlphaNovo species directories under {prediction_dir}")
    return summary


def main(
    prediction_dir: Path,
    hdf_dir: Path,
    species: str | None = None,
    alphabet_contract: Path = typer.Option(..., "--alphabet-contract"),
) -> None:
    """Recompute AlphaNovo metrics from saved benchmark predictions."""
    alphabet = load_alphabet_contract(alphabet_contract)
    if species is not None:
        count = score_prediction_species(prediction_dir / species, _species_hdf(hdf_dir, species), alphabet)
        typer.echo(f"scored {count} retained spectra for {species}")
        return
    summary = score_prediction_directory(prediction_dir, hdf_dir, alphabet)
    typer.echo(f"scored {sum(summary.values())} retained spectra across {len(summary)} species")


if __name__ == "__main__":
    typer.run(main)
