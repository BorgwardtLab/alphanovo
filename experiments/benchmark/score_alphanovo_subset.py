"""Recompute AlphaNovo metrics from subsetted prediction CSVs."""

import json
from collections.abc import Collection
from pathlib import Path

import pandas as pd
import torch
import typer

from alphanovo.model.evaluate import get_batchable_metrics, get_unbatchable_metrics
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import Results
from alphanovo.utils.data_tensors import coerce_token_sequences
from experiments.benchmark.score import PUBLISHED_METRIC_NAMES

REQUIRED_COLUMNS = {
    "truth",
    "prec_charge",
    "prec_mz",
    "peptide_prediction",
    "score",
    "spec_idx",
    "beam_rank",
}

ALPHABET_CONTRACT_SCHEMA_VERSION = 1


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


def compute_prediction_metrics(
    frame: pd.DataFrame,
    alphabet: Alphabet | None = None,
    metric_names: Collection[str] = PUBLISHED_METRIC_NAMES,
) -> dict[str, float]:
    """Compute the published metric set from saved best-beam predictions.

    ``metric_names`` defaults to :data:`PUBLISHED_METRIC_NAMES`, the metrics the
    suite reports. The full set is dominated by ``test/mass_auc``, which
    re-derives every peptide match at twenty curve points and is read by
    nothing.
    """
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"AlphaNovo prediction is missing columns: {sorted(missing)}")
    best = frame.loc[frame["beam_rank"].astype(int) == 0].sort_values("spec_idx", kind="stable")
    if best.empty:
        raise ValueError("AlphaNovo prediction has no best-beam rows")
    if best["spec_idx"].duplicated().any():
        raise ValueError("AlphaNovo prediction has duplicate best-beam spec_idx values")

    predictions = coerce_token_sequences(best["peptide_prediction"].tolist())
    targets = coerce_token_sequences(best["truth"].tolist())
    precursor_mz = torch.as_tensor(pd.to_numeric(best["prec_mz"], errors="raise").to_numpy())
    precursor_charge = torch.as_tensor(pd.to_numeric(best["prec_charge"], errors="raise").to_numpy())
    confidence = torch.as_tensor(pd.to_numeric(best["score"], errors="raise").to_numpy())
    alphabet = alphabet or Alphabet()
    values: dict[str, object] = {}
    for name, metric in get_batchable_metrics(
        "test",
        alphabet,
        precursor_mass_tol=50.0,
        isotope_error_range=(0, 1),
        precursor_match_mode="ppm",
    ).items():
        if name not in metric_names:
            continue
        metric.update(
            preds=predictions,
            targets=targets,
            prec_mz=precursor_mz,
            prec_charge=precursor_charge,
            conf=confidence,
        )
        values[name] = metric.compute()
    for name, metric in get_unbatchable_metrics(
        "test",
        alphabet,
    ).items():
        if name not in metric_names:
            continue
        values[name] = metric.compute_unbatched(
            preds=predictions,
            targets=targets,
            prec_mz=precursor_mz,
            prec_charge=precursor_charge,
            conf=confidence,
        )
    assert values, f"metric_names selected nothing from {sorted(metric_names)}"
    return _flatten_metrics(values)


def score_prediction_species(species_dir: Path, alphabet: Alphabet | None = None) -> int:
    """Recompute and write metrics for one saved AlphaNovo species prediction."""
    species_dir = Path(species_dir)
    prediction_path = species_dir / f"{species_dir.name}_predictions.csv"
    if not prediction_path.is_file():
        raise FileNotFoundError(f"missing AlphaNovo prediction file: {prediction_path}")
    frame = pd.read_csv(prediction_path)
    metrics = compute_prediction_metrics(frame, alphabet)
    Results(metrics=metrics, name=species_dir.name).save_metrics(species_dir)
    return int((frame["beam_rank"].astype(int) == 0).sum())


def score_prediction_directory(prediction_dir: Path, alphabet: Alphabet | None = None) -> dict[str, int]:
    """Recompute and write per-species metrics below an AlphaNovo cell directory."""
    prediction_dir = Path(prediction_dir)
    summary: dict[str, int] = {}
    for species_dir in sorted(path for path in prediction_dir.iterdir() if path.is_dir()):
        summary[species_dir.name] = score_prediction_species(species_dir, alphabet)
    if not summary:
        raise ValueError(f"no AlphaNovo species directories under {prediction_dir}")
    return summary


def main(
    prediction_dir: Path,
    species: str | None = None,
    alphabet_contract: Path | None = typer.Option(None, "--alphabet-contract"),
) -> None:
    """Recompute AlphaNovo metrics from saved benchmark predictions."""
    alphabet = load_alphabet_contract(alphabet_contract) if alphabet_contract is not None else None
    if species is not None:
        count = score_prediction_species(prediction_dir / species, alphabet)
        typer.echo(f"scored {count} retained spectra for {species}")
        return
    summary = score_prediction_directory(prediction_dir, alphabet)
    typer.echo(f"scored {sum(summary.values())} retained spectra across {len(summary)} species")


if __name__ == "__main__":
    typer.run(main)
