"""Read saved ablation inputs and align predictions with source spectra."""

import csv
from collections.abc import Iterator
from functools import lru_cache
from math import isfinite
from pathlib import Path
from typing import cast

import h5py
import pyarrow as pa
import torch
from omegaconf import OmegaConf
from pyarrow import ipc

from alphanovo.dataset.dataset import BaseSpectraDataset
from alphanovo.tokenizers import Alphabet, DecodeDirection

REFERENCE_FIELDS = ("spec_idx", "sequence", "mods", "mod_sites")


@lru_cache(maxsize=16)
def load_checkpoint_alphabet(checkpoint_path: str) -> Alphabet:
    """Restore the vocabulary used to write a checkpoint's prediction tokens.

    Parameters
    ----------
    checkpoint_path : str
        Explicit checkpoint file from the saved inference configuration.

    Returns
    -------
    Alphabet
        Stored token ordering, modifications and masses.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
    return Alphabet.from_checkpoint(checkpoint, checkpoint_path)


def load_inference_config(job: dict) -> dict:
    """Load the selected evaluation's resolved inference settings.

    Parameters
    ----------
    job : dict
        Analysis index entry containing the evaluation's ``destination``.

    Returns
    -------
    dict
        Settings from the evaluation directory's ``config.yaml``.
    """
    return cast("dict", OmegaConf.to_container(OmegaConf.load(Path(job["destination"]) / "config.yaml"), resolve=True))


def _reference_rows(path: Path) -> Iterator[dict]:
    if path.suffix == ".hdf":
        with h5py.File(path, "r") as handle:
            columns = {name: handle[f"library/precursor_df/{name}"][:] for name in REFERENCE_FIELDS}
        for values in zip(*columns.values(), strict=True):
            yield dict(zip(columns, values, strict=True))
    if path.suffix == ".arrow":
        with pa.memory_map(str(path), "r") as handle:
            for batch in ipc.open_stream(handle):
                yield from batch.select(REFERENCE_FIELDS).to_pylist()


def source_references(dataset: dict, alphabet: Alphabet) -> tuple[dict, dict]:
    """Encode source labels while retaining their unmodified backbone.

    Parameters
    ----------
    dataset : dict
        Manifested HDF/Arrow dataset with its source file paths.
    alphabet : Alphabet
        Alphabet restored from the selected checkpoint.

    Returns
    -------
    tuple of dict
        Spectrum IDs mapped to backbones and full CLS/sequence/EOS tokens.
    """
    backbones, references = {}, {}
    for path in dataset["files"]:
        for row in _reference_rows(Path(path)):
            identifier = int(row["spec_idx"])
            sequence, mods, sites = (BaseSpectraDataset._normalize_value(row[key]) for key in REFERENCE_FIELDS[1:])
            if identifier in backbones:
                raise ValueError(f"Duplicate source reference: {dataset['name']}/{identifier}")
            tokens = alphabet.encode(sequence, mods, sites)
            if not tokens:
                raise ValueError(f"Empty source reference: {dataset['name']}/{identifier}")
            # Deamidated N/Q encode as D/E, so recover backbones from source
            # sequences rather than decoding their chemically equivalent tokens.
            backbones[identifier] = sequence.replace("I", "L")
            references[identifier] = (alphabet.cls_idx, *tokens, alphabet.eos_idx)
    if not backbones:
        raise ValueError(f"No source references: {dataset['name']}")
    return backbones, references


def prediction_rows(
    output: Path, *, expected_candidates: int | None = None, decoder: DecodeDirection | None = None
) -> tuple[list[dict], str]:
    """Read nonempty, unique best-beam predictions and their source path.

    Parameters
    ----------
    output : pathlib.Path
        Prediction directory selected by the saved inference configuration.
    expected_candidates : int or None, optional
        Require this many ranked candidates for every predicted spectrum.
    decoder : {"n_to_c", "c_to_n"} or None, optional
        Select each spectrum's best candidate from this decoder alone. The
        fused pool must retain every beam of both decoders, so the selection
        equals that decoder's own top beam.

    Returns
    -------
    tuple of list and str
        CSV rows and the selected prediction filename.
    """
    files = list(output.glob("*_predictions.csv"))
    if len(files) != 1:
        raise ValueError(f"Expected one prediction file: {output}")
    with files[0].open(newline="") as handle:
        candidates = _ranked_candidates(csv.DictReader(handle))
    if expected_candidates is not None and any(len(ranked) != expected_candidates for ranked in candidates.values()):
        raise ValueError(f"Require {expected_candidates} candidates for every predicted spectrum.")
    if decoder is None:
        return [ranked[0] for ranked in candidates.values()], str(files[0])
    rows = [row for ranked in candidates.values() for row in ranked if row["chosen_direction"] == decoder]
    best = list({int(row["spec_idx"]): row for row in reversed(rows)}.values())
    if len(best) != len(candidates):
        raise ValueError(f"Some spectra lack a {decoder} candidate; return every beam of both decoders: {output}")
    return best, str(files[0])


def _ranked_candidates(records: Iterator[dict]) -> dict[int, list[dict]]:
    """Group candidates by spectrum, requiring contiguous ranks and descending finite scores."""
    candidates: dict[int, list[dict]] = {}
    for row in records:
        identifier, rank, score = int(row["spec_idx"]), int(row["beam_rank"]), float(row["uncalibrated_score"])
        ranked = candidates.setdefault(identifier, [])
        if rank == 0 and ranked:
            raise ValueError("Prediction spectrum IDs must be unique.")
        if rank != len(ranked):
            raise ValueError(f"Candidate ranks must start at zero and be contiguous: {identifier}")
        if not isfinite(score):
            raise ValueError("Prediction scores must be finite.")
        if ranked and score > float(ranked[-1]["uncalibrated_score"]):
            raise ValueError(f"Candidate scores must be ordered from highest to lowest: {identifier}")
        ranked.append(row)
    if not candidates:
        raise ValueError("Require nonempty best-beam prediction rows.")
    return candidates


def align_prediction_rows(rows: list[dict], order: list[int], name: str) -> list[dict]:
    """Order prediction rows by source identity with exact spectrum coverage.

    Parameters
    ----------
    rows : list of dict
        Unique rows from ``prediction_rows``.
    order : list of int
        Sorted spectrum identities from the source references.
    name : str
        Dataset and comparison identifier for diagnostics.

    Returns
    -------
    list of dict
        The same prediction records in source order.
    """
    positions = {int(row["spec_idx"]): row for row in rows}
    if set(positions) != set(order):
        raise ValueError(f"Prediction/reference spectrum coverage differs: {name}")
    return [positions[identifier] for identifier in order]
