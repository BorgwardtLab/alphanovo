"""Measure exact minimum backbone edit distance to the full training reference."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import typer
import yaml
from loguru import logger
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from alphanovo.utils.logging import configure_logging


def nearest_training(queries: list[str], reference: list[str], workers: int) -> pd.DataFrame:
    """Search every reference sequence and retain a minimum-distance witness.

    Parameters
    ----------
    queries, reference : list of str
        Nonempty I/L-normalized peptide backbones. Queries form one memory-bounded batch.
    workers : int
        Number of RapidFuzz worker threads.

    Returns
    -------
    pandas.DataFrame
        Query backbone, exact integer minimum distance and one training witness.
    """
    assert queries
    assert reference
    assert workers > 0
    assert all(queries)
    assert all(reference)
    assert max(map(len, queries + reference)) < np.iinfo(np.int16).max
    distances = process.cdist(queries, reference, scorer=Levenshtein.distance, dtype=np.int16, workers=workers)
    indices = distances.argmin(axis=1)
    distances_min = distances[np.arange(len(queries)), indices]
    witnesses = [reference[index] for index in indices]
    assert all(
        Levenshtein.distance(query, witness) == distance
        for query, witness, distance in zip(queries, witnesses, distances_min, strict=True)
    )
    return pd.DataFrame({"seq_il": queries, "distance_min": distances_min, "training_witness": witnesses})


def run(config_path: Path) -> None:
    """Write nearest-training distances for the saved supplement query population.

    Parameters
    ----------
    config_path : pathlib.Path
        Workflow YAML with repository-relative inputs, output directory and search resources.
    """
    config = yaml.safe_load(config_path.read_text())
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    configure_logging(output / "distances.log")
    similarity = pd.read_parquet(config["similarity"])
    reference = pd.read_parquet(config["training_backbones"], columns=["seq_il"]).seq_il.tolist()
    assert not similarity.seq_il.duplicated().any()
    assert similarity.reference_complete.all()
    assert similarity[["exact", "edit1"]].isin([True, False]).all().all()
    assert similarity.seq_il.str.fullmatch("[ACDEFGHKLMNPQRSTVWY]+").all()
    assert pd.Series(reference).str.fullmatch("[A-HJ-Z]+").all()
    assert np.array_equal(similarity.seq_il.isin(reference), similarity.exact)

    known = similarity.loc[similarity.exact | similarity.edit1].copy()
    known["distance_min"] = np.where(known.exact, 0, 1)
    known["training_witness"] = np.where(known.exact, known.seq_il, known.edit1_example)
    assert known.training_witness.isin(reference).all()
    assert all(
        Levenshtein.distance(query, witness) == distance
        for query, witness, distance in known[["seq_il", "training_witness", "distance_min"]].itertuples(index=False)
    )
    results = [known[["seq_il", "distance_min", "training_witness"]]]
    queries = similarity.loc[~similarity.exact & ~similarity.edit1, "seq_il"].tolist()
    batch_size = int(config["distance"]["batch_size"])
    workers = int(config["distance"]["workers"])
    assert batch_size > 0
    assert workers > 0
    logger.info("Searching {} unresolved backbones against {} training backbones", len(queries), len(reference))
    start = time.monotonic()
    for offset in range(0, len(queries), batch_size):
        batch = nearest_training(queries[offset : offset + batch_size], reference, workers)
        assert batch.distance_min.ge(2).all(), "The saved one-edit census disagrees with the full reference"
        results.append(batch)
        logger.info(
            "Completed {}/{} backbones in {:.1f} s",
            min(offset + batch_size, len(queries)),
            len(queries),
            time.monotonic() - start,
        )
    result = pd.concat(results, ignore_index=True).sort_values("seq_il").reset_index(drop=True)
    assert len(result) == len(similarity)
    assert not result.seq_il.duplicated().any()
    assert set(result.seq_il) == set(similarity.seq_il)
    result.to_parquet(output / "nearest_training.parquet", index=False)
    result.groupby("distance_min").size().rename("backbones").to_csv(output / "distance_backbone_counts.csv")
    logger.info("Saved exact distances for {} benchmark backbones", len(result))


if __name__ == "__main__":
    typer.run(run)
