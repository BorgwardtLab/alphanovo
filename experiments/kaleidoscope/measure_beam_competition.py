"""Measure whether competing beam candidates separates target from decoy.

The problem this tests: kaleidoscope's decoy is a reversed genome, so a candidate's target/decoy
label records where its sequence was found, not how well it explains its spectrum. With one
candidate per spectrum nothing competes, and every spectrum-reading feature measured so far
separates target from decoy at AUC 0.44-0.51 (.context/rescore/FINDINGS.md).

Keeping ten candidates can only help through one mechanism: a spectrum that has both a
target-matching and a decoy-matching candidate now has a choice, and picking the candidate that
better explains the spectrum should prefer the target one. This script measures how often that
choice exists and whether anything actually wins it.

Reported, in order of what would change a decision:

1. How many spectra even have the choice. If few do, competition cannot matter and nothing else
   here is worth reading.
2. Whether the de novo score already wins those choices, which is the free baseline.
3. Which candidate the shipped pipeline would accept under each winner rule.
"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger

from kaleidoscope.cohort_validation import load_run_contract
from kaleidoscope.prediction_validation import validate_prediction_generation_identity
from kaleidoscope.rescore_features import build_run_features

app = typer.Typer(add_completion=False)

CANDIDATE_COLUMNS = [
    "spec_idx",
    "Sequence",
    "Score",
    "Annotation",
    "has_target",
    "has_decoy",
    "competition_state",
    "accepted",
    "Q",
]

RANK_DIR_NAMES = tuple(f"rank{rank:02d}" for rank in range(10))


def _content_digest(value: object, label: str) -> tuple[str, int]:
    if not isinstance(value, Mapping):
        raise TypeError(f"beam run contract has no {label} identity")
    digest = value.get("sha256")
    size = value.get("size")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or isinstance(size, bool)
        or not isinstance(size, int)
        or size < 0
    ):
        raise TypeError(f"beam run contract has an invalid {label} identity")
    return digest, size


def _beam_run_identity(contract: Mapping[str, object], rank: int) -> dict[str, object]:
    inputs = contract.get("inputs")
    if not isinstance(inputs, Mapping):
        raise TypeError("beam run contract has no input identities")
    predictions = inputs.get("predictions")
    if not isinstance(predictions, Mapping):
        raise TypeError("beam run contract has no prediction identity")
    generation = validate_prediction_generation_identity(predictions.get("generation"))
    derivation = generation.get("derivation")
    if not isinstance(derivation, Mapping) or derivation.get("source_beam_rank") != rank:
        raise ValueError(f"rank{rank:02d}: source beam rank does not match its run directory")
    checkpoint = generation["checkpoint"]
    implementation = generation["generation_implementation_manifest"]
    assert isinstance(checkpoint, Mapping)
    assert isinstance(implementation, Mapping)
    return {
        "spectrum_hdf": _content_digest(inputs.get("spectrum_hdf"), "spectrum HDF"),
        "source_prediction_csv": _content_digest(
            derivation.get("source_prediction_csv"),
            "source prediction CSV",
        ),
        "checkpoint_sha256": checkpoint["sha256"],
        "score_generation_config": generation["score_generation_config"],
        "score_generation_config_sha256": generation["score_generation_config_sha256"],
        "generation_implementation_sha256": implementation["sha256"],
        "source_input_sha256": generation["source_input_sha256"],
        "split_implementation": _content_digest(
            derivation.get("split_implementation"),
            "split implementation",
        ),
    }


def load_ranks(run_root: Path) -> pd.DataFrame:
    """Read one complete, certified ten-rank search array.

    Parameters
    ----------
    run_root : pathlib.Path
        Directory containing exactly ``rank00`` through ``rank09``.

    Returns
    -------
    pandas.DataFrame
        Candidate rows from all ten ranks.

    Raises
    ------
    ValueError
        If the rank set or any immutable run result is incomplete or invalid.
    """
    if not run_root.is_dir():
        raise ValueError(f"beam run root is not a directory: {run_root}")
    observed = {entry.name for entry in run_root.iterdir() if entry.name.startswith("rank")}
    expected = set(RANK_DIR_NAMES)
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if missing or extra:
        raise ValueError(f"beam run requires exactly rank00..rank09; missing={missing}, extra={extra}")

    frames = []
    expected_identity: dict[str, object] | None = None
    for rank, rank_name in enumerate(RANK_DIR_NAMES):
        rank_dir = run_root / rank_name
        contract = load_run_contract(run_root.name, rank_dir)
        identity = _beam_run_identity(contract, rank)
        if expected_identity is None:
            expected_identity = identity
        elif identity != expected_identity:
            raise ValueError(f"{rank_name}: run contract does not match the other beam ranks")
        frame = pd.read_parquet(rank_dir / "psm_results.parquet", columns=CANDIDATE_COLUMNS)
        frame["beam_rank"] = rank
        frames.append(frame)
    candidates = pd.concat(frames, ignore_index=True)
    logger.info(f"loaded {len(candidates)} candidate rows from {len(frames)} certified ranks")
    return candidates


def summarise_choice(candidates: pd.DataFrame) -> pd.DataFrame:
    """Count, per spectrum, whether a target-matching and a decoy-matching candidate both exist."""
    grouped = candidates.groupby("spec_idx", sort=False).agg(
        n_candidates=("beam_rank", "size"),
        n_target=("has_target", "sum"),
        n_decoy=("has_decoy", "sum"),
    )
    grouped["has_choice"] = grouped["n_target"].gt(0) & grouped["n_decoy"].gt(0)
    return grouped


def pairwise_preference(candidates: pd.DataFrame, choice: pd.DataFrame, score_column: str) -> dict[str, float]:
    """How often ``score_column`` ranks a target-matching candidate over a decoy-matching one.

    Restricted to spectra holding both, and to candidates that matched exactly one class, so the
    comparison is between a target answer and a decoy answer for the same spectrum. A collision
    candidate is both at once and cannot express a preference.
    """
    contested = candidates.loc[candidates["spec_idx"].isin(choice.index[choice["has_choice"]])]
    target_only = contested.loc[contested["has_target"] & ~contested["has_decoy"]]
    decoy_only = contested.loc[contested["has_decoy"] & ~contested["has_target"]]
    best_target = target_only.groupby("spec_idx")[score_column].max()
    best_decoy = decoy_only.groupby("spec_idx")[score_column].max()
    shared = best_target.index.intersection(best_decoy.index)
    if len(shared) == 0:
        return {"n_spectra": 0.0, "target_preferred": float("nan"), "ties": float("nan"), "decided": float("nan")}
    target_values = best_target.loc[shared].to_numpy()
    decoy_values = best_decoy.loc[shared].to_numpy()
    wins = float(np.mean(target_values > decoy_values))
    ties = float(np.mean(target_values == decoy_values))
    # A feature that cannot separate two candidates has not voted for the decoy. Charge is the same
    # for every candidate of a spectrum and length is the same for most, so the strict rate above
    # scores those near zero while saying nothing. This is the rate over spectra it actually decided.
    decided = 1.0 - ties
    return {
        "n_spectra": float(len(shared)),
        "target_preferred": wins,
        "ties": ties,
        "decided": wins / decided if decided > 0 else float("nan"),
    }


def load_features(run_root: Path, spectrum_hdf: Path, split_root: Path, stem: str) -> pd.DataFrame:
    """Compute spectral match features for every candidate, rank by rank."""
    frames = []
    for rank, rank_name in enumerate(RANK_DIR_NAMES):
        rank_dir = run_root / rank_name
        predictions = split_root / rank_name / f"{stem}_predictions.csv"
        frame = build_run_features(rank_dir, spectrum_hdf, predictions)
        frame["beam_rank"] = rank
        frames.append(frame)
        logger.info(f"{rank_name}: {len(frame)} feature rows")
    return pd.concat(frames, ignore_index=True)


@app.command()
def main(
    run_root: Path = typer.Option(..., help="Directory holding rank00..rank09 search outputs."),
    spectrum_hdf: Path = typer.Option(None, help="Spectrum HDF; enables the spectral feature comparison."),
    split_root: Path = typer.Option(None, help="Directory holding the per-rank prediction CSVs."),
    stem: str = typer.Option(None, help="Run stem used to name the per-rank prediction CSVs."),
) -> None:
    """Report whether keeping ten candidates gives target/decoy anything to compete over."""
    candidates = load_ranks(run_root)
    choice = summarise_choice(candidates)

    n_spectra = len(choice)
    contested = int(choice["has_choice"].sum())
    logger.info("=" * 72)
    print(f"spectra searched                     : {n_spectra}")
    print(f"candidates per spectrum (median)     : {int(choice['n_candidates'].median())}")
    print(f"spectra with >=1 target match        : {int(choice['n_target'].gt(0).sum())}")
    print(f"spectra with >=1 decoy match         : {int(choice['n_decoy'].gt(0).sum())}")
    print(f"spectra with BOTH (a real choice)    : {contested} ({100 * contested / max(n_spectra, 1):.2f}%)")
    print()

    preference = pairwise_preference(candidates, choice, "Score")
    print("Does the de novo score prefer the target-matching candidate?")
    print(f"  contested spectra scored           : {int(preference['n_spectra'])}")
    print(f"  target preferred                   : {preference['target_preferred']:.4f}  (0.5 = no signal)")
    print(f"  ties                               : {preference['ties']:.4f}")
    print()

    per_rank = candidates.groupby("beam_rank").agg(
        target_matches=("has_target", "sum"),
        decoy_matches=("has_decoy", "sum"),
        accepted=("accepted", "sum"),
    )
    per_rank["decoy_over_target"] = per_rank["decoy_matches"] / per_rank["target_matches"].clip(lower=1)
    print("Per-rank yield (rank 0 is the shipped single-candidate baseline):")
    print(per_rank.to_string())

    if spectrum_hdf is None:
        return
    if split_root is None or stem is None:
        raise typer.BadParameter("--split-root and --stem are required with --spectrum-hdf")

    # A spectrum-reading feature can only express a preference between candidates of the same
    # spectrum, which is exactly the comparison a reversed-genome decoy denied it before.
    features = load_features(run_root, spectrum_hdf, split_root, stem)
    redundant = [c for c in ("Decoy", "Annotation", "competition_state", "sample") if c in features]
    scored = candidates.merge(
        features.drop(columns=redundant),
        on=["spec_idx", "Sequence", "beam_rank"],
        how="left",
    )
    print()
    print("Which score wins the contested choice? (0.5 = no signal)")
    rows = []
    for column in ["Score", *[c for c in scored.columns if c.startswith("feat_")]]:
        usable = scored.loc[scored[column].notna()]
        result = pairwise_preference(usable, summarise_choice(usable), column)
        rows.append(
            {
                "score": column,
                "contested_spectra": int(result["n_spectra"]),
                "target_preferred": round(float(result["target_preferred"]), 4),
                "ties": round(float(result["ties"]), 4),
                "win_rate_where_decided": round(float(result["decided"]), 4),
            }
        )
    print(pd.DataFrame(rows).sort_values("target_preferred", ascending=False).to_string(index=False))


if __name__ == "__main__":
    app()
