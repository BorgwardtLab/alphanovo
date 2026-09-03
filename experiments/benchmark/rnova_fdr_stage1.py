"""RNoVA stage-one target-decoy filtering with exact FDR cutoffs.

This file replaces the broken upstream ``FDR_stage1.py`` during environment
setup. Upstream searches for a rounded FDR equal to exactly 1% by repeatedly
scaling an array index. That search can overflow or loop forever and splits
score ties according to input order. This implementation selects the largest
score-tied prefix whose unrounded cumulative decoy fraction is at most 1%.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger

app = typer.Typer(add_completion=False)
LOG_FORMAT = "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}"


def _select_fdr_cutoff(
    tagged_scores: list[tuple[float, int]],
    max_fdr: float = 0.01,
) -> tuple[float | None, int, float | None]:
    """Select the largest tie-complete score prefix satisfying ``max_fdr``.

    Parameters
    ----------
    tagged_scores : list[tuple[float, int]]
        ``(score, is_decoy)`` observations. Decoy tags must be zero or one.
    max_fdr : float, default=0.01
        Maximum cumulative decoy fraction.

    Returns
    -------
    tuple[float | None, int, float | None]
        Inclusive score cutoff, retained observation count, and cumulative
        decoy fraction. The cutoff and fraction are ``None`` when no complete
        score-tie group satisfies the requested FDR.
    """
    if not 0 <= max_fdr <= 1:
        raise ValueError(f"max_fdr must be within [0, 1], got {max_fdr}")
    if any(tag not in (0, 1) for _, tag in tagged_scores):
        raise ValueError("decoy tags must be zero or one")

    ranked = sorted(tagged_scores, key=lambda item: item[0], reverse=True)
    best_cutoff: float | None = None
    best_count = 0
    best_fdr: float | None = None
    decoys = 0
    index = 0

    while index < len(ranked):
        score = ranked[index][0]
        while index < len(ranked) and ranked[index][0] == score:
            decoys += ranked[index][1]
            index += 1
        fdr = decoys / index
        if fdr <= max_fdr:
            best_cutoff = score
            best_count = index
            best_fdr = fdr

    return best_cutoff, best_count, best_fdr


def _score_values(row: pd.Series) -> list[float]:
    return [float(value) for value in row["score"].split(";")][1:-1]


def _winner_scores(target_df: pd.DataFrame, decoy_df: pd.DataFrame) -> list[tuple[float, int]]:
    tagged: list[tuple[float, int]] = []
    for index in range(len(decoy_df)):
        target_scores = _score_values(target_df.iloc[index])
        decoy_scores = _score_values(decoy_df.iloc[index])
        if sum(target_scores) > sum(decoy_scores):
            tagged.extend((score, 0) for score in target_scores)
        else:
            tagged.extend((score, 1) for score in decoy_scores)
    return tagged


def _path_winners(
    target_df: pd.DataFrame,
    decoy_df: pd.DataFrame,
    node_cutoff: float,
) -> list[tuple[float, int]]:
    tagged: list[tuple[float, int]] = []
    for index in range(len(decoy_df)):
        target_sum = sum(score for score in _score_values(target_df.iloc[index]) if score >= node_cutoff)
        decoy_sum = sum(score for score in _score_values(decoy_df.iloc[index]) if score >= node_cutoff)
        if target_sum > decoy_sum:
            tagged.append((target_sum, 0))
        else:
            tagged.append((decoy_sum, 1))
    return tagged


def _write_filtered(
    output_path: Path,
    target_df: pd.DataFrame,
    node_cutoff: float | None,
    path_cutoff: float | None,
) -> None:
    with output_path.open("w") as output:
        output.write("scan,node_mass,node_score\n")
        if node_cutoff is None or path_cutoff is None:
            return
        for _, (scan, node_mass, node_score, _) in target_df.iterrows():
            masses = np.fromstring(node_mass, sep=";")
            scores = np.fromstring(node_score, sep=";")
            keep = scores >= node_cutoff
            masses = masses[keep]
            scores = scores[keep]
            if sum(scores[1:-1]) < path_cutoff:
                continue
            mass_text = np.array2string(
                masses,
                separator=";",
                formatter={"float_kind": lambda value: f"{value:.4f}"},
                max_line_width=999999,
            ).strip("[]")
            score_text = np.array2string(
                scores,
                separator=";",
                formatter={"float_kind": lambda value: f"{value:.4f}"},
                max_line_width=999999,
            ).strip("[]")
            output.write(f"{scan},{mass_text},{score_text}\n")


def _log_cutoff(label: str, cutoff: float | None, count: int, fdr: float | None) -> None:
    if cutoff is None:
        logger.warning("{}: no score-tie prefix satisfies FDR <= 0.01; retaining none", label)
        return
    logger.info("{} fdr {:.8f} cutoff {} retained {}", label, fdr, cutoff, count)


def _configure_logging(log_file: Path) -> None:
    logger.remove()
    logger.add(sys.stdout, level="INFO", format=LOG_FORMAT)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger.add(log_file, level="INFO", format=LOG_FORMAT)


@app.command()
def main(
    target_directory: Path,
    decoy_directory: Path,
    log_file: Path | None = typer.Option(
        None,
        "--log-file",
        help="File-log destination; defaults to TARGET_DIRECTORY/rnova_fdr_stage1.log.",
    ),
) -> None:
    """Filter RNoVA stage-one target paths at an exact tie-complete FDR.

    Parameters
    ----------
    target_directory : pathlib.Path
        Directory containing target RNoVA path CSVs.
    decoy_directory : pathlib.Path
        Directory containing matching decoy RNoVA path CSVs.
    log_file : pathlib.Path | None
        Optional file log destination. Defaults inside ``target_directory``.
    """
    _configure_logging(log_file or target_directory / "rnova_fdr_stage1.log")
    target_files = sorted(target_directory.glob("*rnova_denovo_path.csv"))
    if not target_files:
        raise FileNotFoundError(f"no RNoVA target path CSVs in {target_directory}")

    for target_path in target_files:
        sample = target_path.name.removesuffix("_rnova_denovo_path.csv")
        logger.info("processing {}", target_path)
        target_df = pd.read_csv(target_path)
        decoy_path = decoy_directory / f"{sample}.mgf.decoy_random0.40_rnova_denovo_path.csv"
        decoy_df = pd.read_csv(decoy_path)
        if len(decoy_df) != len(target_df):
            raise ValueError(f"target/decoy row mismatch for {sample}: {len(target_df)} != {len(decoy_df)}")

        node_cutoff, node_count, node_fdr = _select_fdr_cutoff(_winner_scores(target_df, decoy_df))
        _log_cutoff("node-level", node_cutoff, node_count, node_fdr)

        if node_cutoff is None:
            path_cutoff, path_count, path_fdr = None, 0, None
        else:
            path_cutoff, path_count, path_fdr = _select_fdr_cutoff(_path_winners(target_df, decoy_df, node_cutoff))
        _log_cutoff("path-level", path_cutoff, path_count, path_fdr)

        output_path = target_directory / f"{sample}_rnova_denovo_path_node_path001fdr.csv"
        _write_filtered(output_path, target_df, node_cutoff, path_cutoff)


if __name__ == "__main__":
    app()
