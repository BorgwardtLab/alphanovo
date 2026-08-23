"""Depth rarefaction of the individual-specific peptide set (caveat 1).

Holding the candidate peptide set fixed (step 03 output, independent of repertoire
depth), every individual's productive repertoire is rarefied to an increasing number
of records and the step-05 matching re-run at each level. As depth grows, peptides
that looked private start appearing in other individuals' repertoires and are
reclassified as public, so the individual-specific count should fall (and ideally
plateau). Records are taken in read order, so the first ``d`` records are exactly the
depth-``d`` repertoire.

Pools come from :mod:`pipeline_core` (mmap artifact if built, else built in memory),
so the AIRR is read at most once per individual.

Run against a deep IgBLAST output by pointing the loaders at it::

    PLASMA_BCR_IGBLAST_DIR=/.../igblast_fulldepth PLASMA_BCR_POOL_DIR=/.../pools_fulldepth \\
        uv run python experiments/plasma/bcr/12_depth_rarefaction.py

Outputs
-------
results/12_depth_rarefaction/rarefaction_by_depth.tsv      per-depth totals
results/12_depth_rarefaction/rarefaction_by_individual.tsv per-(depth, individual)
results/figures/depth_rarefaction.png                      specificity-vs-depth curve
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import pandas as pd
import pipeline_core as pc
import typer
from loguru import logger
from plasma_bcr_data import (
    DEFAULT_MIN_LEN,
    DEFAULT_SCORE_CUTOFF,
    FIGURES_DIR,
    N_INDIVIDUALS,
    RESULTS_DIR,
    load_candidates,
)

app = typer.Typer(add_completion=False)

DEFAULT_DEPTHS = "2000,5000,10000,20000,34000,50000,100000,200000,500000,1000000,2000000,3000000,5000000"


@app.command()
def main(
    score_cutoff: float = typer.Option(DEFAULT_SCORE_CUTOFF, "--score-cutoff", help="Candidate score cutoff"),
    min_len: int = typer.Option(DEFAULT_MIN_LEN, "--min-len", help="Minimum candidate peptide length"),
    depths: str = typer.Option(DEFAULT_DEPTHS, "--depths", help="Comma-separated record-count depths to rarefy to"),
    out_dir: Path = typer.Option(RESULTS_DIR / "12_depth_rarefaction", "--out-dir", help="Output directory"),
    dia_confirmed_root: Path = typer.Option(
        None,
        "--dia-confirmed-root",
        help="dia_search cohort whose peptide_confirmations.tsv gates candidates on 1% DIA FDR.",
    ),
    mass_equiv: Annotated[  # noqa: FBT002
        bool,
        typer.Option(
            "--mass-equiv/--exact",
            help="Match peptides to repertoires through mass-equivalent substitutions (project default); "
            "--exact restricts matching to literal identity as a comparison.",
        ),
    ] = True,
) -> None:
    """Rarefy repertoires over a depth grid and track the individual-specific count."""
    out_dir.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    depth_grid = sorted({int(d) for d in depths.split(",") if d.strip()})

    cand = load_candidates(score_cutoff, min_len, dia_confirmed_root)
    owners: dict[str, set[int]] = defaultdict(set)
    for ind, p_il in zip(cand["individual"], cand["peptide_il"]):
        owners[p_il].add(int(ind))
    logger.info(f"Candidates: {len(cand):,} rows | {cand['peptide_il'].nunique():,} distinct I/L peptides")

    variant_index: dict[str, set[str]] | None = None
    if mass_equiv:
        automaton, variant_index = pc.build_search_index(owners.keys(), mass_equiv=True)
    else:
        automaton = pc.build_automaton(owners.keys())

    # hits[d][peptide_il] = set of individuals whose first-d-record pool contains it.
    hits: dict[int, dict[str, set[int]]] = {d: defaultdict(set) for d in depth_grid}
    realized: dict[int, list[int]] = {d: [] for d in depth_grid}

    for ind in range(1, N_INDIVIDUALS + 1):
        pool = pc.get_pool(ind)
        logger.info(f"Ind{ind:02d}: {pool.n_records:,} productive records, {len(pool.il_seq):,} AA chars")
        for d in depth_grid:
            realized[d].append(min(d, pool.n_records))
            for _end, (pep, _plen) in automaton.iter(pool.prefix_seq(d)):
                for orig in variant_index[pep] if variant_index is not None else (pep,):
                    hits[d][orig].add(ind)

    by_ind_rows: list[dict] = []
    by_depth_rows: list[dict] = []
    for d in depth_grid:
        total_specific = total_self = total_cross = 0
        for ind in range(1, N_INDIVIDUALS + 1):
            owned = {p for p, who in owners.items() if ind in who}
            self_hit = {p for p in owned if ind in hits[d][p]}
            specific = {p for p in self_hit if not (hits[d][p] - {ind})}
            by_ind_rows.append(
                {
                    "depth": d,
                    "individual": ind,
                    "n_candidate_peptides": len(owned),
                    "n_with_self_BCR_hit": len(self_hit),
                    "n_also_in_other_individuals": len(self_hit) - len(specific),
                    "n_individual_specific_BCR_hit": len(specific),
                }
            )
            total_self += len(self_hit)
            total_cross += len(self_hit) - len(specific)
            total_specific += len(specific)
        mean_realized = sum(realized[d]) / max(len(realized[d]), 1)
        by_depth_rows.append(
            {
                "depth_target": d,
                "mean_realized_records": round(mean_realized, 1),
                "total_with_self_BCR_hit": total_self,
                "total_also_in_other_individuals": total_cross,
                "total_individual_specific_BCR_hit": total_specific,
            }
        )
        logger.info(f"depth {d:>9,}: individual-specific = {total_specific:,} (cross = {total_cross:,})")

    by_depth = pd.DataFrame(by_depth_rows)
    by_depth.to_csv(out_dir / "rarefaction_by_depth.tsv", sep="\t", index=False)
    pd.DataFrame(by_ind_rows).to_csv(out_dir / "rarefaction_by_individual.tsv", sep="\t", index=False)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        by_depth["mean_realized_records"],
        by_depth["total_individual_specific_BCR_hit"],
        "o-",
        color="#1f77b4",
        label="individual-specific",
    )
    ax.plot(
        by_depth["mean_realized_records"],
        by_depth["total_also_in_other_individuals"],
        "s--",
        color="#d62728",
        label="also in another individual (public)",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Productive repertoire records per individual (mean, log scale)")
    ax.set_ylabel("Unique I/L peptides (summed over 18 individuals)")
    ax.set_title("Individual-specific peptides vs repertoire depth")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig_path = FIGURES_DIR / "depth_rarefaction.png"
    fig.savefig(fig_path, dpi=150)
    logger.info(f"Wrote {out_dir / 'rarefaction_by_depth.tsv'} and {fig_path}")


if __name__ == "__main__":
    app()
