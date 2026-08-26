"""Empirical null for the BCR matching / individual-specificity step (caveat 3).

The matching step calls a candidate peptide *individual-specific* when the owner's repertoire
pool explains it and the other 17 pools do not. By default the relation is the one the search
FASTA was built with -- the peptide's own I/L-collapsed spelling, a record filling its
unresolved region (anchor-bag pattern), an equal-mass substitution, and a carbamidomethylated
cysteine spelled ``CG``/``GC`` -- and ``--exact`` narrows it to literal identity. This bounds
the chance rate of that outcome with two nulls, each re-running the *same* relation, layer for
layer: a null that asks a narrower question than the observed statistic does not bound it.

- ``decoy``      shuffle each candidate peptide's residues (preserve length + AA
                 composition) and match the decoys against the real repertoires. Each side
                 input is redrawn with the peptide: the bag pattern's residues are permuted
                 inside its own anchor/bag structure, and a decoy of a carbamidomethylated
                 peptide marks its own cysteines.
- ``repertoire`` keep the real peptides and their side inputs but shuffle each pool's residues
                 (preserve per-pool composition and record boundaries) and re-match.

For each null we draw ``n_shuffles`` permutations and report the observed
individual-specific count against the null: empirical FDR (mean(null)/observed), a
permutation p-value, and the spread. Pools come from :mod:`pipeline_core`.

Run against a deep IgBLAST output by pointing the loaders at it::

    PLASMA_BCR_IGBLAST_DIR=/.../igblast_fulldepth PLASMA_BCR_POOL_DIR=/.../pools_fulldepth \\
        uv run python experiments/plasma/bcr/13_matching_null.py --n-shuffles 200 --workers 32

Outputs
-------
results/13_matching_null_len<min_len>/null_summary.tsv   observed + null stats per null type
results/13_matching_null_len<min_len>/null_draws.tsv     every per-shuffle count
results/figures/matching_null.png            null distributions vs observed
"""

from __future__ import annotations

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pipeline_core as pc
import typer
from bcr import il
from loguru import logger
from plasma_bcr_data import (
    DEFAULT_MIN_LEN,
    DEFAULT_SCORE_CUTOFF,
    FIGURES_DIR,
    N_INDIVIDUALS,
    RESULTS_DIR,
    load_candidates,
)

from alphanovo.utils.anchor_bag_matcher import parse_pattern
from alphanovo.utils.mass_equivalent import CAM_TOKEN, build_swap_table, carbamidomethyl_modified_map

app = typer.Typer(add_completion=False)
SEP = ord("*")

# Module-global state shared with forked workers (avoids pickling large pools).
_G: dict = {}


def shuffle_pattern(pattern: str, rng: np.random.Generator) -> str:
    """Redraw a bag pattern's residues, keeping its anchor and bag structure.

    The decoy null asks what a peptide of this composition would match by chance, so the pattern
    it carries has to be redrawn the same way the peptide is. Anchor lengths and bag sizes are
    left alone because they alone decide whether and how the pattern can be searched, so the
    decoy asks the layer an equally hard question. Keeping the real pattern would let a decoy
    answer with real evidence; dropping it would leave the null one layer short of the statistic
    it bounds.

    Parameters
    ----------
    pattern : str
        A ``sequence_with_bags`` pattern.
    rng : numpy.random.Generator
        The draw's generator, so a decoy pattern is reproducible from the draw's seed.

    Returns
    -------
    str
        A pattern with the same element structure and residue multiset, redrawn.
    """
    elements = parse_pattern(pattern, str)
    assert elements, f"{pattern} parses to no pattern element"
    residues = [
        residue for element in elements for residue in (element if isinstance(element, str) else element.elements())
    ]
    assert residues, f"{pattern} holds no residue to redraw"
    rng.shuffle(residues)

    parts: list[str] = []
    taken = 0
    for element in elements:
        size = len(element) if isinstance(element, str) else sum(element.values())
        drawn = "".join(residues[taken : taken + size])
        parts.append(drawn if isinstance(element, str) else f"[{drawn}]")
        taken += size
    assert taken == len(residues), "the redrawn pattern consumed a different number of residues"
    return "".join(parts)


def _decoy_draw(seed: int) -> int:
    """One decoy-null draw: shuffle peptide residues and side inputs, match against real pools."""
    rng = np.random.default_rng(seed)
    owners: dict[str, set[int]] = {}
    decoys: list[str] = []
    spellings: list[str] = []
    patterns: dict[str, set[str]] = {}
    for ind, pep, bag, carbamidomethylated in _G["cand_rows"]:
        chars = list(pep)
        rng.shuffle(chars)
        decoy = il("".join(chars))
        owners.setdefault(decoy, set()).add(ind)
        decoys.append(decoy)
        # A permutation moves the cysteines but keeps their number, so the decoy of a
        # carbamidomethylated peptide marks its own; a source with no site contributes a
        # spelling the gate in carbamidomethyl_modified_map drops.
        spellings.append(decoy.replace("C", CAM_TOKEN) if carbamidomethylated else decoy)
        if bag:
            patterns.setdefault(shuffle_pattern(bag, rng), set()).add(decoy)
    if not _G["mass_equiv"]:
        return pc.specific_total(owners, pc.membership(pc.build_automaton(owners.keys()), _G["real_seqs"]))
    automaton, variant_index = pc.build_search_index(
        owners.keys(),
        mass_equiv=True,
        swap_table=_G["swap_table"],
        modified=carbamidomethyl_modified_map(decoys, spellings),
    )
    hits = pc.relation_hits(automaton, _G["real_seqs"], variant_index=variant_index, patterns=patterns)
    return pc.specific_total(owners, hits)


def _repertoire_draw(seed: int) -> int:
    """One repertoire-null draw: shuffle each pool's residues, match real peptides.

    Shuffles and scans one pool at a time and frees it before the next, so a worker
    only ever holds a single pool copy (not all 18) -- otherwise 32 fork workers each
    copying every pool exhausts node memory at full depth. The anchor-bag layer is asked of the
    same shuffled pool, as a whole-pool reference: this null needs only whether a pool explains
    a peptide, not which record does.
    """
    rng = np.random.default_rng(seed)
    automaton = _G["automaton_real"]
    variant_index = _G["variant_index_real"]
    patterns = _G["bag_patterns"]
    hits: dict[str, set[int]] = {}
    for ind, (arr, nonsep_idx) in enumerate(_G["pool_arrays"], start=1):
        a = arr.copy()
        vals = a[nonsep_idx]
        rng.shuffle(vals)
        a[nonsep_idx] = vals
        seq = a.tobytes().decode("ascii")
        for _end, (pep, _plen) in automaton.iter(seq):
            for orig in variant_index[pep]:
                hits.setdefault(orig, set()).add(ind)
        if patterns:
            for peptide in pc.bag_hits(patterns, {pc.POOL_ENTRY: seq}):
                hits.setdefault(peptide, set()).add(ind)
        del a, seq
    return pc.specific_total(_G["owners_real"], hits)


def _draw(args: tuple[str, int]) -> int:
    kind, seed = args
    return _decoy_draw(seed) if kind == "decoy" else _repertoire_draw(seed)


def summarize(kind: str, observed: int, draws: list[int]) -> dict:
    """Empirical FDR, permutation p-value and spread for one null."""
    arr = np.asarray(draws, dtype=float)
    return {
        "null_type": kind,
        "n_shuffles": len(draws),
        "observed": observed,
        "null_mean": round(float(arr.mean()), 2),
        "null_sd": round(float(arr.std(ddof=1)), 2) if len(arr) > 1 else 0.0,
        "null_min": int(arr.min()),
        "null_max": int(arr.max()),
        "empirical_fdr": round(float(arr.mean()) / observed, 4) if observed else float("nan"),
        "p_value": round((int((arr >= observed).sum()) + 1) / (len(arr) + 1), 4),
    }


@app.command()
def main(
    score_cutoff: float = typer.Option(DEFAULT_SCORE_CUTOFF, "--score-cutoff", help="Candidate score cutoff"),
    min_len: int = typer.Option(DEFAULT_MIN_LEN, "--min-len", help="Minimum candidate peptide length"),
    n_shuffles: int = typer.Option(200, "--n-shuffles", help="Permutations per null"),
    seed_base: int = typer.Option(12345, "--seed-base", help="Base RNG seed"),
    workers: int = typer.Option(1, "--workers", help="Parallel worker processes"),
    nulls: str = typer.Option("decoy,repertoire", "--nulls", help="Comma list: decoy, repertoire"),
    out_dir: Path = typer.Option(
        None, "--out-dir", help="Output directory (default: <results>/13_matching_null_len<min-len>)"
    ),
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
    """Compute empirical nulls for the individual-specific matching step."""
    out_dir = out_dir or RESULTS_DIR / f"13_matching_null_len{min_len}"
    out_dir.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    kinds = [k.strip() for k in nulls.split(",") if k.strip()]

    cand = load_candidates(score_cutoff, min_len, dia_confirmed_root)
    owners_real: dict[str, set[int]] = {}
    for ind, p_il in zip(cand["individual"], cand["peptide_il"]):
        owners_real.setdefault(p_il, set()).add(int(ind))

    modified: dict[str, set[str]] | None = None
    bag_patterns: dict[str, set[str]] = {}
    if mass_equiv:
        bags, modified = pc.query_side_inputs(cand)
        bag_patterns, unsearchable = pc.bag_patterns(bags)
        # Only a gated pattern is worth carrying into a draw: shuffling preserves anchor lengths
        # and bag sizes, so a pattern the layer cannot seed on stays unsearchable when redrawn.
        searchable = set(bag_patterns)
        cand_rows = [
            (int(ind), pep, bag if bag in searchable else "", il(pep) in modified)
            for ind, pep, bag in zip(cand["individual"], cand["peptide"], cand["sequence_with_bags"].astype(str))
        ]
        logger.info(
            f"Query side inputs: {len(bag_patterns):,} distinct searchable anchor-bag patterns "
            f"({len(unsearchable):,} peptides have no anchor long enough to search) | "
            f"{len(modified):,} peptides carry a carbamidomethyl site"
        )
    else:
        cand_rows = [(int(ind), pep, "", False) for ind, pep in zip(cand["individual"], cand["peptide"])]
    logger.info(f"Candidates: {len(cand_rows):,} (ind, peptide) | {len(owners_real):,} distinct I/L peptides")

    logger.info("Loading repertoire pools ...")
    real_seqs = [pc.get_pool(ind).il_seq for ind in range(1, N_INDIVIDUALS + 1)]
    swap_table = build_swap_table() if mass_equiv else None
    automaton_real, variant_index_real = pc.build_search_index(
        owners_real.keys(), mass_equiv=mass_equiv, swap_table=swap_table, modified=modified
    )
    observed = pc.specific_total(
        owners_real,
        pc.relation_hits(automaton_real, real_seqs, variant_index=variant_index_real, patterns=bag_patterns),
    )
    logger.info(f"Observed individual-specific (ind, peptide) pairs: {observed}")

    _G["cand_rows"] = cand_rows
    _G["real_seqs"] = real_seqs
    _G["owners_real"] = owners_real
    _G["automaton_real"] = automaton_real
    _G["mass_equiv"] = mass_equiv
    _G["swap_table"] = swap_table
    _G["variant_index_real"] = variant_index_real
    _G["bag_patterns"] = bag_patterns
    if "repertoire" in kinds:
        _G["pool_arrays"] = [
            (arr := np.frombuffer(seq.encode("ascii"), dtype=np.uint8).copy(), np.flatnonzero(arr != SEP))
            for seq in real_seqs
        ]

    jobs = [(kind, seed_base + i) for kind in kinds for i in range(n_shuffles)]
    total = len(jobs)
    log_every = max(1, total // 20)
    draws_by_kind: dict[str, list[int]] = {k: [] for k in kinds}

    def _log_progress(done: int, start: float) -> None:
        elapsed = time.perf_counter() - start
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (total - done) / rate if rate > 0 else float("nan")
        logger.info(
            f"draws {done}/{total} ({100 * done / total:.0f}%) | {rate:.2f}/s | elapsed {elapsed:.0f}s | ETA {eta:.0f}s"
        )

    logger.info(f"Running {total} draws ({n_shuffles} x {len(kinds)} nulls) on {workers} workers ...")
    start = time.perf_counter()
    if workers > 1:
        ctx = mp.get_context("fork")  # share large pools via copy-on-write, no pickling
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futures = {ex.submit(_draw, job): job[0] for job in jobs}
            for done, fut in enumerate(as_completed(futures), start=1):
                draws_by_kind[futures[fut]].append(fut.result())
                if done % log_every == 0 or done == total:
                    _log_progress(done, start)
    else:
        for done, job in enumerate(jobs, start=1):
            draws_by_kind[job[0]].append(_draw(job))
            if done % log_every == 0 or done == total:
                _log_progress(done, start)

    summary = pd.DataFrame([summarize(k, observed, draws_by_kind[k]) for k in kinds])
    summary.to_csv(out_dir / "null_summary.tsv", sep="\t", index=False)
    pd.DataFrame(
        [{"null_type": k, "draw": i, "count": v} for k in kinds for i, v in enumerate(draws_by_kind[k])]
    ).to_csv(out_dir / "null_draws.tsv", sep="\t", index=False)
    logger.info(f"Summary:\n{summary.to_string(index=False)}")

    fig, axes = plt.subplots(1, len(kinds), figsize=(6 * len(kinds), 4.5), squeeze=False)
    for ax, k in zip(axes[0], kinds):
        ax.hist(draws_by_kind[k], bins=30, color="#bbbbbb", edgecolor="white")
        ax.axvline(observed, color="#d62728", lw=2, label=f"observed = {observed}")
        ax.set_title(f"{k} null (n={n_shuffles})")
        ax.set_xlabel("individual-specific (ind, peptide) pairs")
        ax.set_ylabel("permutations")
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "matching_null.png", dpi=150)
    logger.info(f"Wrote {out_dir / 'null_summary.tsv'} and {FIGURES_DIR / 'matching_null.png'}")


if __name__ == "__main__":
    app()
