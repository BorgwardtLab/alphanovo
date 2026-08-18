"""Germline vs somatically-mutated partition of retained BCR-V peptides (E2).

The aggregate "donor-specific" claim mixes two kinds of retained peptide: germline
framework stretches that many people share (public, recoverable by permutation) and
somatically-mutated / CDR3-junctional stretches that are the affinity-matured,
person-specific part of the antibody. This step splits the retained set on the
*per-read germline* and re-runs the repertoire null within each stratum, so we can
say how donor-specific the somatically-mutated fraction is on its own.

Somatic-hypermutation signal
----------------------------
For each retained peptide we locate it (I/L-collapsed) inside its matched reads'
``sequence_alignment_aa`` and read the co-aligned span of IgBLAST's
``germline_alignment_aa``. A position counts as a somatic substitution when the
germline carries a standard residue that differs from the observed one; a position
whose germline is a gap/``X`` (the N-region of the junction) is junctional, not
germline-encoded. The peptide's substitution count is the minimum over its matched
reads -- the distance to its *nearest* germline -- so a peptide is called
``germline`` only if some matched read explains it with zero somatic changes.

``germline_alignment_aa`` lives only in the multi-GB AIRR, so it is pulled for just
the matched ``sequence_id``s with a single streaming ``awk`` pass per donor
(donors scanned concurrently), never a full parse.

Per-stratum null
----------------
The repertoire null (cf. ``13_matching_null.py``) shuffles each pool's residues and
re-matches. Here one shuffle is scored against every stratum at once (germline, SHM,
junctional, framework, CDR ...), so per-stratum enrichment costs one null run, not
one per stratum.

Pipeline
--------
::

    results/validated_candidates.tsv
    results/05_bcr_matches/peptide_matches.tsv
    results/cdr_overlap.tsv
    <IGBLAST_DIR>/sample_S*/airr.tsv      (germline_alignment_aa)
    <pools>                               (repertoire null)
           |
           v
    results/16_imgt_partition/peptide_strata.tsv        per-peptide germline/SHM + region + nearest-germline allele
    results/16_imgt_partition/stratum_null_summary.tsv  per-stratum observed + null stats
"""

from __future__ import annotations

import multiprocessing as mp
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pipeline_core as pc
import typer
from bcr import il, locate_peptide
from loguru import logger
from plasma_bcr_data import BCR_MATCH_DIR, N_INDIVIDUALS, RESULTS_DIR, airr_path

app = typer.Typer(add_completion=False)
SEP = ord("*")
STD_AA = set("ACDEFGHIKLMNPQRSTVWY")

# Module-global state shared with forked null workers (avoids pickling large pools).
_G: dict = {}


def extract_germline(ind: int, needed_ids: set[str]) -> dict[str, tuple[str, str, str, str]]:
    """Pull ``sequence_id -> (sequence_alignment_aa, germline_alignment_aa, v_call, j_call)``.

    A single streaming ``awk`` pass over the donor's multi-GB AIRR keeps only the
    matched ``sequence_id``s; columns are located by name from the header so the
    schema's column order is never assumed.

    Parameters
    ----------
    ind : int
        Individual / sample number (1-18).
    needed_ids : set[str]
        ``sequence_id``s of the matched reads to fetch.

    Returns
    -------
    dict[str, tuple[str, str, str, str]]
        Matched ``sequence_id`` to its ``(sequence_alignment_aa, germline_alignment_aa,
        v_call, j_call)``.
    """
    fp = airr_path(ind)
    if not fp.exists():
        raise FileNotFoundError(f"Missing AIRR for individual {ind}: {fp}")
    if not needed_ids:
        return {}
    with tempfile.NamedTemporaryFile("w", suffix=f".ids_S{ind:02d}", delete=False) as tf:
        tf.write("\n".join(needed_ids))
        ids_file = tf.name
    prog = (
        r"BEGIN{while((getline l < idf)>0) want[l]=1}"
        r'FNR==1{for(i=1;i<=NF;i++){if($i=="sequence_id")s=i;'
        r'if($i=="sequence_alignment_aa")a=i;if($i=="germline_alignment_aa")g=i;'
        r'if($i=="v_call")v=i;if($i=="j_call")j=i}next}'
        r'($s in want){print $s"\t"$a"\t"$g"\t"$v"\t"$j}'
    )
    try:
        out = subprocess.run(  # noqa: S603
            ["awk", "-F", "\t", "-v", f"idf={ids_file}", prog, str(fp)],  # noqa: S607 (awk from PATH)
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    finally:
        Path(ids_file).unlink(missing_ok=True)
    rec: dict[str, tuple[str, str, str, str]] = {}
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) == 5:
            rec[parts[0]] = (parts[1], parts[2], parts[3], parts[4])
    return rec


def nearest_germline(peptide: str, records: list[tuple[str, str, str, str]]) -> dict:
    """Minimum somatic-substitution count of ``peptide`` over its matched reads.

    Parameters
    ----------
    peptide : str
        The retained peptide.
    records : list[tuple[str, str, str, str]]
        ``(sequence_alignment_aa, germline_alignment_aa, v_call, j_call)`` for each
        matched read.

    Returns
    -------
    dict
        ``min_subs`` (nearest-germline substitutions), ``junctional`` (peptide span
        overlaps an N-region position in its nearest read), ``n_scored`` reads, and
        ``v_call``/``j_call`` (the IgBLAST allele calls of the nearest-germline read).
    """
    pep_il = il(peptide)
    best_subs, best_junc, best_v, best_j, n_scored = None, False, "", "", 0
    for seq_aa, germ_aa, v_call, j_call in records:
        if not isinstance(seq_aa, str) or not isinstance(germ_aa, str):
            continue
        loc = locate_peptide(peptide, seq_aa)
        if loc is None:
            continue
        start, end = loc
        if end > len(germ_aa):
            continue
        n_scored += 1
        germ_span = il(germ_aa[start:end])
        subs = sum(1 for o, g in zip(pep_il, germ_span) if g in STD_AA and o != g)
        junc = any(g not in STD_AA for g in germ_span)
        if best_subs is None or subs < best_subs:
            best_subs, best_junc, best_v, best_j = subs, junc, v_call, j_call
    return {
        "min_subs": best_subs if best_subs is not None else -1,
        "junctional": best_junc,
        "n_scored": n_scored,
        "v_call": best_v,
        "j_call": best_j,
    }


def _specific_by_stratum(hits: dict[str, set[int]]) -> dict[str, int]:
    """``stratum -> count`` of owner-specific (ind, peptide) pairs under ``hits``."""
    return {name: pc.specific_total(owners, hits) for name, owners in _G["strata"].items()}


def _repertoire_draw(seed: int) -> dict[str, int]:
    """One repertoire-null draw scored against every stratum at once.

    Copies each shared pool into a fresh private buffer (a clean sequential memcpy),
    permutes its non-separator residues via the precomputed index, and scans it. The
    shared pools and the index are never written, so they stay shared across forked
    workers; only the per-draw private copy is mutated. (Mutating the shared array in
    place instead would trigger a copy-on-write page-fault storm across all workers.)
    """
    rng = np.random.default_rng(seed)
    automaton = _G["automaton"]
    pools, idxs = _G["pool_arrays"], _G["nonsep_idx"]
    hits: dict[str, set[int]] = {}
    for ind in range(len(pools)):
        a = pools[ind].copy()
        idx = idxs[ind]
        vals = a[idx]
        rng.shuffle(vals)
        a[idx] = vals  # scatter into the private copy 'a' (already resident, no COW fault)
        seq = a.tobytes().decode("ascii")
        for _end, (pep, _plen) in automaton.iter(seq):
            hits.setdefault(pep, set()).add(ind + 1)
        del a, seq, vals
    return _specific_by_stratum(hits)


def summarize(name: str, observed: int, draws: list[int]) -> dict:
    """Observed vs null: enrichment, empirical FDR, permutation p, spread."""
    arr = np.asarray(draws, dtype=float)
    mean = float(arr.mean()) if len(arr) else float("nan")
    return {
        "stratum": name,
        "n_peptides_pairs": observed,
        "observed_specific": observed,
        "null_mean": round(mean, 2),
        "null_sd": round(float(arr.std(ddof=1)), 2) if len(arr) > 1 else 0.0,
        "null_max": int(arr.max()) if len(arr) else 0,
        "enrichment": round(observed / mean, 2) if mean else float("inf"),
        "empirical_fdr": round(mean / observed, 4) if observed else float("nan"),
        "p_value": round((int((arr >= observed).sum()) + 1) / (len(arr) + 1), 4),
    }


def classify_region(consensus: object) -> str:
    """Coarse FR/CDR class from the cdr_overlap consensus region."""
    if consensus in {"cdr1", "cdr2", "cdr3"}:
        return "cdr"
    if consensus == "framework":
        return "framework"
    return "uncertain"


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory (input and output)"),
    n_shuffles: int = typer.Option(200, "--n-shuffles", help="Repertoire-null permutations"),
    seed_base: int = typer.Option(12345, "--seed-base", help="Base RNG seed"),
    workers: int = typer.Option(8, "--workers", help="Parallel null worker processes"),
    max_records: int = typer.Option(200, "--max-records", help="Max matched reads scored per peptide for SHM"),
    skip_null: bool = typer.Option(False, "--skip-null", help="Write the strata table only; skip the pool null"),
) -> None:
    """Partition retained peptides into germline/SHM x FR/CDR and run per-stratum nulls."""
    out_dir = results_dir / "16_imgt_partition"
    out_dir.mkdir(parents=True, exist_ok=True)

    val = pd.read_csv(results_dir / "validated_candidates.tsv", sep="\t")
    val["peptide_il"] = val["peptide"].map(il)
    matches = pd.read_csv(BCR_MATCH_DIR / "peptide_matches.tsv", sep="\t")
    # Matched reads of the retained peptides only.
    matches = matches.merge(val[["individual", "peptide"]], on=["individual", "peptide"], how="inner")
    region = pd.read_csv(results_dir / "cdr_overlap.tsv", sep="\t")[["individual", "peptide", "consensus_region"]]
    logger.info(f"Retained peptides: {len(val):,} | matched reads (retained): {len(matches):,}")

    # Fetch germline for the matched reads, donors scanned concurrently.
    ids_by_ind = {int(i): set(sub["sequence_id"].astype(str)) for i, sub in matches.groupby("individual")}
    logger.info(f"Pulling germline_alignment_aa for {sum(len(s) for s in ids_by_ind.values()):,} matched reads ...")
    germ: dict[int, dict[str, tuple[str, str, str, str]]] = {}
    with ThreadPoolExecutor(max_workers=min(N_INDIVIDUALS, 18)) as ex:
        futs = {ex.submit(extract_germline, ind, ids): ind for ind, ids in ids_by_ind.items()}
        for fut in as_completed(futs):
            ind = futs[fut]
            germ[ind] = fut.result()
            logger.info(f"  Ind{ind:02d}: germline for {len(germ[ind]):,}/{len(ids_by_ind[ind]):,} matched reads")

    # Per-peptide nearest-germline classification.
    recs_by_pep: dict[tuple[int, str], list[tuple[str, str, str, str]]] = {}
    for ind, sub in matches.groupby("individual"):
        gmap = germ.get(int(ind), {})
        for pep, g in sub.groupby("peptide"):
            sids = list(g["sequence_id"].astype(str))[:max_records]
            recs_by_pep[(int(ind), pep)] = [gmap[s] for s in sids if s in gmap]

    rows = []
    for _, r in val.iterrows():
        ind, pep = int(r["individual"]), r["peptide"]
        ng = nearest_germline(pep, recs_by_pep.get((ind, pep), []))
        subs = ng["min_subs"]
        if subs < 0:
            germline_status = "unscored"
        elif subs == 0 and not ng["junctional"]:
            germline_status = "germline"
        elif ng["junctional"]:
            germline_status = "junctional"
        else:
            germline_status = "shm"
        rows.append(
            {
                "individual": ind,
                "peptide": pep,
                "peptide_il": r["peptide_il"],
                "locus": r.get("locus", ""),
                "nearest_germline_subs": subs,
                "junctional": ng["junctional"],
                "n_reads_scored": ng["n_scored"],
                "germline_v_call": ng["v_call"],
                "germline_j_call": ng["j_call"],
                "germline_status": germline_status,
            }
        )
    strata_df = pd.DataFrame(rows).merge(region, on=["individual", "peptide"], how="left")
    strata_df["region_class"] = strata_df["consensus_region"].map(classify_region)
    strata_df.to_csv(out_dir / "peptide_strata.tsv", sep="\t", index=False)
    logger.info(
        "germline_status:\n"
        + strata_df["germline_status"].value_counts().to_string()
        + "\nregion_class:\n"
        + strata_df["region_class"].value_counts().to_string()
    )
    if skip_null:
        logger.info(f"--skip-null set; wrote {out_dir / 'peptide_strata.tsv'} only.")
        return

    # Stratum -> owners {peptide_il: {individuals}} for the per-stratum null.
    def owners_for(mask: pd.Series) -> dict[str, set[int]]:
        owners: dict[str, set[int]] = {}
        for _, rr in strata_df[mask].iterrows():
            owners.setdefault(rr["peptide_il"], set()).add(int(rr["individual"]))
        return owners

    affinity_matured = strata_df["germline_status"].isin(["shm", "junctional"])
    strata = {
        "all": owners_for(strata_df["individual"].notna()),
        "germline": owners_for(strata_df["germline_status"] == "germline"),
        "shm": owners_for(strata_df["germline_status"] == "shm"),
        "junctional": owners_for(strata_df["germline_status"] == "junctional"),
        "affinity_matured": owners_for(affinity_matured),
        "framework": owners_for(strata_df["region_class"] == "framework"),
        "cdr": owners_for(strata_df["region_class"] == "cdr"),
    }
    strata = {k: v for k, v in strata.items() if v}

    logger.info("Loading repertoire pools ...")
    real_seqs = [pc.get_pool(ind).il_seq for ind in range(1, N_INDIVIDUALS + 1)]
    all_peps = {p for owners in strata.values() for p in owners}
    automaton = pc.build_automaton(all_peps)
    real_hits = pc.membership(automaton, real_seqs)
    observed = {name: pc.specific_total(owners, real_hits) for name, owners in strata.items()}
    logger.info("Observed owner-specific pairs per stratum:\n" + pd.Series(observed).to_string())

    _G["strata"] = strata
    _G["automaton"] = automaton
    _G["pool_arrays"] = [np.frombuffer(seq.encode("ascii"), dtype=np.uint8).copy() for seq in real_seqs]
    # Precompute the non-separator index once in the parent (int32, shared read-only via
    # fork copy-on-write) so the draws never recompute flatnonzero over 5-6 GB.
    _G["nonsep_idx"] = [np.flatnonzero(a != SEP).astype(np.int32) for a in _G["pool_arrays"]]
    del real_seqs, real_hits  # free the 5-6 GB of pool strings; the draws use pool_arrays

    logger.info(f"Running {n_shuffles} repertoire-null draws on {workers} workers ...")
    draws_by_stratum: dict[str, list[int]] = {k: [] for k in strata}
    start = time.perf_counter()
    seeds = [seed_base + i for i in range(n_shuffles)]
    if workers > 1:
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for done, res in enumerate(ex.map(_repertoire_draw, seeds), start=1):
                for k, v in res.items():
                    draws_by_stratum[k].append(v)
                if done % max(1, n_shuffles // 10) == 0 or done == n_shuffles:
                    logger.info(f"  draws {done}/{n_shuffles} | elapsed {time.perf_counter() - start:.0f}s")
    else:
        for s in seeds:
            for k, v in _repertoire_draw(s).items():
                draws_by_stratum[k].append(v)

    summary = pd.DataFrame([summarize(k, observed[k], draws_by_stratum[k]) for k in strata])
    summary.to_csv(out_dir / "stratum_null_summary.tsv", sep="\t", index=False)
    pd.DataFrame(
        [{"stratum": k, "draw": i, "count": v} for k in strata for i, v in enumerate(draws_by_stratum[k])]
    ).to_csv(out_dir / "stratum_null_draws.tsv", sep="\t", index=False)
    logger.info(f"Per-stratum null:\n{summary.to_string(index=False)}")
    logger.info(f"Wrote {out_dir / 'stratum_null_summary.tsv'}")


if __name__ == "__main__":
    app()
