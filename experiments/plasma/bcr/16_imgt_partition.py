"""Germline vs somatically-mutated partition of retained BCR-V peptides (E2).

The aggregate "donor-specific" claim mixes two kinds of retained peptide: germline
framework stretches that many people share (public, recoverable by permutation) and
somatically-mutated / CDR3-junctional stretches that are the affinity-matured,
person-specific part of the antibody. This step splits the retained set on the
*per-read germline*, so the somatically-mutated fraction can be described on its own.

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

This stage is purely descriptive and computes no per-stratum null, because every
retained peptide is owner-specific by construction, so a stratum's observed count is
its own size and the statistic cannot discriminate one stratum from another; the
claim-bounding null is the whole-population one in
``13_matching_null_len9/null_summary.tsv``.

Pipeline
--------
::

    results/validated_candidates.tsv
    results/05_bcr_matches/peptide_matches.tsv
    results/cdr_overlap.tsv
    <IGBLAST_DIR>/sample_S*/airr.tsv      (germline_alignment_aa)
           |
           v
    results/16_imgt_partition/peptide_strata.tsv        per-peptide germline/SHM + region + nearest-germline allele
"""

from __future__ import annotations

import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import typer
from bcr import il, locate_peptide
from loguru import logger
from plasma_bcr_data import N_INDIVIDUALS, RESULTS_DIR, airr_path

app = typer.Typer(add_completion=False)
STD_AA = set("ACDEFGHIKLMNPQRSTVWY")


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
    max_records: int = typer.Option(200, "--max-records", help="Max matched reads scored per peptide for SHM"),
) -> None:
    """Partition retained peptides into germline/SHM x FR/CDR strata."""
    matches_path = results_dir / "05_bcr_matches" / "peptide_matches.tsv"
    if not matches_path.exists():
        raise FileNotFoundError(f"Missing {matches_path}; run 05_match_peptides_to_bcr.py on {results_dir} first.")
    out_dir = results_dir / "16_imgt_partition"
    out_dir.mkdir(parents=True, exist_ok=True)

    val = pd.read_csv(results_dir / "validated_candidates.tsv", sep="\t")
    val["peptide_il"] = val["peptide"].map(il)
    matches = pd.read_csv(matches_path, sep="\t")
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
    logger.info(f"Wrote {out_dir / 'peptide_strata.tsv'}")


if __name__ == "__main__":
    app()
