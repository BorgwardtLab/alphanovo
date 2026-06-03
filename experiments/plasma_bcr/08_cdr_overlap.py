"""Region (FR/CDR) distribution of each retained BCR-V peptide across all matches.

A peptide is usually a substring of many of the individual's antibody records, and
because clonotypes differ in CDR3 length the FR/CDR boundaries shift between records.
Labelling from a single arbitrary record is therefore unreliable. Instead, for every
retained peptide this locates it in *all* its matched records (sampled up to a cap)
and reports the **fraction of records in each region** plus a consensus call and an
ambiguity flag.

Pipeline
--------
::

    results/validated_candidates.tsv  +  results/05_bcr_matches/peptide_matches.tsv
           |
           v
    results/cdr_overlap.tsv          per-peptide region fractions + consensus
    results/cdr_overlap_summary.tsv  per-locus aggregate
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import pandas as pd
import pipeline_core as pc
import typer
from bcr import peptide_region_class, region_labels
from loguru import logger
from plasma_bcr_data import BCR_MATCH_DIR, RESULTS_DIR

app = typer.Typer(add_completion=False)

REGION_CLASSES = ["framework", "cdr1", "cdr2", "cdr3", "uncertain"]


def airr_lookup(ind: int, needed_ids: set[str]) -> dict[str, dict]:
    """Return ``sequence_id -> record`` for the matched records only.

    Reads from the pool artifact metadata (FR/CDR columns), which avoids re-parsing
    the multi-GB AIRR table; at full depth the full productive set is millions of
    records per individual.
    """
    meta = pc.get_pool(ind).load_meta()
    meta = meta[meta["sequence_id"].isin(needed_ids)]
    return meta.set_index("sequence_id").to_dict("index")


def record_region(peptide: str, rec: dict) -> str:
    """Single region label for ``peptide`` within one record (most variable wins)."""
    seq, labels = region_labels(rec)
    cls = peptide_region_class(peptide, seq, labels)
    if cls is None:
        return "uncertain"
    if cls["in_cdr3"]:
        return "cdr3"
    if cls["in_cdr2"]:
        return "cdr2"
    if cls["in_cdr1"]:
        return "cdr1"
    if cls["framework_only"]:
        return "framework"
    return "uncertain"


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory (input and output)"),
    max_records: int = typer.Option(500, "--max-records", help="Max matched records sampled per peptide"),
    seed: int = typer.Option(0, "--seed", help="RNG seed for record sub-sampling"),
) -> None:
    """Annotate retained peptides with their FR/CDR region distribution over all matches."""
    val = pd.read_csv(results_dir / "validated_candidates.tsv", sep="\t")
    matches = pd.read_csv(BCR_MATCH_DIR / "peptide_matches.tsv", sep="\t")[["individual", "peptide", "sequence_id"]]

    # All matched record ids per (individual, peptide), then sub-sample per peptide.
    rng = random.Random(seed)  # noqa: S311 - sub-sampling records, not cryptographic
    sids_by_pep = matches.groupby(["individual", "peptide"])["sequence_id"].apply(list).to_dict()
    sampled: dict[tuple, list[str]] = {}
    needed_by_ind: dict[int, set[str]] = {}
    for _, r in val.iterrows():
        key = (int(r["individual"]), r["peptide"])
        all_sids = [s for s in sids_by_pep.get(key, []) if isinstance(s, str)]
        pick = all_sids if len(all_sids) <= max_records else rng.sample(all_sids, max_records)
        sampled[key] = pick
        needed_by_ind.setdefault(key[0], set()).update(pick)

    cache: dict[int, dict] = {}
    rows = []
    for _, r in val.iterrows():
        ind, pep = int(r["individual"]), r["peptide"]
        if ind not in cache:
            cache[ind] = airr_lookup(ind, needed_by_ind.get(ind, set()))
        labels = [record_region(pep, cache[ind][s]) for s in sampled[(ind, pep)] if s in cache[ind]]
        counts = Counter(labels)
        n = len(labels)
        observed = {c for c in REGION_CLASSES if counts.get(c, 0)}
        row = {
            "individual": ind,
            "peptide": pep,
            "locus": r.get("locus", ""),
            "v_call": r.get("v_call", ""),
            "n_records_matched": len(sids_by_pep.get((ind, pep), [])),
            "n_records_scored": n,
            "consensus_region": counts.most_common(1)[0][0] if n else "no_record",
            "ever_cdr3": counts.get("cdr3", 0) > 0,
            "ambiguous": len(observed - {"uncertain"}) > 1,
        }
        for c in REGION_CLASSES:
            row[f"n_{c}"] = counts.get(c, 0)
            row[f"frac_{c}"] = round(counts.get(c, 0) / n, 4) if n else 0.0
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(results_dir / "cdr_overlap.tsv", sep="\t", index=False)

    # Per-locus aggregate: consensus composition, CDR3 reach, and ambiguity.
    agg_rows = []
    for locus, sub in [*out.groupby("locus"), ("ALL", out)]:
        n = len(sub)
        agg_rows.append(
            {
                "locus": locus,
                "n_peptides": n,
                "consensus_framework": int((sub["consensus_region"] == "framework").sum()),
                "consensus_cdr1": int((sub["consensus_region"] == "cdr1").sum()),
                "consensus_cdr2": int((sub["consensus_region"] == "cdr2").sum()),
                "consensus_cdr3": int((sub["consensus_region"] == "cdr3").sum()),
                "ever_cdr3": int(sub["ever_cdr3"].sum()),
                "ambiguous": int(sub["ambiguous"].sum()),
                "mean_frac_cdr3": round(float(sub["frac_cdr3"].mean()), 4) if n else 0.0,
            }
        )
    summ = pd.DataFrame(agg_rows)
    summ.to_csv(results_dir / "cdr_overlap_summary.tsv", sep="\t", index=False)
    logger.info(
        f"Retained peptides: {len(out)}; ambiguous (region varies across records): {int(out['ambiguous'].sum())}"
    )
    logger.info(f"Per-locus region distribution:\n{summ.to_string(index=False)}")


if __name__ == "__main__":
    app()
