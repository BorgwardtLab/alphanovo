"""Match candidate non-canonical peptides against per-individual BCR repertoires.

Candidate peptides (non-canonical, score >= cutoff, length >= min) are Aho-Corasick
scanned (I=L) against every individual's productive ``sequence_alignment_aa`` pool.
A peptide is *individual-specific* when it is in its owner's pool and in no other.

Two passes (memory-bounded at full depth):

1. A membership pass records only *which individuals'* pools contain each peptide
   (sets, no per-record rows) -> self-hit / cross / individual-specific counts.
2. For the individual-specific peptides only, a second scan of the owner pool
   collects the matched records (with V/J/CDR3 metadata) for BLAST + region steps.

Pools come from :mod:`pipeline_core` (mmap artifact if built, else built in memory).

Pipeline
--------
::

    results/peptides_classified.parquet  +  <pools>
           |
           v
    results/05_bcr_matches/{repertoire_summary,peptide_matches,peptide_match_summary,
                            cross_individual_hits,peptides_for_blast}.tsv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pipeline_core as pc
import typer
from loguru import logger
from plasma_bcr_data import (
    BCR_MATCH_DIR,
    DEFAULT_MIN_LEN,
    DEFAULT_SCORE_CUTOFF,
    N_INDIVIDUALS,
    RESULTS_DIR,
    load_candidates,
)

MATCHING_MARKER = "\n## BCR-seq matching results"

app = typer.Typer(add_completion=False)


def append_matching_report(repertoire_meta: list[dict], sumdf: pd.DataFrame, spec: pd.DataFrame) -> None:
    """Append (or refresh) the BCR-seq matching section of REPORT.md (I/L-collapsed counts)."""
    md = [
        "\n## BCR-seq matching results\n",
        "18 BCR-seq libraries (S1-S18) <-> individuals Ind1-Ind18.\n",
        "\n### Repertoire summary (productive Ig records per individual)\n",
        "| Ind | productive | unique V | loci breakdown |\n|---:|---:|---:|---|\n",
    ]
    for r in repertoire_meta:
        md.append(f"| {int(r['individual'])} | {int(r['n_productive']):,} | {int(r['n_unique_v'])} | {r['loci']} |\n")
    md.append("\n### Candidate peptide -> BCR matching (I/L-collapsed unique peptides)\n")
    md.append("| Ind | candidates | with self-BCR hit | also in other indiv | **individual-specific** |\n")
    md.append("|---:|---:|---:|---:|---:|\n")
    for _, r in sumdf.iterrows():
        md.append(
            f"| {int(r['individual'])} | {int(r['n_candidate_peptides'])} | {int(r['n_with_self_BCR_hit'])} | "
            f"{int(r['n_also_in_other_individuals'])} | **{int(r['n_individual_specific_BCR_hit'])}** |\n"
        )
    md.append("\n### Final candidates for BLAST validation\n")
    md.append(
        f"- Individual-specific non-canonical peptides with BCR-seq support: **{spec['peptide_il'].nunique()}** "
        f"unique (I/L-collapsed); {len(spec)} (individual, peptide) observations\n"
    )
    md.append("- 'individual-specific' means absent from the 17 other sequenced repertoires, not the population.\n")

    rep_path = RESULTS_DIR / "REPORT.md"
    text = rep_path.read_text(encoding="utf-8")
    if MATCHING_MARKER in text:
        text = text.split(MATCHING_MARKER)[0]
    rep_path.write_text(text + "".join(md), encoding="utf-8")


def collect_records(pool: pc.Pool, specific_il: set[str], orig_by_il: dict[str, set[str]], ind: int) -> list[dict]:
    """Scan the owner pool for the individual-specific peptides and map hits to records."""
    if not specific_il:
        return []
    meta = pool.load_meta()
    rows: list[dict] = []
    for end_idx, (pep_il, plen) in pc.build_automaton(specific_il).iter(pool.il_seq):
        j = int(np.searchsorted(pool.starts, end_idx - plen + 1, side="right") - 1)
        rec = meta.iloc[j]
        for orig in orig_by_il.get(pep_il, {pep_il}):
            rows.append(
                {
                    "individual": ind,
                    "peptide": orig,
                    "peptide_il": pep_il,
                    "sequence_id": rec["sequence_id"],
                    "locus": rec["locus"],
                    "v_call": rec["v_call"],
                    "j_call": rec["j_call"],
                    "cdr3_aa": rec["cdr3_aa"],
                }
            )
    return rows


@app.command()
def main(
    score_cutoff: float = typer.Option(DEFAULT_SCORE_CUTOFF, "--score-cutoff", help="Candidate score cutoff"),
    min_len: int = typer.Option(DEFAULT_MIN_LEN, "--min-len", help="Minimum candidate peptide length"),
    out_dir: Path = typer.Option(BCR_MATCH_DIR, "--out-dir", help="Output directory for match tables"),
    dia_confirmed_root: Path = typer.Option(
        None,
        "--dia-confirmed-root",
        help="dia_search cohort whose peptide_confirmations.tsv gates candidates on 1% DIA FDR.",
    ),
) -> None:
    """Find self and cross-individual BCR matches and the individual-specific set."""
    out_dir.mkdir(parents=True, exist_ok=True)

    cand = load_candidates(score_cutoff, min_len, dia_confirmed_root)
    logger.info(f"Candidate (ind, peptide) rows: {len(cand):,} | unique peptides: {cand['peptide'].nunique():,}")

    owners: dict[str, set[int]] = {}
    orig_by_ind_il: dict[int, dict[str, set[str]]] = {}
    for ind, p_il, orig in zip(cand["individual"], cand["peptide_il"], cand["peptide"]):
        owners.setdefault(p_il, set()).add(int(ind))
        orig_by_ind_il.setdefault(int(ind), {}).setdefault(p_il, set()).add(orig)
    cand_by_ind = {int(ind): sub for ind, sub in cand.groupby("individual")}

    pools = {ind: pc.get_pool(ind) for ind in range(1, N_INDIVIDUALS + 1)}
    repertoire_meta = []
    for ind, pool in pools.items():
        meta = pool.load_meta()
        repertoire_meta.append(
            {
                "individual": ind,
                "n_productive": pool.n_records,
                "aa_chars": len(pool.il_seq),
                "n_unique_v": meta["v_call"].nunique(),
                "loci": "/".join(f"{k}:{v}" for k, v in meta["locus"].value_counts().to_dict().items()),
            }
        )
        logger.info(f"  Ind{ind:02d}: productive={pool.n_records:,}  AA chars={len(pool.il_seq):,}")
    pd.DataFrame(repertoire_meta).to_csv(out_dir / "repertoire_summary.tsv", sep="\t", index=False)

    automaton = pc.build_automaton(owners.keys())
    hits = pc.membership(automaton, [pools[ind].il_seq for ind in range(1, N_INDIVIDUALS + 1)])

    summ_rows = []
    specific_by_ind: dict[int, set[str]] = {}
    cross_rows = []
    for ind, sub in cand_by_ind.items():
        owned = set(sub["peptide_il"])
        own_il = {p for p in owned if ind in hits.get(p, set())}
        cross_il = {p for p in own_il if hits[p] - {ind}}
        specific_by_ind[ind] = own_il - cross_il
        summ_rows.append(
            {
                "individual": ind,
                "n_candidate_peptides": len(owned),
                "n_with_self_BCR_hit": len(own_il),
                "n_also_in_other_individuals": len(cross_il),
                "n_individual_specific_BCR_hit": len(own_il - cross_il),
            }
        )
        for p_il in cross_il:
            n_other = len(hits[p_il] - {ind})
            for orig in orig_by_ind_il[ind].get(p_il, {p_il}):
                cross_rows.append({"peptide_owner": ind, "peptide": orig, "n_other_individuals_with_hit": n_other})
    sumdf = pd.DataFrame(summ_rows).sort_values("individual")
    sumdf.to_csv(out_dir / "peptide_match_summary.tsv", sep="\t", index=False)
    pd.DataFrame(cross_rows).to_csv(out_dir / "cross_individual_hits.tsv", sep="\t", index=False)
    logger.info(f"Per-individual rollup (I/L-collapsed):\n{sumdf.to_string(index=False)}")

    own_rows = []
    for ind, spec_il in specific_by_ind.items():
        own_rows.extend(collect_records(pools[ind], spec_il, orig_by_ind_il[ind], ind))
    own_df = pd.DataFrame(own_rows).drop_duplicates(["individual", "peptide", "sequence_id"])
    own_df.to_csv(out_dir / "peptide_matches.tsv", sep="\t", index=False)

    spec = own_df.drop_duplicates(["individual", "peptide"]).reset_index(drop=True)
    spec.to_csv(out_dir / "peptides_for_blast.tsv", sep="\t", index=False)
    logger.info(
        f"Individual-specific BCR hits: {spec['peptide_il'].nunique():,} unique (I/L-collapsed); "
        f"{len(spec):,} (ind, peptide) observations"
    )
    append_matching_report(repertoire_meta, sumdf, spec)


if __name__ == "__main__":
    app()
