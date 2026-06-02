"""Match candidate non-canonical peptides against per-individual BCR repertoires.

For each individual the candidate peptides (non-canonical, score >= cutoff,
length >= min) are Aho-Corasick scanned (I=L) against that individual's own
productive ``sequence_alignment_aa`` pool and against every other individual's
pool (the specificity control).

Pipeline
--------
::

    results/peptides_classified.parquet  +  igblast/sample_S*/airr.tsv
           |
           v
    results/05_bcr_matches/repertoire_summary.tsv
    results/05_bcr_matches/peptide_matches.tsv
    results/05_bcr_matches/peptide_match_summary.tsv
    results/05_bcr_matches/cross_individual_hits.tsv
    results/05_bcr_matches/peptides_for_blast.tsv
"""

from __future__ import annotations

from pathlib import Path

import ahocorasick
import pandas as pd
import typer
from bcr import build_pool, il, scan_pool
from loguru import logger
from plasma_bcr_data import (
    BCR_MATCH_DIR,
    DEFAULT_MIN_LEN,
    DEFAULT_SCORE_CUTOFF,
    N_INDIVIDUALS,
    RESULTS_DIR,
    airr_path,
    load_airr,
    load_classified,
)

MATCHING_MARKER = "\n## BCR-seq matching results"


def append_matching_report(repertoire_meta: list[dict], sumdf: pd.DataFrame, spec: pd.DataFrame) -> None:
    """Append (or refresh) the BCR-seq matching section of REPORT.md.

    All peptide counts are I/L-collapsed unique peptides.
    """
    md = [
        "\n## BCR-seq matching results\n",
        "18 BCR-seq libraries (S1-S18) <-> individuals Ind1-Ind18.\n",
        "Pipeline: 50 000 paired reads per sample, pRESTO AssemblePairs (align) + FilterSeq Q20, "
        "IgBLAST 1.22.0 against IMGT human Ig V/D/J, AIRR-format output.\n",
        "\n### Repertoire summary (productive Ig records per individual)\n",
        "| Ind | n_records | productive | unique V | loci breakdown |\n|---:|---:|---:|---:|---|\n",
    ]
    for r in repertoire_meta:
        md.append(
            f"| {int(r['individual'])} | {int(r['n_records_total']):,} | {int(r['n_productive']):,} | "
            f"{int(r['n_unique_v'])} | {r['loci']} |\n"
        )
    md.append("\n### Candidate peptide -> BCR matching (I/L-collapsed unique peptides)\n")
    md.append("| Ind | candidates | with self-BCR hit | also in other indiv | **individual-specific** |\n")
    md.append("|---:|---:|---:|---:|---:|\n")
    for _, r in sumdf.iterrows():
        md.append(
            f"| {int(r['individual'])} | {int(r['n_candidate_peptides'])} | {int(r['n_with_self_BCR_hit'])} | "
            f"{int(r['n_also_in_other_individuals'])} | **{int(r['n_individual_specific_BCR_hit'])}** |\n"
        )

    loci = spec["locus"].value_counts().to_dict()
    v_fam = spec["v_call"].str.extract(r"(IG[HKL]V\d+)")[0].value_counts().head(8).to_dict()
    md.append("\n### Final candidates for NCBI nr BLAST validation\n")
    md.append(
        f"- Individual-specific non-canonical peptides with BCR-seq support: **{spec['peptide_il'].nunique()}** "
        f"unique (I/L-collapsed); {len(spec)} (individual, peptide) observations\n"
    )
    md.append("- Loci distribution: " + ", ".join(f"{k}={v}" for k, v in loci.items()) + "\n")
    md.append("- V family distribution (top): " + ", ".join(f"{k}={v}" for k, v in v_fam.items()) + "\n")
    md.append(
        f"- Peptide length: min {spec['peptide'].str.len().min()}, "
        f"median {spec['peptide'].str.len().median():.0f}, max {spec['peptide'].str.len().max()}\n"
    )
    md.append("\n### Caveats\n")
    md.append("- 50 000 reads per sample subsamples the 1-5 M read libraries; specificity tightens with more reads.\n")
    md.append("- 'individual-specific' means absent from the 17 other sequenced repertoires, not the population.\n")
    md.append("- I/L equivalence is enforced everywhere, including these counts.\n")

    rep_path = RESULTS_DIR / "REPORT.md"
    text = rep_path.read_text(encoding="utf-8")
    if MATCHING_MARKER in text:
        text = text.split(MATCHING_MARKER)[0]
    rep_path.write_text(text + "".join(md), encoding="utf-8")


app = typer.Typer(add_completion=False)

AIRR_COLS = [
    "sequence_id",
    "locus",
    "productive",
    "v_call",
    "d_call",
    "j_call",
    "cdr3_aa",
    "junction_aa",
    "sequence_alignment_aa",
]


@app.command()
def main(
    score_cutoff: float = typer.Option(DEFAULT_SCORE_CUTOFF, "--score-cutoff", help="Candidate score cutoff"),
    min_len: int = typer.Option(DEFAULT_MIN_LEN, "--min-len", help="Minimum candidate peptide length"),
    out_dir: Path = typer.Option(BCR_MATCH_DIR, "--out-dir", help="Output directory for match tables"),
) -> None:
    """Find self and cross-individual BCR matches and the individual-specific set."""
    out_dir.mkdir(parents=True, exist_ok=True)

    cand = load_classified()
    cand = cand[
        (cand["score"] >= score_cutoff) & (cand["category"] == "non_canonical") & (cand["pep_len"] >= min_len)
    ].copy()
    cand["peptide_il"] = cand["peptide"].map(il)
    logger.info(f"Candidate (ind, peptide) rows: {len(cand):,} | unique peptides: {cand['peptide'].nunique():,}")
    cand_by_ind = {int(ind): sub.reset_index(drop=True) for ind, sub in cand.groupby("individual")}

    pools: dict[int, tuple[str, list]] = {}
    repertoire_meta = []
    for ind in range(1, N_INDIVIDUALS + 1):
        if not airr_path(ind).exists():
            continue
        df = load_airr(ind, usecols=AIRR_COLS)
        df_p = df[df["productive"] == "T"].reset_index(drop=True)
        seq, off = build_pool(df_p)
        pools[ind] = (seq, off)
        repertoire_meta.append(
            {
                "individual": ind,
                "n_records_total": len(df),
                "n_productive": len(df_p),
                "aa_chars": len(seq),
                "n_unique_v": df_p["v_call"].nunique(),
                "loci": "/".join(f"{k}:{v}" for k, v in df_p["locus"].value_counts().to_dict().items()),
            }
        )
        logger.info(f"  Ind{ind:02d}: productive={len(df):,}  AA chars={len(seq):,}")
    pd.DataFrame(repertoire_meta).to_csv(out_dir / "repertoire_summary.tsv", sep="\t", index=False)
    if not pools:
        raise FileNotFoundError("No AIRR outputs found. Run 04_igblast.py first.")

    all_pil = sorted({p for sub in cand_by_ind.values() for p in sub["peptide_il"]})
    logger.info(f"Distinct (I->L) candidate peptides: {len(all_pil):,}")
    automaton = ahocorasick.Automaton()
    for p in all_pil:
        automaton.add_word(p, (p, len(p)))
    automaton.make_automaton()

    owners: dict[str, set[int]] = {}
    pep_il_to_orig: dict[str, set[str]] = {}
    for ind, sub in cand_by_ind.items():
        for p_il, p_orig in zip(sub["peptide_il"], sub["peptide"]):
            owners.setdefault(p_il, set()).add(ind)
            pep_il_to_orig.setdefault(p_il, set()).add(p_orig)

    own_hits: list[dict] = []
    cross_hits: list[dict] = []
    for search_ind, (seq, off) in pools.items():

        def cb(p_il: str, _local_off: int, rec: tuple, search_ind: int = search_ind) -> None:
            _, _, sid, locus, v_call, j_call, cdr3, _aa = rec
            for orig in pep_il_to_orig[p_il]:
                if search_ind in owners[p_il]:
                    own_hits.append(
                        {
                            "individual": search_ind,
                            "peptide": orig,
                            "peptide_il": p_il,
                            "sequence_id": sid,
                            "locus": locus,
                            "v_call": v_call,
                            "j_call": j_call,
                            "cdr3_aa": cdr3,
                        }
                    )
                for o in owners[p_il]:
                    if o != search_ind:
                        cross_hits.append(
                            {
                                "peptide_owner": o,
                                "search_individual": search_ind,
                                "peptide": orig,
                                "peptide_il": p_il,
                                "sequence_id": sid,
                            }
                        )

        scan_pool(il(seq), off, automaton, cb)
        logger.info(f"  scanned Ind{search_ind:02d}")

    own_df = pd.DataFrame(own_hits).drop_duplicates(["individual", "peptide", "sequence_id"])
    own_df.to_csv(out_dir / "peptide_matches.tsv", sep="\t", index=False)
    logger.info(
        f"Own-individual hits: {len(own_df):,} rows; {own_df['peptide'].nunique() if len(own_df) else 0:,} unique peptides"
    )

    cross_df = pd.DataFrame(cross_hits)
    if len(cross_df):
        cross_summary = (
            cross_df.groupby(["peptide_owner", "peptide"])["search_individual"]
            .nunique()
            .reset_index(name="n_other_individuals_with_hit")
        )
    else:
        cross_summary = pd.DataFrame(columns=["peptide_owner", "peptide", "n_other_individuals_with_hit"])
    cross_summary.to_csv(out_dir / "cross_individual_hits.tsv", sep="\t", index=False)

    # All counts collapse I/L (mass spec cannot distinguish the residues), so a
    # peptide and its I/L variant count once.
    cross_il_by_owner: dict[int, set[str]] = {}
    for owner, pil in zip(cross_df.get("peptide_owner", []), cross_df.get("peptide_il", [])):
        cross_il_by_owner.setdefault(int(owner), set()).add(pil)

    summ_rows = []
    for ind, sub in cand_by_ind.items():
        own_il = set(own_df.loc[own_df["individual"] == ind, "peptide_il"])
        cross_il = cross_il_by_owner.get(ind, set())
        summ_rows.append(
            {
                "individual": ind,
                "n_candidate_peptides": int(sub["peptide_il"].nunique()),
                "n_with_self_BCR_hit": len(own_il),
                "n_also_in_other_individuals": len(cross_il),
                "n_individual_specific_BCR_hit": len(own_il - cross_il),
            }
        )
    sumdf = pd.DataFrame(summ_rows).sort_values("individual")
    sumdf.to_csv(out_dir / "peptide_match_summary.tsv", sep="\t", index=False)
    logger.info(f"Per-individual rollup (I/L-collapsed):\n{sumdf.to_string(index=False)}")

    if len(own_df):
        bdf = own_df.merge(
            cross_summary[["peptide_owner", "peptide"]],
            left_on=["individual", "peptide"],
            right_on=["peptide_owner", "peptide"],
            how="left",
            indicator=True,
        )
        spec = (
            bdf[bdf["_merge"] == "left_only"]
            .drop(columns=["peptide_owner", "_merge"])
            .drop_duplicates(["individual", "peptide"])
        )
        spec.to_csv(out_dir / "peptides_for_blast.tsv", sep="\t", index=False)
        logger.info(
            f"Individual-specific BCR hits: {spec['peptide_il'].nunique():,} unique (I/L-collapsed); "
            f"{len(spec):,} (ind, peptide) observations"
        )
        append_matching_report(repertoire_meta, sumdf, spec)


if __name__ == "__main__":
    app()
