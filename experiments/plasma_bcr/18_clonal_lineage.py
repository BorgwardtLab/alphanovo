"""Clonal-lineage check for retained BCR-V peptides (E4).

Each retained peptide is an I/L-collapsed substring of one or more of the owner's
productive antibody reads. This step asks whether those matched reads sit in a
*coherent clonal lineage* in the donor's repertoire -- same V and J gene plus a
similar CDR3 -- as opposed to a coincidental short-window match shared across
unrelated clonotypes. A coherent, expanded lineage licenses "same antibody"
language; an isolated singleton match does not.

For each retained ``(individual, peptide)``:

1. Take its matched records (``peptide_matches.tsv``) and pick the dominant matched
   clonotype: the most frequent ``(v_gene, j_gene)`` among the matches and a
   representative ``cdr3_aa``.
2. In the donor's full productive repertoire (the pool metadata), count reads that
   share that ``(v_gene, j_gene)`` and, among them, reads whose CDR3 is similar to
   the representative (normalised similarity >= ``--cdr3-sim``). That similar set is
   the clonal lineage; its size and repertoire fraction give clonal dominance.
3. Flag ``in_coherent_lineage`` when the lineage has at least ``--min-lineage``
   members (an expanded clone, not a singleton).

Donors are processed one at a time (only the gene/CDR3 columns are read) so the
full-depth repertoires -- millions of records each -- never all sit in memory at
once. CDR3 similarity is computed over unique, length-compatible CDR3 strings and
weighted by their read counts, so a popular V/J gene does not blow up runtime.

Pipeline
--------
::

    results/validated_candidates.tsv
    results/05_bcr_matches/peptide_matches.tsv
    <pools>/pool_S*.meta.parquet
           |
           v
    results/19_clonal_lineage/clonal_lineage.tsv          per-peptide lineage metrics
    results/19_clonal_lineage/clonal_lineage_summary.tsv   per-locus / per-region rollup
"""

from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
import pipeline_core as pc
import typer
from loguru import logger
from plasma_bcr_data import BCR_MATCH_DIR, RESULTS_DIR

app = typer.Typer(add_completion=False)


def gene_of(call: object) -> str:
    """Return the IMGT gene of a (possibly multi-allele) V/J call.

    ``"IGKV1-5*03,IGKV1D-5*03" -> "IGKV1-5"`` (first call, allele stripped).
    """
    if not isinstance(call, str) or not call:
        return ""
    return call.split(",")[0].split("*")[0]


def cdr3_similarity(a: str, b: str) -> float:
    """Normalised CDR3 similarity in ``[0, 1]`` (1 = identical).

    Uses :class:`difflib.SequenceMatcher` so it tolerates length differences from
    junctional diversity without an external Levenshtein dependency.
    """
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def lineage_metrics(rep_vgene: str, rep_jgene: str, rep_cdr3: str, donor: pd.DataFrame, cdr3_sim: float) -> dict:
    """Clonal-lineage metrics for one matched clonotype against the donor repertoire.

    Parameters
    ----------
    rep_vgene, rep_jgene, rep_cdr3 : str
        The representative (dominant) matched clonotype.
    donor : pd.DataFrame
        The donor's full productive repertoire with ``v_gene``/``j_gene``/``cdr3_aa``.
    cdr3_sim : float
        Minimum normalised CDR3 similarity for lineage membership.

    Returns
    -------
    dict
        Lineage size / similarity / dominance metrics.
    """
    vj = donor[(donor["v_gene"] == rep_vgene) & (donor["j_gene"] == rep_jgene)]
    n_vj = len(vj)
    n_donor = len(donor)
    if not rep_cdr3 or n_vj == 0:
        return {
            "rep_v_gene": rep_vgene,
            "rep_j_gene": rep_jgene,
            "rep_cdr3_aa": rep_cdr3,
            "n_vj_records": n_vj,
            "clone_size": 0,
            "max_cdr3_identity": 0.0,
            "mean_cdr3_identity": 0.0,
            "clone_fraction": 0.0,
        }
    # Similarity over unique, length-compatible CDR3s, weighted by read counts.
    lo, hi = len(rep_cdr3) - 2, len(rep_cdr3) + 2
    counts = vj["cdr3_aa"].value_counts()
    counts = counts[[isinstance(c, str) and lo <= len(c) <= hi for c in counts.index]]
    sims = {c: cdr3_similarity(rep_cdr3, c) for c in counts.index}
    in_lin = {c: s for c, s in sims.items() if s >= cdr3_sim}
    clone_size = int(sum(int(counts[c]) for c in in_lin))
    return {
        "rep_v_gene": rep_vgene,
        "rep_j_gene": rep_jgene,
        "rep_cdr3_aa": rep_cdr3,
        "n_vj_records": n_vj,
        "clone_size": clone_size,
        "max_cdr3_identity": round(max(sims.values()), 4) if sims else 0.0,
        "mean_cdr3_identity": round(sum(in_lin.values()) / len(in_lin), 4) if in_lin else 0.0,
        "clone_fraction": round(clone_size / n_donor, 6) if n_donor else 0.0,
    }


def _rollup(kind: str, key: str, sub: pd.DataFrame) -> dict:
    """One summary row: lineage coherence + dominance over a peptide subset."""
    n = len(sub)
    return {
        "group_kind": kind,
        "group": key,
        "n_peptides": int(n),
        "n_coherent_lineage": int(sub["in_coherent_lineage"].sum()) if n else 0,
        "frac_coherent_lineage": round(float(sub["in_coherent_lineage"].mean()), 4) if n else 0.0,
        "median_clone_size": int(sub["clone_size"].median()) if n else 0,
        "median_max_cdr3_identity": round(float(sub["max_cdr3_identity"].median()), 4) if n else 0.0,
        "median_clone_fraction": round(float(sub["clone_fraction"].median()), 6) if n else 0.0,
    }


def _donor_repertoire(ind: int) -> pd.DataFrame:
    """Load one donor's productive repertoire genes (lazy, gene columns only)."""
    meta = pd.read_parquet(pc.POOL_DIR / f"pool_S{ind:02d}.meta.parquet", columns=["v_call", "j_call", "cdr3_aa"])
    meta["v_gene"] = meta["v_call"].map(gene_of)
    meta["j_gene"] = meta["j_call"].map(gene_of)
    return meta


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory (input and output)"),
    cdr3_sim: float = typer.Option(0.8, "--cdr3-sim", help="Min normalised CDR3 similarity for lineage membership"),
    min_lineage: int = typer.Option(2, "--min-lineage", help="Min lineage members to call a coherent clone"),
) -> None:
    """Score each retained peptide's matched clonotype for clonal-lineage coherence."""
    out_dir = results_dir / "19_clonal_lineage"
    out_dir.mkdir(parents=True, exist_ok=True)

    val = pd.read_csv(results_dir / "validated_candidates.tsv", sep="\t")
    matches = pd.read_csv(BCR_MATCH_DIR / "peptide_matches.tsv", sep="\t")
    matches["v_gene"] = matches["v_call"].map(gene_of)
    matches["j_gene"] = matches["j_call"].map(gene_of)
    logger.info(f"Retained peptides: {len(val):,} | matched records: {len(matches):,}")

    region = None
    cdr_path = results_dir / "cdr_overlap.tsv"
    if cdr_path.exists():
        region = pd.read_csv(cdr_path, sep="\t")[["individual", "peptide", "consensus_region"]]

    matches_by_pep = dict(matches.groupby(["individual", "peptide"]))
    rows = []
    for ind in sorted(val["individual"].unique()):
        donor = _donor_repertoire(int(ind))
        logger.info(f"  Ind{int(ind):02d}: productive repertoire = {len(donor):,} records")
        for _, r in val[val["individual"] == ind].iterrows():
            pep = r["peptide"]
            sub = matches_by_pep.get((int(ind), pep))
            if sub is None or sub.empty:
                continue
            vj_counts = sub.groupby(["v_gene", "j_gene"]).size().sort_values(ascending=False)
            rep_vgene, rep_jgene = vj_counts.index[0]
            clon = sub[(sub["v_gene"] == rep_vgene) & (sub["j_gene"] == rep_jgene)]
            cdr3_mode = clon["cdr3_aa"].mode()
            rep_cdr3 = str(cdr3_mode.iloc[0]) if len(cdr3_mode) and isinstance(cdr3_mode.iloc[0], str) else ""
            m = lineage_metrics(rep_vgene, rep_jgene, rep_cdr3, donor, cdr3_sim)
            rows.append(
                {
                    "individual": int(ind),
                    "peptide": pep,
                    "locus": r.get("locus", ""),
                    "n_matched_records": len(sub),
                    "n_matched_clonotypes": int(vj_counts.size),
                    **m,
                    "in_coherent_lineage": m["clone_size"] >= min_lineage,
                }
            )
        del donor

    out = pd.DataFrame(rows)
    if region is not None and not out.empty:
        out = out.merge(region, on=["individual", "peptide"], how="left")
    out.to_csv(out_dir / "clonal_lineage.tsv", sep="\t", index=False)

    agg_rows = [_rollup("locus", str(locus), sub) for locus, sub in out.groupby("locus")]
    agg_rows.append(_rollup("locus", "ALL", out))
    if "consensus_region" in out.columns:
        agg_rows += [_rollup("region", str(g), sub) for g, sub in out.groupby("consensus_region")]
    summ = pd.DataFrame(agg_rows)
    summ.to_csv(out_dir / "clonal_lineage_summary.tsv", sep="\t", index=False)

    n_coh = int(out["in_coherent_lineage"].sum()) if not out.empty else 0
    logger.info(f"Coherent clonal lineage (>= {min_lineage} members): {n_coh}/{len(out)} retained peptides")
    logger.info(f"Summary:\n{summ.to_string(index=False)}")
    logger.info(f"Wrote {out_dir / 'clonal_lineage.tsv'}")


if __name__ == "__main__":
    app()
