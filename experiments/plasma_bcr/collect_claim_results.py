"""Consolidate the claim-strengthening experiment results across model variants.

Reads the small per-variant result tables written by E1-E5 and emits one markdown
summary (printed and written to ``<OUTPUT>/claim_experiments_summary.md``) so the
figure/text updates can be made from a single place. Missing tables are reported as
``pending`` rather than failing, so this can be run while jobs are still in flight.

- E1  ``13_matching_null_len9/null_summary.tsv``     donor-specificity null (len>=9)
- E2  ``16_imgt_partition/{peptide_strata,stratum_null_summary}.tsv``  germline/SHM split
- E3  ``17_fragment_evidence/fragment_evidence.tsv``  fragment coverage / ions
- E4  ``19_clonal_lineage/clonal_lineage_summary.tsv``  clonal-lineage coherence
- E5  ``06_blast/{retained,human_screen}.tsv``        contaminant invalidations
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from plasma_bcr_data import OUTPUT_DIR

app = typer.Typer(add_completion=False)

VARIANTS = ["peptdeep_1pp", "peptdeep_2pp", "peptdeep_retrained_1pp", "peptdeep_retrained_2pp"]


def _read(fp: Path) -> pd.DataFrame | None:
    return pd.read_csv(fp, sep="\t") if fp.exists() else None


def e1_row(rd: Path) -> dict:
    """E1: repertoire null from the analytical run (p_poisson); decoy from permutation."""
    ana = _read(rd / "20_null_analytic" / "e1_repertoire_null.tsv")
    perm = _read(rd / "13_matching_null_len9" / "null_summary.tsv")
    out: dict = {}
    if perm is not None:
        rep = perm[perm["null_type"] == "repertoire"].iloc[0]
        dec = perm[perm["null_type"] == "decoy"].iloc[0]
        out["decoy_enrich"] = round(rep["observed"] / dec["null_mean"], 1) if dec["null_mean"] else float("inf")
    if ana is not None:
        r = ana.iloc[0]
        out.update(
            retained=int(r["observed_specific"]),
            rep_enrich=round(float(r["enrichment"]), 2),
            rep_fdr=round(float(r["empirical_fdr"]), 3),
            rep_p=float(r["p_poisson"]),
        )
    return out


def e2_rows(rd: Path) -> tuple[dict, pd.DataFrame | None]:
    strata = _read(rd / "16_imgt_partition" / "peptide_strata.tsv")
    nullsum = _read(rd / "16_imgt_partition" / "stratum_null_summary.tsv")
    counts = {}
    if strata is not None:
        vc = strata["germline_status"].value_counts()
        counts = {f"n_{k}": int(v) for k, v in vc.items()}
    return counts, nullsum


def e3_row(rd: Path) -> dict:
    df = _read(rd / "17_fragment_evidence" / "fragment_evidence.tsv")
    if df is None:
        return {}
    return {
        "n_peptides": len(df),
        "med_by_cov": round(float(df["by_coverage"].median()), 3),
        "med_ions": int(df["n_annotated_by"].median()),
        "med_expl": round(float(df["explained_intensity"].median()), 3),
        "frac_full_cov": round(float((df["by_coverage"] >= 0.99).mean()), 3),
    }


def e4_row(rd: Path) -> dict:
    df = _read(rd / "19_clonal_lineage" / "clonal_lineage_summary.tsv")
    if df is None:
        return {}
    allr = df[(df["group_kind"] == "locus") & (df["group"] == "ALL")]
    if allr.empty:
        return {}
    r = allr.iloc[0]
    return {
        "n_coherent": int(r["n_coherent_lineage"]),
        "n_total": int(r["n_peptides"]),
        "frac_coherent": round(float(r["frac_coherent_lineage"]), 3),
        "median_clone": int(r["median_clone_size"]),
    }


def e5_row(rd: Path) -> dict:
    retained = _read(rd / "06_blast" / "retained.tsv")
    human = _read(rd / "06_blast" / "human_screen.tsv")
    out = {}
    if retained is not None:
        out["n_retained"] = int(retained["peptide"].nunique()) if "peptide" in retained else len(retained)
    if human is not None:
        out["human_invalidated"] = int((human["human_verdict"] == "invalidated").sum())
    return out


@app.command()
def main(
    output_dir: Path = typer.Option(OUTPUT_DIR, "--output-dir", help="Root holding results_fulldepth_<variant>"),
    out_md: Path = typer.Option(
        None, "--out-md", help="Markdown output path (default <output>/claim_experiments_summary.md"
    ),
) -> None:
    """Aggregate E1-E5 result tables across the four variants into one markdown summary."""
    out_md = out_md or output_dir / "claim_experiments_summary.md"
    lines = ["# Plasma-BCR claim-strengthening experiments — consolidated results\n"]

    e1 = {v: e1_row(output_dir / f"results_fulldepth_{v}") for v in VARIANTS}
    lines.append("## E1 — full-depth donor-specificity null (len>=9)\n")
    lines.append("| variant | retained | decoy enrich | repertoire enrich | repertoire FDR | p |")
    lines.append("|---|--:|--:|--:|--:|--:|")
    for v in VARIANTS:
        r = e1[v]
        lines.append(
            f"| {v} | {r.get('retained', '-')} | {r.get('decoy_enrich', '-')}x | "
            f"{r.get('rep_enrich', '-')}x | {r.get('rep_fdr', '-')} | {r.get('rep_p', '-')} |"
            if r
            else f"| {v} | pending | | | | |"
        )

    lines.append("\n## E2 — germline / SHM partition + per-stratum repertoire null\n")
    for v in VARIANTS:
        counts, nullsum = e2_rows(output_dir / f"results_fulldepth_{v}")
        lines.append(
            f"\n**{v}** — strata: " + (", ".join(f"{k.replace('n_', '')}={n}" for k, n in counts.items()) or "pending")
        )
        if nullsum is not None:
            lines.append("\n| stratum | observed | null mean | enrichment | FDR | p (Poisson) |")
            lines.append("|---|--:|--:|--:|--:|--:|")
            for _, r in nullsum.iterrows():
                lines.append(
                    f"| {r['stratum']} | {int(r['observed_specific'])} | {r['null_mean']} | "
                    f"{r['enrichment']}x | {r['empirical_fdr']} | {r['p_poisson']:.1e} |"
                )

    lines.append("\n## E3 — MS fragment-ion evidence\n")
    lines.append("| variant | n peptides | median b/y cov | median #ions | median explained | frac full-cov |")
    lines.append("|---|--:|--:|--:|--:|--:|")
    for v in VARIANTS:
        r = e3_row(output_dir / f"results_fulldepth_{v}")
        lines.append(
            f"| {v} | {r['n_peptides']} | {r['med_by_cov']} | {r['med_ions']} | {r['med_expl']} | {r['frac_full_cov']} |"
            if r
            else f"| {v} | pending | | | | |"
        )

    lines.append("\n## E4 — clonal-lineage coherence\n")
    lines.append("| variant | coherent / total | frac coherent | median clone size |")
    lines.append("|---|--:|--:|--:|")
    for v in VARIANTS:
        r = e4_row(output_dir / f"results_fulldepth_{v}")
        lines.append(
            f"| {v} | {r['n_coherent']}/{r['n_total']} | {r['frac_coherent']} | {r['median_clone']} |"
            if r
            else f"| {v} | pending | | |"
        )

    lines.append("\n## E5 — contaminant invalidation (human non-Ig full-length 100%)\n")
    lines.append("| variant | retained | human-invalidated |")
    lines.append("|---|--:|--:|")
    for v in VARIANTS:
        r = e5_row(output_dir / f"results_fulldepth_{v}")
        lines.append(f"| {v} | {r.get('n_retained', '-')} | {r.get('human_invalidated', 'pending')} |")

    text = "\n".join(lines) + "\n"
    out_md.write_text(text)
    logger.info("\n" + text)
    logger.info(f"Wrote {out_md}")


if __name__ == "__main__":
    app()
