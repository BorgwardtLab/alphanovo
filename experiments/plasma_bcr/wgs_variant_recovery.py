"""WGS personalized-proteome variant recovery by AlphaNovo de novo plasma peptides (E6).

For every plasma donor we Aho-Corasick scan that donor's non-canonical de novo peptides
against every WGS donor's mutated proteins. A hit *recovers a variant* when its span
covers the variant residue -- so the peptide carries the donor's own germline missense
change, and (being non-canonical) cannot come from the reference allele. Counting these
per (plasma donor x WGS donor) gives an 18x18 matrix whose diagonal-maximising one-to-one
assignment is the WGS<->plasma mapping; the diagonal >> off-diagonal contrast is the
donor-specificity result (a donor's plasma carries its own variants; off-diagonal hits are
shared common variants). Cohort-internal variant frequency stratifies private vs common.

Outputs
-------
``recovery_matrix.tsv``     plasma donor x WGS donor recovered-variant counts
``donor_mapping.tsv``       inferred plasma Ind -> WGS sample + diagonal / best off-diagonal
``recovered_variants.tsv``  matched-pair recoveries (gene, change, peptide, score, cohort freq)
``gene_summary.tsv``        gene -> donors / recoveries (private-variant emphasis)
"""

from __future__ import annotations

import bisect
from collections.abc import Iterator
from pathlib import Path

import ahocorasick
import pandas as pd
import pipeline_core as pc
import typer
import wgs_variant_data as wd
from bcr import il
from loguru import logger
from plasma_bcr_data import RESULTS_DIR
from scipy.optimize import linear_sum_assignment

app = typer.Typer(add_completion=False)
SEP = "*"


def build_variant_pool(variants: list[wd.Variant]) -> tuple[str, list[int], list[wd.Variant]]:
    """Concatenate I/L mutated proteins into one ``*``-separated pool.

    Returns the pool string, per-entry start offsets, and the row-aligned variants, so a
    scan hit can be mapped back to its protein and tested against the variant position.
    """
    seqs = [il(v.seq) for v in variants]
    starts: list[int] = []
    pos = 0
    for s in seqs:
        starts.append(pos)
        pos += len(s) + 1  # +1 for the separator
    return SEP.join(seqs), starts, variants


def recoveries_against(
    automaton: ahocorasick.Automaton, pool: str, starts: list[int], variants: list[wd.Variant]
) -> Iterator[tuple[str, wd.Variant]]:
    """Yield ``(peptide_il, variant)`` for de novo hits that span a variant residue."""
    for end_idx, (pep_il, plen) in automaton.iter(pool):
        start = end_idx - plen + 1
        j = bisect.bisect_right(starts, start) - 1
        if j < 0:
            continue
        v = variants[j]
        entry_start = starts[j]
        if start < entry_start or end_idx >= entry_start + len(il(v.seq)):
            continue  # hit not fully inside this protein (spans a separator)
        var_local = v.pos - 1  # 0-based variant position within the protein/entry
        if start - entry_start <= var_local <= end_idx - entry_start:
            yield pep_il, v


def derive_mapping(matrix: pd.DataFrame, plasma: list[int], wgs: list[str], mode: str) -> dict[int, str]:
    """``plasma Ind -> WGS sample``. ``positional``: Ind{N}<->s{N} with leftovers matched by
    best mutual recovery; ``hungarian``: fit the whole matrix."""
    if mode == "hungarian":
        r, c = linear_sum_assignment(-matrix.to_numpy())
        return {plasma[i]: wgs[j] for i, j in zip(r, c)}
    mapping = {p: f"s{p:02d}" for p in plasma if f"s{p:02d}" in wgs}
    rem_p = [p for p in plasma if p not in mapping]
    rem_s = [s for s in wgs if s not in set(mapping.values())]
    if rem_p and rem_s:
        sub = matrix.loc[[f"Ind{p}" for p in rem_p], rem_s].to_numpy()
        r, c = linear_sum_assignment(-sub)
        for i, j in zip(r, c):
            mapping[rem_p[i]] = rem_s[j]
    return mapping


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Plasma de novo results dir (input)"),
    out_dir: Path = typer.Option(None, "--out-dir", help="Output dir (default <results_dir>/21_wgs_variants)"),
    score_cutoff: float = typer.Option(0.9, "--score-cutoff", help="De novo confidence cutoff"),
    min_len: int = typer.Option(7, "--min-len", help="Minimum de novo peptide length"),
    mapping_mode: str = typer.Option("positional", "--mapping", help="positional|hungarian"),
) -> None:
    """Recover individual germline variants from AlphaNovo de novo plasma peptides."""
    out_dir = out_dir or results_dir / "21_wgs_variants"
    out_dir.mkdir(parents=True, exist_ok=True)

    wgs = wd.samples()
    by_sample = {s: wd.parse_mutated_proteins(s) for s in wgs}
    freq = wd.cohort_frequency(by_sample)
    logger.info(
        f"WGS donors: {len(wgs)} | variants/donor: {min(len(v) for v in by_sample.values())}-"
        f"{max(len(v) for v in by_sample.values())} | distinct cohort variants: {len(freq):,}"
    )
    pools = {s: build_variant_pool(by_sample[s]) for s in wgs}

    denovo = wd.load_noncanonical_denovo(results_dir, score_cutoff, min_len)
    plasma = sorted(int(i) for i in denovo["individual"].unique())
    logger.info(f"plasma donors with de novo: {len(plasma)} | non-canonical peptides: {len(denovo):,}")

    # plasma donor x WGS donor: distinct recovered variants + the detailed records.
    matrix = pd.DataFrame(0, index=[f"Ind{p}" for p in plasma], columns=wgs, dtype=int)
    records: dict[tuple[int, str], list[dict]] = {}
    for p in plasma:
        sub = denovo[denovo["individual"] == p]
        pep_of = dict(zip(sub["peptide_il"], sub["peptide"]))
        score_of = dict(zip(sub["peptide_il"], sub["score"]))
        automaton = pc.build_automaton(sub["peptide_il"])
        for s in wgs:
            pool, starts, variants = pools[s]
            seen: dict[str, dict] = {}
            for pep_il, v in recoveries_against(automaton, pool, starts, variants):
                seen.setdefault(
                    f"{v.key}|{pep_il}",
                    {
                        "plasma": f"Ind{p}",
                        "wgs": s,
                        "gene": v.gene,
                        "accession": v.acc,
                        "change": v.change,
                        "peptide": pep_of[pep_il],
                        "peptide_il": pep_il,
                        "score": round(float(score_of[pep_il]), 4),
                        "cohort_freq": freq[v.key],
                        "private": freq[v.key] == 1,
                    },
                )
            matrix.loc[f"Ind{p}", s] = len({r["change"] + r["accession"] for r in seen.values()})
            records[(p, s)] = list(seen.values())
    matrix.to_csv(out_dir / "recovery_matrix.tsv", sep="\t")

    # Derive the WGS<->plasma mapping. Default is positional Ind{N}<->s{N} (by donor
    # number), which the cohort-private variants independently confirm: a private variant
    # is in exactly one genome and read off exactly one plasma, so each private recovery
    # pins its donor. Leftover donors (a plasma Ind with no same-number WGS, and vice
    # versa) are matched by best mutual recovery. ``--mapping hungarian`` instead fits the
    # whole matrix (over-fits the sparse off-diagonal; kept for comparison).
    n_priv_pairs = {(p, s): sum(r["private"] for r in recs) for (p, s), recs in records.items()}
    matched = derive_mapping(matrix, plasma, wgs, mapping_mode)
    mapping_rows = []
    n_anchored = 0
    for p, s in matched.items():
        diag = int(matrix.loc[f"Ind{p}", s])
        off = sorted(int(matrix.loc[f"Ind{p}", k]) for k in wgs if k != s)
        priv = int(n_priv_pairs.get((p, s), 0))
        n_anchored += priv > 0
        mapping_rows.append(
            {
                "plasma": f"Ind{p}",
                "wgs": s,
                "recovered_on_match": diag,
                "private_on_match": priv,
                "best_off_diagonal": off[-1] if off else 0,
                "median_off_diagonal": off[len(off) // 2] if off else 0,
            }
        )
    mapping = pd.DataFrame(mapping_rows).sort_values("plasma")
    mapping.to_csv(out_dir / "donor_mapping.tsv", sep="\t", index=False)
    diag_total = int(mapping["recovered_on_match"].sum())
    logger.info(
        f"mapping={mapping_mode}: matched recovered total={diag_total} ({diag_total / len(mapping):.1f}/donor) | "
        f"median off-diagonal={mapping['median_off_diagonal'].median():.1f} | "
        f"{n_anchored}/{len(mapping)} donors confirmed by a cohort-private variant"
    )
    logger.info("mapping:\n" + mapping.to_string(index=False))

    # Recovered-variant records on the matched pairs (the headline set).
    rec = pd.DataFrame([r for p, s in matched.items() for r in records[(p, s)]])
    rec = rec.sort_values(["plasma", "private", "score"], ascending=[True, False, False])
    rec.to_csv(out_dir / "recovered_variants.tsv", sep="\t", index=False)
    n_priv = int(rec["private"].sum()) if not rec.empty else 0
    logger.info(
        f"matched-pair recoveries: {len(rec)} peptide-variant pairs | "
        f"{rec['change'].add(rec['accession']).nunique() if not rec.empty else 0} distinct variants | "
        f"{n_priv} private (cohort-unique) | {rec['gene'].nunique() if not rec.empty else 0} genes"
    )

    if not rec.empty:
        gene = (
            rec.groupby("gene")
            .agg(
                donors=("plasma", "nunique"), recoveries=("peptide", "nunique"), min_cohort_freq=("cohort_freq", "min")
            )
            .sort_values(["donors", "recoveries"], ascending=False)
            .reset_index()
        )
        gene.to_csv(out_dir / "gene_summary.tsv", sep="\t", index=False)
        heroes = rec[rec["private"]].drop_duplicates("gene").head(5)
        logger.info(
            "hero private-variant recoveries:\n"
            + heroes[["plasma", "gene", "change", "peptide", "score", "cohort_freq"]].to_string(index=False)
        )
    logger.info(f"wrote {out_dir}/recovery_matrix.tsv, donor_mapping.tsv, recovered_variants.tsv, gene_summary.tsv")


if __name__ == "__main__":
    app()
