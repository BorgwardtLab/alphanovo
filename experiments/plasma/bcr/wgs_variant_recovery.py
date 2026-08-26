"""WGS personalized-proteome variant recovery by AlphaNovo de novo plasma peptides (E6).

For every plasma donor we Aho-Corasick scan that donor's candidate de novo peptides against
every WGS donor's mutated proteins. A hit *recovers a variant* when its span covers the
variant residue -- so the peptide carries the donor's own germline missense change, and
(being non-canonical) cannot come from the reference allele. Counting these per
(plasma donor x WGS donor) gives an 18x18 matrix whose diagonal-maximising one-to-one
assignment is the WGS<->plasma mapping; the diagonal >> off-diagonal contrast is the
donor-specificity result (a donor's plasma carries its own variants; off-diagonal hits are
shared common variants). Cohort-internal variant frequency stratifies private vs common.

Candidates come from :func:`plasma_bcr_data.load_candidates`, the same population every other
matching stage consumes: non-canonical AlphaNovo calls that the paired DIA run of the *same*
donor independently identified at 1% FDR. Without that gate this stage would rest on de novo
sequences with no second acquisition behind them, and its counts would not be comparable to
the nulls the other stages report. Matching is the relation the search FASTA was built with,
the same one every other matching stage asks -- the peptide's own spelling, a protein filling
its unresolved region (anchor-bag pattern), an equal-mass substitution, and a
carbamidomethylated cysteine spelled ``CG``/``GC`` -- and every layer still has to span the
variant residue. For the string layers the span is evaluated on the matched string, not on the
peptide, because a mass-equivalent substitution shifts length; for the pattern layer, which
reports the protein it matched rather than the offset, the span is established by masking the
variant residue (see :func:`variant_references`).

Outputs
-------
``recovery_matrix.tsv``     plasma donor x WGS donor recovered-variant counts
``donor_mapping.tsv``       inferred plasma Ind -> WGS sample + diagonal / best off-diagonal
``recovered_variants.tsv``  matched-pair recoveries (gene, change, peptide, score, cohort freq)
``gene_summary.tsv``        gene -> donors / recoveries (private-variant emphasis)
``donor_mapping_stats.json``  matched vs off-diagonal medians, paired Wilcoxon, row-maximum count
"""

from __future__ import annotations

import bisect
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import ahocorasick
import pandas as pd
import pipeline_core as pc
import typer
import wgs_variant_data as wd
from bcr import il
from loguru import logger
from plasma_bcr_data import (
    DEFAULT_DIA_CONFIRMED_ROOT,
    DEFAULT_MATCH_MIN_LEN,
    DEFAULT_SCORE_CUTOFF,
    RESULTS_DIR,
    load_candidates,
)
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon

from alphanovo.utils.mass_equivalent import build_swap_table

app = typer.Typer(add_completion=False)
SEP = "*"


@dataclass(frozen=True)
class VariantPool:
    """One WGS donor's mutated proteins concatenated into a single scannable string.

    Attributes
    ----------
    seq : str
        I/L-collapsed mutated proteins joined by ``*``, which no peptide contains.
    starts : list[int]
        Ascending offset of every entry in ``seq``.
    seqs : list[str]
        The I/L-collapsed proteins themselves, row-aligned with ``starts``. The anchor-bag layer
        reports which reference entry a pattern matched rather than where, so it needs the
        proteins as separate entries; they are the pieces ``seq`` is joined from, not a copy.
    variants : list[wd.Variant]
        The variant carried by each entry, row-aligned with ``starts``.
    """

    seq: str
    starts: list[int]
    seqs: list[str]
    variants: list[wd.Variant]


def build_variant_pool(variants: list[wd.Variant]) -> VariantPool:
    """Concatenate I/L mutated proteins into one ``*``-separated pool.

    The per-entry offsets let a scan hit be mapped back to its protein and tested against
    the variant position.
    """
    seqs = [il(v.seq) for v in variants]
    starts: list[int] = []
    pos = 0
    for s in seqs:
        starts.append(pos)
        pos += len(s) + 1  # +1 for the separator
    return VariantPool(seq=SEP.join(seqs), starts=starts, seqs=seqs, variants=variants)


def recoveries_against(
    automaton: ahocorasick.Automaton, hit_index: dict[str, set[str]], pool: VariantPool
) -> Iterator[tuple[str, str, wd.Variant]]:
    """Yield ``(matched_string, peptide_il, variant)`` for hits that span a variant residue.

    Matching somewhere inside a mutated protein is not evidence: the rest of that protein is
    reference sequence and would match every donor. The span is measured on the matched
    string rather than on the peptide, because a mass-equivalent substitution changes its
    length; ``hit_index`` carries each matched string back to the peptides that generated it.
    """
    for end_idx, (matched_il, hit_len) in automaton.iter(pool.seq):
        start = end_idx - hit_len + 1
        j = bisect.bisect_right(pool.starts, start) - 1
        if j < 0:
            continue
        variant = pool.variants[j]
        entry_start = pool.starts[j]
        if end_idx >= entry_start + len(variant.seq):
            continue  # hit not fully inside this protein (spans a separator)
        var_local = variant.pos - 1  # 0-based variant position within the protein/entry
        if start - entry_start <= var_local <= end_idx - entry_start:
            for pep_il in hit_index[matched_il]:
                yield matched_il, pep_il, variant


def variant_references(pool: VariantPool) -> tuple[dict[str, str], dict[str, str]]:
    """Per-protein references for the anchor-bag layer: as sequenced, and with the variant masked.

    The layer reports which entries a pattern matched, not where, so the span requirement cannot
    be tested on an offset the way :func:`recoveries_against` tests it. Masking the variant
    residue with the separator -- which is neither an anchor residue nor a bag member, so no
    pattern matches across it -- answers the same question: a pattern that matches a protein and
    stops matching it masked can only have matched over the variant residue. A protein holding a
    second match away from the variant keeps matching when masked and hides the spanning one, so
    the test errs toward reporting no recovery.

    Parameters
    ----------
    pool : VariantPool
        The WGS donor's mutated proteins.

    Returns
    -------
    tuple[dict[str, str], dict[str, str]]
        Entry row (as a string) to the protein, and to the same protein with its variant residue
        replaced by the separator.
    """
    assert pool.variants, "no variant to build a reference from"
    assert len(pool.seqs) == len(pool.variants), "proteins and variants disagree on the entry count"
    full: dict[str, str] = {}
    masked: dict[str, str] = {}
    for entry, (seq, variant) in enumerate(zip(pool.seqs, pool.variants, strict=True)):
        var_local = variant.pos - 1
        assert 0 <= var_local < len(seq), f"{variant.key} sits outside the protein it was applied to"
        full[str(entry)] = seq
        masked[str(entry)] = seq[:var_local] + SEP + seq[var_local + 1 :]
    return full, masked


def bag_recoveries_against(patterns: dict[str, set[str]], pool: VariantPool) -> Iterator[tuple[str, str, wd.Variant]]:
    """Yield ``(pattern, peptide_il, variant)`` for bag matches that span a variant residue.

    Parameters
    ----------
    patterns : dict[str, set[str]]
        Pattern to the peptides it stands for, from :func:`pipeline_core.bag_patterns`.
    pool : VariantPool
        The WGS donor's mutated proteins.

    Yields
    ------
    tuple[str, str, wd.Variant]
        The pattern that matched, the peptide it stands for, and the variant it spans.
    """
    assert patterns, "no searchable bag pattern to look for"
    assert pool.variants, "no variant to search"
    full, masked = variant_references(pool)
    matched = pc.bag_hits(patterns, full, find_any=False)
    off_variant = pc.bag_hits(patterns, masked, find_any=False) if matched else {}
    for pep_il, witnesses in matched.items():
        for pattern, entry in witnesses - off_variant.get(pep_il, set()):
            yield pattern, pep_il, pool.variants[int(entry)]


def recovery_record(
    plasma: int, sample: str, variant: wd.Variant, peptide: str, peptide_il: str, score: float, cohort_freq: int
) -> dict:
    """One ``recovered_variants.tsv`` row, before its witnesses and layers are joined onto it."""
    assert peptide, "a recovery with no peptide is not a recovery"
    assert cohort_freq >= 1, "a recovered variant is carried by at least the genome it was read from"
    return {
        "plasma": f"Ind{plasma}",
        "wgs": sample,
        "gene": variant.gene,
        "accession": variant.acc,
        "change": variant.change,
        "peptide": peptide,
        "peptide_il": peptide_il,
        "score": round(float(score), 4),
        "cohort_freq": cohort_freq,
        "private": cohort_freq == 1,
    }


def derive_mapping(matrix: pd.DataFrame, plasma: list[int], wgs: list[str], mode: str) -> dict[int, str]:
    """``plasma Ind -> WGS sample``.

    ``positional`` (default): the **explicit cohort pairing, strict identity Ind{N} = s{N}**
    (plasma donor Ind_i and WGS sample s_i are the same individual). A plasma donor with no
    same-number WGS (e.g. Ind4, since s04 is absent) is left **unmatched** -- not
    force-paired to a leftover sample (e.g. s19, which has no plasma). ``hungarian``: fit the
    whole matrix (over-fits the sparse off-diagonal; kept only for comparison).
    """
    if mode == "hungarian":
        r, c = linear_sum_assignment(-matrix.to_numpy())
        return {plasma[i]: wgs[j] for i, j in zip(r, c)}
    return {p: f"s{p:02d}" for p in plasma if f"s{p:02d}" in wgs}


def write_donor_mapping_stats(out_dir: Path) -> dict[str, float | int | str]:
    """Summarise ``donor_mapping.tsv`` and test matched against off-diagonal recovery.

    The test is paired over donors because both numbers in a comparison come from the same
    plasma donor's row of the recovery matrix: ``recovered_on_match`` is that donor's cell
    against its own genome and ``median_off_diagonal`` is the same donor's typical cell
    against the other genomes. A donor's overall recovery count depends on how deeply that
    plasma was sequenced and how many variants its genome carries, so the donors are not
    exchangeable and an unpaired test would compare that between-donor spread instead of the
    within-donor matched-vs-mismatched contrast. One-sided (``alternative="greater"``):
    the claim is that a donor's own genome explains more of its peptides, not merely that the
    two differ. Donors whose matched and off-diagonal counts tie carry no directional
    information and are dropped by ``zero_method="wilcox"``, so the reported statistic is over
    ``n_pairs_nonzero_difference`` donors.

    Parameters
    ----------
    out_dir
        Directory holding ``donor_mapping.tsv``; ``donor_mapping_stats.json`` is written
        beside it.

    Returns
    -------
    dict
        The statistics written to ``donor_mapping_stats.json``.

    Raises
    ------
    FileNotFoundError
        If ``out_dir`` holds no ``donor_mapping.tsv``.
    """
    mapping_path = out_dir / "donor_mapping.tsv"
    if not mapping_path.is_file():
        msg = f"no donor mapping table to summarise: {mapping_path} does not exist"
        raise FileNotFoundError(msg)
    mapping = pd.read_csv(mapping_path, sep="\t")
    matched = mapping["recovered_on_match"]
    off = mapping["median_off_diagonal"]
    test = wilcoxon(matched, off, alternative="greater", zero_method="wilcox")
    stats = {
        "n_pairs": len(mapping),
        "n_pairs_nonzero_difference": int((matched != off).sum()),
        "median_recovered_on_match": float(matched.median()),
        "median_off_diagonal": float(off.median()),
        "wilcoxon_alternative": "greater",
        "wilcoxon_statistic": float(test.statistic),
        "wilcoxon_p": float(test.pvalue),
        "n_matched_above_all_off_diagonal": int((matched > mapping["best_off_diagonal"]).sum()),
    }
    (out_dir / "donor_mapping_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    logger.info(
        f"{stats['n_pairs']} donor-WGS pairs: median recovered on match {stats['median_recovered_on_match']:.1f} "
        f"vs median off-diagonal {stats['median_off_diagonal']:.1f} | one-sided paired Wilcoxon "
        f"W={stats['wilcoxon_statistic']:g} P={stats['wilcoxon_p']:.4g} over "
        f"{stats['n_pairs_nonzero_difference']} non-tied donors | "
        f"{stats['n_matched_above_all_off_diagonal']}/{stats['n_pairs']} donors whose matched cell beats "
        "every off-diagonal cell in its row"
    )
    return stats


@app.command("recover")
def recover(
    out_dir: Path = typer.Option(RESULTS_DIR / "21_wgs_variants", "--out-dir", help="Output directory"),
    score_cutoff: float = typer.Option(DEFAULT_SCORE_CUTOFF, "--score-cutoff", help="De novo confidence cutoff"),
    min_len: int = typer.Option(DEFAULT_MATCH_MIN_LEN, "--min-len", help="Minimum de novo peptide length"),
    dia_confirmed_root: Path = typer.Option(
        DEFAULT_DIA_CONFIRMED_ROOT,
        "--dia-confirmed-root",
        help="dia_search cohort whose peptide_confirmations.tsv gates candidates on 1% DIA FDR.",
    ),
    mass_equiv: Annotated[  # noqa: FBT002
        bool,
        typer.Option(
            "--mass-equiv/--exact",
            help="Match peptides to mutated proteins through mass-equivalent substitutions, not exact identity.",
        ),
    ] = True,
    mapping_mode: str = typer.Option("positional", "--mapping", help="positional|hungarian"),
) -> None:
    """Recover individual germline variants from AlphaNovo de novo plasma peptides."""
    out_dir.mkdir(parents=True, exist_ok=True)

    wgs = wd.samples()
    by_sample = {s: wd.parse_mutated_proteins(s) for s in wgs}
    freq = wd.cohort_frequency(by_sample)
    logger.info(
        f"WGS donors: {len(wgs)} | variants/donor: {min(len(v) for v in by_sample.values())}-"
        f"{max(len(v) for v in by_sample.values())} | distinct cohort variants: {len(freq):,}"
    )
    pools = {s: build_variant_pool(by_sample[s]) for s in wgs}

    ungated = load_candidates(score_cutoff, min_len)
    gated = load_candidates(score_cutoff, min_len, dia_confirmed_root)
    logger.info(
        f"candidates: {len(ungated):,} (donor, peptide) rows ungated -> {len(gated):,} confirmed at 1% DIA FDR "
        f"({len(gated) / len(ungated):.1%}) from {dia_confirmed_root}"
    )
    # I/L spellings of one call are one observation; the highest-scoring spelling represents it.
    denovo = gated.sort_values("score", ascending=False).drop_duplicates(["individual", "peptide_il"])
    plasma = sorted(int(i) for i in denovo["individual"].unique())
    logger.info(
        f"plasma donors with candidates: {len(plasma)} | distinct (donor, I/L peptide): {len(denovo):,} | "
        f"matching={'mass_equivalent' if mass_equiv else 'exact'}"
    )
    swap_table = build_swap_table() if mass_equiv else None
    modified: dict[str, set[str]] | None = None
    cohort_patterns: dict[str, set[str]] = {}
    if mass_equiv:
        bags, modified = pc.query_side_inputs(denovo)
        cohort_patterns, unsearchable = pc.bag_patterns(bags)
        logger.info(
            f"query side inputs: {len(cohort_patterns):,} distinct searchable anchor-bag patterns "
            f"({len(unsearchable):,} peptides have no anchor long enough to search) | "
            f"{len(modified):,} peptides carry a carbamidomethyl site"
        )

    # plasma donor x WGS donor: distinct recovered variants + the detailed records.
    matrix = pd.DataFrame(0, index=[f"Ind{p}" for p in plasma], columns=wgs, dtype=int)
    records: dict[tuple[int, str], list[dict]] = {}
    for p in plasma:
        sub = denovo[denovo["individual"] == p]
        pep_of = dict(zip(sub["peptide_il"], sub["peptide"]))
        score_of = dict(zip(sub["peptide_il"], sub["score"]))
        # One search index per plasma donor, reused across every WGS donor's proteins: the
        # queries are the donor's peptides, the databases are the 19 genomes.
        automaton, hit_index = pc.build_search_index(
            sub["peptide_il"], mass_equiv=mass_equiv, swap_table=swap_table, modified=modified
        )
        owned = set(sub["peptide_il"])
        patterns = {
            pattern: peptides & owned for pattern, peptides in cohort_patterns.items() if not peptides.isdisjoint(owned)
        }
        for s in wgs:
            seen: dict[str, dict] = {}
            spellings: dict[str, set[str]] = {}
            layers: dict[str, set[str]] = {}
            for matched_il, pep_il, v in recoveries_against(automaton, hit_index, pools[s]):
                key = f"{v.key}|{pep_il}"
                spellings.setdefault(key, set()).add(matched_il)
                layers.setdefault(key, set()).add("exact" if matched_il == pep_il else "mass_equivalent")
                if key not in seen:
                    seen[key] = recovery_record(p, s, v, pep_of[pep_il], pep_il, score_of[pep_il], freq[v.key])
            if patterns:
                for pattern, pep_il, v in bag_recoveries_against(patterns, pools[s]):
                    key = f"{v.key}|{pep_il}"
                    spellings.setdefault(key, set()).add(pattern)
                    layers.setdefault(key, set()).add("anchor_bag")
                    if key not in seen:
                        seen[key] = recovery_record(p, s, v, pep_of[pep_il], pep_il, score_of[pep_il], freq[v.key])
            for key, record in seen.items():
                record["matched_spellings"] = ";".join(sorted(spellings[key]))
                record["match_layer"] = ";".join(sorted(layers[key]))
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
    write_donor_mapping_stats(out_dir)
    logger.info(
        f"wrote {out_dir}/recovery_matrix.tsv, donor_mapping.tsv, recovered_variants.tsv, gene_summary.tsv, "
        "donor_mapping_stats.json"
    )


@app.command("mapping-stats")
def mapping_stats(
    out_dir: Path = typer.Option(
        RESULTS_DIR / "21_wgs_variants",
        "--out-dir",
        help="Directory holding a donor_mapping.tsv from an earlier recover run.",
    ),
) -> None:
    """Summarise an existing ``donor_mapping.tsv`` without redoing the variant search."""
    write_donor_mapping_stats(out_dir)


if __name__ == "__main__":
    app()
