"""Match candidate non-canonical peptides against per-individual BCR repertoires.

Candidate peptides (non-canonical, score >= cutoff, length >= min) are matched (I=L) against
every individual's productive ``sequence_alignment_aa`` pool. A peptide is
*individual-specific* when its owner's pool explains it and no other pool does.

Under ``--mass-equiv`` the relation is the one the search FASTA was built with, so a peptide
counted as explained here is explained the same way in every other panel: the peptide's own
spelling, a record filling its unresolved region (anchor-bag pattern), an equal-mass
substitution, and a carbamidomethylated cysteine spelled ``CG``/``GC``. The first, third and
fourth layers are query-side string expansions and ride one Aho-Corasick scan per pool; the
anchor-bag layer is a pattern, not a string, so it is searched per pool separately. ``--exact``
drops every expansion and asks for literal identity as a comparison.

Two passes (memory-bounded at full depth):

1. A membership pass records only *which individuals'* pools explain each peptide
   (sets, no per-record rows) -> self-hit / cross / individual-specific counts.
2. For the individual-specific peptides only, a second pass over the owner pool
   collects the matched records (with V/J/CDR3 metadata) for BLAST + region steps,
   reusing the membership pass's search index and stamping the layer onto each row.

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

import json
from pathlib import Path
from typing import Annotated

import ahocorasick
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

from alphanovo.utils.mass_equivalent import build_swap_table

MATCHING_MARKER = "\n## BCR-seq matching results"
# Which layer of the relation explained a record: the peptide's own spelling, an equal-mass
# substitution of it (swap or carbamidomethyl), or a repertoire record filling its unresolved
# region. Stamped onto every match row so a reader can report the evidence rather than assume
# the strongest one.
MATCH_LAYERS = ("exact", "mass_equivalent", "anchor_bag")

app = typer.Typer(add_completion=False)


def append_matching_report(
    repertoire_meta: list[dict], sumdf: pd.DataFrame, spec: pd.DataFrame, *, mass_equiv: bool
) -> None:
    """Append (or refresh) the BCR-seq matching section of REPORT.md (I/L-collapsed counts)."""
    assert not sumdf.empty, "no per-individual matching rollup to report"
    assert "match_layer" in spec.columns, "match rows carry no evidence layer to report"
    layers = spec["match_layer"].value_counts()
    md = [
        "\n## BCR-seq matching results\n",
        f"Matching relation: **{'mass_equivalent' if mass_equiv else 'exact'}** substring matching (I/L-collapsed; "
        "see `matching_relation.json` in this stage's output directory). The mass-equivalent relation is the one "
        "the search FASTA was built with: the peptide's own spelling, a repertoire record filling its unresolved "
        "region (anchor-bag), an equal-mass substitution, and a carbamidomethylated cysteine spelled `CG`/`GC`.\n",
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
    md.append(
        "- Evidence layer of the matched records: "
        + ", ".join(f"{layer} {int(count)}" for layer, count in layers.items())
        + "\n"
    )
    md.append("- 'individual-specific' means absent from the 17 other sequenced repertoires, not the population.\n")

    rep_path = RESULTS_DIR / "REPORT.md"
    text = rep_path.read_text(encoding="utf-8")
    if MATCHING_MARKER in text:
        text = text.split(MATCHING_MARKER)[0]
    rep_path.write_text(text + "".join(md), encoding="utf-8")


def match_row(ind: int, peptide: str, peptide_il: str, spelling: str, layer: str, record: pd.Series) -> dict:
    """One ``peptide_matches.tsv`` row: the record that explained a peptide, and how.

    ``spelling`` is what the repertoire actually held -- the peptide itself under the exact layer,
    an equal-mass variant under the mass-equivalent layer, and the bag pattern the record filled
    under the anchor-bag layer, where no single substring stands for the match.
    """
    assert layer in MATCH_LAYERS, f"{layer} is not one of the relation's layers {MATCH_LAYERS}"
    assert spelling, "a match whose spelling is empty explains nothing"
    return {
        "individual": ind,
        "peptide": peptide,
        "peptide_il": peptide_il,
        "matched_spelling": spelling,
        "match_layer": layer,
        "sequence_id": record["sequence_id"],
        "locus": record["locus"],
        "v_call": record["v_call"],
        "j_call": record["j_call"],
        "cdr3_aa": record["cdr3_aa"],
    }


def collect_records(
    pool: pc.Pool,
    specific_il: set[str],
    orig_by_il: dict[str, set[str]],
    ind: int,
    *,
    automaton: ahocorasick.Automaton,
    variant_index: dict[str, set[str]],
    patterns: dict[str, set[str]],
) -> list[dict]:
    """Map every individual-specific peptide back to the owner records that explain it.

    The membership pass already found these peptides, possibly through an equal-mass variant or
    through a record filling the unresolved region rather than through the literal spelling, so
    this pass has to ask the same relation or an individual-specific peptide ends up with no
    record. It reuses the automaton and variant index the membership pass built instead of
    rebuilding a narrower one per individual, and restricts the anchor-bag patterns to the
    peptides that survived specificity.

    Parameters
    ----------
    pool : pc.Pool
        The owner's pool.
    specific_il : set[str]
        The owner's individual-specific peptides.
    orig_by_il : dict[str, set[str]]
        Peptide_il to the original spellings the owner's candidates carried.
    ind : int
        The owning individual.
    automaton : ahocorasick.Automaton
        Automaton over every search string, from :func:`pc.build_search_index`.
    variant_index : dict[str, set[str]]
        Search string to peptides, from :func:`pc.build_search_index`.
    patterns : dict[str, set[str]]
        Pattern to peptides, from :func:`pc.bag_patterns`; empty under exact matching.

    Returns
    -------
    list[dict]
        One row per (peptide, record, witness), each naming the layer that explained it.
    """
    if not specific_il:
        return []
    assert specific_il <= orig_by_il.keys(), "an individual-specific peptide carries no original spelling"
    assert ind > 0, "individuals are numbered from 1"

    meta = pool.load_meta()
    rows: list[dict] = []
    for end_idx, (matched_il, plen) in automaton.iter(pool.il_seq):
        explained = variant_index[matched_il]
        if explained.isdisjoint(specific_il):
            continue
        j = int(np.searchsorted(pool.starts, end_idx - plen + 1, side="right") - 1)
        rec = meta.iloc[j]
        for pep_il in explained:
            if pep_il not in specific_il:
                continue
            layer = "exact" if matched_il == pep_il else "mass_equivalent"
            rows.extend(match_row(ind, orig, pep_il, matched_il, layer, rec) for orig in sorted(orig_by_il[pep_il]))

    owned_patterns = {
        pattern: peptides & specific_il
        for pattern, peptides in patterns.items()
        if not peptides.isdisjoint(specific_il)
    }
    if owned_patterns:
        for pep_il, witnesses in pc.bag_hits(owned_patterns, pc.record_reference(pool)).items():
            for pattern, entry in sorted(witnesses):
                rec = meta.iloc[int(entry)]
                rows.extend(
                    match_row(ind, orig, pep_il, pattern, "anchor_bag", rec) for orig in sorted(orig_by_il[pep_il])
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
    mass_equiv: Annotated[  # noqa: FBT002
        bool,
        typer.Option(
            "--mass-equiv/--exact",
            help="Match peptides to repertoires through mass-equivalent substitutions (project default); "
            "--exact restricts matching to literal identity as a comparison.",
        ),
    ] = True,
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

    swap_table = build_swap_table() if mass_equiv else None
    patterns: dict[str, set[str]] = {}
    modified: dict[str, set[str]] | None = None
    if mass_equiv:
        bags, modified = pc.query_side_inputs(cand)
        patterns, unsearchable = pc.bag_patterns(bags)
        logger.info(
            f"Query side inputs: {len(bags):,} peptides carry an anchor-bag pattern "
            f"({len(patterns):,} distinct searchable patterns; {len(unsearchable):,} peptides have no anchor long "
            f"enough to search) | {len(modified):,} carry a carbamidomethyl site"
        )
    automaton, variant_index = pc.build_search_index(
        owners.keys(), mass_equiv=mass_equiv, swap_table=swap_table, modified=modified
    )
    hits = pc.relation_hits(
        automaton,
        [pools[ind].il_seq for ind in range(1, N_INDIVIDUALS + 1)],
        list(range(1, N_INDIVIDUALS + 1)),
        variant_index=variant_index,
        patterns=patterns,
    )
    (out_dir / "matching_relation.json").write_text(
        json.dumps(
            {
                "matching": "mass_equivalent" if mass_equiv else "exact",
                "layers": list(MATCH_LAYERS) if mass_equiv else ["exact"],
            },
            indent=2,
        )
        + "\n"
    )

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
            for orig in orig_by_ind_il[ind][p_il]:
                cross_rows.append({"peptide_owner": ind, "peptide": orig, "n_other_individuals_with_hit": n_other})
    sumdf = pd.DataFrame(summ_rows).sort_values("individual")
    sumdf.to_csv(out_dir / "peptide_match_summary.tsv", sep="\t", index=False)
    pd.DataFrame(cross_rows).to_csv(out_dir / "cross_individual_hits.tsv", sep="\t", index=False)
    logger.info(f"Per-individual rollup (I/L-collapsed):\n{sumdf.to_string(index=False)}")

    own_rows = []
    for ind, spec_il in specific_by_ind.items():
        own_rows.extend(
            collect_records(
                pools[ind],
                spec_il,
                orig_by_ind_il[ind],
                ind,
                automaton=automaton,
                variant_index=variant_index,
                patterns=patterns,
            )
        )
    own_df = pd.DataFrame(own_rows).drop_duplicates(["individual", "peptide", "sequence_id"])
    own_df.to_csv(out_dir / "peptide_matches.tsv", sep="\t", index=False)

    spec = own_df.drop_duplicates(["individual", "peptide"]).reset_index(drop=True)
    spec.to_csv(out_dir / "peptides_for_blast.tsv", sep="\t", index=False)
    logger.info(
        f"Individual-specific BCR hits: {spec['peptide_il'].nunique():,} unique (I/L-collapsed); "
        f"{len(spec):,} (ind, peptide) observations"
    )
    append_matching_report(repertoire_meta, sumdf, spec, mass_equiv=mass_equiv)


if __name__ == "__main__":
    app()
