"""Anchor-bag mapping of unmatched de novo predictions to the microbial catalogue.

Uses the extend_fasta anchor-bag matcher (streaming) to rescue peptides that exact
matching missed: for each unmatched prediction that carries a bag pattern, stream the
protein catalogue and record which proteins (and thus genomes) contain a composition-
and-mass-equivalent match. Emits ``pattern -> protein / genome`` hits per FASTA shard;
``cli.py fold-bags`` joins them back onto the predictions and onto the taxonomy the same
way the exact ``*_hits.tsv`` do.

The streaming matcher is single-threaded, so parallelism is one task per FASTA shard;
pack the tasks onto idle CPUs of GPU-busy nodes.
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.anchor_bag_matcher import anchor_bag_search_streaming

app = typer.Typer(add_completion=False, help=__doc__)

DEFAULT_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations")


@app.command()
def patterns(output_root: Path = DEFAULT_ROOT, out: Path | None = None) -> None:
    """Extract unique unmatched searchable bag patterns from the matches parquet.

    Every pattern the automaton can seed on is swept, with no anchor-length pre-cut. The cut
    belongs to ``cli.py fold-bags`` instead: sweeping wide once yields the whole
    entrapment-versus-anchor-length curve, where a pre-cut yields a single point and hides
    what the discarded patterns would have cost.
    """
    out = out or (output_root / "matches" / "anchor_bag" / "patterns.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    pm = pd.read_parquet(
        output_root / "matches" / "peptide_matches.parquet",
        columns=["pattern", "searchable", "microbial", "human", "contaminant"],
    )
    for c in ("searchable", "microbial", "human", "contaminant"):
        pm[c] = pm[c].astype("boolean").fillna(value=False)
    unmatched = pm[~(pm["microbial"] | pm["human"] | pm["contaminant"]) & pm["searchable"]]
    pats = unmatched["pattern"].dropna()
    bagged = pats[pats.str.contains(r"\[", regex=True)].unique()
    out.write_text("\n".join(map(str, bagged)) + "\n")
    logger.info(f"unmatched searchable rows={len(unmatched):,}, unique bag patterns={len(bagged):,} -> {out}")


@app.command()
def search(
    shard: Path,
    patterns_file: Path,
    out_tsv: Path,
    source_label: str = "microbial",
    max_proteins_per_pattern: int | None = None,
) -> None:
    """Stream one FASTA shard against the pattern automaton; write pattern->protein/genome hits.

    Retention is uncapped by default because the genome set decides the LCA: capping the
    proteins per pattern drops genomes the pattern really hits, and a peptide whose matched
    genomes are truncated to one clade resolves to a rank its full match set would not
    support. Set a cap only for a yield-counting run that never reaches the taxonomy.
    """
    pats = [ln for ln in patterns_file.read_text().splitlines() if ln]
    logger.info(f"{len(pats):,} patterns; streaming {shard}")
    res = anchor_bag_search_streaming(pats, [(shard, source_label)], max_proteins_per_pattern=max_proteins_per_pattern)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with out_tsv.open("w") as fh:
        fh.write("pattern\tcount\tprotein_id\tgenome\n")
        for pat, prots in res.pattern_to_proteins.items():
            cnt = res.pattern_to_count[pat]
            for pid in prots:
                genome = pid.rsplit("_", 1)[0]
                fh.write(f"{pat}\t{cnt}\t{pid}\t{genome}\n")
                rows += 1
    logger.info(f"matched patterns={len(res.pattern_to_proteins):,}, rows={rows:,} -> {out_tsv}")


if __name__ == "__main__":
    app()
