"""Collapse per-peptide Unipept taxon hits to an NCBI lowest-common-ancestor table.

`unipept_query.py` emits, per peptide, the NCBI taxon IDs of every matching
protein. This turns that into the same per-peptide, per-rank taxonomy frame the
UHGP Sankey consumes: for each of the seven standard ranks, the taxon name shared
by *all* of a peptide's hits (its LCA at that rank), or NA where the hits disagree.
Ranks below the deepest agreement are NA, so the figure's existing resolved/cummin
logic treats the Unipept path identically to the GTDB one.
"""

import subprocess
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.peptides import normalize_peptide_sequence

app = typer.Typer(add_completion=False)

RANKS = ["domain", "phylum", "class", "order", "family", "genus", "species"]
# 0-based columns of each standard rank in the Unipept lineages.tsv (col 0 = taxon_id,
# then the 28-rank NCBI lineage). Verified against Azorhizobium (taxon 6).
LINEAGE_RANK_COLUMNS = {"domain": 1, "phylum": 6, "class": 9, "order": 12, "family": 16, "genus": 20, "species": 24}


def _read_lz4_tsv(path: Path, usecols: list[int], names: list[str], dtype: object) -> pd.DataFrame:
    """Stream-decompress an lz4 TSV into a DataFrame, treating `\\N` as missing."""
    proc = subprocess.Popen(["lz4", "-dc", str(path)], stdout=subprocess.PIPE)  # noqa: S603, S607
    try:
        frame = pd.read_csv(
            proc.stdout, sep="\t", header=None, usecols=usecols, names=names, na_values="\\N", dtype=dtype
        )
    finally:
        proc.stdout.close()
        returncode = proc.wait()
    # A truncated stream still parses into a shorter, well-formed frame; only the exit
    # status distinguishes a complete table from a silently cut one.
    if returncode != 0:
        raise RuntimeError(f"lz4 -dc {path} exited {returncode}; refusing the possibly truncated table")
    return frame


@app.command()
def main(
    hits: Path = typer.Option(..., help="Per-peptide taxon hits parquet from unipept_query.py."),
    tables: Path = typer.Option(..., help="Unipept tables dir with lineages.tsv.lz4 and taxons.tsv.lz4."),
    out: Path = typer.Option(..., help="Output parquet: peptide, norm, and the seven rank names."),
) -> None:
    """Assign an NCBI LCA per peptide and write a UHGP-shaped taxonomy frame."""
    logger.info(f"loading hits from {hits}")
    hit_df = pd.read_parquet(hits, columns=["peptide", "taxa"])
    hit_df = hit_df[hit_df["taxa"].str.len() > 0].reset_index(drop=True)
    logger.info(f"{len(hit_df):,} peptides with >=1 hit")

    logger.info("loading NCBI lineages")
    lineage = _read_lz4_tsv(
        tables / "lineages.tsv.lz4",
        usecols=[0, *LINEAGE_RANK_COLUMNS.values()],
        names=["taxon", *RANKS],
        dtype="Int64",
    ).set_index("taxon")

    logger.info("loading taxon names")
    names = _read_lz4_tsv(
        tables / "taxons.tsv.lz4", usecols=[0, 1], names=["taxon", "name"], dtype={0: "Int64", 1: "string"}
    ).set_index("taxon")["name"]

    logger.info("exploding peptide -> taxon and joining lineages")
    exploded = hit_df.assign(taxon=hit_df["taxa"].str.split(";")).explode("taxon", ignore_index=True)
    exploded["taxon"] = pd.to_numeric(exploded["taxon"], errors="raise").astype("Int64")
    exploded = exploded.drop(columns="taxa").join(lineage, on="taxon")

    logger.info("computing per-peptide LCA (rank resolved iff all hits share one non-null ancestor)")
    grouped = exploded.groupby("peptide", sort=False)
    lca = pd.DataFrame(index=grouped.size().index)
    for rank in RANKS:
        nunique = grouped[rank].nunique(dropna=True)
        # min ignores NaN; when nunique == 1 every non-null value is identical, so min is that value.
        lca[rank] = grouped[rank].min().where(nunique == 1)

    logger.info("mapping resolved taxon ids to names")
    for rank in RANKS:
        lca[rank] = lca[rank].map(names).astype("string")

    lca = lca.reset_index()
    lca["norm"] = lca["peptide"].map(normalize_peptide_sequence)
    lca = lca[["peptide", "norm", *RANKS]]

    resolved_species = lca["species"].notna().sum()
    resolved_genus = lca["genus"].notna().sum()
    logger.info(f"resolved to genus: {resolved_genus:,}; to species: {resolved_species:,} of {len(lca):,}")
    out.parent.mkdir(parents=True, exist_ok=True)
    lca.to_parquet(out, index=False)
    logger.info(f"wrote {out}")


if __name__ == "__main__":
    app()
