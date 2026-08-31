"""Query a local Unipept `sa-server` for peptide -> protein taxon hits.

`sa-server` returns matching proteins (accession + NCBI taxon + functional
annotations) per peptide; it does NOT compute an LCA. This client batches the
peptide list over the HTTP API and writes one row per peptide with the taxon
IDs of every matching protein. LCA assignment over the NCBI lineages happens
downstream, mirroring how the UHGP path assigns taxonomy from GTDB lineages.
"""

import json
import time
import urllib.request
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

app = typer.Typer(add_completion=False)


def _search(server: str, peptides: list[str], *, equate_il: bool, cutoff: int) -> list[dict]:
    body = json.dumps({"peptides": peptides, "equate_il": equate_il, "tryptic": False, "cutoff": cutoff}).encode()
    req = urllib.request.Request(  # noqa: S310 - fixed localhost sa-server, http scheme by design
        f"{server.rstrip('/')}/search",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:  # noqa: S310
        return json.loads(resp.read())


@app.command()
def main(  # noqa: PLR0913
    peptides: Path = typer.Option(..., help="Newline-delimited peptide list."),
    out: Path = typer.Option(..., help="Output parquet: peptide, n_proteins, taxa."),
    server: str = typer.Option("http://localhost:3000", help="sa-server base URL."),
    batch_size: int = typer.Option(1000, help="Peptides per POST /search."),
    cutoff: int = typer.Option(10000, help="Max suffix-array matches per peptide."),
    equate_il: bool = typer.Option(  # noqa: FBT001
        True,  # noqa: FBT003
        help="Treat I and L as equivalent (matches normalize_peptide_sequence).",
    ),
    limit: int = typer.Option(0, help="Only query the first N peptides (0 = all). Used for probing."),
) -> None:
    """Query `sa-server` and write per-peptide taxon hits, logging throughput."""
    all_peptides = [p for p in peptides.read_text().splitlines() if p]
    if limit:
        all_peptides = all_peptides[:limit]
    logger.info(f"querying {len(all_peptides):,} peptides against {server}")

    rows: list[dict] = []
    start = time.monotonic()
    for i in range(0, len(all_peptides), batch_size):
        batch = all_peptides[i : i + batch_size]
        results = _search(server, batch, equate_il=equate_il, cutoff=cutoff)
        by_seq = {r["sequence"]: r for r in results}
        for pep in batch:
            hit = by_seq.get(pep)
            taxa = sorted({p["taxon"] for p in hit["proteins"]}) if hit else []
            rows.append(
                {"peptide": pep, "n_proteins": len(hit["proteins"]) if hit else 0, "taxa": ";".join(map(str, taxa))}
            )
        done = i + len(batch)
        rate = done / (time.monotonic() - start)
        logger.info(f"{done:,}/{len(all_peptides):,} ({rate:,.0f} pep/s)")

    elapsed = time.monotonic() - start
    logger.info(f"done: {len(rows):,} peptides in {elapsed:,.1f}s ({len(rows) / elapsed:,.0f} pep/s)")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    logger.info(f"wrote {out}")


if __name__ == "__main__":
    app()
