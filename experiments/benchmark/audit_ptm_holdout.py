"""Attest that the v0.8.3 PTM holdout is absent from the corpus the checkpoint was trained on.

The holdout is peptide-pool-defined: ``_build/ptm_holdout_pool.txt`` lists the backbones routed to
the ``ptm_holdout`` split, stored I/L-collapsed. Every training split descends from
``_build/gathered/train``, so a pool peptide appearing in any of them means a peptide withheld for
evaluation also carried gradient updates.

Two commands, because the two leakage routes need different verdicts:

``scan``
    Intersect the pool against one split's ``sequence`` column. A hit in a *train* split is
    disqualifying. A hit in *validation* is model-selection leakage, not gradient leakage: the
    checkpoint was chosen on ``val/pep_recall``, so those peptides bias selection rather than
    weights. Both are reported; only the caller can judge which matters.

``impact``
    Given a peptide list, quantify how much of the evaluation subset it touches, per modification
    stratum. This turns a "107 peptides overlap" headline into the number that decides whether the
    builder must exclude them.

Example
-------
>>> from experiments.benchmark.audit_ptm_holdout import collapse_il
>>> collapse_il("PEPTIDEK")
'PEPTLDEK'
"""

import collections
import json
from pathlib import Path

import pyarrow as pa
import typer
from loguru import logger

app = typer.Typer(add_completion=False, help=__doc__)


def collapse_il(sequence: str) -> str:
    """Collapse isoleucine onto leucine, the convention the holdout pool is stored in.

    Parameters
    ----------
    sequence : str
        Bare amino-acid sequence.

    Returns
    -------
    str
        The sequence with every ``I`` rewritten to ``L``.

    Example
    -------
    >>> collapse_il("IIILLL")
    'LLLLLL'
    """
    return sequence.replace("I", "L")


def load_pool(path: Path) -> set[str]:
    """Read a holdout peptide pool as an I/L-collapsed set."""
    peptides = {collapse_il(line.strip()) for line in path.read_text().splitlines() if line.strip()}
    if not peptides:
        raise ValueError(f"empty peptide pool: {path}")
    return peptides


def _sequences(split_dir: Path) -> tuple[list[str], int]:
    """Yield the ``sequence`` column of every Arrow shard in a split, with the shard count."""
    shards = sorted(split_dir.glob("data-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"no Arrow shards in {split_dir}")
    sequences: list[str] = []
    for shard in shards:
        with pa.memory_map(str(shard), "rb") as source:
            table = pa.ipc.open_stream(source).read_all()
        sequences.extend(table.column("sequence").to_pylist())
    return sequences, len(shards)


@app.command()
def scan(
    split: Path = typer.Option(..., help="Arrow split directory to scan"),
    pool: Path = typer.Option(..., help="Holdout peptide pool, one bare sequence per line"),
    out: Path | None = typer.Option(None, help="Write the verdict as JSON here"),
) -> None:
    """Intersect a holdout peptide pool against one split's peptide column."""
    wanted = load_pool(pool)
    sequences, n_shards = _sequences(split)
    hits: collections.Counter[str] = collections.Counter()
    for sequence in sequences:
        if collapse_il(sequence) in wanted:
            hits[sequence] += 1

    verdict = {
        "split": str(split),
        "pool": str(pool),
        "pool_peptides": len(wanted),
        "shards_scanned": n_shards,
        "rows_scanned": len(sequences),
        "hit_psms": sum(hits.values()),
        "hit_peptides": len(hits),
        "peptides": dict(hits),
    }
    logger.info(
        f"{split.name}: {verdict['rows_scanned']:,} rows, "
        f"{verdict['hit_psms']:,} hit PSMs on {verdict['hit_peptides']:,} peptides"
    )
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(verdict, indent=1))
    typer.echo(json.dumps({k: v for k, v in verdict.items() if k != "peptides"}, indent=1))


@app.command()
def impact(
    subset: Path = typer.Option(..., help="Evaluation subset Arrow directory"),
    peptides: Path = typer.Option(..., help="JSON verdict from `scan`, or a newline-delimited peptide list"),
    out: Path | None = typer.Option(None, help="Write the per-stratum impact as JSON here"),
) -> None:
    """Quantify how much of an evaluation subset a peptide list touches, per modification."""
    text = peptides.read_text()
    if peptides.suffix == ".json":
        listed = {collapse_il(p) for p in json.loads(text)["peptides"]}
    else:
        listed = {collapse_il(line.strip()) for line in text.splitlines() if line.strip()}

    shards = sorted(subset.glob("data-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"no Arrow shards in {subset}")

    affected_psms = total_psms = 0
    affected_backbones: set[str] = set()
    per_token: collections.Counter[str] = collections.Counter()
    token_total: collections.Counter[str] = collections.Counter()
    for shard in shards:
        with pa.memory_map(str(shard), "rb") as source:
            table = pa.ipc.open_stream(source).read_all()
        for sequence, mods in zip(table.column("sequence").to_pylist(), table.column("mods").to_pylist(), strict=True):
            total_psms += 1
            tokens = {token for token in mods.split(";") if token}
            for token in tokens:
                token_total[token] += 1
            if collapse_il(sequence) in listed:
                affected_psms += 1
                affected_backbones.add(sequence)
                for token in tokens:
                    per_token[token] += 1

    report = {
        "subset": str(subset),
        "listed_peptides": len(listed),
        "total_psms": total_psms,
        "affected_psms": affected_psms,
        "affected_fraction": affected_psms / total_psms,
        "affected_backbones": len(affected_backbones),
        "per_stratum": {
            token: {
                "affected": count,
                "total": token_total[token],
                "fraction": count / token_total[token],
            }
            for token, count in per_token.most_common()
        },
        "excluded_backbones": sorted(affected_backbones),
    }
    logger.info(
        f"{affected_psms:,} / {total_psms:,} PSMs ({report['affected_fraction']:.3%}) "
        f"on {len(affected_backbones)} backbones"
    )
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1))
    typer.echo(json.dumps({k: v for k, v in report.items() if k != "excluded_backbones"}, indent=1))


if __name__ == "__main__":
    app()
