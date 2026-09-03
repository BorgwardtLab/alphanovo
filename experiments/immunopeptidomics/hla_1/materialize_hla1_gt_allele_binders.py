"""Per-allele ground-truth binder membership for PXD006939 HLA-I.

Samples are multi-allelic, so a GT peptide carries no allele label. Following the convention already used by
``materialize_hla1_binder_counts.py`` and ``shared/binder_by_allele.py``, a peptide is attributed to EVERY
allele it is predicted to bind (NetMHCpan-4.2 ``%Rank_EL <= 2``) among the alleles of the samples it was
observed in. Attribution therefore overlaps rather than partitions: a promiscuous peptide is counted under
each allele it binds, and per-allele populations do not sum to the dataset.

Attribution is defined on the ground truth, not on model output, so every model is scored against the same
per-allele spectrum population and the per-allele figures stay comparable across models.

The existing binder-count materializers throw the ranks away and keep only aggregate counts; this one
persists the ``(allele, peptide)`` membership that the per-allele length figure needs.

    uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_gt_allele_binders build \\
        --allele 'A*02:01' --out-dir $BENCH/gt_allele_binders
    uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_gt_allele_binders merge \\
        --in-dir $BENCH/gt_allele_binders
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.hla_1.pxd6939_hla1_paths import (
    GT_ALLELE_BINDERS,
    GT_ALLELE_BINDERS_DIR,
    GT_PARQUET,
    MAX_LEN,
    MIN_LEN,
)
from experiments.immunopeptidomics.shared.binder_by_allele import CLASS_I_RANK, nmi_rank_matrix

app = typer.Typer(add_completion=False, help=__doc__)


def sample_alleles(gt: pd.DataFrame) -> dict[str, list[str]]:
    """Sample -> its A/B/C genotype, from the ``hla`` column (constant within a sample)."""
    return {s: str(g["hla"].iloc[0]).split(";") for s, g in gt.groupby("sample")}


@app.command()
def build(
    allele: str = typer.Option(..., help="Allele, e.g. 'A*02:01'."),
    out_dir: Path = typer.Option(Path(GT_ALLELE_BINDERS_DIR), help="Directory for the per-allele parquet."),
) -> None:
    """Score the GT peptides of every sample carrying ``allele`` against it; keep the binders."""
    gt = pd.read_parquet(GT_PARQUET)
    gt = gt[gt["nAA"].between(MIN_LEN, MAX_LEN)]
    carrying = [s for s, al in sample_alleles(gt).items() if allele in al]
    if not carrying:
        raise ValueError(f"no sample carries {allele}")

    peps = gt.loc[gt["sample"].isin(carrying), "peptide_unmod"].dropna().astype(str).unique().tolist()
    ranks = nmi_rank_matrix(peps, [allele])[allele].dropna()
    binders = ranks[ranks <= CLASS_I_RANK]
    logger.info(
        f"{allele}: {len(binders):,}/{len(ranks):,} GT peptides bind "
        f"({len(binders) / len(ranks):.1%}) across {len(carrying)} samples"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"binders_{allele.replace('*', '').replace(':', '')}.parquet"
    pd.DataFrame({"allele": allele, "peptide": binders.index, "rank_el": binders.to_numpy()}).to_parquet(
        out_path, index=False
    )
    logger.info(f"{allele}: wrote {out_path}")


@app.command()
def merge(
    in_dir: Path = typer.Option(Path(GT_ALLELE_BINDERS_DIR), help="Directory of per-allele parquets."),
    out: Path = typer.Option(Path(GT_ALLELE_BINDERS), help="Combined parquet."),
) -> None:
    """Concatenate the per-allele parquets into the membership table the figures read."""
    parts = sorted(in_dir.glob("binders_*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no per-allele parquets in {in_dir}")
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df.to_parquet(out, index=False)
    logger.info(f"merged {len(parts)} alleles, {len(df):,} (allele, peptide) pairs -> {out}")


if __name__ == "__main__":
    app()
