"""Train/test-deleaked PXD006939 HLA-I ground truth.

68% of the PXD006939 HLA-I ground-truth peptides occur in AlphaNovo's training corpus, so the headline recall
is measured largely on sequences the model was taught. This writes the complement: the GT restricted to
peptides absent from every training-sequence list on disk, which is the only subset on which "de novo" means
inferred rather than recalled.

Two conventions matter and both are deliberate:

* **I/L-merged comparison.** ``eval.il`` folds I into L before matching, because the two are isobaric and MS
  cannot separate them. A training peptide differing from a GT peptide only at an I/L position is therefore
  leakage, and exact string matching (what ``scripts/preprocessing/filter_validation_data.py`` does) misses it.
* **Union of every list.** The benchmark checkpoint does not record its training corpus in its
  hyperparameters, so no single list is provably the right one. The union is a superset of whatever it saw,
  which understates our own numbers rather than flattering them. massiveKB is in the union because it is what
  the external models trained on, so those sequences are leakage for them too.

Deleaking removes peptides, not spectra directly: every spectrum whose GT peptide is leaked leaves with it.

    uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_deleaked_gt
    uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_deleaked_gt --report-only
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.hla_1.pxd6939_hla1_paths import (
    GT_DELEAKED,
    GT_PARQUET,
    TRAINING_SEQUENCE_LISTS,
)
from experiments.immunopeptidomics.shared import eval as ev

app = typer.Typer(add_completion=False, help=__doc__)


def leaked_peptides(gt_peptides: set[str], lists: tuple[str, ...]) -> dict[str, set[str]]:
    """Which GT peptides each training-sequence list contains, keyed by list path.

    Membership is tested per line rather than by building a set per list: the lists hold up to 4.8M sequences
    each and only the (much smaller) GT intersection is ever needed.

    Parameters
    ----------
    gt_peptides : set[str]
        I/L-merged ground-truth peptides.
    lists : tuple[str, ...]
        Training-sequence list paths, one sequence per line.

    Returns
    -------
    dict[str, set[str]]
        List path -> the GT peptides it contains.

    Raises
    ------
    FileNotFoundError
        If a list is missing, rather than silently shrinking the exclusion set.
    """
    out = {}
    for path in lists:
        if not Path(path).exists():
            raise FileNotFoundError(f"training-sequence list missing: {path}")
        hits = set()
        with open(path) as fh:
            for line in fh:
                seq = line.strip()
                if seq and ev.il(seq) in gt_peptides:
                    hits.add(ev.il(seq))
        out[path] = hits
    return out


@app.command()
def main(
    gt: Path = typer.Option(Path(GT_PARQUET), "--gt", help="Source ground-truth parquet."),
    out: Path = typer.Option(Path(GT_DELEAKED), "--out", help="Deleaked ground-truth parquet."),
    *,
    report_only: bool = typer.Option(default=False, help="Report leakage without writing."),
) -> None:
    """Write the ground truth restricted to peptides absent from every training-sequence list."""
    frame = pd.read_parquet(gt)
    frame["pep_gt"] = frame["peptide_unmod"].map(ev.il)
    gt_peptides = set(frame["pep_gt"])
    spectra = frame.drop_duplicates(["rawbase", "scan"])
    logger.info(f"{gt}: {len(spectra):,} labelled spectra, {len(gt_peptides):,} unique peptides")

    per_list = leaked_peptides(gt_peptides, TRAINING_SEQUENCE_LISTS)
    leaked: set[str] = set()
    for path, hits in per_list.items():
        logger.info(f"  {Path(path).name}: {len(hits):,} leaked ({len(hits) / len(gt_peptides):.2%})")
        leaked |= hits

    keep = gt_peptides - leaked
    deleaked = frame[frame["pep_gt"].isin(keep)]
    kept_spectra = deleaked.drop_duplicates(["rawbase", "scan"])
    logger.info(
        f"union: {len(leaked):,}/{len(gt_peptides):,} peptides leaked ({len(leaked) / len(gt_peptides):.2%}); "
        f"keeping {len(keep):,} peptides over {len(kept_spectra):,} spectra "
        f"({len(kept_spectra) / len(spectra):.2%} of the labelled set)"
    )
    if not len(keep):
        raise ValueError("every GT peptide is leaked; the deleaked set would be empty")

    if report_only:
        logger.info("--report-only: nothing written")
        return
    deleaked.drop(columns=["pep_gt"]).to_parquet(out, index=False)
    logger.info(f"wrote {len(deleaked):,} rows -> {out}")


if __name__ == "__main__":
    app()
