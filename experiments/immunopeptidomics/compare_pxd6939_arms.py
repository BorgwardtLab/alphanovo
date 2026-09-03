"""Score two AlphaNovo checkpoints on the PXD006939 HLA benchmark and report the difference.

Both arms are scored here, in one process, against the same ground truth and with the same eval
code. Quoting a fresh number against eval tables written weeks ago by an older revision of
``shared.eval`` would attribute harness drift to the model, which is the one thing a checkpoint
comparison exists to rule out.

The per-allele and per-length tables are joined rather than concatenated so a row is only reported
where both arms scored the same stratum; an allele present for one arm and absent for the other is
a coverage bug worth seeing as a missing row instead of a silent zero.
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared.eval import evaluate

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"

CLASSES = {
    "I": (f"{IMMUNO}/pxd6939_hla1_bench", "pxd6939_hla1_gt.parquet"),
    "II": (f"{IMMUNO}/pxd6939_bench", "pxd6939_gt.parquet"),
}
HEADLINE = ("peptide_exact_recall", "aa_recall", "prec_coverage_auc", "denovo_search_recovery")

app = typer.Typer(add_completion=False, help=__doc__)


def _score(bench: str, gt_name: str, arm_dir: str, out_prefix: str) -> pd.DataFrame:
    """Score one arm of one HLA class and return its overall-metric row."""
    evaluate(f"{bench}/{arm_dir}", f"{bench}/{gt_name}", out_prefix)
    return pd.read_csv(f"{out_prefix}_overall.csv")


def _delta(new: pd.DataFrame, old: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Join two eval tables on ``keys`` and append a delta column per headline metric."""
    merged = new.merge(old, on=keys, how="inner", suffixes=("_new", "_old"))
    for metric in HEADLINE:
        if f"{metric}_new" in merged.columns:
            merged[f"{metric}_delta"] = merged[f"{metric}_new"] - merged[f"{metric}_old"]
    return merged


@app.command()
def main(
    out_dir: str = typer.Option(..., help="Directory for eval tables and the comparison CSVs."),
    new_arm: str = typer.Option(
        "predictions_alphanovo_joint_bidirectional", help="Prediction subdirectory of the new arm."
    ),
    old_arm: str = typer.Option(
        "predictions_alphanovo_no_pxd006939_ptm_holdout", help="Prediction subdirectory of the incumbent arm."
    ),
) -> None:
    """Score both arms on both HLA classes and write per-class comparison tables."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    overall_rows = []

    for cls, (bench, gt_name) in CLASSES.items():
        for label, arm_dir in (("new", new_arm), ("old", old_arm)):
            prefix = f"{out_dir}/hla{cls}_{label}"
            logger.info(f"scoring class {cls} {label} arm: {arm_dir}")
            row = _score(bench, gt_name, arm_dir, prefix)
            row.insert(0, "arm", label)
            row.insert(0, "hla_class", cls)
            overall_rows.append(row)

        for table, keys in (("per_sample", ["sample"]), ("per_length", ["len_bin"])):
            new = pd.read_csv(f"{out_dir}/hla{cls}_new_{table}.csv")
            old = pd.read_csv(f"{out_dir}/hla{cls}_old_{table}.csv")
            cmp_path = f"{out_dir}/hla{cls}_{table}_comparison.csv"
            _delta(new, old, keys).to_csv(cmp_path, index=False)
            logger.info(f"wrote {cmp_path}")

    overall = pd.concat(overall_rows, ignore_index=True)
    overall.to_csv(f"{out_dir}/overall_comparison.csv", index=False)
    cols = ["hla_class", "arm", "n_labeled", *HEADLINE]
    print(overall[[c for c in cols if c in overall.columns]].to_string(index=False))


if __name__ == "__main__":
    app()
