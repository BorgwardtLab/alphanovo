"""Build the old-model (Dec 2025 search, pan_ext_all_plate1) IFN-gamma hydrophobic-shift TSV.

Same computation as build_ifngamma_panel_data, but pointed at the pre-remap peptide report in Maria
Wahle's folder so the old-model figure can be regenerated. Writes the dated TSV; render with
``plot_ifngamma_hydrophobic_shift.py --input <tsv> --output-stem ifngamma_hydrophobic_shift_oldmodel_2025-12``.
"""

import os
import sys
from pathlib import Path

import anndata as ad
import pandas as pd
import yaml
from loguru import logger

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))

from plot_reference_binder_counts import subset_adata, terminal_hydrophobic_shift
from reference_binder_counts_data import FIGURE_DATA_DIR

HERE = Path(__file__).parent
CFG = yaml.safe_load((HERE / "ifngamma_config.yaml").read_text())
H5AD = Path(CFG["plate1_dir"]) / CFG["h5ad"]
OLD_REPORT = Path(CFG["plate1_dir"]) / "pan_ext_all_plate1" / "infered_report.pr_matrix.tsv"
OUT = FIGURE_DATA_DIR / "data" / "ifngamma_hydrophobic_oldmodel_2025-12.tsv"


def main() -> None:
    adata = ad.read_h5ad(H5AD)
    ann = pd.read_csv(OLD_REPORT, sep="\t", usecols=["sequence", "Proteins"])
    adata.var["protein"] = adata.var.index.map(dict(zip(ann["sequence"], ann["Proteins"], strict=False)))

    records = []
    for row in ("no_alphanovo", "alphanovo"):
        subset = subset_adata(adata, row)
        for terminus in ("N", "C"):
            for pair_id, shift in terminal_hydrophobic_shift(subset, terminus).dropna().items():
                records.append(
                    {"row": row, "terminus": terminus, "pair_id": int(pair_id), "aa_class_shift": float(shift)}
                )

    df = pd.DataFrame(records)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, sep="\t", index=False)
    groups = set(zip(df["row"], df["terminus"], strict=False))
    assert groups >= {("no_alphanovo", "N"), ("no_alphanovo", "C"), ("alphanovo", "N"), ("alphanovo", "C")}
    logger.info(f"wrote {len(df)} rows ({df['pair_id'].nunique()} pairs) -> {OUT}")


if __name__ == "__main__":
    main()
