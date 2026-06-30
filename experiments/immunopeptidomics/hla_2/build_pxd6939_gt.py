"""PXD006939 HLA-II ground truth from MSFragger pepXML (1% FDR), tagged with per-sample DRB1 genotype.

PXD006939 is MULTI-allelic per sample (2 DRB1 + 2 DQB1). The mapping has no DQA1, so binder validation
is DR-only (the DRB1 alleles, which dominate B-cell ligandomes). GT join key is `scan_num` (the reader's
`spec_idx` is `scan_num`-1; the HDF spec_idx must be checked against `scan_num`).
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared", "PXD006939"))
from fdr_control import read_msfragger_pep_xml


def sample_of(raw: str) -> str | None:
    m = re.search(r"HLApII_([A-Za-z0-9-]+?)_\d", raw)
    return m.group(1) if m else None


def main() -> None:
    search_dir, mapping_json, out = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(mapping_json) as f:
        mp = json.load(f)
    samp_dr: dict[str, list[str]] = {}
    for v in mp.values():
        if v.get("class") == "II":
            samp_dr.setdefault(v["sample"], [a for a in v["alleles"].get("DRB1", []) if a.startswith("DRB1")])
    frames = []
    for px in sorted(glob.glob(os.path.join(search_dir, "interact-*HLApII*.pep.xml"))):
        try:
            df = read_msfragger_pep_xml(px, fdr=0.01)
        except Exception as e:  # noqa: BLE001
            print("skip", os.path.basename(px), e)
            continue
        df = df[df["decoy"] == 0].copy()
        df["rawbase"] = df["raw_name"]
        df["scan"] = df["scan_num"].astype(int)
        df["peptide_unmod"] = df["sequence"].astype(str).str.upper().str.replace(r"[^A-Z]", "", regex=True)
        df["sample"] = df["rawbase"].map(sample_of)
        df["dr"] = df["sample"].map(lambda s: ";".join(dict.fromkeys(samp_dr.get(s, []))))
        df["nAA"] = df["peptide_unmod"].str.len()
        frames.append(df[["rawbase", "scan", "peptide_unmod", "nAA", "sample", "dr"]])
    gt = pd.concat(frames, ignore_index=True)
    gt = gt[gt["nAA"] >= 9].reset_index(drop=True)
    gt.to_parquet(out)
    print(f"runs={gt.rawbase.nunique()} samples={gt['sample'].nunique()} PSMs={len(gt)} medlen={int(gt.nAA.median())}")
    print(gt.groupby("sample").agg(psms=("scan", "size"), dr=("dr", "first")).to_string())


if __name__ == "__main__":
    main()
