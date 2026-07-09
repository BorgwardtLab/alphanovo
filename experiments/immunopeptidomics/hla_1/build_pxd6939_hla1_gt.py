"""PXD006939 HLA-I ground truth from MSFragger pepXML (1% FDR), tagged with per-sample A/B/C genotype.

The HLA-I fraction of the (dual-class) Chong/Bassani-Sternberg deposit -- the class-I analog of
build_pxd6939_gt.py. Each sample is multi-allelic (up to 2x HLA-A/B/C); the per-sample genotype comes from
hla_file_to_allele_mapping.json. GT is restricted to canonical HLA-I ligand lengths (8-11); the nonspecific
HLA search also returns longer peptides that are not class-I ligands. Join key is scan_num (spec_idx = scan_num-1).
"""

import glob
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared", "PXD006939"))
from fdr_control import read_msfragger_pep_xml

HLA_I_MIN_LEN = 8
HLA_I_MAX_LEN = 11


def sample_of(raw: str) -> str | None:
    """Sample name from an HLApI raw/spectrum name, dropping the '-spike' tracer suffix."""
    m = re.search(r"HLApI_([A-Za-z0-9-]+?)(?:spike)?_\d", raw)
    return m.group(1) if m else None


def main() -> None:
    search_dir, mapping_json, out = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(mapping_json) as f:
        mp = json.load(f)
    samp_hla: dict[str, list[str]] = {}
    for v in mp.values():
        if v.get("class") == "I":
            alleles = [a for locus in ("A", "B", "C") for a in v["alleles"].get(locus, [])]
            samp_hla.setdefault(v["sample"], alleles)

    frames = []
    for px in sorted(glob.glob(os.path.join(search_dir, "interact-*HLApI_*.pep.xml"))):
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
        df["hla"] = df["sample"].map(lambda s: ";".join(dict.fromkeys(samp_hla.get(s, []))))
        df["nAA"] = df["peptide_unmod"].str.len()
        frames.append(df[["rawbase", "scan", "peptide_unmod", "nAA", "sample", "hla"]])

    gt = pd.concat(frames, ignore_index=True)
    gt = gt[gt["nAA"].between(HLA_I_MIN_LEN, HLA_I_MAX_LEN)].reset_index(drop=True)
    gt.to_parquet(out)
    print(f"runs={gt.rawbase.nunique()} samples={gt['sample'].nunique()} PSMs={len(gt)} medlen={int(gt.nAA.median())}")
    print(gt.groupby("sample").agg(psms=("scan", "size"), hla=("hla", "first")).to_string())


if __name__ == "__main__":
    main()
