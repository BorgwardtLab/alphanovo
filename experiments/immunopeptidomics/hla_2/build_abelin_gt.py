"""Build Abelin/MAPTAC mono-allelic HLA-II ground truth.

Abelin's Spectrum Mill .ssv reports are organised one folder per allele (the folder name IS the
allele, e.g. `DRB1_1601`, `DPB1_0201_DPA1_0103`), unlike CAPTAn where the allele is in the .ssv
filename. Otherwise the .ssv column format is identical, so `ssv_reader.parse_ssv` applies.
"""

from __future__ import annotations

import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))
import ssv_reader  # noqa: E402


def main() -> None:
    classII_search_dir, out = sys.argv[1], sys.argv[2]
    frames = []
    for allele_dir in sorted(glob.glob(os.path.join(classII_search_dir, "*"))):
        if not os.path.isdir(allele_dir):
            continue
        allele = os.path.basename(allele_dir)
        for ssv in glob.glob(os.path.join(allele_dir, "*.ssv")):
            try:
                d = ssv_reader.parse_ssv(ssv)
                d["allele"] = allele
                frames.append(d)
            except Exception as e:  # noqa: BLE001
                print("skip", os.path.basename(ssv), e)
    gt = pd.concat(frames, ignore_index=True)
    gt = gt[gt["score"] > gt["reverseScore"]].reset_index(drop=True)
    gt.to_parquet(out)
    print(f"rawbases={gt.rawbase.nunique()} alleles={gt.allele.nunique()} PSMs={len(gt)}")
    print("alleles:", sorted(gt.allele.unique()))
    print("median length:", int(gt.nAA.median()))


if __name__ == "__main__":
    main()
