"""Parse Spectrum Mill PSM-export .ssv files into a ground-truth peptide table.

Each .ssv `filename` field encodes `<rawbase>.<scan>.<scan>.<charge>`. The peptide is in
`sequence` (lowercase letters mark modified residues). `score`/`reverseScore` give the
target-decoy comparison used to keep confident PSMs.
"""

from __future__ import annotations

import glob
import os
import re
import tempfile

import pandas as pd


def parse_ssv(path: str) -> pd.DataFrame:
    """Parse one Spectrum Mill PSM-export .ssv into (rawbase, scan, charge, peptide_mod,
    peptide_unmod, nAA, score, reverseScore)."""
    df = pd.read_csv(path, sep=";", engine="python", on_bad_lines="skip")
    fn = df["filename"].astype(str)
    parts = fn.str.rsplit(".", n=3, expand=True)  # rawbase . scan . scan . charge
    out = pd.DataFrame(
        {
            "rawbase": parts[0],
            "scan": pd.to_numeric(parts[1], errors="coerce"),
            "charge": pd.to_numeric(parts[3], errors="coerce"),
            "peptide_mod": df["sequence"].astype(str),
            "score": pd.to_numeric(df["score"], errors="coerce"),
            "reverseScore": pd.to_numeric(df["reverseScore"], errors="coerce"),
            "ssv_file": os.path.basename(path),
        }
    )
    out["peptide_unmod"] = out["peptide_mod"].str.upper().str.replace(r"[^A-Z]", "", regex=True)
    out["nAA"] = out["peptide_unmod"].str.len()
    out = out.dropna(subset=["scan", "peptide_unmod"])
    out = out[out["peptide_unmod"].str.len() > 0]
    out["scan"] = out["scan"].astype(int)
    return out


def allele_from_ssv_name(ssv_file: str) -> str:
    """`DRB0411_DRA0101_overnight.PSMexport.1.ssv` -> `DRB0411_DRA0101`."""
    m = re.match(r"([A-Z]{2,4}\d{3,4}(?:_[A-Za-z]+\d{3,4})?)", ssv_file)
    return m.group(1) if m else ssv_file.split(".", maxsplit=1)[0]


def build_ground_truth(ssv_dir: str, *, confident_only: bool = True) -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(os.path.join(ssv_dir, "*.ssv"))):
        d = parse_ssv(f)
        d["allele"] = allele_from_ssv_name(os.path.basename(f))
        frames.append(d)
    gt = pd.concat(frames, ignore_index=True)
    if confident_only:
        gt = gt[gt["score"] > gt["reverseScore"]]  # forward beats decoy
    return gt.reset_index(drop=True)


def _demo() -> None:
    """Self-check: scan parsing + mod stripping on a synthetic row."""
    s = pd.DataFrame(
        {"filename": ["RAWX.123.123.2"], "sequence": ["AHALAVIVAGnQTWYVnPFS"], "score": [7.0], "reverseScore": [5.0]}
    )
    demo_path = os.path.join(tempfile.gettempdir(), "_demo.ssv")
    s.to_csv(demo_path, sep=";", index=False)
    d = parse_ssv(demo_path)
    assert d.loc[0, "scan"] == 123
    assert d.loc[0, "charge"] == 2
    assert d.loc[0, "peptide_unmod"] == "AHALAVIVAGNQTWYVNPFS"  # lowercase n -> N, stripped
    assert d.loc[0, "nAA"] == 20
    print("ssv_reader demo OK")


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        _demo()
    else:
        ssv_dir, out_path = sys.argv[1], sys.argv[2]
        gt = build_ground_truth(ssv_dir)
        gt.to_parquet(out_path)
        print(f"rawbases={gt.rawbase.nunique()} alleles={gt.allele.nunique()} PSMs={len(gt)}")
        print("alleles:", sorted(gt.allele.unique())[:50])
        print("length distribution (class II expects 13-25 mode):")
        print(gt.nAA.describe()[["min", "25%", "50%", "75%", "max"]].to_string())
        print((gt.nAA.value_counts().sort_index().loc[8:30]).to_string())
