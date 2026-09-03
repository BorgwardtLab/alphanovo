"""Export a raw input SpecLib HDF to MGF for external de novo tools (Casanovo/InstaNovo).

Writes the observed peaks only — no SEQ field — so the ground-truth peptide never leaks to the
de novo tool. TITLE carries ``Index={spec_idx}`` so the tool's output (Casanovo mzTab ``index=`` /
InstaNovo positional order) maps back to the AlphaNovo ``spec_idx`` that joins to GT ``scan``.
"""

import sys
from pathlib import Path

import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat


def labeled_scans(gt_parquet: str, rawbase: str) -> set[int]:
    """spec_idx values that have a ground-truth peptide for this rawbase."""
    gt = pd.read_parquet(gt_parquet, columns=["rawbase", "scan"])
    return set(gt.loc[gt["rawbase"] == rawbase, "scan"].astype(int))


def export(hdf: str, out_mgf: str, keep: set[int] | None = None, exclude: set[int] | None = None) -> int:
    """Write an MGF of the HDF's spectra; ``keep`` whitelists spec_idx, ``exclude`` blacklists it."""
    s = SpecLibFlat()
    s.load_hdf(str(hdf))
    p = s.precursor_df
    f = s._fragment_df
    mz = f["mz"].to_numpy()
    inten = f["intensity"].to_numpy()
    Path(out_mgf).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_mgf, "w") as o:
        for r in p.itertuples():
            if keep is not None and int(r.spec_idx) not in keep:
                continue
            if exclude is not None and int(r.spec_idx) in exclude:
                continue
            a, b = int(r.flat_frag_start_idx), int(r.flat_frag_stop_idx)
            o.write("BEGIN IONS\n")
            o.write(f"TITLE=Index={int(r.spec_idx)}\n")
            o.write(f"SCANS={int(r.spec_idx)}\n")  # RNovA SeqFiller maps spectra by SCANS; harmless to others
            o.write(f"PEPMASS={float(r.precursor_mz)}\n")
            o.write(f"CHARGE={int(r.charge)}+\n")
            rt = float(getattr(r, "rt", 0.0) or 0.0)
            if rt > 0:
                o.write(f"RTINSECONDS={rt}\n")
            o.write("".join(f"{mz[j]} {inten[j]}\n" for j in range(a, b)))
            o.write("END IONS\n\n")
            n += 1
    return n


if __name__ == "__main__":
    hdf_in, mgf_out = sys.argv[1], sys.argv[2]
    keep = None
    if len(sys.argv) > 3 and sys.argv[3]:  # optional GT parquet -> labeled-only export
        rawbase = Path(hdf_in).stem
        keep = labeled_scans(sys.argv[3], rawbase)
    print(f"wrote {export(hdf_in, mgf_out, keep)} spectra -> {mgf_out}")
