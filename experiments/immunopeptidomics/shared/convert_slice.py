"""Convert a SLURM-array slice of HDF SpecLibs to labeled-only MGF, in one process.

Avoids per-file interpreter startup. Slices the sorted HDF list by (task_id, task_count).
"""

from __future__ import annotations

import glob
import os
import sys

from hdf_to_mgf import export, labeled_scans


def main() -> None:
    hdf_dir, out_dir, gt, task_id, task_count = sys.argv[1:6]
    task_id, task_count = int(task_id), int(task_count)
    os.makedirs(out_dir, exist_ok=True)
    hdfs = sorted(glob.glob(f"{hdf_dir}/*.hdf"))
    for k in range(task_id, len(hdfs), task_count):
        hdf = hdfs[k]
        rawbase = os.path.basename(hdf)[:-4]
        out = f"{out_dir}/{rawbase}.mgf"
        if os.path.exists(out) and os.path.getsize(out) > 0:
            print(f"skip {rawbase} (exists)", flush=True)
            continue
        keep = labeled_scans(gt, rawbase) if gt and gt != "none" else None
        if keep is not None and not keep:
            print(f"skip {rawbase} (no labeled scans)", flush=True)
            continue
        n = export(hdf, out, keep)
        print(f"{rawbase}: {n} spectra", flush=True)


if __name__ == "__main__":
    main()
