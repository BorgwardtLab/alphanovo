"""Batch-build AlphaNovo inference HDFs from mono-allelic mzML files.

Each mzML -> one HDF SpecLib (MS2 spectra) consumable by `scripts/inference.py`
(`data.dataset_type=in_memory`). Skips already-built HDFs so it is resumable.
"""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path


def main() -> None:
    src_glob, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    from alphanovo.utils.converters.mzml_to_speclib import MzMLParser  # noqa: PLC0415

    files = sorted(glob.glob(src_glob, recursive=True))
    print(f"{len(files)} mzML -> {out_dir}", flush=True)
    for i, f in enumerate(files, 1):
        out = Path(out_dir) / (Path(f).stem + ".hdf")
        if out.exists() and out.stat().st_size > 0:
            print(f"[{i}/{len(files)}] skip {out.name}", flush=True)
            continue
        try:
            MzMLParser.process_single_file(mzml_file=Path(f), output_folder=Path(out_dir))
            print(f"[{i}/{len(files)}] ok {out.name}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{i}/{len(files)}] FAIL {Path(f).name}: {e}", flush=True)
    print("BUILD HDFS DONE", flush=True)


if __name__ == "__main__":
    main()
