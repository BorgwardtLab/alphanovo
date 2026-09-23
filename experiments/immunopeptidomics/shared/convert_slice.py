"""Stage one deterministic HDF-to-MGF slice of a frozen, named HLA input cohort.

Arguments: HDF_DIR OUT_DIR GT_PARQUET TASK_ID TASK_COUNT COHORT_JSON.
Stale conversions fail instead of being reused or silently overwritten.
"""

import importlib
import sys
from pathlib import Path

_hdf = importlib.import_module(f"{__package__}.hdf_to_mgf" if __package__ else "hdf_to_mgf")
_evidence = importlib.import_module(f"{__package__}.input_evidence" if __package__ else "input_evidence")


def main() -> None:
    hdf_dir, out_dir, gt, task_id, task_count, cohort_path = sys.argv[1:7]
    task_id, task_count = int(task_id), int(task_count)
    if task_count < 1 or not 0 <= task_id < task_count:
        raise ValueError("slice requires 0 <= task_id < task_count")
    cohort = _evidence.load_cohort(cohort_path)
    if _evidence.reference_identity(gt) != cohort["reference"]:
        raise ValueError("stage the full frozen reference, not a different or deleaked GT")
    labels = _evidence.cohort_labels(gt, cohort_path)
    scans = labels.groupby("rawbase")["scan"].agg(lambda values: set(values.astype(int)))
    paths = [Path(hdf_dir) / f"{run}.hdf" for run in cohort["runs"]]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise ValueError(f"source HDFs absent for {len(missing)} declared runs: {missing[:5]}")
    for path in paths[task_id::task_count]:
        output = Path(out_dir) / f"{path.stem}.mgf"
        count = _hdf.export(str(path), str(output), scans.loc[path.stem], gt_parquet=gt)
        print(f"{path.stem}: {count} authenticated labelled spectra", flush=True)


if __name__ == "__main__":
    main()
