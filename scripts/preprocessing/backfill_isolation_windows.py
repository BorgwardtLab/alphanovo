"""Backfill isolation-window columns into a materialized validation arrow.

Prototype (validation only). Reads isolation windows from Thermo ``.raw`` via
alpharaw and joins them onto an existing materialized HF arrow split on
``(raw_name, spec_idx)``, writing a new dataset with the three isolation-window
columns added and every other column byte-identical.

This runs under the standalone ``rawiso`` pixi env (mono + alpharaw), NOT the
repo's uv env, because Thermo ``.raw`` reading needs a .NET runtime that uv
cannot provide::

    /fs/pool/pool-hartout/pixi/rawiso/.pixi/envs/default/bin/python \
        scripts/preprocessing/backfill_isolation_windows.py <output_root>

Source ``.raw`` files under pool-mann-projects are read-only inputs; nothing is
ever written there. Output goes to <output_root> (must be writable).

ponytail: one-off prototype script, run via a foreign pixi env, so paths are
module constants + one positional arg rather than a Typer package CLI.
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
from pyarrow import ipc

# Mirror alphanovo.utils.isolation_windows.ISOLATION_WINDOW_COLUMNS. Hardcoded
# because the rawiso env does not have the alphanovo package installed.
ISOLATION_WINDOW_COLUMNS = (
    "isolation_window_target_mz",
    "isolation_window_lower_offset",
    "isolation_window_upper_offset",
)

INPUT_SPLIT_DIR = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/metaptcm/v0.8/filtered_validation/Monodelphis_domestica/validation"
)
RAW_DIR = Path("/fs/pool/pool-mann-projects/metaptcm/projects/muller_2024_5/raw_data/7_uniprotkb_Monodelphis_domestica")


def _read_raw_isolation_map(raw_path: Path) -> dict[int, tuple[float, float, float]]:
    """Map MS2 ``spec_idx`` -> (target_mz, lower_offset, upper_offset) for one raw."""
    from alpharaw.thermo import ThermoRawData

    data = ThermoRawData()
    data.import_raw(str(raw_path))
    sdf = data.spectrum_df
    ms2 = sdf[sdf["ms_level"] == 2]
    lo = ms2["isolation_lower_mz"].to_numpy(dtype=np.float64)
    hi = ms2["isolation_upper_mz"].to_numpy(dtype=np.float64)
    target = (lo + hi) / 2.0
    out: dict[int, tuple[float, float, float]] = {}
    for sidx, t, low, high in zip(ms2["spec_idx"].to_numpy(), target, lo, hi, strict=True):
        out[int(sidx)] = (float(t), float(t - low), float(high - t))
    return out


def _load_split_table(split_dir: Path) -> pa.Table:
    shards = sorted(split_dir.glob("data-*-of-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"No Arrow shards in {split_dir}")
    tables = []
    for shard in shards:
        with shard.open("rb") as handle:
            tables.append(ipc.open_stream(handle).read_all())
    return pa.concat_tables(tables)


def _backfill(table: pa.Table) -> tuple[pa.Table, int, int]:
    raw_names = table.column("raw_name").to_pylist()
    spec_idx = table.column("spec_idx").to_pylist()
    unique_raws = sorted(set(raw_names))

    iso_by_raw: dict[str, dict[int, tuple[float, float, float]]] = {}
    for rn in unique_raws:
        raw_path = RAW_DIR / f"{rn}.raw"
        if not raw_path.exists():
            print(f"WARN missing .raw for {rn} -> rows stay NaN")
            continue
        print(f"reading {raw_path.name}")
        iso_by_raw[rn] = _read_raw_isolation_map(raw_path)

    nan = float("nan")
    cols = {c: np.full(len(table), nan, dtype=np.float64) for c in ISOLATION_WINDOW_COLUMNS}
    matched = 0
    for i, (rn, si) in enumerate(zip(raw_names, spec_idx, strict=True)):
        triple = iso_by_raw.get(rn, {}).get(int(si))
        if triple is None:
            continue
        for c, v in zip(ISOLATION_WINDOW_COLUMNS, triple, strict=True):
            cols[c][i] = v
        matched += 1

    for c in ISOLATION_WINDOW_COLUMNS:
        table = table.append_column(c, pa.array(cols[c], type=pa.float64()))
    return table, matched, len(table)


def main() -> None:
    """Backfill iso columns and write a drop-in HF dataset to ``argv[1]``."""
    if len(sys.argv) != 2:
        raise SystemExit("usage: backfill_isolation_windows.py <output_root>")
    output_root = Path(sys.argv[1])
    out_split = output_root / INPUT_SPLIT_DIR.name
    out_split.mkdir(parents=True, exist_ok=True)

    table = _load_split_table(INPUT_SPLIT_DIR)
    table, matched, total = _backfill(table)

    # Single output shard; preserves the data-*-of-*.arrow naming the loader expects.
    out_name = "data-00000-of-00001.arrow"
    with (out_split / out_name).open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)

    for meta in ("dataset_info.json", "dataset_dict.json"):
        src = INPUT_SPLIT_DIR.parent / meta
        if src.exists():
            shutil.copy2(src, output_root / meta)

    print(f"matched {matched}/{total} rows ({100 * matched / total:.1f}%)")
    print(f"wrote {out_split / out_name}")
    print(f"point validation_data_path at: {out_split}")


if __name__ == "__main__":
    main()
