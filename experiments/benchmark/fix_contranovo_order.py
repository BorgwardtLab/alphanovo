"""Reorder ContraNovo prediction CSVs into MGF spectrum order.

ContraNovo's injected ``CsvPredictionWriter`` sorted rows by ``int(spectrum_id)``
with a lexicographic ``str`` fallback. The spectrum ids are never plain integers
(``Index=N,SourceFile=...`` on the five-species cells, ``controllerType=0
controllerNumber=1 scan=N`` on the nine-species cells), so ``int(...)`` always
raised and every file was written in lexicographic order. The competitor scorer
pairs prediction row *i* with ground-truth spectrum *i* positionally, so a
lexicographically-ordered file mis-aligns every prediction and scores ~0. The
predictions themselves are correct and carry the true spectrum id, so this is a
pure re-order — no re-inference.

Two id schemes:

* ``Index=N`` (five-species cells) — N is the dense 0-based MGF position; sort by N.
* ``scan=N`` (nine-species cells) — the MGFs have COLLIDING scans, so scan alone
  cannot place a row. Match each prediction to its MGF position by the composite
  key ``(scan, charge, float32-exact precursor_mz)``: the CSV ``precursor_mz`` is
  the float32 record of the MGF ``PEPMASS`` (float64), so keying on the exact
  float32 bit pattern — no decimal rounding, which would break key equality —
  makes the key unique for all but a handful of genuinely-collided spectra. The
  multiset of keys is identical on both sides, so pairing within each key group
  in file order yields a full permutation. A residual set of spectra that share a
  key but carry *different* ground-truth peptides is placed arbitrarily; that is
  logged, and refused under ``require_clean`` since only re-inference can resolve it.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger

from experiments.benchmark.registry import load_datasets
from experiments.benchmark.staging import bench_root, normalize_species, prediction_dir

CFG = Path("experiments/benchmark/config")
_INDEX = re.compile(r"Index=(\d+)")
_SCAN = re.compile(r"scan=(\d+)")


def _mz_bits(mz: float) -> int:
    """Exact float32 bit pattern of ``mz`` — the CSV precursor_mz is float32."""
    return int(np.float32(mz).view(np.int32))


def reorder_index_csv(csv_path: Path) -> int:
    """Reorder a dense ``Index=N`` (five-species) CSV in place into MGF order."""
    frame = pd.read_csv(csv_path)
    key = frame["spectrum_id"].astype(str).str.extract(_INDEX)[0].astype(int)
    if sorted(key) != list(range(len(frame))):
        raise ValueError(f"{csv_path.name}: Index values are not a dense 0..n-1 range; cannot trust reorder")
    frame.assign(_k=key).sort_values("_k", kind="stable").drop(columns="_k").to_csv(csv_path, index=False)
    return len(frame)


def mgf_keys_and_seqs(mgf_path: Path) -> tuple[list[tuple[int, int, int]], list[str]]:
    """Composite keys and ground-truth peptides for each MGF spectrum, in file order."""
    keys: list[tuple[int, int, int]] = []
    seqs: list[str] = []
    scan = charge = None
    mz = seq = None
    with mgf_path.open() as handle:
        for line in handle:
            if line.startswith("SCANS="):
                scan = int(line.split("=", 1)[1].strip())
            elif line.startswith("TITLE=") and scan is None and (m := _SCAN.search(line)):
                scan = int(m.group(1))
            elif line.startswith("PEPMASS="):
                mz = float(line.split("=", 1)[1].split()[0])
            elif line.startswith("CHARGE="):
                charge = int(re.sub(r"[^0-9]", "", line))
            elif line.startswith("SEQ="):
                seq = line[4:].strip()
            elif line.startswith("END IONS"):
                keys.append((scan, charge, _mz_bits(mz)))
                seqs.append(seq or "")
                scan = charge = mz = seq = None
    return keys, seqs


def reorder_scan_csv(csv_path: Path, mgf_path: Path, *, require_clean: bool) -> tuple[int, int]:
    """Reorder a ``scan=N`` ContraNovo CSV into MGF order via the composite key.

    Returns
    -------
    tuple[int, int]
        ``(n_rows, n_nonbenign)`` — the reordered row count and the number of rows
        placed arbitrarily inside a key group whose members carry *different*
        ground-truth peptides (0 for a clean cell).

    Raises
    ------
    ValueError
        If the key multisets differ (a real mis-count, safe-fail) or, when
        ``require_clean`` is set, if any different-peptide key collision exists.
    """
    frame = pd.read_csv(csv_path)
    csv_scan = frame["spectrum_id"].astype(str).str.extract(_SCAN)[0].astype(int)
    csv_keys = [
        (int(s), int(c), _mz_bits(m)) for s, c, m in zip(csv_scan, frame["charge"], frame["precursor_mz"], strict=True)
    ]

    mgf_keys, mgf_seqs = mgf_keys_and_seqs(mgf_path)
    if len(mgf_keys) != len(frame):
        raise ValueError(f"{csv_path.name}: {len(frame)} CSV rows vs {len(mgf_keys)} MGF spectra")
    if Counter(mgf_keys) != Counter(csv_keys):
        raise ValueError(f"{csv_path.name}: CSV and MGF composite-key multisets differ; cannot align")

    # Group the MGF ground truth by key so a >1 group can be checked for peptide identity.
    seqs_by_key: dict[tuple[int, int, int], set[str]] = defaultdict(set)
    for key, seq in zip(mgf_keys, mgf_seqs, strict=True):
        seqs_by_key[key].add(seq)

    # Pair CSV rows to MGF positions within each key group, both in file order.
    csv_rows_by_key: dict[tuple[int, int, int], deque[int]] = defaultdict(deque)
    for i, key in enumerate(csv_keys):
        csv_rows_by_key[key].append(i)
    order = np.empty(len(frame), dtype=int)
    n_nonbenign = 0
    for pos, key in enumerate(mgf_keys):
        order[pos] = csv_rows_by_key[key].popleft()
        if len(seqs_by_key[key]) > 1:
            n_nonbenign += 1
    if set(order.tolist()) != set(range(len(frame))):
        raise ValueError(f"{csv_path.name}: reorder is not a permutation")
    if n_nonbenign and require_clean:
        raise ValueError(f"{csv_path.name}: {n_nonbenign} different-peptide key collisions; needs re-inference")

    frame.iloc[order].to_csv(csv_path, index=False)
    return len(frame), n_nonbenign


def main(runtag: str = "20260628", model: str = "ContraNovo", *, require_clean: bool = False) -> None:
    """Reorder every ContraNovo prediction CSV into its cell's MGF order.

    Parameters
    ----------
    runtag : str
        Suite run tag selecting the bench root.
    model : str
        Model whose CSVs to reorder (ContraNovo).
    require_clean : bool
        If set, refuse to write any scan-based cell that has a different-peptide
        key collision (i.e. force re-inference for it). Default False: apply the
        reorder — a full, verified permutation — and log the arbitrary residual.
    """
    root = bench_root(runtag)
    cells = load_datasets(CFG / "datasets.yaml")
    total_nonbenign = 0
    for cell in cells.values():
        pred_dir = prediction_dir(root, model, cell.key)
        if not pred_dir.exists():
            continue
        mgf_by_species = {normalize_species(p.stem): p for p in Path(cell.mgf_dir).glob("*.mgf")}
        for csv_path in sorted(pred_dir.glob("*.csv")):
            ids = pd.read_csv(csv_path, usecols=["spectrum_id"], nrows=1)["spectrum_id"].astype(str)
            if ids.str.contains("Index=").all():
                n = reorder_index_csv(csv_path)
                typer.echo(f"reordered {model}/{cell.key}/{csv_path.name}: {n} rows (Index)")
                continue
            mgf = mgf_by_species.get(normalize_species(csv_path.stem))
            if mgf is None:
                logger.warning(f"{cell.key}/{csv_path.stem}: no MGF, skipping")
                continue
            n, nonbenign = reorder_scan_csv(csv_path, mgf, require_clean=require_clean)
            total_nonbenign += nonbenign
            flag = f" ({nonbenign} arbitrary collisions)" if nonbenign else ""
            typer.echo(f"reordered {model}/{cell.key}/{csv_path.name}: {n} rows (scan){flag}")
    if total_nonbenign:
        logger.warning(
            f"{total_nonbenign} rows placed arbitrarily inside different-peptide key collisions "
            f"(bounded, ~0.006% of the leaked cell); re-inference is the only way to resolve them exactly."
        )


if __name__ == "__main__":
    typer.run(main)
