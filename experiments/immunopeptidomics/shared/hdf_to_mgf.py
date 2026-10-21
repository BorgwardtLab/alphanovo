"""Export full labelled spectrum cohorts without leaking peptide labels into MGF.

Reused outputs must contain the requested spectrum selection. Request
``refresh=True`` after replacing a source file.
"""

import importlib
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat

_evidence = importlib.import_module(f"{__package__}.input_evidence" if __package__ else "input_evidence")
_atomic = importlib.import_module(f"{__package__}.atomic_io" if __package__ else "atomic_io")


def labeled_scans(gt_parquet: str, rawbase: str) -> set[int]:
    """Spectrum identities with a reference label, without any run intersection."""
    gt = pd.read_parquet(gt_parquet, columns=["rawbase", "scan"])
    return {scan for run, scan in _evidence.spectrum_keys(gt) if run == rawbase}


def _validate_observed_precursors(precursors: pd.DataFrame, source: str) -> None:
    if "charge_observed" not in precursors:
        raise ValueError(f"{source} lacks charge_observed; rebuild the HDF from the acquisition")
    charges = precursors["charge_observed"].to_numpy(dtype=float)
    if not np.all(np.isfinite(charges) & (charges > 0) & (charges == np.floor(charges))):
        raise ValueError(f"{source} contains invalid observed precursor charge values")
    if "precursor_mz_observed" not in precursors:
        raise ValueError(f"{source} lacks precursor_mz_observed; rebuild the HDF from the acquisition")
    observed_mzs = precursors["precursor_mz_observed"].to_numpy(dtype=float)
    if not np.all(np.isfinite(observed_mzs) & (observed_mzs > 0)):
        raise ValueError(f"{source} contains invalid observed precursor m/z values")


def export(  # noqa: PLR0913 - explicit spectrum selection, reference and refresh controls
    hdf: str,
    out_mgf: str,
    keep: set[int] | None = None,
    exclude: set[int] | None = None,
    *,
    gt_parquet: str | None = None,
    refresh: bool = False,
) -> int:
    """Export exact HDF spectrum IDs, refusing missing requested spectra or mismatched selections."""
    target = Path(out_mgf)
    if target.is_file() and not refresh:
        scans = _evidence.mgf_scans(target)
        if keep is not None and set(scans) != keep - (exclude or set()):
            raise ValueError(f"existing conversion has different requested spectrum IDs: {target}")
        return len(scans)
    library = SpecLibFlat()
    library.load_hdf(str(hdf))
    precursors = library.precursor_df
    _validate_observed_precursors(precursors, hdf)
    frame = precursors[["spec_idx"]].rename(columns={"spec_idx": "scan"})
    frame["rawbase"] = Path(hdf).stem
    available = {scan for _, scan in _evidence.spectrum_keys(frame)}
    if len(available) != len(frame):
        raise ValueError(f"duplicate source spectrum identity in {hdf}")
    requested = available if keep is None else keep
    if missing := requested - available:
        raise ValueError(f"{hdf} lacks {len(missing)} requested labelled spectra: {sorted(missing)[:5]}")
    selected = requested - (exclude or set())
    fragments = library._fragment_df
    mz, intensity = fragments["mz"].to_numpy(), fragments["intensity"].to_numpy()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    scans = []
    try:
        with os.fdopen(fd, "w") as output:
            for row in precursors.itertuples():
                scan = int(row.spec_idx)
                if scan not in selected:
                    continue
                scans.append(scan)
                output.write(f"BEGIN IONS\nTITLE=Index={scan}\nSCANS={scan}\n")
                output.write(f"PEPMASS={float(row.precursor_mz_observed)}\nCHARGE={int(row.charge_observed)}+\n")
                rt = float(getattr(row, "rt", 0.0) or 0.0)
                if rt > 0:
                    output.write(f"RTINSECONDS={rt * 60}\n")
                start, stop = int(row.flat_frag_start_idx), int(row.flat_frag_stop_idx)
                output.write("".join(f"{mz[j]} {intensity[j]}\n" for j in range(start, stop)))
                output.write("END IONS\n\n")
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return len(scans)


if __name__ == "__main__":
    args = sys.argv[1:]
    refresh = "--refresh" in args
    args = [arg for arg in args if arg != "--refresh"]
    hdf_in, mgf_out = args[:2]
    gt = args[2] if len(args) > 2 and args[2] else None
    keep = labeled_scans(gt, Path(hdf_in).stem) if gt else None
    print(f"wrote {export(hdf_in, mgf_out, keep, gt_parquet=gt, refresh=refresh)} spectra -> {mgf_out}")
