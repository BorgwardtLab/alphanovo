"""Read Thermo precursor metadata without materializing spectrum peaks."""

from pathlib import Path

import numpy as np
import pyarrow as pa
from alpharaw.raw_access.pythermorawfilereader import RawFileReader
from alpharaw.thermo import _get_mono_and_charge

_METADATA_SCHEMA = pa.schema(
    [
        ("spec_idx", pa.int64()),
        ("rt", pa.float64()),
        ("precursor_mz_observed", pa.float64()),
        ("charge_observed", pa.int64()),
        ("isolation_center", pa.float64()),
        ("isolation_window_target_mz", pa.float64()),
        ("isolation_window_lower_offset", pa.float64()),
        ("isolation_window_upper_offset", pa.float64()),
    ]
)


def _precursor_fields(reader: RawFileReader, scan: int, *, selected: bool) -> dict:
    assert scan > 0, "Thermo native scan numbers are one-based"
    event = reader.GetScanEventForScanNum(scan)
    center = float(event.GetReaction(0).PrecursorMass)
    width = float(event.GetIsolationWidth(0))
    # Adapted from AlphaRaw _import_batch(dda=True): retain trailer charge and
    # substitute the isolation center only when the trailer m/z is unavailable.
    # https://github.com/MannLabs/alpharaw/blob/2b9879e2b830486473cdb1c3044b9467d729cf4c/alpharaw/thermo.py
    mono_mz, charge = _get_mono_and_charge(reader.GetTrailerExtraForScanNum(scan), event)
    # Selected extraction also falls back for NaN; AlphaRaw's whole import does not.
    use_center = not mono_mz > 0 if selected else mono_mz <= 0
    return {
        "precursor_mz_observed": center if use_center else mono_mz,
        "charge_observed": charge,
        "isolation_center": center,
        "isolation_window_target_mz": center,
        "isolation_window_lower_offset": width / 2,
        "isolation_window_upper_offset": width / 2,
    }


def read_metadata(source: Path, indices: np.ndarray | None = None) -> pa.Table:
    """Read acquisition scalars using AlphaRaw's trailer interpretation.

    Parameters
    ----------
    source : Path
        Original Thermo RAW acquisition. Fragment peaks are never loaded.
    indices : np.ndarray or None, optional
        Selected zero-based acquisition indices in the requested order. Each
        selected scan must be within the acquisition and be an MS/MS spectrum.
        Without a selection, all native scans are retained, including MS1.

    Returns
    -------
    pa.Table
        Acquisition indices, retention times, observed precursor m/z and charge,
        isolation center and window fields. Whole-acquisition MS1 spectra use
        m/z and center -1, charge zero and null window fields, as do MS/MS scans
        with a nonpositive precursor m/z. Selected MS/MS scans retain their
        acquisition values even when the precursor m/z is nonpositive.
    """
    assert indices is None or indices.ndim == 1, "selected acquisition indices must be one-dimensional"
    reader = RawFileReader(str(source))
    rows = []
    try:
        first, last = reader.FirstSpectrumNumber, reader.LastSpectrumNumber
        scans = range(first, last + 1) if indices is None else (int(index) + 1 for index in indices)
        for scan in scans:
            if not first <= scan <= last:
                raise ValueError(f"{source}: selected native scan {scan} is outside the acquisition")
            is_msms = reader.GetMSOrderForScanNum(scan) > 1
            if indices is not None and not is_msms:
                raise ValueError(f"{source}: selected native scan {scan} is not an MS/MS spectrum")
            # AlphaRaw MSData_Base defines Thermo spec_idx as native scan minus one.
            # https://github.com/MannLabs/alpharaw/blob/2b9879e2b830486473cdb1c3044b9467d729cf4c/alpharaw/ms_data_base.py
            row = {
                "spec_idx": scan - 1,
                "rt": float(reader.RTFromScanNum(scan)),
                "precursor_mz_observed": -1.0,
                "charge_observed": 0,
                "isolation_center": -1.0,
                "isolation_window_target_mz": None,
                "isolation_window_lower_offset": None,
                "isolation_window_upper_offset": None,
            }
            if is_msms:
                fields = _precursor_fields(reader, scan, selected=indices is not None)
                # AlphaRaw _import_batch treats nonpositive MSn precursors as MS1.
                # Selected extraction retains the original selected-scan behavior.
                if indices is not None or not (fields["precursor_mz_observed"] <= 0):
                    row.update(fields)
            rows.append(row)
        expected_count = max(0, last - first + 1) if indices is None else len(indices)
        assert len(rows) == expected_count, "metadata extraction must retain every requested spectrum"
    finally:
        reader.Close()
    return pa.Table.from_pylist(rows, schema=_METADATA_SCHEMA)
