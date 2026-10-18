"""Read mzML precursor metadata without decoding fragment peak arrays."""

from pathlib import Path

import numpy as np
import pyarrow as pa
from alpharaw.mzml import parse_mzml_entry
from pyteomics import mzml

_WINDOW_FIELDS = {
    "isolation_window_target_mz": "isolation window target m/z",
    "isolation_window_lower_offset": "isolation window lower offset",
    "isolation_window_upper_offset": "isolation window upper offset",
}
_METADATA_SCHEMA = pa.schema(
    [
        ("spec_idx", pa.int64()),
        ("rt", pa.float64()),
        ("precursor_mz_observed", pa.float64()),
        ("charge_observed", pa.int64()),
        ("isolation_center", pa.float64()),
        *[(name, pa.float64()) for name in _WINDOW_FIELDS],
    ]
)


def _metadata_row(spectrum: dict, index: int) -> dict:
    metadata_only = {**spectrum, "m/z array": np.empty(0), "intensity array": np.empty(0)}
    rt, precursor_mz, _lower, _upper, _ms_level, _nce, charge, _mzs, _intensities = parse_mzml_entry(metadata_only)
    precursors = spectrum.get("precursorList", {}).get("precursor", [])
    window = precursors[0].get("isolationWindow", {}) if precursors else {}
    fields = {
        name: float(window[xml_name]) if xml_name in window else None for name, xml_name in _WINDOW_FIELDS.items()
    }
    return {
        "spec_idx": index,
        "rt": rt,
        "precursor_mz_observed": precursor_mz,
        "charge_observed": charge,
        "isolation_center": fields["isolation_window_target_mz"],
        **fields,
    }


def read_metadata(source: Path, indices: np.ndarray | None = None) -> pa.Table:
    """Read acquisition scalars with AlphaRaw's precursor interpretation.

    Parameters
    ----------
    source : Path
        Original mzML acquisition. Fragment arrays are never decoded.
    indices : np.ndarray or None, optional
        Selected zero-based acquisition positions. Selected MS1 spectra are
        rejected. With no selection, every spectrum is retained at its original
        position, including MS1 spectra.

    Returns
    -------
    pa.Table
        Acquisition indices, retention times, precursor m/z, charge, and direct
        isolation-window fields. Missing windows remain null; unknown charge
        remains zero. Retention times follow AlphaRaw without unit conversion.
    """
    with mzml.MzML(str(source), decode_binary=False, use_index=True) as reader:
        if indices is None:
            rows = [_metadata_row(spectrum, index) for index, spectrum in enumerate(reader)]
            assert len(rows) == len(reader), "mzML spectrum index and parsed metadata disagree"
        else:
            if np.any(indices < 0) or np.any(indices >= len(reader)):
                raise ValueError(f"{source}: selected acquisition index is outside the mzML")
            rows = []
            for index in indices:
                spectrum = reader.get_by_index(int(index))
                if spectrum["ms level"] <= 1:
                    raise ValueError(f"selected acquisition index {index} is not an MS/MS spectrum")
                rows.append(_metadata_row(spectrum, int(index)))
    return pa.Table.from_pylist(rows, schema=_METADATA_SCHEMA)
