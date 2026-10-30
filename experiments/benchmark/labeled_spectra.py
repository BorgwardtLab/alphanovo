"""Read complete labeled spectral cohorts independently of model vocabularies."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from pyarrow import ipc

from alphanovo.peptides import parse_modified_sequence, reference_residue_masses
from experiments.benchmark.spectrum_identity import iter_mgf_metadata, mgf_identity, validate_spectrum_identity


def _strings(values: np.ndarray) -> list[str]:
    return [value.decode() if isinstance(value, bytes) else str(value) for value in values]


def _read_mgf_labels(path: Path) -> pd.DataFrame:
    records = []
    for params in iter_mgf_metadata(path):
        identity = mgf_identity(params, path)
        label = params.get("seq")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"{path}: {identity}, label={label!r}: a nonempty reference label is required")
        try:
            sequence, mods, sites, _ = parse_modified_sequence(label)
        except ValueError as error:
            raise ValueError(f"{path}: {identity}, label={label!r}: {error}") from error
        records.append(
            {**identity, "sequence": sequence, "mods": ";".join(mods), "mod_sites": ";".join(map(str, sites))}
        )
    return pd.DataFrame(records)


def _reference_masses(frame: pd.DataFrame, source: Path) -> list[list[float]]:
    """Calculate reference masses with file and spectrum context for failures."""
    masses = []
    for psm in frame.itertuples(index=False):
        if not isinstance(psm.sequence, str) or not psm.sequence.strip():
            raise ValueError(
                f"{source}: {psm.source_file}/{psm.source_spectrum_id}: a nonempty reference label is required"
            )
        try:
            resolved = reference_residue_masses(psm.sequence, psm.mods, psm.mod_sites)
        except ValueError as error:
            raise ValueError(f"{source}: {psm.source_file}/{psm.source_spectrum_id}: {error}") from error
        masses.append(resolved.tolist())
    return masses


def read_labeled_spectra(path: Path) -> pd.DataFrame:
    """Resolve all reference labels and original IDs without selecting model targets.

    Parameters
    ----------
    path : pathlib.Path
        Labeled MGF/HDF library, annotated Parquet, or Arrow split. Acquisition charge is not required
        to score a reference and never determines cohort membership.
        HDF/Arrow spectrum identity uses ``spec_idx`` unless benchmark acquisition
        metadata was supplied separately.

    Returns
    -------
    pandas.DataFrame
        Original source pairs, annotations, backbone identities and residue masses.
        Repeated spectra and labels remain in input order; preparation selects PSMs.
        Reference failures include their file and original spectrum identity.
    """
    if path.suffix.lower() == ".mgf":
        frame = _read_mgf_labels(path)
    elif path.suffix.lower() in {".hdf", ".h5"}:
        with h5py.File(path) as handle:
            precursors = handle["library/precursor_df"]
            identifier = "source_spectrum_id" if "source_spectrum_id" in precursors else "spec_idx"
            frame = pd.DataFrame(
                {
                    name: _strings(precursors[name][:])
                    for name in ("source_file", identifier, "sequence", "mods", "mod_sites")
                }
            ).rename(columns={identifier: "source_spectrum_id"})
    elif path.is_dir() and (shards := sorted(path.glob("data-*-of-*.arrow"))):
        frames = []
        for shard in shards:
            with shard.open("rb") as handle:
                reader = ipc.open_stream(handle)
                identifier = "source_spectrum_id" if "source_spectrum_id" in reader.schema.names else "spec_idx"
                columns = ["source_file", identifier, "sequence", "mods", "mod_sites"]
                for batch in reader:
                    frame = batch.select(columns).to_pandas().rename(columns={identifier: "source_spectrum_id"})
                    if identifier == "spec_idx":
                        frame["source_spectrum_id"] = frame["source_spectrum_id"].astype(str)
                    frames.append(frame)
        frame = pd.concat(frames, ignore_index=True)
    elif path.suffix.lower() == ".parquet" or path.is_dir():
        frame = pd.read_parquet(path)
    else:
        raise ValueError(f"expected a labeled MGF/HDF/Parquet reference: {path}")
    if frame.empty:
        raise ValueError(f"{path}: reference cohort is empty")
    validate_spectrum_identity(frame, where=str(path), require_unique=False)
    frame["target_masses"] = _reference_masses(frame, path)
    frame["backbone_id"] = frame["sequence"].str.replace("I", "L")
    return frame
