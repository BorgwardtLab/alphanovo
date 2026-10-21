"""HLA input records and spectrum membership; prediction rows do not define input opportunity."""

import json
from pathlib import Path

import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat

from experiments.immunopeptidomics.shared.atomic_io import write_text_atomic


def spectrum_keys(frame: pd.DataFrame) -> set[tuple[str, int]]:
    if frame[["rawbase", "scan"]].isna().any().any():
        raise ValueError("null spectrum identity")
    scans = pd.to_numeric(frame["scan"], errors="raise")
    if (scans != scans.astype("int64")).any():
        raise ValueError("non-integral spectrum identity")
    return set(zip(frame["rawbase"].astype(str), scans.astype("int64"), strict=True))


def freeze_cohort(gt_parquet: str | Path, runs_file: str | Path, output: str | Path) -> None:
    """Write the configured reference and run selection."""
    runs = Path(runs_file).read_text().split()
    if not runs or len(runs) != len(set(runs)):
        raise ValueError("declare a nonempty unique run list")
    frame = pd.read_parquet(gt_parquet)
    if set(runs) - set(frame["rawbase"]):
        raise ValueError("declared runs are absent from the reference")
    config = {"reference": {"path": str(Path(gt_parquet).resolve())}, "runs": sorted(runs)}
    write_text_atomic(json.dumps(config, sort_keys=True) + "\n", output)


def load_cohort(path: str | Path) -> dict:
    """Read the configured reference path and selected runs."""
    cohort = json.loads(Path(path).read_text())
    runs = cohort["runs"]
    if not runs or len(runs) != len(set(runs)) or not all(isinstance(run, str) and run for run in runs):
        raise ValueError("cohort requires nonempty unique run names")
    if not Path(cohort["reference"]["path"]).is_file():
        raise FileNotFoundError(cohort["reference"]["path"])
    return cohort


def cohort_labels(gt_parquet: str | Path, cohort_path: str | Path) -> pd.DataFrame:
    """Select configured runs and preserve each spectrum's reference label."""
    cohort = load_cohort(cohort_path)
    frame = pd.read_parquet(gt_parquet)
    full = pd.read_parquet(cohort["reference"]["path"])
    runs = set(cohort["runs"])
    if runs - set(full["rawbase"]):
        raise ValueError("declared runs are absent from the reference")
    frame = frame[frame["rawbase"].isin(runs)].copy()
    full = full[full["rawbase"].isin(runs)]
    for labels in (frame, full):
        spectrum_keys(labels)
        if labels["peptide_unmod"].isna().any() or labels["peptide_unmod"].astype(str).str.strip().eq("").any():
            raise ValueError("missing reference peptide")
        if labels.groupby(["rawbase", "scan"])["peptide_unmod"].nunique(dropna=False).gt(1).any():
            raise ValueError("conflicting reference labels for a spectrum")
    joined = frame.merge(
        full[["rawbase", "scan", "peptide_unmod"]].drop_duplicates(),
        on=["rawbase", "scan"],
        how="left",
        suffixes=("", "_full"),
        validate="many_to_one",
    )
    if not joined["peptide_unmod"].eq(joined["peptide_unmod_full"]).all():
        raise ValueError("variant labels are not a subset of the configured reference cohort")
    return frame


def mgf_scans(path: str | Path) -> list[int]:
    scans = []
    active = False
    scan = None
    with Path(path).open() as handle:
        for line in handle:
            text = line.strip()
            if text == "BEGIN IONS":
                if active:
                    raise ValueError(f"nested MGF spectrum in {path}")
                active, scan = True, None
            elif text.startswith("SCANS=") and active:
                if scan is not None:
                    raise ValueError(f"duplicate SCANS field in {path}")
                scan = int(text.removeprefix("SCANS="))
            elif text == "END IONS":
                if not active or scan is None:
                    raise ValueError(f"MGF spectrum without authoritative SCANS in {path}")
                scans.append(scan)
                active = False
    if active or len(scans) != len(set(scans)):
        raise ValueError(f"incomplete or duplicate MGF spectra in {path}")
    return scans


def _input_scans(path: Path, input_format: str) -> list[int]:
    if input_format == "mgf":
        return mgf_scans(path)
    library = SpecLibFlat()
    library.load_hdf(str(path))
    frame = library.precursor_df[["spec_idx"]].rename(columns={"spec_idx": "scan"})
    frame["rawbase"] = path.stem
    run_keys = spectrum_keys(frame)
    if len(run_keys) != len(frame):
        raise ValueError(f"duplicate HDF spectrum identity in {path}")
    return [scan for _, scan in run_keys]


def input_inventory(input_dir: str | Path, input_format: str) -> dict:
    if input_format not in {"mgf", "hdf"}:
        raise ValueError("input format must be mgf or hdf")
    files = sorted(Path(input_dir).glob(f"*.{input_format}"))
    if not files:
        raise ValueError(f"no {input_format} inputs in {input_dir}")
    entries, keys = [], set()
    for path in files:
        scans = _input_scans(path, input_format)
        entries.append({"path": str(path.resolve()), "rawbase": path.stem, "scans": sorted(scans)})
        keys.update((path.stem, scan) for scan in scans)
    return {
        "directory": str(Path(input_dir).resolve()),
        "format": input_format,
        "files": entries,
        "n_spectra": len(keys),
    }


def inventory_keys(inventory: dict) -> set[tuple[str, int]]:
    """Return unique spectrum keys from the configured input files."""
    keys = [(entry["rawbase"], scan) for entry in inventory["files"] for scan in entry["scans"]]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate spectrum keys in input files")
    return set(keys)


def require_reference_inputs(gt_parquet: str | Path, inventory: dict, cohort_path: str | Path) -> None:
    missing = spectrum_keys(cohort_labels(gt_parquet, cohort_path)) - inventory_keys(inventory)
    if missing:
        raise ValueError(f"no input opportunity for {len(missing)} labelled spectra; examples: {sorted(missing)[:5]}")


def load_input_spectra_paths(paths: list[str | Path], gt_parquet: str | Path, cohort_path: str | Path) -> pd.DataFrame:
    """Read exactly the configured MGF or HDF files and check labelled opportunities."""
    files = [Path(path).resolve() for path in paths]
    if not files or len(files) != len(set(files)):
        raise ValueError("inference inputs require a nonempty unique file list")
    formats = {path.suffix.lower().removeprefix(".") for path in files}
    if len(formats) != 1 or not formats <= {"mgf", "hdf"}:
        raise ValueError("inference inputs must be homogeneous MGF or HDF files")
    input_format = formats.pop()
    entries = [{"path": str(path), "rawbase": path.stem, "scans": _input_scans(path, input_format)} for path in files]
    inventory = {"files": entries}
    keys = inventory_keys(inventory)
    cohort = load_cohort(cohort_path)
    require_reference_inputs(cohort["reference"]["path"], inventory, cohort_path)
    cohort_labels(gt_parquet, cohort_path)
    return pd.DataFrame(sorted(keys), columns=["rawbase", "scan"])
