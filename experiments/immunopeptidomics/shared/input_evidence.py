"""HLA input records and spectrum membership; prediction rows do not define input opportunity."""

import hashlib
import json
from pathlib import Path

import pandas as pd
from alphabase.spectral_library.flat import SpecLibFlat

from experiments.benchmark.artifacts import file_identity
from experiments.immunopeptidomics.shared.atomic_io import write_text_atomic


def spectrum_keys(frame: pd.DataFrame) -> set[tuple[str, int]]:
    if frame[["rawbase", "scan"]].isna().any().any():
        raise ValueError("null spectrum identity")
    scans = pd.to_numeric(frame["scan"], errors="raise")
    if (scans != scans.astype("int64")).any():
        raise ValueError("non-integral spectrum identity")
    return set(zip(frame["rawbase"].astype(str), scans.astype("int64"), strict=True))


def keys_sha256(keys: set[tuple[str, int]]) -> str:
    payload = json.dumps(sorted(keys), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def reference_identity(gt_parquet: str | Path) -> dict:
    frame = pd.read_parquet(gt_parquet)
    keys = spectrum_keys(frame)
    if frame.groupby(["rawbase", "scan"])["peptide_unmod"].nunique(dropna=False).gt(1).any():
        raise ValueError("conflicting reference labels for a spectrum")
    if frame["peptide_unmod"].isna().any() or frame["peptide_unmod"].astype(str).str.strip().eq("").any():
        raise ValueError("missing reference peptide")
    return {**file_identity(gt_parquet), "n_spectra": len(keys), "spectrum_sha256": keys_sha256(keys)}


def freeze_cohort(gt_parquet: str | Path, runs_file: str | Path, output: str | Path) -> None:
    """Freeze declared runs and reference spectra, never infer them from predictions.

    Parameters
    ----------
    gt_parquet : str or Path
        Reference table containing spectrum identities and peptide labels.
    runs_file : str or Path
        Explicitly declared run list to select from the reference.
    output : str or Path
        Fresh path for the frozen cohort manifest.
    """
    if Path(output).exists():
        raise ValueError("a cohort requires a fresh manifest path")
    runs = sorted(set(Path(runs_file).read_text().split()))
    frame = pd.read_parquet(gt_parquet)
    if not runs or set(runs) - set(frame["rawbase"]):
        raise ValueError("declared cohort is empty or has runs absent from the reference")
    keys = spectrum_keys(frame[frame["rawbase"].isin(runs)])
    manifest = {
        "schema_version": 1,
        "reference": reference_identity(gt_parquet),
        "declared_runs": file_identity(runs_file),
        "runs": runs,
        "n_spectra": len(keys),
        "spectrum_sha256": keys_sha256(keys),
    }
    write_text_atomic(json.dumps(manifest, sort_keys=True) + "\n", output)


def load_cohort(path: str | Path) -> dict:
    """Load a frozen cohort and validate its declared runs and reference spectra.

    Parameters
    ----------
    path : str or Path
        Frozen cohort manifest to load.

    Returns
    -------
    dict
        Cohort manifest with validated run and spectrum identities.
    """
    cohort = json.loads(Path(path).read_text())
    if cohort.get("schema_version") != 1:
        raise ValueError("missing versioned input cohort")
    reference = reference_identity(cohort["reference"]["path"])
    if any(cohort["reference"][key] != reference[key] for key in ("n_spectra", "spectrum_sha256")):
        raise ValueError("cohort reference spectrum identities differ")
    frame = pd.read_parquet(cohort["reference"]["path"])
    keys = spectrum_keys(frame[frame["rawbase"].isin(cohort["runs"])])
    if cohort["n_spectra"] != len(keys) or cohort["spectrum_sha256"] != keys_sha256(keys):
        raise ValueError("stale cohort spectrum identities")
    if sorted(set(Path(cohort["declared_runs"]["path"]).read_text().split())) != cohort["runs"]:
        raise ValueError("cohort runs differ from declaration")
    return cohort


def cohort_labels(gt_parquet: str | Path, cohort_path: str | Path) -> pd.DataFrame:
    cohort = load_cohort(cohort_path)
    reference_identity(gt_parquet)
    frame = pd.read_parquet(gt_parquet)
    frame = frame[frame["rawbase"].isin(cohort["runs"])].copy()
    full = pd.read_parquet(cohort["reference"]["path"])
    full = full[full["rawbase"].isin(cohort["runs"])]
    joined = frame.merge(
        full[["rawbase", "scan", "peptide_unmod"]].drop_duplicates(),
        on=["rawbase", "scan"],
        how="left",
        suffixes=("", "_full"),
        validate="many_to_one",
    )
    if not joined["peptide_unmod"].eq(joined["peptide_unmod_full"]).all():
        raise ValueError("variant labels are not a subset of the frozen reference cohort")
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
        identity = file_identity(path)
        scans = _input_scans(path, input_format)
        entries.append({**identity, "rawbase": path.stem, "scans": sorted(scans)})
        keys.update((path.stem, scan) for scan in scans)
    return {
        "directory": str(Path(input_dir).resolve()),
        "format": input_format,
        "files": entries,
        "n_spectra": len(keys),
        "spectrum_sha256": keys_sha256(keys),
    }


def inventory_keys(inventory: dict) -> set[tuple[str, int]]:
    keys = {(entry["rawbase"], scan) for entry in inventory["files"] for scan in entry["scans"]}
    if inventory.get("n_spectra") != len(keys) or inventory.get("spectrum_sha256") != keys_sha256(keys):
        raise ValueError("invalid input spectrum inventory")
    return keys


def require_reference_inputs(gt_parquet: str | Path, inventory: dict, cohort_path: str | Path) -> None:
    missing = spectrum_keys(cohort_labels(gt_parquet, cohort_path)) - inventory_keys(inventory)
    if missing:
        raise ValueError(f"no input opportunity for {len(missing)} labelled spectra; examples: {sorted(missing)[:5]}")


def prediction_identity(pred_dir: str | Path) -> list[dict]:
    paths = sorted(Path(pred_dir).glob("*_predictions.csv"))
    if not paths:
        raise ValueError(f"no prediction CSVs in {pred_dir}; emit an empty schema-valid CSV for complete abstention")
    return [file_identity(path) for path in paths]


def _selected_alphabet(manifest: dict, alphabet_contract: str | Path | None) -> dict | None:
    declared_contract = manifest.get("alphabet_contract")
    native_contract = file_identity(declared_contract["path"]) if declared_contract is not None else None
    if alphabet_contract is None:
        return native_contract
    selected = file_identity(alphabet_contract)
    if native_contract is not None and selected["path"] != native_contract["path"]:
        raise ValueError("selected alphabet contract differs from input manifest")
    return selected


def verify_input_receipt(
    pred_dir: str | Path,
    gt_parquet: str | Path,
    cohort_path: str | Path,
    *,
    model: str | None = None,
    alphabet_contract: str | Path | None = None,
) -> dict:
    """Check the declared input inventory and explicitly selected native alphabet."""
    manifest_path = Path(pred_dir) / "input_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("obsolete input manifest")
    if Path(manifest["cohort"]["path"]).resolve() != Path(cohort_path).resolve():
        raise ValueError("input manifest belongs to a different cohort")
    if model is not None and manifest.get("model", model).lower() != model.lower():
        raise ValueError("input manifest model differs from registry")
    inventory = manifest["inputs"]
    if inventory["format"] not in {"mgf", "hdf"}:
        raise ValueError("input format must be mgf or hdf")
    inventory_keys(inventory)
    for entry in inventory["files"]:
        path = Path(entry["path"])
        if not path.is_file():
            raise FileNotFoundError(f"missing supplied spectrum input: {path}")
        if path.stem != entry["rawbase"] or sorted(_input_scans(path, inventory["format"])) != entry["scans"]:
            raise ValueError(f"supplied spectrum identities differ from input manifest: {path}")
    # Always demand the full frozen cohort, including when scoring its deleaked subset.
    cohort = load_cohort(cohort_path)
    require_reference_inputs(cohort["reference"]["path"], inventory, cohort_path)
    cohort_labels(gt_parquet, cohort_path)
    predictions = prediction_identity(pred_dir)
    expected_runs = set(cohort["runs"])
    observed_runs = {Path(prediction["path"]).name.removesuffix("_predictions.csv") for prediction in predictions}
    if observed_runs != expected_runs:
        raise ValueError(
            f"prediction cohort is incomplete or unexpected: "
            f"missing={sorted(expected_runs - observed_runs)}, extra={sorted(observed_runs - expected_runs)}"
        )
    return {
        "input_manifest": file_identity(manifest_path),
        "cohort": file_identity(cohort_path),
        "reference": reference_identity(gt_parquet),
        "inputs": {k: inventory[k] for k in ("n_spectra", "spectrum_sha256")},
        "predictions": predictions,
        "alphabet_contract": _selected_alphabet(manifest, alphabet_contract),
    }


def load_input_spectra(pred_dir: str | Path, gt_parquet: str | Path, cohort_path: str | Path) -> pd.DataFrame:
    verify_input_receipt(pred_dir, gt_parquet, cohort_path)
    inventory = json.loads((Path(pred_dir) / "input_manifest.json").read_text())["inputs"]
    return pd.DataFrame(sorted(inventory_keys(inventory)), columns=["rawbase", "scan"])
