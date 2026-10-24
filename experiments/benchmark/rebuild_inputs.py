"""Rebuild benchmark inputs with acquisition charge and unchanged reference membership."""

import json
import os
import subprocess
import tempfile
from array import array
from copy import deepcopy
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import typer
import yaml
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from pyteomics import mgf, mzml

from alphanovo.utils.converters.mzml_to_speclib import MzMLParser
from alphanovo.utils.converters.speclib_to_mgf import convert_speclib_to_mgf
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS
from experiments.benchmark.curated_inputs import validate_hdf

app = typer.Typer(add_completion=False)


def _path(value: str, base: Path) -> Path:
    assert isinstance(value, str), "Paths must be strings"
    assert value, "Paths must be explicit nonempty strings"
    path = (base / Path(value).expanduser()).resolve(strict=True)
    assert path.exists(), path
    return path


def _read_reference(path: Path) -> pd.DataFrame:
    with h5py.File(path, "r") as handle:
        precursors = handle["library/precursor_df"]
        frame = pd.DataFrame(
            {
                name: values.asstr()[:] if values.dtype.kind in "OSU" else values[:]
                for name, values in precursors.items()
            }
        )
    assert not frame.empty, f"Reference population is empty: {path}"
    assert frame.spec_idx.is_unique, f"Reference spectrum IDs must be unique: {path}"
    return frame


def _read_plan(plan: dict[str, Any], base: Path) -> tuple[pd.DataFrame, Path]:
    reference_path = _path(plan["reference_hdf"], base)
    manifest_path = _path(plan["acquisition_manifest"], base)
    frame = _read_reference(reference_path)
    keys = plan["acquisition_keys"]
    assert keys, "Declare acquisition identity columns"
    assert len(keys) == len(set(keys)), "Acquisition keys must be distinct"
    manifest = pd.read_csv(manifest_path, keep_default_na=False, dtype=str)
    assert not manifest.duplicated(keys).any(), "Acquisition manifest has duplicate keys"
    frame = frame.drop(columns=["acquisition_source"], errors="ignore").merge(
        manifest[[*keys, "acquisition_source"]],
        on=keys,
        how="left",
        sort=False,
        validate="many_to_one",
    )
    assert frame.acquisition_source.notna().all(), "Acquisition manifest does not cover every reference spectrum"
    sources = {value: str(_path(value, manifest_path.parent)) for value in frame.acquisition_source.unique()}
    frame["acquisition_source"] = frame.acquisition_source.map(sources)
    frame["acquisition_spec_idx"] = frame[plan["source_index_column"]]
    indices = frame.acquisition_spec_idx.to_numpy()
    assert np.isfinite(indices).all()
    assert (indices >= 0).all()
    assert (indices == np.floor(indices)).all()
    frame["charge_reference"] = frame[plan["charge_reference_column"]]
    charges = frame.charge_reference.to_numpy()
    assert np.isfinite(charges).all()
    assert (charges > 0).all()
    assert (charges == np.floor(charges)).all()
    return frame, reference_path


def _read_mzml_spectrum(spectrum: dict[str, Any], index: int) -> dict[str, Any]:
    assert spectrum["ms level"] == 2, f"Selected acquisition index {index} is not MS2"
    spectrum = deepcopy(spectrum)
    precursors = spectrum["precursorList"]["precursor"]
    assert len(precursors) == 1, "Selected spectrum has multiple precursor assignments"
    ions = precursors[0]["selectedIonList"]["selectedIon"]
    assert len(ions) == 1, "Selected spectrum has multiple selected ions"
    ion = ions[0]
    # Missing acquisition charge is explicitly unavailable; peptide labels never supply it.
    if "charge state" not in ion or ion["charge state"] is None:
        ion["charge state"] = 0
    charge = float(ion["charge state"])
    assert np.isfinite(charge), "Acquisition charge must be finite"
    assert charge >= 0, "Acquisition charge must be nonnegative"
    assert charge == int(charge), "Acquisition charge must be an integer"
    precursor = MzMLParser._extract_precursor_info(spectrum, index)
    precursor["charge_observed"] = precursor.pop("charge")
    precursor["precursor_mz_observed"] = precursor.pop("precursor_mz")
    time = spectrum["scanList"]["scan"][0]["scan start time"]
    assert time.unit_info in {"minute", "second"}, f"Unsupported retention-time unit: {time.unit_info}"
    precursor["rt"] = float(time) / (60 if time.unit_info == "second" else 1)
    precursor["source_spec_idx"] = index
    precursor["mzs"] = np.asarray(spectrum["m/z array"], dtype=np.float64)
    precursor["intensities"] = np.asarray(spectrum["intensity array"], dtype=np.float64)
    assert precursor["mzs"].shape == precursor["intensities"].shape
    assert precursor["mzs"].size > 0
    return precursor


def _read_acquisition(source: Path, indices: np.ndarray, raw: dict[str, Any] | None, directory: Path) -> pd.DataFrame:
    assert indices.size > 0
    assert len(np.unique(indices)) == len(indices)
    assert source.suffix.lower() in {".raw", ".mzml"}, f"Unsupported acquisition format: {source}"
    if source.suffix.lower() == ".mzml":
        with mzml.MzML(str(source), use_index=True) as reader:
            assert indices.max() < len(reader), f"Acquisition index outside {source}"
            records = [_read_mzml_spectrum(reader.get_by_index(int(index)), int(index)) for index in indices]
        return pd.DataFrame(records).set_index("source_spec_idx")
    if raw is None:
        raise ValueError("Thermo RAW requires an explicit raw runtime in the configuration")
    selection = directory / "selection.csv"
    output = directory / "spectra.parquet"
    pd.DataFrame({"source_spec_idx": indices}).to_csv(selection, index=False)
    environment = dict(os.environ)
    environment["LD_LIBRARY_PATH"] = str(raw["library_dir"])
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [
        str(raw["python"]),
        "-B",
        str(Path(__file__).with_name("read_thermo.py")),
        str(source),
        str(selection),
        str(output),
    ]
    result = subprocess.run(  # noqa: S603 -- explicit local runtime; arguments never pass through a shell.
        command, check=True, capture_output=True, text=True, env=environment, timeout=raw["timeout_seconds"]
    )
    logger.info("{}", result.stdout.strip())
    if result.stderr:
        logger.info("{}", result.stderr.strip())
    frame = pq.read_table(output).to_pandas().set_index("source_spec_idx")
    assert frame.index.tolist() == indices.tolist(), "RAW reader changed selection order"
    return frame


def _check_spectrum(
    reference: pd.Series, acquired: pd.Series, fragments: dict[str, np.ndarray], tolerance: float
) -> None:
    assert np.isfinite(acquired.rt), "Acquisition retention time must be finite"
    assert abs(reference.rt - acquired.rt) <= tolerance, (
        f"Retention time differs at reference spectrum {reference.spec_idx}"
    )
    start, stop = int(reference.flat_frag_start_idx), int(reference.flat_frag_stop_idx)
    assert 0 <= start < stop <= len(fragments["mz"]), "Reference peak offsets are invalid"
    for source_column, acquired_column in (("mz", "mzs"), ("intensity", "intensities")):
        expected = fragments[source_column][start:stop]
        actual = np.asarray(acquired[acquired_column])
        assert np.array_equal(expected, actual), (
            f"Acquisition peaks differ at reference spectrum {reference.spec_idx}: {source_column}"
        )
    assert np.isfinite(acquired.charge_observed)
    assert acquired.charge_observed >= 0
    assert acquired.charge_observed == int(acquired.charge_observed), "Acquisition charge must be integral"


def _recover_charges(
    frame: pd.DataFrame,
    fragments: dict[str, np.ndarray],
    plan: dict[str, Any],
    raw: dict[str, Any] | None,
    directory: Path,
) -> pd.DataFrame:
    result = frame.copy()
    tolerance = float(plan["rt_minutes_tolerance"])
    assert np.isfinite(tolerance), "Retention-time tolerance must be finite"
    assert tolerance >= 0, "Retention-time tolerance must be nonnegative"
    for source, group in frame.groupby("acquisition_source", sort=False):
        indices = np.unique(group.acquisition_spec_idx.to_numpy(dtype=np.int64))
        with tempfile.TemporaryDirectory(dir=directory, prefix="acquisition-") as temporary:
            acquired = _read_acquisition(Path(source), indices, raw, Path(temporary))
        assert acquired.index.is_unique, source
        assert set(acquired.index) == set(indices), source
        for position, reference in group.iterrows():
            spectrum = acquired.loc[int(reference.acquisition_spec_idx)]
            _check_spectrum(reference, spectrum, fragments, tolerance)
            result.loc[position, "charge_observed"] = int(spectrum.charge_observed)
            for column in ISOLATION_WINDOW_COLUMNS:
                result.loc[position, column] = spectrum[column]
        logger.info("Read {} selected acquisition spectra from {}", len(indices), source)
    result["charge_observed"] = result.charge_observed.astype(np.int64)
    result["charge"] = result.charge_observed
    if "precursor_mz_reference" not in result:
        result["precursor_mz_reference"] = frame.precursor_mz
    result["precursor_mz"] = result.precursor_mz_observed
    result = result.drop(columns=["mod_seq_charge_hash"], errors="ignore")
    assert result.spec_idx.tolist() == frame.spec_idx.tolist(), "Reference order changed"
    assert (result.precursor_mz_observed > 0).all(), "Curated acquisition m/z must already be available"
    return result


def _save_hdf(frame: pd.DataFrame, fragments: dict[str, np.ndarray], path: Path) -> None:
    assert not path.exists(), path
    assert frame.spec_idx.is_unique, "Output spectrum IDs must be unique"
    frame = frame.copy()
    if frame.empty:
        # Empty object columns have no HDF dtype; fixed-width bytes cannot truncate absent values.
        frame = frame.astype(dict.fromkeys(frame.select_dtypes("object").columns, "S1"))
    mzs, intensities = array("d"), array("d")
    for position, precursor in frame.iterrows():
        start, stop = int(precursor.flat_frag_start_idx), int(precursor.flat_frag_stop_idx)
        assert 0 <= start < stop <= len(fragments["mz"]), "Invalid fragment offsets"
        frame.loc[position, "flat_frag_start_idx"] = len(mzs)
        mzs.extend(fragments["mz"][start:stop])
        intensities.extend(fragments["intensity"][start:stop])
        frame.loc[position, "flat_frag_stop_idx"] = len(mzs)
    frame["flat_frag_start_idx"] = frame.flat_frag_start_idx.astype(np.int64)
    frame["flat_frag_stop_idx"] = frame.flat_frag_stop_idx.astype(np.int64)
    # Save through AlphaBase without recomputing the cohort's retention-time normalization.
    library = SpecLibFlat()
    library._precursor_df = frame
    library._fragment_df = pd.DataFrame({"mz": np.asarray(mzs), "intensity": np.asarray(intensities)})
    library._protein_df = pd.DataFrame()
    library.save_hdf(str(path))
    with h5py.File(path, "r") as handle:
        stored = handle["library/precursor_df"]
        for name in (
            "spec_idx",
            "charge",
            "charge_observed",
            "precursor_mz",
            "rt_norm",
            "sequence",
            "mods",
            "mod_sites",
            "nAA",
        ):
            values = stored[name].asstr()[:] if stored[name].dtype.kind in "OSU" else stored[name][:]
            assert np.array_equal(values, frame[name].to_numpy()), f"HDF roundtrip changed {name}"


def _native_frame(reference: pd.DataFrame) -> pd.DataFrame:
    native = reference.loc[reference.charge_observed > 0].copy()
    assert len(native) <= len(reference), "Native spectra must be a subset of the reference population"
    # Only acquisition fields enter inference; source annotations stay in reference.hdf.
    columns = [
        "spec_idx",
        "charge",
        "charge_observed",
        "precursor_mz_observed",
        "rt",
        "rt_norm",
        "flat_frag_start_idx",
        "flat_frag_stop_idx",
        *ISOLATION_WINDOW_COLUMNS,
    ]
    columns.extend(
        name
        for name in (
            "rt_max",
            "activation",
            "nce",
            "ms_level",
            "source_spec_idx",
            "acquisition_spec_idx",
            "acquisition_source",
        )
        if name in native
    )
    native = native[columns]
    native["spec_idx"] = np.arange(len(native), dtype=np.int64)
    native["precursor_mz"] = native.precursor_mz_observed
    for column in ("sequence", "mods", "mod_sites"):
        native[column] = ""
    native["nAA"] = 0
    assert (native.charge == native.charge_observed).all()
    return native


def _export_mgf(source: Path, destination: Path) -> None:
    converted = source.with_suffix(".mgf")
    assert converted.parent != destination.parent, "Convert in the temporary output directory"
    assert not destination.exists(), destination
    convert_speclib_to_mgf(source, converted)
    with converted.open() as original, destination.open("x") as output:
        for line in original:
            if line.startswith("SEQ="):
                assert line.strip() == "SEQ=", "Reference labels entered native export"
                continue
            output.write(line)
            if line.startswith("TITLE=Index="):
                identifier = int(line.removeprefix("TITLE=Index=").split(",")[0])
                output.write(f"SCANS={identifier}\n")


def _validate_mgf(path: Path, native: pd.DataFrame, fragments: dict[str, np.ndarray]) -> None:
    count = 0
    with mgf.MGF(str(path), convert_arrays=1, read_charges=False) as reader:
        for spectrum, (_, precursor) in zip(reader, native.iterrows(), strict=True):
            count += 1
            parameters = spectrum["params"]
            assert list(parameters["charge"]) == [int(precursor.charge_observed)], "MGF charge differs from acquisition"
            assert parameters["pepmass"][0] == precursor.precursor_mz_observed, "MGF precursor m/z changed"
            assert "seq" not in parameters, "Reference annotations entered native MGF"
            assert parameters["scans"] == str(int(precursor.spec_idx)), "MGF scan identity changed"
            assert parameters["title"].split(",")[0] == f"Index={int(precursor.spec_idx)}", "MGF identity changed"
            if precursor.rt > 0:
                assert float(parameters["rtinseconds"]) == precursor.rt * 60, "MGF retention-time units differ"
            start, stop = int(precursor.flat_frag_start_idx), int(precursor.flat_frag_stop_idx)
            assert np.array_equal(spectrum["m/z array"], fragments["mz"][start:stop]), "MGF peaks changed"
            assert np.array_equal(spectrum["intensity array"], fragments["intensity"][start:stop]), (
                "MGF intensities changed"
            )
    assert count == len(native), "MGF spectrum count differs from native HDF"


def _write_outputs(
    reference: pd.DataFrame, fragments: dict[str, np.ndarray], plan: dict[str, Any], directory: Path
) -> dict[str, Any]:
    native = _native_frame(reference)
    _save_hdf(reference, fragments, directory / "reference.hdf")
    _save_hdf(native, fragments, directory / "input.hdf")
    if len(native):
        validate_hdf(directory / "input.hdf", precursor_match_mode=plan["precursor_match_mode"])
    with tempfile.TemporaryDirectory(dir=directory, prefix="mgf-") as temporary:
        export = native.copy()
        export["rt"] = export.rt * 60
        source = Path(temporary) / "input.hdf"
        _save_hdf(export, fragments, source)
        _export_mgf(source, directory / "input.mgf")
    _validate_mgf(directory / "input.mgf", native, fragments)
    available = (reference.charge_observed > 0).to_numpy()
    mapping = {
        "source": str(directory / "reference.hdf"),
        "source_spectra": len(reference),
        "native_spectra": len(native),
        "source_rows": np.flatnonzero(available).tolist(),
        "unavailable_rows": np.flatnonzero(~available).tolist(),
        "unavailable_reason": "unavailable_acquisition_charge",
    }
    for filename in ("input.hdf.availability.json", "input.mgf.availability.json"):
        (directory / filename).write_text(json.dumps(mapping, indent=2) + "\n")
    reference[["spec_idx", "acquisition_source", "acquisition_spec_idx", "charge_reference", "charge_observed"]].to_csv(
        directory / "charges.csv", index=False
    )
    report = {
        "benchmark": plan["name"],
        "reference_spectrum_entries": len(reference),
        "native_spectrum_entries": len(native),
        "unknown_charge_entries": int((~available).sum()),
        "charge_disagreements": int((available & (reference.charge_reference != reference.charge_observed)).sum()),
    }
    assert report["reference_spectrum_entries"] == report["native_spectrum_entries"] + report["unknown_charge_entries"]
    assert (reference.charge == reference.charge_observed).all()
    return report


def _load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text())
    plans = config["benchmarks"]
    assert isinstance(plans, list), "Benchmarks must be a list"
    assert plans, "Configure at least one benchmark"
    names = [plan["name"] for plan in plans]
    assert len(names) == len(set(names)), "Benchmark names must be unique"
    for plan in plans:
        assert Path(plan["name"]).name == plan["name"]
        assert plan["name"] not in {".", ".."}
        assert plan["precursor_match_mode"] in {"window", "ppm"}
    raw = config["raw"]
    if raw is not None:
        raw["python"] = _path(raw["python"], path.parent)
        raw["library_dir"] = _path(raw["library_dir"], path.parent)
        assert raw["python"].is_file()
        assert raw["library_dir"].is_dir()
        assert raw["timeout_seconds"] > 0, "RAW reader timeout must be positive"
    return config


def rebuild(config_path: Path, output_root: Path) -> list[dict[str, Any]]:
    """Recover acquisition charge and write complete, validated benchmark files.

    Parameters
    ----------
    config_path : Path
        YAML declaring reference HDFs, acquisition mappings and the RAW runtime.
    output_root : Path
        Fresh directory for reference/native HDFs, MGFs, availability mappings and logs.

    Returns
    -------
    list of dict
        Counts of reference/native spectrum entries, unknown charges and disagreements.
    """
    config_path = config_path.resolve(strict=True)
    config = _load_config(config_path)
    output_root = output_root.resolve()
    if output_root.exists():
        raise FileExistsError(output_root)
    prepared = [(_read_plan(plan, config_path.parent), plan) for plan in config["benchmarks"]]
    for (frame, _), plan in prepared:
        sources = [Path(value) for value in frame.acquisition_source.unique()]
        sources.append(_path(plan["reference_hdf"], config_path.parent))
        assert all(not output_root.is_relative_to(source.parent) for source in sources), (
            "Output must be outside source directories"
        )
    output_root.mkdir(parents=True, mode=0o700)
    configure_logging(output_root / "rebuild.log")
    reports = []
    for (frame, reference_path), plan in prepared:
        with h5py.File(reference_path, "r") as handle:
            fragments = {name: handle[f"library/fragment_df/{name}"][:] for name in ("mz", "intensity")}
        assert len(fragments["mz"]) == len(fragments["intensity"]), reference_path
        directory = output_root / plan["name"]
        directory.mkdir()
        reference = _recover_charges(frame, fragments, plan, config["raw"], directory)
        report = _write_outputs(reference, fragments, plan, directory)
        reports.append(report)
        logger.info("{}", report)
    assert len(reports) == len(config["benchmarks"])
    (output_root / "summary.json").write_text(json.dumps(reports, indent=2) + "\n")
    return reports


@app.command()
def main(config: Path, output_dir: Path = typer.Option(Path("outputs/benchmark/rebuilt_inputs"))) -> None:
    """Rebuild the configured benchmark inputs in a fresh output directory."""
    rebuild(config, output_dir)


if __name__ == "__main__":
    app()
