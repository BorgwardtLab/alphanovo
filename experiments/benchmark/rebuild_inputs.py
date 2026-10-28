"""Rebuild benchmark inputs with acquisition charge and unchanged reference membership.

Adapted from alphanovo_baselines; local materialization uses the shared prepared-entry contract.
https://github.com/BorgwardtLab/alphanovo_baselines/blob/7b281597ab7add9c94dd37a7f551134eea0bbcda/campaigns/acquisition/preparation/rebuild_inputs.py
"""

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
from pyteomics import mzml

from alphanovo.peptides import peptide_annotations
from alphanovo.utils.converters.mzml_to_speclib import MzMLParser
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS
from experiments.benchmark.curated_inputs import validate_hdf
from experiments.benchmark.prepare import PSM_KEYS, write_prepared_inputs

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
    columns = [*keys, "acquisition_source"]
    flag = "include_reference_and_exception_peaks"
    if flag in manifest:
        manifest[flag] = manifest[flag].str.lower().map({"true": True, "false": False})
        assert manifest[flag].notna().all(), "Acquisition peak flags must be true or false"
        columns.append(flag)
    frame = frame.drop(columns=["acquisition_source", flag], errors="ignore").merge(
        manifest[columns],
        on=keys,
        how="left",
        sort=False,
        validate="many_to_one",
    )
    assert frame.acquisition_source.notna().all(), "Acquisition manifest does not cover every reference spectrum"
    sources = {value: str(_path(value, manifest_path.parent)) for value in frame.acquisition_source.unique()}
    frame["acquisition_source"] = frame.acquisition_source.map(sources)
    frame["acquisition_spec_idx"] = frame[plan["source_index_column"]] + plan["source_index_offset"]
    indices = frame.acquisition_spec_idx.to_numpy()
    assert np.isfinite(indices).all()
    assert (indices >= 0).all()
    assert (indices == np.floor(indices)).all()
    frame["charge_reference"] = frame[plan["charge_reference_column"]]
    charges = frame.charge_reference.to_numpy()
    assert np.isfinite(charges).all()
    assert (charges >= 0).all()
    assert (charges == np.floor(charges)).all()
    return frame, reference_path


def _read_mzml_spectrum(spectrum: dict[str, Any], index: int, *, positive_intensity_only: bool) -> dict[str, Any]:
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
    precursor["source_spectrum_id"] = str(spectrum["id"])
    precursor["mzs"] = np.asarray(spectrum["m/z array"], dtype=np.float64)
    precursor["intensities"] = np.asarray(spectrum["intensity array"], dtype=np.float64)
    assert precursor["mzs"].shape == precursor["intensities"].shape
    assert np.isfinite(precursor["mzs"]).all()
    assert np.isfinite(precursor["intensities"]).all()
    assert (precursor["intensities"] >= 0).all()
    if positive_intensity_only:
        # Preserve AlphaRaw MzMLReader._import's zero-intensity removal when configured:
        # https://github.com/MannLabs/alpharaw/blob/6d96ecf52b42c28723fb626f653c4eb67a6cee22/alpharaw/mzml.py#L94-L97
        keep = precursor["intensities"] > 0
        precursor["mzs"] = precursor["mzs"][keep]
        precursor["intensities"] = precursor["intensities"][keep]
    assert precursor["mzs"].size > 0
    return precursor


def _read_raw_acquisitions(frame: pd.DataFrame, raw: dict[str, Any] | None, directory: Path) -> dict[str, Path]:
    sources = {source for source in frame.acquisition_source.unique() if Path(source).suffix.lower() == ".raw"}
    if sources and raw is not None and raw["extracted_manifest"] is not None:
        manifest = Path(raw["extracted_manifest"])
        extracted = pd.read_csv(manifest, keep_default_na=False, dtype=str)
        assert not extracted.acquisition_source.duplicated().any(), "Extracted acquisitions must be unique"
        outputs = {
            str(_path(record.acquisition_source, manifest.parent)): _path(record.extracted_spectra, manifest.parent)
            for record in extracted.itertuples(index=False)
        }
        assert sources <= outputs.keys(), "Extracted acquisitions do not cover every selected RAW source"
        return {source: outputs[source] for source in sources}
    outputs = {}
    requests = []
    for source_value, group in frame.groupby("acquisition_source", sort=False):
        source = str(source_value)
        if Path(source).suffix.lower() != ".raw":
            continue
        if raw is None:
            raise ValueError("Thermo RAW requires an explicit raw runtime in the configuration")
        index = len(requests)
        selection = directory / f"{index}.csv"
        output = directory / f"{index}.parquet"
        indices = np.unique(group.acquisition_spec_idx.to_numpy(dtype=np.int64))
        pd.DataFrame({"source_spec_idx": indices}).to_csv(selection, index=False)
        flag = "include_reference_and_exception_peaks"
        if flag in group:
            assert group[flag].eq(group[flag].iloc[0]).all(), f"Conflicting peak settings for {source}"
            include_flagged_peaks = bool(group[flag].iloc[0])
        else:
            include_flagged_peaks = raw[flag]
        requests.append(
            {
                "source": source,
                "selection": str(selection),
                "output": str(output),
                "include_reference_and_exception_peaks": include_flagged_peaks,
            }
        )
        outputs[source] = output
    if not requests:
        return outputs
    if raw is None:
        raise ValueError("Thermo RAW requires an explicit raw runtime in the configuration")
    manifest = directory / "requests.json"
    manifest.write_text(json.dumps(requests))
    environment = dict(os.environ)
    environment["LD_LIBRARY_PATH"] = str(raw["library_dir"])
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [
        str(raw["python"]),
        "-B",
        str(Path(__file__).with_name("read_thermo.py")),
        str(manifest),
    ]
    try:
        result = subprocess.run(  # noqa: S603 -- explicit local runtime; arguments never pass through a shell.
            command, check=True, capture_output=True, text=True, env=environment, timeout=raw["timeout_seconds"]
        )
    except subprocess.CalledProcessError as error:
        logger.error("{}", error.stderr)
        raise
    logger.info("{}", result.stdout.strip())
    if result.stderr:
        logger.info("{}", result.stderr.strip())
    return outputs


def _read_acquisition(
    source: Path, indices: np.ndarray, raw_output: Path | None, *, mzml_positive_intensity_only: bool
) -> pd.DataFrame:
    assert indices.size > 0
    assert len(np.unique(indices)) == len(indices)
    assert source.suffix.lower() in {".raw", ".mzml"}, f"Unsupported acquisition format: {source}"
    if source.suffix.lower() == ".mzml":
        with mzml.MzML(str(source), use_index=True) as reader:
            assert indices.max() < len(reader), f"Acquisition index outside {source}"
            records = [
                _read_mzml_spectrum(
                    reader.get_by_index(int(index)), int(index), positive_intensity_only=mzml_positive_intensity_only
                )
                for index in indices
            ]
        return pd.DataFrame(records).set_index("source_spec_idx")
    assert raw_output is not None, f"Missing RAW extraction for {source}"
    frame = pq.read_table(raw_output).to_pandas().set_index("source_spec_idx")
    frame["source_spectrum_id"] = frame["spec_idx"].astype(str)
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


def _prepare_reference(
    frame: pd.DataFrame,
    fragments: dict[str, np.ndarray],
    plan: dict[str, Any],
    raw: dict[str, Any] | None,
    directory: Path,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    result = frame.copy()
    acquired_spectra = {}
    tolerance = float(plan["rt_minutes_tolerance"])
    assert np.isfinite(tolerance), "Retention-time tolerance must be finite"
    assert tolerance >= 0, "Retention-time tolerance must be nonnegative"
    with tempfile.TemporaryDirectory(dir=directory, prefix="acquisitions-") as temporary:
        raw_outputs = _read_raw_acquisitions(frame, raw, Path(temporary))
        for source, group in frame.groupby("acquisition_source", sort=False):
            indices = np.unique(group.acquisition_spec_idx.to_numpy(dtype=np.int64))
            acquired = _read_acquisition(
                Path(source),
                indices,
                raw_outputs.get(source),
                mzml_positive_intensity_only=plan["mzml_positive_intensity_only"],
            )
            assert acquired.index.is_unique, source
            assert set(acquired.index) == set(indices), source
            for position, reference in group.iterrows():
                spectrum = acquired.loc[int(reference.acquisition_spec_idx)].copy()
                for field, column in (("mzs", "mz"), ("intensities", "intensity")):
                    assert fragments[column].dtype in (np.dtype("float32"), np.dtype("float64"))
                    # Preserve the original converter's storage precision before exact comparison.
                    spectrum[field] = np.asarray(spectrum[field], dtype=fragments[column].dtype)
                _check_spectrum(reference, spectrum, fragments, tolerance)
                acquired_spectra[position] = spectrum
                if "source_file" not in frame:
                    result.loc[position, "source_file"] = str(source)
                if "source_spectrum_id" not in frame:
                    result.loc[position, "source_spectrum_id"] = spectrum.source_spectrum_id
                result.loc[position, "rt"] = float(spectrum.rt)
                result.loc[position, "charge_observed"] = int(spectrum.charge_observed)
                result.loc[position, "precursor_mz_observed"] = float(spectrum.precursor_mz_observed)
                result.loc[position, "precursor_mz_source"] = spectrum.precursor_mz_source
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
    assert (result.precursor_mz_observed > 0).all(), "Acquisition m/z must be positive"
    mzs, intensities = array("d"), array("d")
    for position, reference in result.iterrows():
        spectrum = acquired_spectra[position]
        result.loc[position, "flat_frag_start_idx"] = len(mzs)
        mzs.extend(spectrum.mzs)
        intensities.extend(spectrum.intensities)
        result.loc[position, "flat_frag_stop_idx"] = len(mzs)
        annotations = peptide_annotations(reference.sequence, reference.mods, reference.mod_sites)
        result.loc[position, "mods"] = ";".join(name for name, _ in annotations)
        result.loc[position, "mod_sites"] = ";".join(str(site) for _, site in annotations)
        result.loc[position, "nAA"] = len(reference.sequence)
    return result, {
        "mz": np.asarray(mzs, dtype=fragments["mz"].dtype),
        "intensity": np.asarray(intensities, dtype=fragments["intensity"].dtype),
    }


def _write_outputs(
    reference: pd.DataFrame,
    fragments: dict[str, np.ndarray],
    plan: dict[str, Any],
    directory: Path,
    seen_psms: set[tuple],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    library = SpecLibFlat()
    library._precursor_df = reference
    library._fragment_df = pd.DataFrame(fragments)
    references, mapping = write_prepared_inputs(
        library,
        directory,
        dataset=plan["dataset"],
        species=plan["species"],
        name=plan["name"],
        rt_unit="minutes",
        excluded_backbones=set(),
        seen_psms=seen_psms,
    )
    if not references.empty:
        path = directory / f"{plan['name']}.hdf"
        validate_hdf(path, precursor_match_mode=plan["precursor_match_mode"])
    reference = reference.drop_duplicates(PSM_KEYS)
    retained = pd.MultiIndex.from_frame(references[PSM_KEYS])
    reference = reference.loc[pd.MultiIndex.from_frame(reference[PSM_KEYS]).isin(retained)]
    reference[["spec_idx", "acquisition_source", "acquisition_spec_idx", "charge_reference", "charge_observed"]].to_csv(
        directory / "charges.csv", index=False
    )
    available = reference.charge_observed > 0
    report = {
        "benchmark": plan["name"],
        "reference_psms": len(references),
        "reference_spectra": len(references.drop_duplicates(["source_file", "source_spectrum_id"])),
        "unknown_charge_entries": int((~available).sum()),
        "charge_disagreements": int((available & (reference.charge_reference != reference.charge_observed)).sum()),
        "isolation_target_entries": int(reference.precursor_mz_source.eq("isolation_target").sum()),
        "precursor_mz_disagreements": int(reference.precursor_mz.ne(reference.precursor_mz_reference).sum()),
    }

    return report, references, mapping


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
        assert isinstance(plan["source_index_offset"], int), "Declare the source index offset"
        assert isinstance(plan["mzml_positive_intensity_only"], bool), "Declare the mzML peak convention"
    raw = config["raw"]
    if raw is not None:
        if raw["extracted_manifest"] is not None:
            raw["extracted_manifest"] = _path(raw["extracted_manifest"], path.parent)
        raw["python"] = _path(raw["python"], path.parent)
        raw["library_dir"] = _path(raw["library_dir"], path.parent)
        assert raw["python"].is_file()
        assert raw["library_dir"].is_dir()
        assert raw["timeout_seconds"] > 0, "RAW reader timeout must be positive"
        assert isinstance(raw["include_reference_and_exception_peaks"], bool)
    return config


def rebuild(config_path: Path, output_root: Path) -> list[dict[str, Any]]:
    """Recover acquisition precursors and write complete, validated benchmark files.

    Parameters
    ----------
    config_path : Path
        YAML declaring reference HDFs, acquisition mappings and the RAW runtime.
    output_root : Path
        Fresh directory for labeled inputs, reference tables, format mappings and logs.

    Returns
    -------
    list of dict
        Counts of reference/native spectrum entries, unknown charges, fallbacks and disagreements.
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
    references_all, mappings_all = [], []
    seen: dict[tuple[str, str], set[tuple]] = {}
    for (frame, reference_path), plan in prepared:
        with h5py.File(reference_path, "r") as handle:
            fragments = {name: handle[f"library/fragment_df/{name}"][:] for name in ("mz", "intensity")}
        assert len(fragments["mz"]) == len(fragments["intensity"]), reference_path
        directory = output_root / plan["name"]
        directory.mkdir()
        reference, acquired_fragments = _prepare_reference(frame, fragments, plan, config["raw"], directory)
        cohort = (plan["dataset"], plan["species"])
        report, references, mapping = _write_outputs(
            reference, acquired_fragments, plan, directory, seen.setdefault(cohort, set())
        )
        if not references.empty:
            references_all.append(references)
            mappings_all.append(mapping)
        reports.append(report)
        logger.info("{}", report)
    assert len(reports) == len(config["benchmarks"])
    assert references_all, "acquisition preparation retained no PSMs"
    pd.concat(references_all, ignore_index=True).to_parquet(output_root / "references.parquet", index=False)
    pd.concat(mappings_all, ignore_index=True).to_parquet(output_root / "input_mapping.parquet", index=False)
    entries = [{"path": "references.parquet", "dataset": dataset, "species": species} for dataset, species in seen]
    (output_root / "references.yaml").write_text(yaml.safe_dump({"references": entries}, sort_keys=False))
    (output_root / "summary.json").write_text(json.dumps(reports, indent=2) + "\n")
    return reports


@app.command()
def main(config: Path, output_dir: Path = typer.Option(Path("outputs/benchmark/rebuilt_inputs"))) -> None:
    """Rebuild the configured benchmark inputs in a fresh output directory."""
    rebuild(config, output_dir)


if __name__ == "__main__":
    app()
