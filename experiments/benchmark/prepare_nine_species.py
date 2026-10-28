"""Prepare Nine Species references and inference inputs from release MGFs and RAWs."""

import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
import yaml
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from pyteomics import mgf, mzml

from alphanovo.peptides.masses import reference_residue_masses
from alphanovo.peptides.parsing import parse_modified_sequence
from alphanovo.utils.converters.base_converter import ConversionMode
from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from alphanovo.utils.converters.mzml_to_speclib import MzMLParser
from alphanovo.utils.evaluation import SPECTRUM_KEYS, load_references
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.spectrum_identity import mgf_identity
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS, validate_isolation_window_values

app = typer.Typer(add_completion=False)
_PRODUCER_VERSION = "1.3.4"
_SOURCE_KEYS = ["project", "raw_name", "scan"]
_SOURCE_COLUMNS = ["species", "mgf_row", *_SOURCE_KEYS, "charge", "precursor_mz", "retention_time"]


def _path(value: str, parent: Path) -> Path:
    path = Path(value).expanduser()
    return (parent / path).resolve() if not path.is_absolute() else path.resolve()


def _name(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or value in {".", ".."} or any(c in value for c in "/\\\x00"):
        raise ValueError(f"expected a nonempty benchmark name: {value!r}")
    return value


def _producer_command(producer: dict) -> list[str]:
    if producer["version"] != _PRODUCER_VERSION:
        raise ValueError(f"Nine Species requires ThermoRawFileParser {_PRODUCER_VERSION}")
    command = producer["command"]
    if not isinstance(command, list) or not command or not all(isinstance(arg, str) and arg for arg in command):
        raise ValueError("producer.command must be a nonempty argument list")
    result = subprocess.run([*command, "--version"], check=True, capture_output=True, text=True)  # noqa: S603 - configured producer argv
    version = result.stdout.strip()
    if re.search(r"(?<![\d.])1\.3\.4(?:\.0)?(?![\d.])", version) is None:
        raise ValueError(f"configured producer does not report ThermoRawFileParser {_PRODUCER_VERSION}: {version!r}")
    return command


def _source_mapping(path: Path, configured_species: dict) -> pd.DataFrame:
    mapping = pd.read_csv(
        path,
        dtype={"species": str, "project": str, "raw_name": str},
        keep_default_na=False,
        float_precision="round_trip",
    )
    missing = set(_SOURCE_COLUMNS) - set(mapping)
    if missing or mapping.empty:
        raise ValueError(f"source map must contain spectra and columns {_SOURCE_COLUMNS}; missing {sorted(missing)}")
    source_species = [entry["source_species"] for entry in configured_species.values()]
    if len(set(source_species)) != len(source_species) or set(source_species) != set(mapping["species"]):
        raise ValueError("configured species must match the complete source-map population exactly")
    if mapping.duplicated(_SOURCE_KEYS).any():
        raise ValueError("source map contains duplicate acquisition spectrum identities")
    for column in ("mgf_row", "scan", "charge"):
        values = pd.to_numeric(mapping[column], errors="raise").to_numpy(dtype=float)
        if not np.all(np.isfinite(values) & (values >= (1 if column == "scan" else 0)) & (values == np.floor(values))):
            raise ValueError(f"source map has invalid {column} values")
        mapping[column] = values.astype(np.int64)
    for column in ("species", "project", "raw_name"):
        if not mapping[column].str.strip().ne("").all():
            raise ValueError(f"source map has empty {column} values")
    return mapping


def _validate_source(source: Path, mapping: pd.DataFrame) -> pd.DataFrame:
    if not np.array_equal(mapping["mgf_row"].to_numpy(), np.arange(len(mapping))):
        raise ValueError(f"{source}: source-map positions must cover the entire MGF in order")
    labels = []
    with mgf.read(str(source), use_index=False) as spectra:
        for index, spectrum in enumerate(spectra):
            if index >= len(mapping):
                raise ValueError(f"{source}: MGF has more spectra than its source map")
            record = mapping.iloc[index]
            params = spectrum["params"]
            label = params.get("seq")
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"{source}, spectrum {index}, label {label!r}: a nonempty label is required")
            try:
                sequence, mods, sites, _ = parse_modified_sequence(label)
                masses = reference_residue_masses(sequence, ";".join(mods), ";".join(map(str, sites)))
            except ValueError as error:
                raise ValueError(f"{source}, spectrum {index}, label {label!r}: {error}") from error
            charge = MGFParser._extract_charge(params)
            precursor_mz = float(params["pepmass"][0])
            rt_s = float(params["rtinseconds"])
            if (charge, precursor_mz, rt_s) != (record.charge, record.precursor_mz, record.retention_time):
                raise ValueError(f"{source}: acquisition fields disagree with source map at spectrum {index}")
            mzs, intensities = spectrum["m/z array"], spectrum["intensity array"]
            if not len(mzs) or len(mzs) != len(intensities):
                raise ValueError(f"{source}: missing or unpaired peaks at spectrum {index}")
            if not np.all(np.isfinite(mzs) & (mzs > 0)) or not np.all(np.isfinite(intensities) & (intensities >= 0)):
                raise ValueError(f"{source}: invalid peaks at spectrum {index}")
            labels.append(
                {
                    **mgf_identity({"source_file": record.raw_name, **params}, source),
                    "label": label,
                    "backbone_id": sequence.replace("I", "L"),
                    "target_masses": masses.tolist(),
                    "original_title": str(params.get("title", "")),
                    "original_scans": str(params.get("scans", "")),
                }
            )
    if len(labels) != len(mapping):
        raise ValueError(f"{source}: MGF spectrum count differs from its source map")
    return pd.concat([mapping.reset_index(drop=True), pd.DataFrame(labels)], axis=1)


def _stage_source(source: Path, mapping: pd.DataFrame, destination: Path) -> None:
    """Attach recorded acquisition sources before invoking the shared converter."""
    index = -1
    with source.open() as reader, destination.open("w") as writer:
        for line in reader:
            writer.write(line)
            if line.strip() == "BEGIN IONS":
                index += 1
                record = mapping.iloc[index]
                writer.write(f"SOURCE_FILE={record.source_file}\nSOURCE_SPECTRUM_ID={record.source_spectrum_id}\n")


def _acquisition_metadata(
    source: Path,
    library: SpecLibFlat,
    mapping: pd.DataFrame,
) -> pd.DataFrame:
    selected = dict(zip(mapping["scan"], mapping.index, strict=True))
    metadata = {}
    with mzml.MzML(str(source), use_index=False, iterative=True, decode_binary=False) as spectra:
        for spectrum in spectra:
            match = re.search(r"(?:^|\s)scan=(\d+)(?:\s|$)", spectrum["id"])
            if match is None:
                raise ValueError(f"{source}: producer spectrum lacks a native scan identity")
            scan = int(match.group(1))
            if scan not in selected:
                continue
            if scan in metadata or spectrum["ms level"] != 2:
                raise ValueError(f"{source}: selected scan {scan} is repeated or is not MS2")
            index = selected[scan]
            reference = library.precursor_df.iloc[index]
            acquired = MzMLParser._extract_precursor_info(spectrum, index)
            if acquired["precursor_mz_source"] != "selected_ion":
                raise ValueError(f"{source}: selected scan {scan} lacks the release producer's selected-ion m/z")
            if np.float32(reference.precursor_mz) != np.float32(acquired["precursor_mz"]):
                raise ValueError(f"{source}: release precursor m/z differs at scan {scan}")
            if reference.charge != acquired["charge"] or abs(reference.rt - acquired["rt"] * 60.0) > 0.001:
                raise ValueError(f"{source}: acquisition charge or retention time differs at scan {scan}")
            validate_isolation_window_values(*(acquired[name] for name in ISOLATION_WINDOW_COLUMNS))
            metadata[scan] = {"mgf_row": index, **{name: acquired[name] for name in ISOLATION_WINDOW_COLUMNS}}
    if set(metadata) != set(selected):
        raise ValueError(f"{source}: missing selected RAW scans {sorted(set(selected) - set(metadata))[:10]}")
    return pd.DataFrame(metadata.values()).set_index("mgf_row")


def _read_acquisitions(
    raw_files: pd.DataFrame,
    mapping: pd.DataFrame,
    library: SpecLibFlat,
    command: list[str],
    scratch: Path,
) -> pd.DataFrame:
    metadata = []
    for index, ((project, raw_name), selected) in enumerate(mapping.groupby(["project", "raw_name"], sort=False)):
        raw = Path(raw_files.loc[(project, raw_name), "path"])
        output = scratch / f"acquisition_{index}.mzML"
        logger.info("Reading acquisition {} / {}", project, raw_name)
        # The pinned producer implements its own CalculateSelectedIonMz convention.
        # https://github.com/CompOmics/ThermoRawFileParser/blob/2f1d1a030ca7dfaef5143a763412968ebc05cc7d/Writer/SpectrumWriter.cs#L111-L146
        result = subprocess.run(  # noqa: S603 - configured producer argv, without a shell
            [*command, f"-i={raw}", f"-b={output}", "-f=1", "-L=2"],
            check=True,
            capture_output=True,
            text=True,
        )
        logger.info("{}", result.stdout.strip())
        metadata.append(_acquisition_metadata(output, library, selected))
        output.unlink()
    return pd.concat(metadata).sort_index()


def _spectra(library: SpecLibFlat, mapping: pd.DataFrame) -> Iterator[dict]:
    for index, record in mapping.iterrows():
        reference = library.precursor_df.iloc[index]
        peaks = library.fragment_df.iloc[int(reference.flat_frag_start_idx) : int(reference.flat_frag_stop_idx)]
        params = {
            "title": record["original_title"],
            "source_file": record["source_file"],
            "source_spectrum_id": record["source_spectrum_id"],
            "pepmass": reference.precursor_mz,
            "rtinseconds": reference.rt,
            "seq": record["label"],
            **{name.lower(): record[name] for name in ISOLATION_WINDOW_COLUMNS},
        }
        if record["original_scans"]:
            params["scans"] = record["original_scans"]
        if reference.charge > 0:
            params["charge"] = int(reference.charge)
        yield {"params": params, "m/z array": peaks["mz"].to_numpy(), "intensity array": peaks["intensity"].to_numpy()}


def _validate_conversion(original: SpecLibFlat, restored: SpecLibFlat, positions: np.ndarray) -> None:
    expected = original.precursor_df.iloc[positions]
    observed = restored.precursor_df
    if (
        not expected[["source_file", "source_spectrum_id"]]
        .reset_index(drop=True)
        .equals(observed[["source_file", "source_spectrum_id"]].reset_index(drop=True))
    ):
        raise ValueError("prepared spectrum identities differ from the original source pairs")
    columns = ["precursor_mz", "charge", "rt"]
    if not np.array_equal(expected[columns].to_numpy(), observed[columns].to_numpy()):
        raise ValueError("conversion changes released precursor values")
    for source, target in zip(expected.itertuples(), observed.itertuples(), strict=True):
        source_peaks = original.fragment_df.iloc[source.flat_frag_start_idx : source.flat_frag_stop_idx]
        target_peaks = restored.fragment_df.iloc[target.flat_frag_start_idx : target.flat_frag_stop_idx]
        if not np.array_equal(
            source_peaks[["mz", "intensity"]].to_numpy(), target_peaks[["mz", "intensity"]].to_numpy()
        ):
            raise ValueError(f"conversion changes released peaks for spectrum {target.spec_idx}")


def _write_inputs(library: SpecLibFlat, mapping: pd.DataFrame, destination: Path) -> dict[str, int]:
    destination.mkdir(parents=True)
    source = destination / f"{destination.name}.mgf"
    mgf.write(
        _spectra(library, mapping), str(source), fragment_format="%.17g %.17g", write_charges=False, use_numpy=True
    )
    observed = MGFParser.process_single_file(source, destination, mode=ConversionMode.LABELED)
    if observed != len(mapping):
        raise ValueError(f"{source}: conversion retained {observed}/{len(mapping)} required spectra")
    restored = SpecLibFlat()
    restored.load_hdf(str(source.with_suffix(".hdf")))
    _validate_conversion(library, restored, np.arange(len(mapping)))
    entries = [{"path": str(source), "dataset": mapping["dataset"].iloc[0], "species": destination.name}]
    mgf_keys = load_references(entries)[SPECTRUM_KEYS]
    entries[0]["path"] = str(source.with_suffix(".hdf"))
    if not mgf_keys.equals(load_references(entries)[SPECTRUM_KEYS]):
        raise ValueError("prepared MGF and HDF reference cohorts differ")
    return {
        "reference_spectra": len(mapping),
        "inference_spectra": int(mapping["charge"].gt(0).sum()),
        "unavailable_charge_spectra": int(mapping["charge"].eq(0).sum()),
    }


def prepare_nine_species(config_path: Path) -> dict:  # noqa: PLR0915 - one preparation transaction retains the complete cohort
    """Rebuild complete benchmark inputs using the release's original RAW producer.

    Parameters
    ----------
    config_path : pathlib.Path
        YAML declaring the dataset, release MGFs, source-spectrum map, original
        RAW files, pinned producer command and fresh output directory. Relative
        input paths resolve beside this configuration.

    Returns
    -------
    dict
        Producer version and per-species reference, inference and unavailable
        spectrum counts. Unknown acquisition charges remain in the references.
    """
    config_path = config_path.resolve()
    config = yaml.safe_load(config_path.read_text())
    parent = config_path.parent
    output = _path(config["output_dir"], parent)
    if output.exists():
        raise FileExistsError(f"preparation requires a fresh output directory: {output}")
    dataset = _name(config["dataset"])
    species = config["species"]
    assert species, "at least one species must be configured"
    for name in species:
        _name(name)
    mapping = _source_mapping(_path(config["source_map"], parent), species)
    raw_files = pd.DataFrame(config["raw_files"])
    if raw_files.duplicated(["project", "raw_name"]).any():
        raise ValueError("RAW files contain duplicate acquisition identities")
    raw_files["path"] = raw_files["path"].map(lambda value: _path(value, parent))
    raw_files = raw_files.set_index(["project", "raw_name"])
    if set(raw_files.index) != set(map(tuple, mapping[["project", "raw_name"]].to_numpy())):
        raise ValueError("RAW files must match the source-map acquisitions exactly")
    for path in raw_files["path"]:
        if not path.is_file():
            raise FileNotFoundError(path)
    command = _producer_command(config["producer"])
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset": dataset,
        "producer": "ThermoRawFileParser",
        "producer_version": _PRODUCER_VERSION,
        "species": {},
    }
    references = []
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary)
        for name, entry in species.items():
            source = _path(entry["mgf"], parent)
            selected = (
                mapping.loc[mapping["species"].eq(entry["source_species"])]
                .sort_values("mgf_row")
                .reset_index(drop=True)
            )
            selected = _validate_source(source, selected)
            scratch = staging / "_work"
            scratch.mkdir()
            labeled_source = scratch / source.name
            _stage_source(source, selected, labeled_source)
            count = MGFParser.process_single_file(labeled_source, scratch, mode=ConversionMode.LABELED)
            if count != len(selected):
                raise ValueError(f"{source}: conversion dropped required spectra")
            library = SpecLibFlat()
            library.load_hdf(str(scratch / f"{source.stem}.hdf"))
            acquired = _read_acquisitions(raw_files, selected, library, command, scratch)
            assert acquired.index.equals(selected.index), "acquisition join must preserve every reference spectrum"
            selected = selected.join(acquired)
            selected["dataset"], selected["species"] = dataset, name
            summary["species"][name] = _write_inputs(library, selected, staging / name)
            references.append({"path": f"{name}/{name}.mgf", "dataset": dataset, "species": name})
            shutil.rmtree(scratch)
        (staging / "references.yaml").write_text(yaml.safe_dump({"references": references}, sort_keys=False))
        load_references(references, parent=staging)
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        staging.rename(output)
    logger.info("Prepared benchmark inputs: {}", summary)
    return summary


@app.command()
def main(config_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)]) -> None:
    """Prepare the configured release cohort in a fresh output directory."""
    config = yaml.safe_load(config_path.read_text())
    output = _path(config["output_dir"], config_path.resolve().parent)
    configure_logging(output.with_suffix(".log"))
    prepare_nine_species(config_path)


if __name__ == "__main__":
    app()
