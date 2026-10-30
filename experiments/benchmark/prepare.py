"""Prepare one shared labeled population and explicit native-format mappings."""

import json
import tempfile
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
import typer
import yaml
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphanovo.peptides import reference_residue_masses
from alphanovo.utils.converters.labels import ConversionMode
from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from alphanovo.utils.converters.speclib_to_mgf import convert_speclib_to_mgf
from alphanovo.utils.logging import configure_logging
from experiments.benchmark.spectrum_identity import iter_mgf_metadata, mgf_identity, validate_spectrum_identity

app = typer.Typer(add_completion=False)
ENTRY_KEYS = ["dataset", "species", "input_file", "input_entry_id"]
PSM_KEYS = ["source_file", "source_spectrum_id", "sequence", "mods", "mod_sites"]


def write_prepared_inputs(  # noqa: PLR0913 - cohort identity and selection are explicit at preparation
    library: SpecLibFlat,
    destination: Path,
    *,
    dataset: str,
    species: str,
    name: str,
    rt_unit: Literal["seconds", "minutes"],
    excluded_backbones: set[str],
    seen_psms: set[tuple],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write equivalent labeled HDF/MGF inputs after cohort selection.

    Parameters
    ----------
    library : SpecLibFlat
        Complete labeled spectra with acquisition source metadata.
    destination : pathlib.Path
        Output directory.
    dataset, species : str
        Cohort identifiers.
    name : str
        Prepared file stem, unique within its dataset and species.
    rt_unit : {"seconds", "minutes"}
        Retention-time units in the HDF source; MGF always uses seconds.
    excluded_backbones : set of str
        Explicit I/L-normalized training exclusions.
    seen_psms : set of tuple
        Exact PSMs already retained in this cohort; updated in input order.

    Returns
    -------
    tuple of pandas.DataFrame
        Complete reference entries and native-format mappings. Distinct labels
        on the same acquisition remain distinct prediction entries.
    """
    assert dataset
    assert species
    assert Path(name).name == name
    assert name not in {"", ".", ".."}
    assert rt_unit in {"seconds", "minutes"}
    frame = ConversionMode.LABELED.apply_labels(library.precursor_df, source=name).copy()
    frame["source_spectrum_id"] = (
        frame["source_spectrum_id"] if "source_spectrum_id" in frame else frame["spec_idx"].astype(str)
    )
    validate_spectrum_identity(frame, where=name, require_unique=False)
    # TODO: User review pending: compare exact peaks and precursor metadata here
    # before assigning entry IDs, retaining distinct reference labels. Review
    # cross-acquisition merging and spectrum counts; see preparation.md.
    retained = []
    for position, psm in enumerate(frame[PSM_KEYS].itertuples(index=False, name=None)):
        if psm[2].replace("I", "L") in excluded_backbones or psm in seen_psms:
            continue
        seen_psms.add(psm)
        retained.append(position)
    frame = frame.iloc[retained].copy().reset_index(drop=True)
    if frame.empty:
        references = pd.DataFrame(columns=[*ENTRY_KEYS, *PSM_KEYS])
        mapping = pd.DataFrame(
            columns=[
                *ENTRY_KEYS,
                *PSM_KEYS[:2],
                "input_format",
                "native_file",
                "native_path",
                "native_id",
                "native_title",
                "native_scans",
            ]
        )
        return references, mapping
    frame["spec_idx"] = np.arange(len(frame), dtype=np.int64)
    for label in frame[PSM_KEYS[2:]].itertuples(index=False, name=None):
        assert len(reference_residue_masses(*label)), "prepared references require nonempty peptide labels"
    frame["spectrum_title"] = frame["spec_idx"].astype(str)
    fragments = []
    offset = 0
    for position, precursor in frame.iterrows():
        start, stop = int(precursor.flat_frag_start_idx), int(precursor.flat_frag_stop_idx)
        assert 0 <= start < stop <= len(library.fragment_df), "invalid spectrum fragment offsets"
        peaks = library.fragment_df.iloc[start:stop]
        fragments.append(peaks)
        frame.loc[position, "flat_frag_start_idx"] = offset
        offset += len(peaks)
        frame.loc[position, "flat_frag_stop_idx"] = offset
    prepared = SpecLibFlat()
    prepared._precursor_df = frame
    prepared._fragment_df = pd.concat(fragments, ignore_index=True)
    prepared._protein_df = pd.DataFrame()
    destination.mkdir(parents=True, exist_ok=True)
    path_hdf = destination / f"{name}.hdf"
    path_mgf = destination / f"{name}.mgf"
    assert not path_hdf.exists(), "prepared inputs must use fresh paths"
    assert not path_mgf.exists(), "prepared inputs must use fresh paths"
    prepared.save_hdf(str(path_hdf))
    if rt_unit == "minutes":
        with tempfile.TemporaryDirectory(dir=destination) as temporary:
            export = Path(temporary) / path_hdf.name
            prepared._precursor_df = frame.assign(rt=frame.rt * 60)
            prepared.save_hdf(str(export))
            convert_speclib_to_mgf(export, path_mgf)
    else:
        convert_speclib_to_mgf(path_hdf, path_mgf)
    annotations = [column for column in ("rawbase", "scan", "sample", "peptide_unmod", "hla", "dr") if column in frame]
    references = frame[[*PSM_KEYS, *annotations]].assign(
        dataset=dataset,
        species=species,
        input_file=path_hdf.name,
        input_entry_id=frame["spec_idx"].astype(str),
    )
    return references, _input_mapping(references, path_hdf, path_mgf)


def _input_mapping(references: pd.DataFrame, path_hdf: Path, path_mgf: Path) -> pd.DataFrame:
    mapping = []
    for position, params in enumerate(iter_mgf_metadata(path_mgf)):
        keys = references.iloc[position][[*ENTRY_KEYS, "source_file", "source_spectrum_id"]].to_dict()
        mapping.extend(
            [
                {
                    **keys,
                    "input_format": "hdf",
                    "native_file": path_hdf.name,
                    "native_path": str(path_hdf.resolve()),
                    "native_id": references.iloc[position]["input_entry_id"],
                    "native_title": "",
                    "native_scans": "",
                },
                {
                    **keys,
                    "input_format": "mgf",
                    "native_file": path_mgf.name,
                    "native_path": str(path_mgf.resolve()),
                    "native_id": str(position + 1),
                    "native_title": params["title"],
                    "native_scans": params["scans"],
                },
            ]
        )
    assert len(mapping) == 2 * len(references), "both formats must cover every prepared entry"
    assert not references.duplicated(ENTRY_KEYS).any()
    return pd.DataFrame(mapping)


def finish_preparation(
    staging: Path,
    output: Path,
    references: list[pd.DataFrame],
    mappings: list[pd.DataFrame],
    summary: dict | list | None = None,
) -> dict | list:
    """Save the shared preparation boundary and move it to its final directory.

    Parameters
    ----------
    staging, output : pathlib.Path
        Temporary preparation directory and fresh final destination.
    references, mappings : list of pandas.DataFrame
        Per-file reference annotations and native HDF/MGF entry mappings.
    summary : dict or list, optional
        Workflow-specific preparation report. Otherwise report PSM and acquisition counts.

    Returns
    -------
    dict or list
        The report saved beside the prepared tables.
    """
    reference = pd.concat([frame for frame in references if not frame.empty], ignore_index=True)
    mapping = pd.concat([frame for frame in mappings if not frame.empty], ignore_index=True)
    assert not reference.empty, "preparation retained no PSMs"
    assert not reference.duplicated(ENTRY_KEYS).any(), "prepared entry identities must be unique"
    assert not mapping.duplicated([*ENTRY_KEYS, "input_format"]).any()
    keys = pd.MultiIndex.from_frame(reference[ENTRY_KEYS])
    assert set(mapping.input_format) == {"hdf", "mgf"}
    for _, entries in mapping.groupby("input_format"):
        assert pd.MultiIndex.from_frame(entries[ENTRY_KEYS]).equals(keys), "both formats must cover every PSM in order"
    mapping["native_path"] = mapping["native_path"].map(lambda path: str(output / Path(path).relative_to(staging)))
    reference.to_parquet(staging / "references.parquet", index=False)
    mapping.to_parquet(staging / "input_mapping.parquet", index=False)
    cohorts = reference[["dataset", "species"]].drop_duplicates().to_dict("records")
    entries = [{"path": "references.parquet", **cohort} for cohort in cohorts]
    (staging / "references.yaml").write_text(yaml.safe_dump({"references": entries}, sort_keys=False))
    if summary is None:
        summary = {
            "psms": len(reference),
            "spectra": len(reference.drop_duplicates(["dataset", *PSM_KEYS[:2]])),
        }
    (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if output.exists():
        raise FileExistsError(output)
    staging.rename(output)
    return summary


def prepare(config_path: Path) -> dict:
    """Prepare configured labeled cohorts and write their scoring contract.

    Parameters
    ----------
    config_path : pathlib.Path
        YAML with output_dir and inputs (path, dataset, species, name,
        rt_unit, exclusions). Exclusions are text files of I/L-normalized backbones.

    Returns
    -------
    dict
        Retained PSM and unique acquisition-spectrum counts.
    """
    config_path = config_path.resolve()
    config = yaml.safe_load(config_path.read_text())
    output = (config_path.parent / config["output_dir"]).resolve()
    if output.exists():
        raise FileExistsError(output)
    inputs = config["inputs"]
    assert inputs, "configure at least one labeled input"
    identities = [(entry["dataset"], entry["species"], entry["name"]) for entry in inputs]
    assert len(identities) == len(set(identities)), "prepared filenames must be unique within a cohort"
    output.parent.mkdir(parents=True, exist_ok=True)
    references_all, mapping_all = [], []
    seen: dict[tuple[str, str], set[tuple]] = {}
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary)
        for entry in inputs:
            source = (config_path.parent / entry["path"]).resolve()
            exclusions = set()
            for value in entry["exclusions"]:
                path = config_path.parent / value
                exclusions.update(
                    line.strip().replace("I", "L") for line in path.read_text().splitlines() if line.strip()
                )
            library = SpecLibFlat()
            if source.suffix.lower() == ".mgf":
                with tempfile.TemporaryDirectory(dir=staging) as scratch:
                    spectra_count = MGFParser.process_single_file(source, Path(scratch))
                    library.load_hdf(str(Path(scratch) / source.with_suffix(".hdf").name))
                identifiers = [
                    mgf_identity(params, source)["source_spectrum_id"] for params in iter_mgf_metadata(source)
                ]
                assert len(identifiers) == spectra_count, "benchmark identities must cover every converted spectrum"
                library._precursor_df["source_spectrum_id"] = identifiers
            else:
                library.load_hdf(str(source))
            cohort = (entry["dataset"], entry["species"])
            references, mapping = write_prepared_inputs(
                library,
                staging / cohort[0] / cohort[1],
                dataset=cohort[0],
                species=cohort[1],
                name=entry["name"],
                rt_unit=entry["rt_unit"],
                excluded_backbones=exclusions,
                seen_psms=seen.setdefault(cohort, set()),
            )
            references_all.append(references)
            mapping_all.append(mapping)
        for (dataset, species), psms in seen.items():
            if not psms:
                raise ValueError(f"{dataset}/{species}: preparation retained no PSMs")
        summary = finish_preparation(staging, output, references_all, mapping_all)
    assert isinstance(summary, dict)
    logger.info("Prepared {} PSMs from {} acquisition spectra", summary["psms"], summary["spectra"])
    return summary


@app.command()
def main(config: Annotated[Path, typer.Argument(exists=True, dir_okay=False)]) -> None:
    """Write the configured shared benchmark inputs in a fresh directory."""
    settings = yaml.safe_load(config.read_text())
    output = (config.resolve().parent / settings["output_dir"]).resolve()
    configure_logging(output.with_suffix(".log"))
    prepare(config)


if __name__ == "__main__":
    app()
