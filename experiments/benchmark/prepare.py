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
from alphanovo.utils.converters.labels import apply_label_mode
from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from alphanovo.utils.converters.speclib_to_mgf import convert_speclib_to_mgf
from alphanovo.utils.logging import configure_logging
from experiments.benchmark.spectrum_identity import iter_mgf_metadata, validate_spectrum_identity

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
    frame = apply_label_mode(library.precursor_df, source=name).copy()
    validate_spectrum_identity(frame, where=name, require_unique=False)
    retained = []
    for position, psm in enumerate(frame[PSM_KEYS].itertuples(index=False, name=None)):
        if psm[2].replace("I", "L") in excluded_backbones or psm in seen_psms:
            continue
        seen_psms.add(psm)
        retained.append(position)
    frame = frame.iloc[retained].copy().reset_index(drop=True)
    if frame.empty:
        references = pd.DataFrame(columns=[*ENTRY_KEYS, *PSM_KEYS, "target_masses", "backbone_id"])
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
    references["target_masses"] = [
        reference_residue_masses(*label).tolist() for label in frame[PSM_KEYS[2:]].itertuples(index=False, name=None)
    ]
    references["backbone_id"] = frame.sequence.str.replace("I", "L")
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
                    MGFParser.process_single_file(source, Path(scratch))
                    library.load_hdf(str(Path(scratch) / source.with_suffix(".hdf").name))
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
        references = pd.concat([frame for frame in references_all if not frame.empty], ignore_index=True)
        mapping = pd.concat([frame for frame in mapping_all if not frame.empty], ignore_index=True)
        mapping["native_path"] = mapping["native_path"].map(lambda path: str(output / Path(path).relative_to(staging)))
        references.to_parquet(staging / "references.parquet", index=False)
        mapping.to_parquet(staging / "input_mapping.parquet", index=False)
        entries = [{"path": "references.parquet", "dataset": dataset, "species": species} for dataset, species in seen]
        (staging / "references.yaml").write_text(yaml.safe_dump({"references": entries}, sort_keys=False))
        summary = {
            "psms": len(references),
            "spectra": len(references.drop_duplicates(["dataset", *PSM_KEYS[:2]])),
        }
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        staging.rename(output)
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
