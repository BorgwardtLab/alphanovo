"""Prepare one shared labeled population and explicit native-format mappings."""

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
import typer
import yaml
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphanovo.dataset.column_config import ColumnConfig
from alphanovo.peptides import parse_modified_sequence, peptide_annotations, reference_residue_masses
from alphanovo.peptides.annotations import RESIDUES
from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from alphanovo.utils.converters.speclib_to_mgf import convert_speclib_to_mgf
from alphanovo.utils.logging import configure_logging
from experiments.benchmark.spectrum_identity import iter_mgf_metadata, mgf_identity, validate_spectrum_identity

app = typer.Typer(add_completion=False)
ENTRY_KEYS = ["dataset", "species", "input_file", "input_entry_id"]
PSM_KEYS = ["source_file", "source_spectrum_id", "sequence", "mods", "mod_sites"]


@dataclass
class SelectionCounts:
    """Accumulate exclusion and deduplication counts for one dataset/species cohort."""

    psms_input: int = 0
    psms_excluded: int = 0
    psms_deduplicated: int = 0
    backbones_excluded: set[str] = field(default_factory=set)


def _read_exclusions(path: Path) -> set[str]:
    backbones = set()
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        sequence = line.strip()
        if not sequence:
            continue
        if any(residue not in RESIDUES for residue in sequence):
            raise ValueError(f"{path}:{number}: exclusion must be a bare residue sequence, got {sequence!r}")
        backbones.add(sequence.replace("I", "L"))
    return backbones


def _reference_frame(precursors: pd.DataFrame, *, source: str) -> pd.DataFrame:
    """Require complete reference chemistry before cohort selection can remove PSMs."""
    labels = precursors.reindex(columns=["sequence", "mods", "mod_sites"], fill_value="").fillna("")
    for label in labels.reset_index(drop=True).drop_duplicates().itertuples():
        try:
            peptide_annotations(label.sequence, label.mods, label.mod_sites)
        except ValueError as error:
            raise ValueError(
                f"Invalid reference peptide label in {source}, spectrum at index {label.Index}: {error}"
            ) from error
    return precursors.assign(
        sequence=labels["sequence"],
        mods=labels["mods"],
        mod_sites=labels["mod_sites"],
        nAA=labels["sequence"].str.len().astype("int64"),
    )


def _mgf_identifiers(source: Path) -> list[str]:
    """Validate original labels before conversion can clear malformed annotations."""
    identifiers = []
    for position, params in enumerate(iter_mgf_metadata(source)):
        context = f"Invalid reference peptide label in {source}, spectrum at index {position}"
        try:
            *_, residues_count = parse_modified_sequence(params.get("seq", ""))
        except ValueError as error:
            raise ValueError(f"{context}: {error}") from error
        if not residues_count:
            raise ValueError(f"{context}: A nonempty reference peptide label is required")
        identifiers.append(mgf_identity(params, source)["source_spectrum_id"])
    return identifiers


def _count_values(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Preserve the existing count dtype when it represents every new value exactly."""
    converted = values.astype(dtype)
    return converted if np.array_equal(converted, values) else values


def set_model_precursor_mz(frame: pd.DataFrame, *, source: str | Path) -> None:
    """Set the native model input and retain the original library m/z.

    Parameters
    ----------
    frame : pandas.DataFrame
        Preparation copy with acquisition identities. Updated in place.
    source : str or pathlib.Path
        Input name for reporting a missing precursor column.
    """
    column = ColumnConfig.resolve_precursor_mz_column(frame.columns, source=source)
    values = frame[column].to_numpy(dtype=np.float64, na_value=np.nan)
    invalid = np.flatnonzero(~np.isfinite(values) | (values <= 0))
    if invalid.size:
        index = invalid[0]
        raise ValueError(
            f"{frame.source_file.iloc[index]}, spectrum {frame.source_spectrum_id.iloc[index]}: "
            f"invalid {column} {values[index]}."
        )
    if column == "precursor_mz_observed":
        if "precursor_mz" in frame and "precursor_mz_reference" not in frame:
            frame["precursor_mz_reference"] = frame["precursor_mz"]
        frame["precursor_mz"] = frame[column]


def _fragment_indices(frame: pd.DataFrame, fragments_count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gather complete spectra in retained PSM order, including repeated spectra."""
    assert not frame.empty, "fragment assembly requires retained PSMs"
    offsets = frame[["flat_frag_start_idx", "flat_frag_stop_idx"]].to_numpy()
    assert np.isfinite(offsets).all(), "invalid spectrum fragment offsets"
    assert (offsets == np.floor(offsets)).all(), "invalid spectrum fragment offsets"
    starts, stops = offsets.astype(np.int64).T
    assert ((starts >= 0) & (starts < stops) & (stops <= fragments_count)).all(), "invalid spectrum fragment offsets"
    lengths = stops - starts
    stops_prepared = np.cumsum(lengths, dtype=np.int64)
    starts_prepared = np.concatenate(([0], stops_prepared[:-1]))
    indices = np.repeat(starts - starts_prepared, lengths)
    indices += np.arange(stops_prepared[-1])
    return starts_prepared, stops_prepared, indices


def write_prepared_inputs(  # noqa: PLR0913, PLR0915 - assemble one shared cohort and both native formats
    library: SpecLibFlat,
    destination: Path,
    *,
    dataset: str,
    species: str,
    name: str,
    rt_unit: Literal["seconds", "minutes"],
    excluded_backbones: set[str],
    seen_psms: set[tuple],
    source_input_positions: np.ndarray | None = None,
    selection_counts: SelectionCounts | None = None,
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
    source_input_positions : numpy.ndarray, optional
        Original spectrum positions when a reference-defined subset has already
        been selected from the source library. Repeated positions retain
        distinct labels for one acquisition spectrum.
    selection_counts : SelectionCounts, optional
        Accumulate exclusions and duplicate PSMs across the cohort's input files.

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
    frame = _reference_frame(library.precursor_df, source=name)
    frame["source_input_entry_id"] = frame["spec_idx"].astype(str)
    positions = np.arange(len(frame), dtype=np.int64) if source_input_positions is None else source_input_positions
    assert positions.shape == (len(frame),)
    assert np.isfinite(positions).all()
    assert (positions >= 0).all()
    assert (positions == np.floor(positions)).all()
    frame["source_input_position"] = positions.astype(np.int64)
    frame["source_spectrum_id"] = (
        frame["source_spectrum_id"] if "source_spectrum_id" in frame else frame["spec_idx"].astype(str)
    )
    validate_spectrum_identity(frame, where=name, require_unique=False)
    set_model_precursor_mz(frame, source=name)
    # TODO: User review pending: compare exact peaks and precursor metadata here
    # before assigning entry IDs, retaining distinct reference labels. Review
    # cross-acquisition merging and spectrum counts; see preparation.md.
    counts = selection_counts if selection_counts is not None else SelectionCounts()
    counts.psms_input += len(frame)
    retained = []
    for position, psm in enumerate(frame[PSM_KEYS].itertuples(index=False, name=None)):
        backbone = psm[2].replace("I", "L")
        if backbone in excluded_backbones:
            counts.psms_excluded += 1
            counts.backbones_excluded.add(backbone)
            continue
        if psm in seen_psms:
            counts.psms_deduplicated += 1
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
    starts_prepared, stops_prepared, indices = _fragment_indices(frame, len(library.fragment_df))
    frame["flat_frag_start_idx"] = _count_values(starts_prepared, frame.flat_frag_start_idx.dtype)
    frame["flat_frag_stop_idx"] = _count_values(stops_prepared, frame.flat_frag_stop_idx.dtype)
    prepared = SpecLibFlat()
    prepared._precursor_df = frame
    prepared._fragment_df = library.fragment_df.iloc[indices].reset_index(drop=True)
    assert len(prepared._fragment_df) == int(stops_prepared[-1])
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
    annotations = [
        column
        for column in ("rawbase", "scan", "sample", "peptide_unmod", "hla", "dr", "precursor_mz_reference")
        if column in frame
    ]
    references = frame[[*PSM_KEYS, *annotations, "source_input_entry_id", "source_input_position"]].assign(
        dataset=dataset,
        species=species,
        input_file=path_hdf.name,
        input_entry_id=frame["spec_idx"].astype(str),
    )
    return references, _input_mapping(references, path_hdf, path_mgf)


def _input_mapping(references: pd.DataFrame, path_hdf: Path, path_mgf: Path) -> pd.DataFrame:
    mapping = []
    for position, params in enumerate(iter_mgf_metadata(path_mgf)):
        keys = references.iloc[position][
            [*ENTRY_KEYS, "source_file", "source_spectrum_id", "source_input_entry_id", "source_input_position"]
        ].to_dict()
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
    """Save reference tables, format mappings, and a report in the final directory.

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


def _write_stratum_manifest(reference: pd.DataFrame, source: Path, destination: Path) -> None:
    """Retain curated stratum annotations with the newly prepared PSM counts."""
    assert reference.dataset.eq(reference.dataset.iloc[0]).all(), "a stratum manifest describes one benchmark"
    manifest = pd.read_csv(source)
    assert not manifest.stratum.duplicated().any()
    counts = reference.groupby("species").size()
    assert set(counts.index) == set(manifest.loc[manifest.built, "stratum"])
    manifest["psms_emitted"] = manifest.stratum.map(counts).fillna(0).astype(np.int64)
    manifest["built"] = manifest.psms_emitted.gt(0)
    manifest.to_csv(destination, index=False)


def prepare(config_path: Path) -> dict:
    """Prepare labeled benchmark inputs, reference tables, and format mappings.

    Parameters
    ----------
    config_path : pathlib.Path
        YAML with output_dir and inputs (path, dataset, species, name,
        rt_unit, exclusions). Exclusions are text files of I/L-normalized backbones.

    Returns
    -------
    dict
        Retained PSM and unique acquisition-spectrum counts, with per-cohort
        exclusion and deduplication counts.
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
    selection_counts: dict[tuple[str, str], SelectionCounts] = {}
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary)
        for entry in inputs:
            source = (config_path.parent / entry["path"]).resolve()
            exclusions = set()
            for value in entry["exclusions"]:
                exclusions.update(_read_exclusions(config_path.parent / value))
            library = SpecLibFlat()
            if source.suffix.lower() == ".mgf":
                identifiers = _mgf_identifiers(source)
                with tempfile.TemporaryDirectory(dir=staging) as scratch:
                    spectra_count = MGFParser.process_single_file(source, Path(scratch))
                    library.load_hdf(str(Path(scratch) / source.with_suffix(".hdf").name))
                assert len(identifiers) == spectra_count, "benchmark identities must cover every converted spectrum"
                library._precursor_df["source_spectrum_id"] = identifiers
            else:
                library.load_hdf(str(source))
                if "source_identity" in entry:
                    columns = entry["source_identity"]
                    assert set(columns) == {"source_file", "source_spectrum_id"}
                    library._precursor_df = library.precursor_df.assign(
                        **{name: library.precursor_df[column].astype(str) for name, column in columns.items()}
                    )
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
                selection_counts=selection_counts.setdefault(cohort, SelectionCounts()),
            )
            references_all.append(references)
            mapping_all.append(mapping)
        for (dataset, species), psms in seen.items():
            if not psms:
                raise ValueError(f"{dataset}/{species}: preparation retained no PSMs")
        if "stratum_manifest" in config:
            _write_stratum_manifest(
                pd.concat(references_all, ignore_index=True),
                config_path.parent / config["stratum_manifest"],
                staging / "manifest.csv",
            )
        reference = pd.concat(references_all, ignore_index=True)
        cohorts = []
        for (dataset, species), counts in selection_counts.items():
            retained = len(seen[(dataset, species)])
            assert counts.psms_input == counts.psms_excluded + counts.psms_deduplicated + retained
            cohorts.append(
                {
                    "dataset": dataset,
                    "species": species,
                    "psms_input": counts.psms_input,
                    "psms_excluded": counts.psms_excluded,
                    "backbones_excluded": len(counts.backbones_excluded),
                    "psms_deduplicated": counts.psms_deduplicated,
                    "psms_retained": retained,
                }
            )
            logger.info(
                "{}/{}: excluded {} PSMs across {} backbones; deduplicated {} PSMs; retained {} PSMs",
                dataset,
                species,
                counts.psms_excluded,
                len(counts.backbones_excluded),
                counts.psms_deduplicated,
                retained,
            )
        summary = finish_preparation(
            staging,
            output,
            references_all,
            mapping_all,
            summary={
                "psms": len(reference),
                "spectra": len(reference.drop_duplicates(["dataset", *PSM_KEYS[:2]])),
                "selection": cohorts,
            },
        )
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
