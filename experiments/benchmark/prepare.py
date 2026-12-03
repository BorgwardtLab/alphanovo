"""Prepare one shared labeled population and explicit native-format mappings."""

import json
import tempfile
from collections import defaultdict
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
from alphanovo.peptides import peptide_annotations
from alphanovo.peptides.annotations import RESIDUES
from alphanovo.utils.converters.mgf_to_speclib import MGFParser
from alphanovo.utils.converters.speclib_to_mgf import convert_speclib_to_mgf
from alphanovo.utils.logging import configure_logging
from experiments.benchmark.spectrum_identity import iter_mgf_metadata, mgf_identity, validate_spectrum_identity

app = typer.Typer(add_completion=False)
ENTRY_KEYS = ["dataset", "species", "input_file", "input_entry_id"]
PSM_KEYS = ["source_file", "source_spectrum_id", "sequence", "mods", "mod_sites"]
SEARCH_KEYS = ["raw_file", "scan", "sequence"]


@dataclass
class CohortSelection:
    """Track retained PSM identities and exclusions within one dataset/species cohort."""

    seen_psms: set[tuple] = field(default_factory=set)
    psms_input: int = 0
    psms_label_rejected: int = 0
    psms_excluded: int = 0
    psms_deduplicated: int = 0
    backbones_excluded: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class LabelFilter:
    """Keep reference labels that their search engine reports as confident target PSMs.

    Attributes
    ----------
    labels : pandas.DataFrame
        One row per searched raw file, scan and bare sequence with ``label_probability`` and ``decoy_label``.
    raw_file_column : str
        Input column holding the raw file name as the search engine reports it. Acquisition identities can spell
        it differently.
    scan_offset : int
        Scan number minus the input's ``source_spectrum_id``; 1 for spectrum indices counted from 0.
    probability_min : float
        Lowest search probability of a kept label.
    source : str
        Search table name for error messages.
    """

    labels: pd.DataFrame
    raw_file_column: str
    scan_offset: int
    probability_min: float
    source: str

    def kept(self, frame: pd.DataFrame) -> np.ndarray:
        """Return which PSMs carry a target label at or above ``probability_min``.

        Every PSM must match one searched row by raw file, scan and bare sequence, so a label that the search table
        cannot explain stops preparation instead of being kept or dropped silently.
        """
        keys = pd.DataFrame(
            {
                "raw_file": frame[self.raw_file_column].astype(str).to_numpy(),
                "scan": frame["source_spectrum_id"].astype(np.int64).to_numpy() + self.scan_offset,
                "sequence": frame["sequence"].to_numpy(),
            }
        )
        joined = keys.merge(self.labels, on=SEARCH_KEYS, how="left", validate="many_to_one")
        missing = joined["label_probability"].isna()
        if missing.any():
            first = joined.loc[missing, SEARCH_KEYS].iloc[0].to_dict()
            raise ValueError(f"{self.source}: {int(missing.sum())} reference labels have no search row, first {first}")
        kept = (~joined["decoy_label"].astype(bool) & joined["label_probability"].ge(self.probability_min)).to_numpy()
        assert kept.shape == (len(frame),)
        return kept


def read_search_labels(path: Path, engine: Literal["fragpipe", "maxquant"]) -> pd.DataFrame:
    """Read the search probability and decoy flag of every searched PSM.

    FragPipe ``psm.tsv`` lists target PSMs with the PeptideProphet ``Probability``; its ``Spectrum`` holds the raw
    file and scan. MaxQuant ``evidence.txt`` reports the posterior error probability ``PEP`` and marks decoys with
    ``Reverse``, so the probability is ``1 - PEP``. MaxQuant evidence rows that share a scan and bare sequence (other
    modifications or matches without MS/MS) are represented by their lowest probability and any decoy flag; rows
    without an MS/MS scan cannot label a spectrum and are dropped.

    Parameters
    ----------
    path : pathlib.Path
        Search output table.
    engine : {"fragpipe", "maxquant"}
        Search engine that wrote ``path``.

    Returns
    -------
    pandas.DataFrame
        Unique ``raw_file``, ``scan`` and ``sequence`` with ``label_probability`` and ``decoy_label``.
    """
    if engine == "fragpipe":
        table = pd.read_csv(path, sep="\t", usecols=["Spectrum", "Peptide", "Probability"])
        spectrum = table["Spectrum"].str.rsplit(".", n=3, expand=True)
        labels = pd.DataFrame(
            {
                "raw_file": spectrum[0],
                "scan": spectrum[1].astype(np.int64),
                "sequence": table["Peptide"],
                "label_probability": table["Probability"].astype(np.float64),
                "decoy_label": False,
            }
        )
    elif engine == "maxquant":
        table = pd.read_csv(
            path, sep="\t", usecols=["Raw file", "MS/MS scan number", "Sequence", "PEP", "Reverse"], low_memory=False
        )
        table = table.dropna(subset=["MS/MS scan number"])
        labels = pd.DataFrame(
            {
                "raw_file": table["Raw file"],
                "scan": table["MS/MS scan number"].astype(np.int64),
                "sequence": table["Sequence"],
                "label_probability": 1 - table["PEP"].astype(np.float64),
                "decoy_label": table["Reverse"].eq("+"),
            }
        )
        labels = labels.groupby(SEARCH_KEYS, as_index=False, sort=False).agg(
            label_probability=("label_probability", "min"), decoy_label=("decoy_label", "any")
        )
    else:
        raise ValueError(f"{path}: unknown search engine {engine!r}; expected 'fragpipe' or 'maxquant'")
    if labels.duplicated(SEARCH_KEYS).any():
        raise ValueError(f"{path}: search rows must be unique by raw file, scan and sequence")
    if not labels["label_probability"].between(0, 1).all():
        raise ValueError(f"{path}: search probabilities must lie between 0 and 1")
    return labels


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
    return [mgf_identity(params, source)["source_spectrum_id"] for params in iter_mgf_metadata(source)]


def count_values(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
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
    ColumnConfig.require_precursor_mz_observed(frame.columns, source=source)
    column = ColumnConfig.precursor_mz_observed_col
    values = frame[column].to_numpy(dtype=np.float64, na_value=np.nan)
    invalid = np.flatnonzero(~np.isfinite(values) | (values <= 0))
    if invalid.size:
        index = invalid[0]
        raise ValueError(
            f"{frame.source_file.iloc[index]}, spectrum {frame.source_spectrum_id.iloc[index]}: "
            f"invalid {column} {values[index]}."
        )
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


def _select_psms(
    frame: pd.DataFrame, excluded_backbones: set[str], selection: CohortSelection, labels_kept: np.ndarray
) -> pd.DataFrame:
    # TODO: User review pending: compare exact peaks and precursor metadata here
    # before assigning entry IDs, retaining distinct reference labels. Review
    # cross-acquisition merging and spectrum counts; see preparation.md.
    assert labels_kept.shape == (len(frame),)
    selection.psms_input += len(frame)
    retained = []
    for position, psm in enumerate(frame[PSM_KEYS].itertuples(index=False, name=None)):
        if not labels_kept[position]:
            selection.psms_label_rejected += 1
            continue
        backbone = psm[2].replace("I", "L")
        if backbone in excluded_backbones:
            selection.psms_excluded += 1
            selection.backbones_excluded.add(backbone)
            continue
        if psm in selection.seen_psms:
            selection.psms_deduplicated += 1
            continue
        selection.seen_psms.add(psm)
        retained.append(position)
    return frame.iloc[retained].copy().reset_index(drop=True)


def _write_native_files(
    frame: pd.DataFrame, fragments: pd.DataFrame, path_hdf: Path, path_mgf: Path, rt_unit: Literal["seconds", "minutes"]
) -> None:
    starts_prepared, stops_prepared, indices = _fragment_indices(frame, len(fragments))
    frame["flat_frag_start_idx"] = count_values(starts_prepared, frame.flat_frag_start_idx.dtype)
    frame["flat_frag_stop_idx"] = count_values(stops_prepared, frame.flat_frag_stop_idx.dtype)
    prepared = SpecLibFlat()
    prepared._precursor_df = frame
    prepared._fragment_df = fragments.iloc[indices].reset_index(drop=True)
    assert len(prepared._fragment_df) == int(stops_prepared[-1])
    prepared._protein_df = pd.DataFrame()
    path_hdf.parent.mkdir(parents=True, exist_ok=True)
    assert not path_hdf.exists(), "prepared inputs must use fresh paths"
    assert not path_mgf.exists(), "prepared inputs must use fresh paths"
    prepared.save_hdf(str(path_hdf))
    if rt_unit == "minutes":
        with tempfile.TemporaryDirectory(dir=path_hdf.parent) as temporary:
            export = Path(temporary) / path_hdf.name
            prepared._precursor_df = frame.assign(rt=frame.rt * 60)
            prepared.save_hdf(str(export))
            convert_speclib_to_mgf(export, path_mgf)
    else:
        convert_speclib_to_mgf(path_hdf, path_mgf)


def write_prepared_inputs(  # noqa: PLR0913 - explicit cohort, selection and source metadata
    library: SpecLibFlat,
    destination: Path,
    *,
    dataset: str,
    species: str,
    name: str,
    rt_unit: Literal["seconds", "minutes"],
    excluded_backbones: set[str],
    selection: CohortSelection,
    source_input_positions: np.ndarray | None = None,
    label_filter: LabelFilter | None = None,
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
    selection : CohortSelection
        Retained PSM identities and selection counts, updated in input order.
    source_input_positions : numpy.ndarray, optional
        Original spectrum positions when a reference-defined subset has already
        been selected from the source library. Repeated positions retain
        distinct labels for one acquisition spectrum.
    label_filter : LabelFilter, optional
        Search evidence that removes decoy and low-probability labels before
        backbone exclusion and deduplication. Without it every label is kept.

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
    validate_spectrum_identity(frame, where=name)
    set_model_precursor_mz(frame, source=name)
    labels_kept = np.ones(len(frame), dtype=bool) if label_filter is None else label_filter.kept(frame)
    frame = _select_psms(frame, excluded_backbones, selection, labels_kept)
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
    frame["spectrum_title"] = frame["spec_idx"].astype(str)
    path_hdf = destination / f"{name}.hdf"
    path_mgf = destination / f"{name}.mgf"
    _write_native_files(frame, library.fragment_df, path_hdf, path_mgf, rt_unit)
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
    summary: dict | list,
) -> None:
    """Save reference tables, format mappings, and a report in the final directory.

    Parameters
    ----------
    staging, output : pathlib.Path
        Temporary preparation directory and fresh final destination.
    references, mappings : list of pandas.DataFrame
        Per-file reference annotations and native HDF/MGF entry mappings.
    summary : dict or list
        Workflow-specific preparation report written to summary.json.
    """
    (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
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
    if output.exists():
        raise FileExistsError(output)
    staging.rename(output)


def _load_label_filter(entry: dict, config_dir: Path) -> LabelFilter | None:
    if "label_search" not in entry:
        return None
    search = entry["label_search"]
    assert set(search) == {"path", "engine", "raw_file_column", "scan_offset", "probability_min"}, search
    assert 0 < search["probability_min"] <= 1, search
    path = (config_dir / search["path"]).resolve()
    return LabelFilter(
        labels=read_search_labels(path, search["engine"]),
        raw_file_column=search["raw_file_column"],
        scan_offset=int(search["scan_offset"]),
        probability_min=float(search["probability_min"]),
        source=f"{entry['name']} against {path.name}",
    )


def _load_input(entry: dict, config_dir: Path, staging: Path) -> tuple[SpecLibFlat, set[str]]:
    source = (config_dir / entry["path"]).resolve()
    exclusions = set()
    for value in entry["exclusions"]:
        exclusions.update(_read_exclusions(config_dir / value))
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
    return library, exclusions


def population_counts(reference: pd.DataFrame) -> dict[str, int]:
    """Count prepared PSMs and unique acquisition spectra across cohorts.

    Parameters
    ----------
    reference : pandas.DataFrame
        Prepared PSMs with dataset and source spectrum identities.

    Returns
    -------
    dict of str to int
        PSM count and acquisition-spectrum count within datasets.
    """
    return {"psms": len(reference), "spectra": len(reference.drop_duplicates(["dataset", *PSM_KEYS[:2]]))}


def _selection_summary(reference: pd.DataFrame, selections: dict[tuple[str, str], CohortSelection]) -> dict:
    cohorts = []
    for (dataset, species), counts in selections.items():
        retained = len(counts.seen_psms)
        if not retained:
            raise ValueError(f"{dataset}/{species}: preparation retained no PSMs")
        assert (
            counts.psms_input == counts.psms_label_rejected + counts.psms_excluded + counts.psms_deduplicated + retained
        )
        cohorts.append(
            {
                "dataset": dataset,
                "species": species,
                "psms_input": counts.psms_input,
                "psms_label_rejected": counts.psms_label_rejected,
                "psms_excluded": counts.psms_excluded,
                "backbones_excluded": len(counts.backbones_excluded),
                "psms_deduplicated": counts.psms_deduplicated,
                "psms_retained": retained,
            }
        )
        logger.info(
            "{}/{}: rejected {} decoy or low-probability labels; excluded {} PSMs across {} backbones; "
            "deduplicated {} PSMs; retained {} PSMs",
            dataset,
            species,
            counts.psms_label_rejected,
            counts.psms_excluded,
            len(counts.backbones_excluded),
            counts.psms_deduplicated,
            retained,
        )
    return {**population_counts(reference), "selection": cohorts}


def prepare(config_path: Path) -> dict:
    """Prepare labeled benchmark inputs, reference tables, and format mappings.

    Parameters
    ----------
    config_path : pathlib.Path
        YAML with output_dir and inputs (path, dataset, species, name,
        rt_unit, exclusions, optional source_identity and label_search).
        Exclusions are bare peptide backbones. Loading normalizes I to L.
        ``label_search`` (path, engine, raw_file_column, scan_offset,
        probability_min) keeps
        only labels that the search table reports as targets at or above
        ``probability_min``.

    Returns
    -------
    dict
        Retained PSM and unique acquisition-spectrum counts, with per-cohort
        label rejection, exclusion and deduplication counts.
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
    selections: dict[tuple[str, str], CohortSelection] = defaultdict(CohortSelection)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary)
        for entry in inputs:
            library, exclusions = _load_input(entry, config_path.parent, staging)
            cohort = (entry["dataset"], entry["species"])
            references, mapping = write_prepared_inputs(
                library,
                staging / cohort[0] / cohort[1],
                dataset=cohort[0],
                species=cohort[1],
                name=entry["name"],
                rt_unit=entry["rt_unit"],
                excluded_backbones=exclusions,
                selection=selections[cohort],
                label_filter=_load_label_filter(entry, config_path.parent),
            )
            references_all.append(references)
            mapping_all.append(mapping)
        summary = _selection_summary(pd.concat(references_all, ignore_index=True), selections)
        finish_preparation(staging, output, references_all, mapping_all, summary)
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
