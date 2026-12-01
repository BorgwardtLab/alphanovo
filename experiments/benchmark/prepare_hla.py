"""Prepare complete labeled HLA entries from curated references and source spectra."""

import json
import tempfile
from pathlib import Path

import pandas as pd
import typer
import yaml
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.benchmark.prepare import CohortSelection, finish_preparation, population_counts, write_prepared_inputs


def prepare(config: Path) -> dict:
    """Write full and held-out HLA references with equivalent labeled inputs.

    Parameters
    ----------
    config : pathlib.Path
        YAML declaring curated full/held-out labels, source HDF files, native
        identifier columns, dataset/species, retention-time units and output.

    Returns
    -------
    dict
        Counts of prepared PSMs and acquisition spectra.
    """
    config = config.resolve()
    settings = yaml.safe_load(config.read_text())

    def resolve(value: str) -> Path:
        return (config.parent / value).resolve()

    labels = pd.read_parquet(resolve(settings["references"]))
    heldout = pd.read_parquet(resolve(settings["references_deleaked"]))
    run_column, id_column = settings["reference_run_column"], settings["reference_id_column"]
    output = resolve(settings["output_dir"])
    output.parent.mkdir(parents=True, exist_ok=True)
    sources = settings["inputs"]
    runs = [entry["run"] for entry in sources]
    assert len(runs) == len(set(runs))
    labels = labels.loc[labels[run_column].isin(runs)].copy()
    heldout = heldout.loc[heldout[run_column].isin(runs)].copy()
    assert set(runs) == set(labels[run_column])
    selection = CohortSelection()
    references, mappings = [], []
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary)
        for entry in sources:
            selected = labels.loc[labels[run_column].eq(entry["run"])].copy()
            library = SpecLibFlat()
            library.load_hdf(str(resolve(entry["path"])))
            original = library.precursor_df
            identities = pd.Index(original[settings["input_id_column"]].astype(str))
            assert identities.is_unique, "source spectra require unique native identifiers"
            positions = identities.get_indexer(selected[id_column].astype(str))
            assert (positions >= 0).all(), f"curated references are absent from source spectra: {entry['run']}"
            precursors = original.iloc[positions].reset_index(drop=True).copy()
            for column in ["sequence", "mods", "mod_sites", "sample", "hla", "dr"]:
                if column in selected:
                    precursors[column] = selected[column].to_numpy()
            precursors["source_spectrum_id"] = selected[id_column].astype(str).to_numpy()
            precursors["rawbase"] = entry["run"]
            precursors["scan"] = selected[id_column].astype(str).to_numpy()
            assert precursors.source_file.map(lambda value: Path(value).stem).eq(entry["run"]).all()
            library._precursor_df = precursors
            reference, mapping = write_prepared_inputs(
                library,
                staging / settings["dataset"] / settings["species"],
                dataset=settings["dataset"],
                species=settings["species"],
                name=entry["name"],
                rt_unit=settings["rt_unit"],
                excluded_backbones=set(),
                selection=selection,
                source_input_positions=positions,
            )
            references.append(reference)
            mappings.append(mapping)
        full = pd.concat(references, ignore_index=True)
        keys = ["rawbase", "scan", "sequence", "mods", "mod_sites"]
        selected = heldout.rename(columns={run_column: "rawbase", id_column: "scan"})[keys].fillna("")
        selected["scan"] = selected["scan"].astype(str)
        selected = selected.drop_duplicates(keys)
        variants = full.merge(selected, on=keys, how="inner", validate="one_to_one", sort=False)
        assert len(variants) == len(selected), "held-out labels must belong to the full prepared reference cohort"
        variants.to_parquet(staging / "references_deleaked.parquet", index=False)
        cohort = {"reference": {"path": str(output / "references.parquet")}, "runs": sorted(runs)}
        (staging / "cohort.json").write_text(json.dumps(cohort, indent=2) + "\n")
        summary = population_counts(full)
        finish_preparation(staging, output, references, mappings, summary)
        return summary


def main(config: Path) -> None:
    """Prepare the configured HLA inputs with console and file logging.

    Parameters
    ----------
    config : pathlib.Path
        Curated reference and acquisition-input configuration.
    """
    settings = yaml.safe_load(config.read_text())
    output = (config.resolve().parent / settings["output_dir"]).resolve()
    configure_logging(output.with_suffix(".log"))
    summary = prepare(config)
    logger.info("Prepared {} PSMs from {} acquisition spectra", summary["psms"], summary["spectra"])


if __name__ == "__main__":
    typer.run(main)
