"""Select model-encodable targets from a labeled HDF before training preparation."""

import json
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger

from alphanovo.peptides.errors import UnsupportedPeptideEncodingError
from alphanovo.peptides.masses import reference_residue_masses
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.logging import configure_logging

app = typer.Typer(add_completion=False)


def prepare_training_labels(
    input_hdf: Path,
    output_hdf: Path,
    *,
    alphabet: Alphabet | None = None,
    source_definitions: Path | None = None,
) -> dict[str, int]:
    """Write a separate HDF containing targets representable by the model.

    Parameters
    ----------
    input_hdf : pathlib.Path
        Labeled spectral library with valid reference annotations.
    output_hdf : pathlib.Path
        Fresh output HDF. An adjacent ``.excluded.csv`` records excluded spectrum
        identifiers, annotations, and encoding reasons.
    alphabet : Alphabet | None
        Model vocabulary. None uses the standard AlphaNovo alphabet.
    source_definitions : pathlib.Path | None
        JSON mapping literal source annotations to declared checkpoint annotations.

    Returns
    -------
    dict[str, int]
        Input, retained, and excluded spectrum counts.

    Raises
    ------
    ValueError
        If required annotations are invalid or no targets can be encoded.
    FileExistsError
        If an output already exists or would replace the source.
    """
    exclusions_path = output_hdf.with_suffix(".excluded.csv")
    if input_hdf.resolve() == output_hdf.resolve():
        raise FileExistsError("Training preparation requires a separate output HDF.")
    for path in (output_hdf, exclusions_path):
        if path.exists():
            raise FileExistsError(f"Training preparation requires a fresh output: {path}")

    library = SpecLibFlat()
    library.load_hdf(str(input_hdf))
    precursors = library.precursor_df
    fields = ["spec_idx", "sequence", "mods", "mod_sites"]
    fields = [name for name in ("source_file", "source_spectrum_id") if name in precursors.columns] + fields
    annotations = precursors[fields]
    alphabet = Alphabet() if alphabet is None else alphabet
    definitions = json.loads(source_definitions.read_text()) if source_definitions is not None else {}
    encoded_modifications = []
    excluded: dict[int, str] = {}
    for index, record in enumerate(annotations.itertuples(index=False)):
        try:
            reference_residue_masses(record.sequence, record.mods, record.mod_sites)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid required label in {input_hdf}, spectrum {record.spec_idx}: "
                f"sequence={record.sequence!r}, mods={record.mods!r}, sites={record.mod_sites!r}: {error}"
            ) from error
        training_mods = ";".join(definitions.get(name, name) for name in record.mods.split(";"))
        encoded_modifications.append(training_mods)
        if any(name.startswith("MassShift:") and name not in definitions for name in record.mods.split(";")):
            excluded[index] = "Numeric training labels require explicit source definitions for checkpoint tokens"
            continue
        try:
            alphabet.encode(record.sequence, training_mods, record.mod_sites)
        except UnsupportedPeptideEncodingError as error:
            excluded[index] = str(error)

    counts = {
        "input_spectra": len(precursors),
        "retained_spectra": len(precursors) - len(excluded),
        "excluded_spectra": len(excluded),
    }
    if counts["retained_spectra"] == 0:
        raise ValueError(f"No model-encodable targets in {input_hdf}; excluded {len(excluded)} spectra.")

    exclusions = annotations.iloc[list(excluded)].copy()
    exclusions["reason"] = pd.Series(list(excluded.values()), index=exclusions.index, dtype=str)
    retained = [index for index in range(len(precursors)) if index not in excluded]
    library._precursor_df = precursors.iloc[retained].copy().reset_index(drop=True)
    library._precursor_df["mods"] = [encoded_modifications[index] for index in retained]
    library.remove_unused_fragments()

    output_hdf.parent.mkdir(parents=True, exist_ok=True)
    library.save_hdf(str(output_hdf))
    exclusions.to_csv(exclusions_path, index=False)
    logger.info(
        "{}: retained {}/{} spectra for training; excluded {} unsupported targets. Reasons: {}",
        input_hdf,
        counts["retained_spectra"],
        counts["input_spectra"],
        counts["excluded_spectra"],
        exclusions_path,
    )
    return counts


@app.command()
def main(
    input_hdf: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    output_hdf: Annotated[Path, typer.Argument(help="Fresh HDF for supervised model inputs.")],
    source_definitions: Annotated[
        Path | None, typer.Option(help="JSON mapping literal source annotations to declared checkpoint annotations.")
    ] = None,
) -> None:
    """Prepare training targets with the standard AlphaNovo alphabet."""
    configure_logging(output_hdf.with_suffix(".log"))
    prepare_training_labels(input_hdf, output_hdf, source_definitions=source_definitions)


if __name__ == "__main__":
    app()
