"""Distinct peptidoforms of the Figure 6 DIA library, split into reference and appended forms.

A peptidoform is one ``ModifiedPeptide`` of the DIA-NN library, collapsed over charge. The library
numbers its deduplicated peptides in order, predicted reference binders first, so a form is added
by AlphaNovo when its unmodified sequence is an appended FASTA entry (``alphanovo_``) and every
number in its ``ProteinID`` lies past the reference binders. An appended sequence that is also a
reference binder keeps the reference number. Reference peptides placed on the reference proteins
that contain them carry those proteins' accessions instead of a number and count as reference.
Shuffled controls (``entrap_`` entries) are counted by the same rule and left out of the reference.
Numbering starts at zero, so a form whose ``ProteinID`` holds a number below the binder count is a
binder form. The binder forms are the reference before AlphaNovo added anything, and the added forms
and the reference forms outside the binders are reported as shares of them.
"""

import json
from pathlib import Path
from typing import cast

import hydra
import pandas as pd
import typer
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.logging import configure_logging

app = typer.Typer(add_completion=False)


def count_peptidoforms(speclib: Path, fasta: Path, reference_binders: int, chunksize: int = 5_000_000) -> dict:
    """Count the library's distinct peptidoforms by origin.

    Parameters
    ----------
    speclib : pathlib.Path
        DIA-NN TSV library.
    fasta : pathlib.Path
        Extended FASTA the library was built from, with the appended entries and shuffled controls.
    reference_binders : int
        Predicted reference binders, which the library numbers before the appended peptides.
    chunksize : int
        Library rows read at once.

    Returns
    -------
    dict
        Distinct peptidoforms, forms of appended sequences, forms added by AlphaNovo, forms of
        shuffled controls, reference forms, binder forms, reference forms outside the binders,
        and the added forms, the reference forms outside the binders and both together as
        percentages of the binder forms.

    Example
    -------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from experiments.dark_immunopeptidome.peptidoforms import count_peptidoforms
    >>> folder = Path(tempfile.mkdtemp())
    >>> fasta = folder / "extended.fasta"
    >>> _ = fasta.write_text(">sp|P1|REF\\nAAAAKLLLL\\n>xx|alphanovo_1|\\nSIINFEKL\\n>xx|entrap_1|\\nLKEFNIIS\\n")
    >>> speclib = folder / "speclib.tsv"
    >>> _ = speclib.write_text(
    ...     "ModifiedPeptide\\tStrippedPeptide\\tProteinID\\n"
    ...     "_AAAAKLLLL_\\tAAAAKLLLL\\t0\\n_SIINFEKL_\\tSIINFEKL\\t2\\n_SIINFEKL_\\tSIINFEKL\\t2\\n"
    ...     "_SIINFEK[Oxidation]L_\\tSIINFEKL\\t2\\n_LKEFNIIS_\\tLKEFNIIS\\t3\\n_AAAAK_\\tAAAAK\\tP1\\n"
    ... )
    >>> counts = count_peptidoforms(speclib, fasta, reference_binders=2)
    >>> counts["peptidoforms"], counts["added"], counts["controls"], counts["reference"], counts["binders"]
    (5, 2, 1, 2, 1)
    >>> counts["reference_outside_binders"], counts["total_percent_of_binders"]
    (1, 300.0)
    """
    records = parse_fasta(fasta)
    appended = {sequence for name, sequence in records.items() if "|alphanovo_" in name}
    controls = {sequence for name, sequence in records.items() if "|entrap_" in name}
    logger.info("{} appended sequences, {} control sequences", len(appended), len(controls))
    forms: dict[str, tuple[str, str]] = {}
    columns = ["ModifiedPeptide", "StrippedPeptide", "ProteinID"]
    for chunk in pd.read_csv(speclib, sep="\t", usecols=columns, dtype=str, chunksize=chunksize):
        for modified, stripped, proteins in chunk.drop_duplicates("ModifiedPeptide").itertuples(index=False):
            forms.setdefault(modified, (stripped, proteins))
        logger.info("{} distinct peptidoforms so far", len(forms))
    past_binders = [
        (stripped, all(index.isdigit() and int(index) >= reference_binders for index in proteins.split(";")))
        for stripped, proteins in forms.values()
    ]
    added = sum(stripped in appended and past for stripped, past in past_binders)
    control_forms = sum(stripped in controls and past for stripped, past in past_binders)
    reference = len(forms) - added - control_forms
    binders = sum(
        any(index.isdigit() and int(index) < reference_binders for index in proteins.split(";"))
        for _, proteins in forms.values()
    )
    return {
        "peptidoforms": len(forms),
        "appended_sequence_forms": sum(stripped in appended for stripped, _ in forms.values()),
        "added": added,
        "controls": control_forms,
        "reference": reference,
        "binders": binders,
        "reference_outside_binders": reference - binders,
        "added_percent_of_binders": 100 * added / binders,
        "reference_outside_binders_percent_of_binders": 100 * (reference - binders) / binders,
        "total_percent_of_binders": 100 * (added + reference - binders) / binders,
    }


@app.command()
def main(
    predicted_error: float = typer.Option(..., help="Predicted error level of the predictions"),
    reference_binders: int = typer.Option(..., help="Predicted reference binders that the library build reports"),
    config: Path = typer.Option(Path(__file__).with_name("figures.yaml"), exists=True, dir_okay=False),
) -> None:
    """Write the peptidoform counts of one level's library."""
    with hydra.initialize_config_dir(version_base="1.3", config_dir=str(config.parent.resolve())):
        figures = hydra.compose(config.stem, overrides=[f"+predicted_error={predicted_error}"])
    figure6 = cast("dict", OmegaConf.to_container(figures.figure6, resolve=True))
    output = Path(figure6["outputs"]["peptidoforms"])
    configure_logging(output.with_suffix(".log"))
    speclib = Path(figure6["inputs"]["speclib"])
    counts = {
        "speclib": str(speclib),
        **count_peptidoforms(speclib, Path(figure6["shuffled_entrapment"]["fasta"]), reference_binders),
    }
    output.write_text(json.dumps(counts, indent=2) + "\n")
    logger.info("{}", counts)


if __name__ == "__main__":
    app()
