"""Plasma commands for the shuffled entrapment search: the FDP summary and the library peptidoforms."""

import json
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.logging import configure_logging
from experiments.entrapment.fdp_report import read_library_reference_forms
from experiments.entrapment.shuffled_entrapment import analyze
from experiments.plasma.provenance.provenance_common import load_config

app = typer.Typer(add_completion=False)


def count_peptidoforms(library: Path, library_forms: pd.DataFrame, chunksize: int = 5_000_000) -> dict:
    """Count the searched library's distinct peptidoforms by origin.

    A peptidoform is one ``ModifiedPeptide`` collapsed over charge. A form whose every ``ProteinID``
    accession is an appended entry (``alphanovo_``) was added by AlphaNovo, one whose every accession
    is a shuffled control (``entrap_``) is a control, and every other form is reference. AlphaNovo
    also added the reference forms outside the reference digestion, so the reference before
    AlphaNovo leaves them out, and both additions are reported as shares of it.

    Parameters
    ----------
    library : pathlib.Path
        DIA-NN TSV library of the expanded search.
    library_forms : pandas.DataFrame
        Reference forms in the library, from :func:`read_library_reference_forms`.
    chunksize : int
        Library rows read at once.

    Returns
    -------
    dict
        Distinct peptidoforms, forms added from appended entries, control forms, reference forms
        outside the digestion, reference forms before AlphaNovo, and the two additions and their
        sum as percentages of the reference before AlphaNovo.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import pandas as pd
    >>> from experiments.plasma.dia_search.shuffled_entrapment import count_peptidoforms
    >>> library = Path(tempfile.mkdtemp()) / "speclib.tsv"
    >>> _ = library.write_text(
    ...     "ModifiedPeptide\\tProteinID\\n_AAAAK_\\tsp|P1|A\\n_AAAAK_\\tsp|P1|A\\n_SIINFEKL_\\talphanovo_1\\n"
    ...     "_LKEFNIIS_\\tentrap_1\\n_AAAAKL_\\tsp|P1|A\\n"
    ... )
    >>> counts = count_peptidoforms(library, pd.DataFrame({"in_digest": [True, False]}))
    >>> counts["added"], counts["controls"], counts["reference_outside_digest"], counts["reference_before_alphanovo"]
    (1, 1, 1, 1)
    >>> counts["total_percent_of_reference"]
    200.0
    """
    forms: dict[str, str] = {}
    columns = ["ModifiedPeptide", "ProteinID"]
    for chunk in pd.read_csv(library, sep="\t", usecols=columns, dtype=str, chunksize=chunksize):
        for modified, proteins in chunk.drop_duplicates("ModifiedPeptide").itertuples(index=False):
            forms.setdefault(modified, proteins)
        logger.info("{} distinct peptidoforms so far", len(forms))
    accessions = [proteins.split(";") for proteins in forms.values()]
    added = sum(all("alphanovo_" in accession for accession in ids) for ids in accessions)
    controls = sum(all("entrap_" in accession for accession in ids) for ids in accessions)
    outside = int((~library_forms["in_digest"]).sum())
    reference = len(forms) - added - controls - outside
    return {
        "peptidoforms": len(forms),
        "added": added,
        "controls": controls,
        "reference_outside_digest": outside,
        "reference_before_alphanovo": reference,
        "added_percent_of_reference": 100 * added / reference,
        "reference_outside_digest_percent_of_reference": 100 * outside / reference,
        "total_percent_of_reference": 100 * (added + outside) / reference,
    }


@app.command("analyze")
def analyze_command(config_path: Path = typer.Option(..., exists=True, dir_okay=False)) -> None:
    """Summarize the entrapment search from a plasma configuration file.

    Every reference protein beside an appended peptide drops the detection from the AlphaNovo panel.
    """
    analyze(load_config(config_path), lambda _: True)


@app.command("peptidoforms")
def peptidoforms_command(
    config_path: Path = typer.Option(..., exists=True, dir_okay=False),
    output: Path = typer.Option(..., help="JSON file for the counts"),
) -> None:
    """Count the expanded library's peptidoforms by origin from a plasma configuration file."""
    settings = load_config(config_path)
    configure_logging(output.with_suffix(".log"))
    library = Path(settings["paths"]["spectral_library"])
    library_forms = read_library_reference_forms(Path(settings["shuffled_entrapment"]["library_reference_forms"]))
    counts = {"library": str(library), **count_peptidoforms(library, library_forms)}
    output.write_text(json.dumps(counts, indent=2) + "\n")
    logger.info("{}", counts)


if __name__ == "__main__":
    app()
