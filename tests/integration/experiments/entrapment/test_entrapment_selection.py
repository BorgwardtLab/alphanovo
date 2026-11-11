"""Pseudo-FDR selection configuration of each target species."""

from unittest.mock import Mock

from alphanovo.cli import pseudo_fdr
from alphanovo.entrapment.panels import SELECTION_DIRECTORY
from experiments.entrapment import selection

SPECIES = "E_coli"


def test_selection_searches_the_species_run_against_its_references(tmp_path, monkeypatch):
    mzml = tmp_path / SPECIES / "mzML" / "run_DDA.mzML"
    predictions = tmp_path / SPECIES / "tryptic" / "predictions" / "run_DDA_predictions.csv"
    proteome = tmp_path / "proteomes" / f"{SPECIES}_UP000000625.fasta"
    contaminant = tmp_path / "contaminants.fasta"
    for path in (mzml, predictions, proteome, contaminant):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    submit = Mock()
    monkeypatch.setattr(pseudo_fdr, "submit_stages", submit)

    selection.main([SPECIES], tmp_path, proteome.parent, [contaminant], "cpu")

    submitted = submit.call_args.args[0]
    directory = tmp_path / SPECIES / SELECTION_DIRECTORY
    assert submitted.acquisitions == {"run_DDA": str(predictions)}
    assert submitted.search.reference_fastas == [str(proteome), str(contaminant)]
    assert submitted.search.spectra == [str(mzml)]
    assert submitted.search.config.paths.output_dir == str(directory / "reference_search")
    assert submitted.paths.output_dir == str(directory / "pseudo_fdr")
