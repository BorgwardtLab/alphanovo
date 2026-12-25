# AlphaNovo examples

## Discover peptides in two studies

[Try AlphaNovo in Colab](https://colab.research.google.com/github/MannLabs/alphanovo/blob/c3dd5268b034e1c022fbbd78669f3e7e890164d6/demo/AlphaNovo.ipynb) or open the [same notebook](AlphaNovo.ipynb) in Jupyter.
Choose **Run all** to install AlphaNovo and sequence three spectra from a muscle biopsy.
To sequence your own file, enter its path in `own_file`.

The notebook then loads [saved reports](https://huggingface.co/spaces/MannLabs/alphanovo/resolve/353da706abb2edd76095a28aa82329c7cb35e970/AlphaNovo-examples.zip?download=true) for two studies.

- Identify a cell line from one Thermo run using its HLA peptides and amino acid substitutions.
- Compare astronaut muscle peptides with the published MaxQuant results and trace an additional tau peptide across six biopsies.

The [interactive guides](space) use this notebook for their text, commands and results.

## Quick start data

`Apis-mellifera.hdf` contains 1,000 labelled tandem mass spectra of *Apis mellifera* (921 distinct peptide sequences,
precursor charges 2 to 5, 7 to 45 residues) for the quick start in the [README](../README.md#quick-start).

The spectra and their peptide labels come from the nine-species benchmark, "A multi-species benchmark for training
and validating large scale mass spectrometry proteomics machine learning models"
(<https://doi.org/10.5281/zenodo.13685813>), which is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The underlying acquisitions belong to PRIDE project
PXD004467. We converted the *Apis mellifera* spectra to the HDF layout that AlphaNovo reads, added the isolation
window of each spectrum, kept the spectra whose label is unmodified or has only carbamidomethylated cysteine or
oxidized methionine, and drew 1,000 of them at random.
