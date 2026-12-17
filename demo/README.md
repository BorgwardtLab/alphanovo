# Demo data

`Apis-mellifera.hdf` contains 1,000 labelled tandem mass spectra of *Apis mellifera* (921 distinct peptide sequences,
precursor charges 2 to 5, 7 to 45 residues) for the quick start in the [README](../README.md#quick-start).

The spectra and their peptide labels come from the nine-species benchmark, "A multi-species benchmark for training
and validating large scale mass spectrometry proteomics machine learning models"
(<https://doi.org/10.5281/zenodo.13685813>), which is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The underlying acquisitions belong to PRIDE project
PXD004467. We converted the *Apis mellifera* spectra to the HDF layout that AlphaNovo reads, added the isolation
window of each spectrum, kept the spectra whose label is unmodified or has only carbamidomethylated cysteine or
oxidized methionine, and drew 1,000 of them at random.
