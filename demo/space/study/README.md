# Saved discovery reports

The [AlphaNovo notebook](../../AlphaNovo.ipynb) uses the columns below from three `alphanovo discover` reports.
The two landing runs also appear in the 30-run study. The reports share the same 5% pooled mean predicted error target.
Each `indexes.json` records the library versions, FASTA checksum and score cutoff.

| Folder | Input | Spectra | Distinct peptides |
|---|---|---:|---:|
| `results/unknown` | One Thermo run from [PXD006939](https://www.ebi.ac.uk/pride/archive/projects/PXD006939) | 33,277 | 22,232 |
| `results/iss` | First postflight run per astronaut, 4383 and 4386, from [PXD028435](https://www.ebi.ac.uk/pride/archive/projects/PXD028435) | 71,656 | 24,937 |
| `results/iss-all` | All 30 injections from the six soleus biopsies | 1,080,114 | 83,360 |

## File layout

- The Thermo and two-run tables retain every peptide, spectrum and library placement. The notebook uses the gene and accession columns from the Thermo reference matches and the modification assignments from the two-run reference alternatives.
- Each muscle acquisition has a spectrum table and a calibrated score table keyed by `spec_idx`. Match on acquisition and spectrum ID when combining runs.
- The full study stores spectrum counts by peptide and acquisition in one matrix per astronaut. Rows with no spectra for that astronaut are omitted. The study also includes all library placements.
- The FASTA entry for P10636 and the MAPT rows of the deposited MaxQuant `evidence.txt` support the tau comparison. The saved `peptides.txt` contains the `Sequence` and `Reverse` columns for all 79,209 rows of the original file. Discovery excludes 261 reverse hits.
- The figure folders contain the measured peaks, fragment assignments, SVGs and plotting settings for the spectra shown in the notebook. The example HDF files in [examples](../examples) retain the measured spectra without peptide labels.

## Sources

[Chong et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5836376/) deposited the Thermo data.
The three unmodified protein FASTA files for HLA-A, HLA-B and HLA-C come from [IPD-IMGT/HLA](https://www.ebi.ac.uk/ipd/imgt/hla/download/),
[Barker et al.](https://doi.org/10.1093/nar/gkaf1218), under its [Attribution-NoDerivs licence](https://www.ebi.ac.uk/ipd/imgt/hla/licence/).
The variant classes come from [Ensembl VEP](https://rest.ensembl.org/documentation/info/vep_id_post).

[Marta Murgia and colleagues](https://www.nature.com/articles/s41526-024-00406-3) deposited the muscle data and MaxQuant results.
Protein sequences and annotations are from [UniProt](https://www.uniprot.org/help/license) release 2026_04, CC BY 4.0.
The tables and FASTA files use lossless XZ compression where indicated by the file extension.
