# Immunopeptidomics benchmark

Baseline prediction formatting and scoring are maintained in the separate
`alphanovo-baselines` repository. The legacy InstaNovo exporter that encoded
predictions through AlphaNovo's training alphabet has been removed.

## PXD006939

### Context
Our first benchmark is running on dataset [PXD006939](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD006939-3&test=no) from [this paper](https://www.sciencedirect.com/science/article/pii/S153594762032260X?via%3Dihub). This is also the one used by InstaNovo.

We reran the search because we couldn't trust the results. We are using FragPipe v2XX.X with MSFragger XX with the HLA workflow.

### File organization

We want to know what maps where so we took the mappings from the supplementary [material of the paper](scripts/misc/benchmarking/immunopeptidomics/paths_PXD006939.pdf) and mapped it to a `file_mappings.json` file. Then to verify that all files existed on our copy of the dataset, we subset it to a `file_mappings_exist.json`. All raw files for this benchmark are in `alphanovo/scripts/misc/benchmarking/immunopeptidomics`. Relevant files for the search are located in `/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/relevant_files`.

### Alphanovo

```bash
sbatch experiments/use_case_benchmarks/immunopeptidomics/run_inference_array.sh
```
