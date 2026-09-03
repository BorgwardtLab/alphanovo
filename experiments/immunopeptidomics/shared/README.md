# Shared immunopeptidomics code

Parsing, evaluation, binder-validation, and sequence-logo modules used by both
[`../hla_1/`](../hla_1/README.md) (HLA-I) and [`../hla_2/`](../hla_2/README.md) (HLA-II), plus the
PXD006939 search-truth setup. Dataset sources and paths are in the [parent README](../README.md#dataset-sources).

## Modules

| File | Purpose |
|------|---------|
| `ssv_reader.py` | Parse Spectrum Mill PSM-export `.ssv` files → ground-truth peptide table (`rawbase, scan, charge, peptide_mod, peptide_unmod, nAA, score, reverseScore, allele`). Used for CAPTAn / Abelin. |
| `eval.py` | Join AlphaNovo predictions to Spectrum Mill GT and compute HLA-II metrics (AA/peptide recall, precision-coverage, de-novo-vs-search overlap). |
| `eval_model.py` | Model-agnostic eval (AlphaNovo / Casanovo / InstaNovo / InstaNovo+) on labeled HLA-II spectra; persists `_per_allele_curve.csv`. |
| `deleak.py` | Benchmark registry and ground-truth variants. PXD006939 uses the strict MetaPTCM v0.8.3 construction-time holdout; CAPTAn/Abelin use the I/L-merged post-hoc training-list complement. `variant()` keeps GT, eval directory and figure suffix aligned; `plan` drives `eval_matrix.sbatch`. |
| `audit_denominators.py` | Verify after the fact that every model of every benchmark variant was scored on the same labeled spectra; exits non-zero on disagreement, a missing eval table, or a `shared_rawbases.txt` that no longer matches the registry. |
| `denovo_spectra.py` | Per-spectrum tables for the figures: labelled spectra, cached top-beam predictions, per-length metrics. `scored_spectra` requires the shared run set, so a panel cannot plot models over different populations. |
| `external_to_predictions.py` | Normalise Casanovo mzTab / InstaNovo CSV / RNovA CSV → AlphaNovo predictions-CSV schema. |
| `hdf_to_mgf.py` | Export a SpecLib HDF → MGF for external de novo tools. |
| `convert_slice.py` | Convert a SLURM-array slice of HDF SpecLibs to labeled-only MGF in one process. |
| `binder_classI.py` | Class-I binder validation via NetMHCpan-4.2 (best `%Rank_EL` over a sample's HLA-A/B/C alleles). |
| `motifs.py` | HLA motif-matrix construction and reference PSSM loading. |
| `logo.py` | Pure-matplotlib sequence-logo primitives (no logomaker/LaTeX) shared across figure panels. |
| `modanovo_wrapper.py` | Run ModaNovo's CLI with a runtime fix for its `split` bug. |
| `PXD006939/build_gt.py` | Build both PXD006939 class-I and class-II ground truths from the read-only Chong-2018 reproduction speclib HDFs at `/fs/pool/pool-mann-projects/Lebedev/immunopeptidomics/benchmarking`, passing all 1,435,658 PSM rows through verbatim and adding only `scan = spec_idx + 1`, per-sample genotype columns from `samples.csv`, and `nAA`. |

## PXD006939

The dual-class benchmark dataset (Chong/Bassani-Sternberg 2018) — InstaNovo's immunopeptidomics set, with
ground truth from the parameter-matched Chong-2018 reproduction. See
[`PXD006939/README.md`](PXD006939/README.md). Key files in that folder:

| File | Purpose |
|------|---------|
| `file_mappings.json` / `file_mappings_exist.json` | file→sample map from the paper supplement (`paths_PXD006939.pdf`), subset to files present on our copy |
| `hla_file_to_allele_mapping.json` | per-file HLA-I/II allele genotype (the `_HLApI_` / `_HLApII_` split) |
| `allele_groupings.py` | homozygous allele groups per class |
| `fdr_control.py` | de-novo-vs-search peptide matching + peptide/prediction-level FDR |
| `process_alphanovo_predictions.py` / `process_instanovo_predictions.py` | per-model prediction post-processing |
| `run_inference_array.sh` | AlphaNovo inference array over the PXD006939 runs |

Raw files: `$IMMUNO/PXD006939/`; search-relevant files: `$IMMUNO/relevant_files/`
(`$IMMUNO = /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics`).
