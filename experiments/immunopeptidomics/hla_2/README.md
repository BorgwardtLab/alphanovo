# HLA class II de novo benchmark

De novo peptide sequencing on HLA **class II** immunopeptidomes, scored against search-engine ground
truth and orthogonal binder prediction. Extends the HLA-I work in [`../hla_1/`](../hla_1/README.md) and
the InstaNovo PXD006939 analysis (which never analysed its HLA-II fraction) to a per-allele class-II
readout. The narrative, results, and figure mockups are in the local `docs/hla2_benchmark.html`.

Models compared: **AlphaNovo** (this repo, `scripts/inference.py`) plus external de novo models
**Casanovo, InstaNovo, InstaNovo+, π-PrimeNovo, ModaNovo, RNovA**. Shared parsing/eval/logo code lives in
[`../shared/`](../shared/README.md); the data-source master table is in the
[parent README](../README.md#dataset-sources).

## Datasets

Base prefix `$IMMUNO = /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics`. Provenance and
re-download recipes: `$IMMUNO/DOWNLOADS.md`.

| Dataset | Accession | Regime | Ground truth | Source path | Builder / eval |
|---------|-----------|--------|--------------|-------------|----------------|
| **CAPTAn** (primary) | MSV000089225 | mono-allelic, 43-heterodimer panel (13 DP + 21 DQ + 9 DR); 37 scored (6 of 9 DR lack peak files) | Spectrum Mill `.ssv` @1% FDR | `$IMMUNO/MSV000089225/…/Expi293_monoallelic_HLA2_rawfiles/<ALLELE_PAIR>/`; PSM reports `…/search/PSMreports/Expi293_monoallelic_HLA2_psmReports/` | `../shared/ssv_reader.py` → GT; eval `../shared/eval.py`, binder `binder_validation.py` |
| **PXD006939-II** | PXD006939 | multi-allelic (2 DRB1 + 2 DQB1/sample; **DR best-rank only** — no DQA1 in mapping) | Chong-2018 reproduction speclib HDFs (MSFragger 4.3 / FragPipe 23.1, 1% peptide/ion/PSM FDR, unspecific, 6 ppm) | `/fs/pool/pool-mann-projects/Lebedev/immunopeptidomics/benchmarking` | `../shared/PXD006939/build_gt.py` → GT; binder `pxd6939_binder.py` |
| **Abelin / MAPTAC** | MSV000083991 | mono-allelic (>40) | Spectrum Mill `.ssv/.tsv` | `$IMMUNO/MSV000083991/` | `build_abelin_gt.py` → GT |
| **HLA Ligand Atlas** | PXD019643 | tissue, DR-only | none (peptide-list recovery + binder) | `$IMMUNO/PXD019643/` (mzML-only) | `atlas_eval.py` |
| **A375 timsTOF** | MSV000091456 | multi, timsTOF/PASEF, **no search GT** | binder-validation only | `$IMMUNO/MSV000091456/` → `$IMMUNO/timstof_bench/` | `timstof_eval.py`, `timstof_compare.py` |
| A375 HLA-I (in-house) | — | no-GT class-I comparison | binder-validation only | `$IMMUNO/external_bench/a375_hlai/` | `a375_eval.py`, `a375_figure.py` |

**Binder predictors** (licensed; installed separately): MixMHC2pred-2.0
(`$IMMUNO/mixmhc2pred_2.0/release/MixMHC2pred_unix`), NetMHCIIpan-4.3 (`$IMMUNO/netMHCIIpan-4.3/`, DTU
academic license). Mono-allelic ⇒ one allele per run ⇒ clean binder fraction with no deconvolution.

## Pipeline

```mermaid
flowchart TD
    R[.raw] -->|ThermoRawFileParser / rawiso — prep| Z[mzML]
    Z -->|build_hdfs.py| H[HDF SpecLib]
    H -->|scripts/inference.py| P[AlphaNovo predictions.csv]
    H -->|convert.sbatch · hdf_to_mgf| G[labeled MGF]
    G -->|infer.sbatch: Casanovo + InstaNovo; infer_primenovo/modanovo, rnova sbatch| X[external model output]
    X -->|external_to_predictions.py| P2[predictions.csv per model]
    S[search export .ssv / pepXML] -->|ssv_reader.py / build_*_gt.py| T[GT table @1% FDR]
    P --> E[eval_model.py / eval.py]
    P2 --> E
    T --> E
    E --> C[per-allele/length metrics CSV]
    P --> B[binder_validation.py / pxd6939_binder.py]
    T --> B
    B --> BC[binder_*.csv]
    C --> F[make_pxd6939_length_recall.py / make_pxd6939_binder_curves.py]
    BC --> F
```

**Stages**

1. **Prep: `.raw → mzML`** where a deposit lacks mzML — ThermoRawFileParser or the `rawiso` pixi env
   (alpharaw). An external prep step (no hla_2 sbatch). CPU.
2. **HDF** — `build_hdfs.py '<mzml_glob>' <out_dir>`: one MS2-only SpecLib HDF per mzML via
   `MzMLParser.process_single_file`. Resumable (skips non-empty HDFs).
3. **AlphaNovo inference** — `scripts/inference.py` on the HDFs
   (`data.dataset_type=in_memory model.varlen=false`; defaults `prediction_method=constrained`, `n_beams=5`,
   `min_peptide_len=6`). Predictions land in `<ds>_bench/predictions/` and are consumed downstream.
4. **External inference** — `convert.sbatch` (array wrapper over `../shared/convert_slice.py` →
   `hdf_to_mgf.export`) turns HDF SpecLibs into labeled-only MGF, then: `infer.sbatch` runs **Casanovo +
   InstaNovo**, `infer_primenovo.sbatch` runs **π-PrimeNovo**, `infer_modanovo.sbatch` **ModaNovo**, and
   `rnova*.sbatch` **RNovA** — each from its own venv (e.g. `/fs/pool/pool-hartout/venvs/{casanovo,instanovo,rnova}/`).
5. **Ground truth** — `../shared/ssv_reader.py` (Spectrum Mill `.ssv`, CAPTAn/Abelin) or `../shared/PXD006939/build_gt.py`
   (Chong-2018 reproduction speclib HDFs, passed through verbatim) → per-scan GT peptide @1% FDR, I/L-merged, mods stripped, allele-tagged. Join key is
   `scan ↔ spec_idx` (verified 100% overlap on the CAPTAn pilot).
6. **Adapt external output** — `../shared/external_to_predictions.py <tool> …` normalises each tool's output
   to AlphaNovo's predictions-CSV schema. Per-tool argv:
   `casanovo <mztab> <mgf_dir> <out_dir>` · `instanovo <csv> <mgf_dir> <out_dir> <pep_col> <score_col> [list]`
   · `modanovo <mztab> <out_dir>` · `rnova <seq_csv> <out_dir>` · `primenovo <tsv> <out_dir> <rawbase>`.
7. **Eval** — `../shared/eval.py <pred_dir> <gt.parquet> <out_prefix>` (AlphaNovo) or `eval_model.py` (any
   model): I/L-merged **exact** peptide-recall + **edit-distance** AA-recall, precision-coverage AUC, and
   de-novo-vs-search recovery; writes `<out_prefix>_{overall,per_allele,per_length}.csv`.
8. **Binder validation** — `binder_validation.py` (mono, MixMHC2pred + NetMHCIIpan; GT / DN-recovered /
   DN-novel / shuffled-decoy sets), `pxd6939_binder.py` (DR best-rank), `timstof_eval.py` (A375, no GT).
9. **Figures** — the PXD006939 family only: `make_pxd6939_length_recall.py`,
   `make_pxd6939_binder_curves.py`, `make_pxd6939_hla2_motif_mirror.py`, `make_pxd6939_core_motifs.py`,
   `make_pxd6939_rank_ridgeline.py`, `make_pxd6939_predictor_robustness.py`, plus `a375_figure.py` and
   `timstof_compare.py`. Matplotlib default theme (data figures — not restyled).

   The CAPTAn per-allele builders and the cross-dataset builders (`make_coverage_curves.py`,
   `make_benchmark_figure.py`, `make_model_figure.py`) were removed on 2026-08-06: PXD006939's AlphaNovo
   arm is the metaPTCM v0.8.3 checkpoint and CAPTAn/Abelin have no v0.8.3 predictions, so those panels
   could only place the new checkpoint beside the superseded one. Both datasets are still scored — their
   eval tables and predictions are intact — they are simply not plotted until they are re-run.

`finalize*.sbatch` chain adapt → eval → binder after inference; `run_external.sh` / `run_primenovo.sh` /
`run_modanovo.sh` / `run_rnova.sh` submit a full per-dataset chain (`{captan|pxd6939|abelin}`).

## Outputs

All git-ignored, under `$IMMUNO`. AlphaNovo artifacts live in per-dataset `<ds>_bench/`; external-model
artifacts in `external_bench/<ds>/`:

```text
<ds>_bench/                         # ds in {monoallelic (CAPTAn), pxd6939, abelin, atlas, timstof}
├── hdf/                            # AlphaNovo inference HDFs (build_hdfs.py)
├── <ds>_gt.parquet                # ground truth (e.g. captan_gt.parquet)
├── predictions/                   # AlphaNovo predictions
├── captan_eval_*.csv              # CAPTAn per-allele/length metrics (monoallelic_bench)
└── binder_both.csv                # CAPTAn dual-predictor binder (monoallelic_bench)
external_bench/<ds>/                # external de novo models
├── mgf/ , mgf_rnova/              # labeled MGF inputs
├── predictions/<model>/           # normalised predictions per model
├── eval_<model>/                  # metrics
└── binder_<model>.csv            # binder fractions
external_bench/a375_hlai/           # A375 HLA-I no-GT comparison
```

## Running

```bash
# 1. HDFs from mzML
uv run python experiments/immunopeptidomics/hla_2/build_hdfs.py \
    '$IMMUNO/MSV000089225/**/*.mzML' $IMMUNO/monoallelic_bench/hdf

# 2. AlphaNovo inference on the HDFs → $IMMUNO/monoallelic_bench/predictions/
uv run python scripts/inference.py inference.peak_path=<hdf> inference.output_path=<out>/ \
    data.dataset_type=in_memory model.varlen=false loaders=h100 compute.n_workers=0

# 3. Ground truth (CPU)
uv run python experiments/immunopeptidomics/shared/ssv_reader.py <psmreports_dir> <captan_gt.parquet>

# 4. Eval + binder
uv run python experiments/immunopeptidomics/shared/eval.py <predictions_dir> <captan_gt.parquet> <out_prefix>
uv run python experiments/immunopeptidomics/hla_2/binder_validation.py <captan_gt.parquet> <predictions_dir> <binder.csv>

# 5. Figures (PXD006939 only; run both variants)
uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall
uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall --deleaked

# Or submit a full external-model per-dataset chain (Casanovo+InstaNovo → adapt → eval → binder)
bash experiments/immunopeptidomics/hla_2/run_external.sh captan
```

SLURM per the Hyde CoC: single-GPU inference → `p.hpcl91` (`--gres=gpu:1 --array=0-N%8`); HDF build, MGF
conversion, `.ssv` parse, eval, and binder scoring are CPU (login or `p.hpcl94c`).

## Caveats

- **Not zero-shot.** MetaPTCM training includes ProteomeTools synthetic non-tryptic HLA-I/II ligands, so
  the model has seen HLA-II-*type* peptides — a fair generalisation benchmark, not a naive one. Quantify
  the CAPTAn–training peptide overlap to contextualise.
- **PXD006939-II is DR-only** for binder validation: the file→allele mapping has no DQA1, so only the DRB1
  alleles (which dominate B-cell ligandomes) are scored.
- HLA-II ligands are 13–25mers, ragged on a shared ~9-mer core — lead with AA-level + core metrics; exact
  peptide match undercounts. Confirm the decoder's max length covers 25mers before a full run.
- Spectrum Mill mods (lowercase residues) are stripped for the unmodified comparison.
