# Immunopeptidomics benchmarks

De novo peptide sequencing and database-search benchmarks on HLA immunopeptidomics data, split by
HLA class. The overarching question mirrors and extends InstaNovo's PXD006939 analysis: how well do
de novo models sequence real HLA ligands, per class and per allele, measured against search-engine
ground truth and orthogonal binder prediction.

## Sub-experiments

| Folder | Scope | README |
|--------|-------|--------|
| [`hla_1/`](hla_1/README.md) | **HLA class I** — A375 binder-recovery + IFN-γ immunopeptidome Figure 2 panels | [`hla_1/README.md`](hla_1/README.md) |
| [`hla_2/`](hla_2/README.md) | **HLA class II** — mono-allelic + multi-dataset de novo benchmark (AlphaNovo + external models) | [`hla_2/README.md`](hla_2/README.md) |
| [`shared/`](shared/README.md) | Shared eval/parsing/logo modules + the PXD006939 search-truth setup | [`shared/README.md`](shared/README.md) |

The design rationale, the InstaNovo framing, the peptide-chemistry (non-tryptic) constraints, the full
dataset survey, and the mono-allelic results walkthrough are consolidated in the local (untracked)
explanatory doc `docs/hla2_benchmark.html`.

## Data roots

Everything derived lands **outside** the worktree. Two prefixes cover all of it:

| Prefix | Holds |
|--------|-------|
| `/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/` | raw/mzML deposits, external tools, and all benchmark outputs (`<accession>/`, `*_bench/`, tool installs). Referred to below as **`$IMMUNO`**. |
| `/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/` | HLA-I figure pipeline data + figures (see `hla_1/README.md`). |

Raw upstream source (read-only, never copied): `/fs/pool/pool-mann-projects/…` (e.g. IFN-γ under
`Maria_Wahle/Projects/`). Per-dataset download provenance and re-download recipes:
`$IMMUNO/DOWNLOADS.md`; per-accession URL lists in each `$IMMUNO/<accession>/_urls*.txt`; download logs
under `$IMMUNO/_download_logs/`.

## Dataset sources

All external deposits live at `$IMMUNO/<accession>/`. None of the HLA-II **spectra** sets are in the
MetaPTCM training corpus (verified against `$IMMUNO/../metaptcm/v0.8.1/metadata/publications.json`;
MetaPTCM's only HLA content is class-I + ProteomeTools). The one exception is **ProteomeTools timsTOF**,
whose synthetic sequences are reused from PXD021013 (in MetaPTCM) — usable as a clean held-out test only
after sequence-level exclusion; otherwise it serves instrument-transfer / training. Shared IEDB/PRIDE
provenance means **peptide-level dedup is mandatory before pooling**; headline counts are modeling
aggregates, not raw PSMs.

| Dataset | Accession | Class | Type | Search truth | Role | On-cluster path |
|---------|-----------|-------|------|--------------|------|-----------------|
| **PXD006939** (Chong/Bassani-Sternberg 2018) | PXD006939 | I + II | dual-class tissue/lines | MSFragger (rerun) | **primary benchmark** (InstaNovo's set) | `$IMMUNO/PXD006939/` (search: `PXD006939/msfragger_search/`; raw: `…/relevant_files/`) |
| **CAPTAn** (Stražar 2023) | MSV000089225 / PXD033106 | II | mono-allelic (43: 13 DP + 21 DQ + 9 DR) | Spectrum Mill `.ssv` | primary HLA-II de novo test | `$IMMUNO/MSV000089225/` (raw: `…/ccms_peak/RAW/Expi293_monoallelic_HLA2_rawfiles/<ALLELE_PAIR>/`; PSM: `…/search/PSMreports/Expi293_monoallelic_HLA2_psmReports/`) |
| **Abelin / MAPTAC** (2019) | MSV000083991 / PXD014293 | II | mono-allelic (>40) | Spectrum Mill `.ssv/.tsv` | second clean anchor | `$IMMUNO/MSV000083991/` |
| **MixMHC2pred-2.0** (Racle 2023) | PXD034773 | II | multi (deconv) | MaxQuant | binder/motif reference + predictor | `$IMMUNO/PXD034773/`; tool: `$IMMUNO/mixmhc2pred_2.0/release/MixMHC2pred_unix` |
| **HLA Ligand Atlas** (2021) | PXD019643 | II | tissue, DR-only | mzML only | tissue realism | `$IMMUNO/PXD019643/` (mzML-only, 445 GB; raw/DIA skipped by decision) |
| **NetMHCIIpan-4.3** (Nilsson 2023) | + PXD044810 | II | peptide lists | EL+BA tables | binder validation predictor | `$IMMUNO/netMHCIIpan-4.3/`; data `$IMMUNO/netmhciipan_4.3_data/` |
| **ProteomeTools timsTOF** | MSV000092456 / PXD043844 | II | synthetic | FASTA (known seq) | ground-truth ref (after seq exclusion) | `$IMMUNO/MSV000092456/` |
| **PCI-DB** (2025) | PXD058376 | II | tissue DB | peptide tables | training diversity | `$IMMUNO/PXD058376/` |
| **Phulphagar timsTOF** (A375 HLA-II) | MSV000091456 | II | multi, timsTOF | none (binder-validate) | instrument transfer | `$IMMUNO/MSV000091456/`; eval: `$IMMUNO/timstof_bench/` |

**Licensed binaries** (installed separately, not redistributable): NetMHCpan-4.2 (class I, used by
`hla_1`), NetMHCIIpan-4.3 (class II, `$IMMUNO/netMHCIIpan-4.3/`), MixMHC2pred-2.0
(`$IMMUNO/mixmhc2pred_2.0/`). NetMHCIIpan needs a DTU academic license (download links expire ~4 h).

## Dataset statistics (HLA-II de novo benchmark sets)

Sizes are source deposit / derived `*_bench`. **Search PSMs** = confident search identifications at 1% FDR
(GT parquet row count); it exceeds **GT-labeled spectra** because a PSM only enters the benchmark denominator
when its scan also has an AlphaNovo prediction. **Only PXD006939 was searched by us** — the other sets reuse
the depositors' search output.

| Dataset | Size (src / bench) | Runs (raw → mzML/.d) | Alleles / donors | Searched by us? | Search PSMs (1% FDR) | Identification method | GT-labeled spectra | Unique GT peptides |
|---------|--------------------|----------------------|------------------|-----------------|----------------------|-----------------------|--------------------|--------------------|
| **CAPTAn** (MSV000089225) | 216 G / 33 G | 247 raw → 200 mzML | 43 panel / 37 scored (13 DP + 21 DQ + 3 DR) | **No** — depositor export | 1,145,192 | Spectrum Mill v7.1, non-specific, ±10 ppm, len 12–25, TD FDR <1% | 815,638 | 226,695 |
| **Abelin / MAPTAC** (MSV000083991) | 219 G / 49 G | 293 raw/mzML | 43 | **No** — depositor export | 725,193 | Spectrum Mill, no-enzyme, min len 7, PSM FDR <1% per charge | 689,396 | 94,162 |
| **PXD006939-II** (PXD006939) | 378 G / 6.9 G | 43 HLApII (+54 HLApI) | 11 samples | **Yes** — Chong-2018 reproduction | 478,032 | MSFragger 4.3 / FragPipe 23.1, unspecific, 6 ppm, 1% peptide+ion+PSM FDR, author-matched mods | 478,032 | 84,287 |
| **HLA Ligand Atlas** (PXD019643) | 445 G / 120 G | 1,471 mzML | 13 donors (DRB1) | **No** — depositor peptide lists | ~223,247 peptides¹ | OpenMS → Comet 2016.01 + Percolator 3.4, no-enzyme, len 8–25, 1% peptide FDR | n/a (recovery)² | 253,007³ |
| **timsTOF A375** (MSV000091456) | 392 G / 41 G | 40 `.d` (138 files) | A375 (DR4/DR7 + DQ) | **N/A** — not searched | 0 | none — binder-validation only | — | — |

¹ Peptide-level, not PSM-level (deposited `peptides.tsv.gz`); not re-searched. ² Atlas has no per-scan GT — de
novo is scored as peptide-list recovery. ³ Sum of per-donor Atlas peptide counts (cross-donor overlap not
deduplicated).

Total confident search PSMs across the three PSM-level sets: **2,348,417** (CAPTAn 1,145,192 + Abelin 725,193
+ PXD006939-II 478,032). The dual-class PXD006939 reproduction adds a further 957,626 class-I PSMs.

**Search space & HLA predictors.** All searches use a **non-specific (no-enzyme) digest of the full human
proteome** — **no HLA binding predictor filters the search space**. Verified for our PXD006939 rerun
(`msfragger_search/fragger.params`: `search_enzyme_name_1 = nonspecific`; `fragpipe.workflow`: rescoring by
MSBooster (DIA-NN spectral/RT) + Percolator, not HLA binding); the depositor searches (Spectrum Mill,
OpenMS/Comet) are likewise non-specific with no predictor filtering. HLA binding predictors
(**NetMHCIIpan-4.3 + MixMHC2pred-2.0**; NetMHCpan-4.2 for class I) are applied only at the downstream
binder-validation step, never to constrain the search.

## Train/test leakage and the deleaked variant

A large share of the complete search truth occurs in model training corpora, so full-GT recall is not a
measure of de novo generalization. The canonical deleaked source is now dataset-specific.

**PXD006939-I/II use a construction-time holdout.** The MetaPTCM v0.8.3 corpus withheld the bottom 10%
of I/L-collapsed peptide hashes before training. The published
`$IMMUNO/../figure_data/hla/PXD006939_deleaked/` dataset then removed 577 spectra that entered training
under a conflicting peptide label. It retains all 97 runs and 141,784 PSMs:

| Class | Runs | Heldout PSMs |
|-------|-----:|-------------:|
| PXD006939-I | 54 | 94,523 |
| PXD006939-II | 43 | 47,261 |

This is a strict generalization set for checkpoints trained on the matching MetaPTCM v0.8.3 holdout
split. It is not a claim that external models never saw these peptides; massiveKB-trained baselines may
overlap the set, which biases their comparison against AlphaNovo rather than in its favour.

**CAPTAn and Abelin remain post-hoc deleaked.** They have no construction-time holdout, so
`shared/deleak.py materialize` removes the I/L-merged union of every training-sequence list on disk
(MetaPTCM v0.7/v0.8/v0.8.1 plus massiveKB). Exact-sequence filtering cannot remove related HLA length
variants, so those two subsets remain upper bounds on de novo capability.

The complete ground truth is heavily leaked and remains useful only as search-truth context:

| Dataset | Unique GT peptides | Peptides in training lists | GT spectra | Spectra in training lists |
|---------|-------------------:|---------------------------:|-----------:|-------------------------:|
| **PXD006939-I** | 154,611 | 107,889 (69.8%) | 957,626 | 820,731 (85.7%) |
| **PXD006939-II** | 84,287 | 19,694 (23.4%) | 478,032 | 162,416 (34.0%) |
| **CAPTAn** | 226,695 | 33,105 (14.6%) | 1,145,192 | 254,158 (22.2%) |
| **Abelin** | 94,162 | 12,625 (13.4%) | 721,419 | 142,550 (19.8%) |

### Regenerating

```bash
# Complete PXD006939 search truth
uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt build

# Strict PXD006939 construction-time holdout
uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt build-deleaked

# Diagnostic training-list leakage report, no writes
uv run python -m experiments.immunopeptidomics.shared.deleak report

# Post-hoc CAPTAn/Abelin variants; validates and preserves the PXD006939 holdout parquets
uv run python -m experiments.immunopeptidomics.shared.deleak materialize

# Recompute every model's recall on BOTH ground-truth variants
# -> <eval_dir>/eval_<model>_*.csv and <eval_dir>/deleaked/eval_<model>_*.csv
sbatch experiments/immunopeptidomics/shared/eval_matrix.sbatch

# Verify every model of every variant landed on the same labeled spectra
uv run python -m experiments.immunopeptidomics.shared.audit_denominators

# Render every figure on both ground truths
sbatch experiments/immunopeptidomics/render_panels.sbatch
```

Every ground-truth-dependent figure script takes `--deleaked`, which switches the ground truth, the
eval-table directory and the output basename (`..._deleaked`) together from a single
`deleak.variant(dataset, deleaked=...)` call. Figures driven by de novo peptide sets or binding-predictor
scores rather than a ground-truth denominator (binder counts, NetMHCIIpan core tables, predictor
robustness) do not move and are rendered once.

Every cross-model panel shares one denominator with the eval tables beside it: the runs every compared
model produced predictions for (`deleak.shared_rawbases`, 31 of PXD006939-I's 54 heldout runs). AlphaNovo
ran on the raw files directly while the external models ran on the labelled-spectrum MGFs, so scoring each
model over its own runs would put a different population under every line of the same panel. Per-allele
atlases facet on the genotypes those shared runs carry, which is why a sample-private allele outside the
denominator (UWB1289's `C*03:32`) has no facet rather than an empty one.

## Benchmark outputs

Per-dataset benchmark artifacts (all under `$IMMUNO/`, all git-ignored):

| Directory | Content |
|-----------|---------|
| `monoallelic_bench/` | CAPTAn eval — `captan_eval_*.csv` (per allele/length), `binder_both.csv` |
| `external_bench/<ds>/` | external-model runs per dataset — `mgf_rnova/`, `predictions/<model>/`, `eval_<model>/`, `binder_<model>.csv` |
| `external_bench/a375_hlai/` | HLA-I external-model comparison on A375 |
| `timstof_bench/` | A375 timsTOF HLA-II binder-validation (no search GT) |

## Environment

Pure-Python deps via `uv` (`uv sync --extra dev`; `uv pip install -e ".[hla]"` for the HLA figure
extras — SciPy, seaborn, AnnData). External de novo models (RNovA, ModaNovo, π-PrimeNovo) run from their
own virtualenvs (e.g. `/fs/pool/pool-hartout/venvs/rnova/`); raw→mzML conversion uses the `rawiso` pixi
env (alpharaw) or ThermoRawFileParser. SLURM per the Hyde CoC: single-GPU → `p.hpcl91`, CPU → `p.hpcl94c`.
