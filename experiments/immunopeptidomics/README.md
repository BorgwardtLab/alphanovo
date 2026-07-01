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
