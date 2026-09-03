# PXD006939 — dataset, search, and per-allele breakdown

The primary immunopeptidomics benchmark. This is the dataset InstaNovo used; unlike InstaNovo (which
treated it as one combined "HLA peptides" set), we split it by **HLA class** and benchmark each class
separately, per allele, against a parameter-matched reproduction of the paper's own search.

## 1. Source

| | |
|---|---|
| Accession | [PXD006939](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD006939) |
| Publication | Chong & Bassani-Sternberg 2018, *Mol. Cell. Proteomics* ([S153594762032260X](https://www.sciencedirect.com/science/article/pii/S153594762032260X)) |
| Assay | IFN-γ–treated HLA ligandome, **sequential immunoaffinity** (HLA-I pull-down, then HLA-II on the flow-through) |
| Instrument | Thermo Q-Exactive HF (Orbitrap) |
| Samples | 12 cell lines / tissues; 11 of them with paired HLA-I and HLA-II fractions |
| Class | **dual-class (I + II)** — 11 samples have both an `HLApI` and an `HLApII` raw set; `UWB1289` (ovarian carcinoma, ± IFN-γ) is class-I only, and absent HLA-II typing is expected there rather than a gap |

The 12 samples: `3830-NJF`, `3849-BR`, `3865-DM`, `3912-BAM`, `CD165`, `CM647`, `JY`, `PD42`, `RA957`,
`TIL1`, `TIL3`, `UWB1289`. All but `UWB1289` contribute to both classes.

## 2. How it was searched

The depositor's own search is not used as the ground truth. Its MaxQuant 1.5.5.1 output covers only 90 of
the 97 runs we hold (six of the seven missing are `CD165`, including the three HLA-I replicates the paper
says carry 15 heavy synthetic spike-in peptides) and reports 2.3x fewer PSMs / 1.8x fewer peptides than the
same spectra searched with a current engine.

The ground truth is instead a **deliberate reproduction of the publication's own search configuration**,
owned by another group and consumed strictly read-only:

| | |
|---|---|
| Source | `/fs/pool/pool-mann-projects/Lebedev/immunopeptidomics/benchmarking` — **read-only**, an input and never an output (`build_gt.py` guards every output path against it) |
| Contents | 97 metaPTCM speclib HDFs (54 class I + 43 class II) plus `samples.csv`; 1,435,658 precursor rows, lossless against the source `psm.tsv` |
| Configured from | the authors' deposited `parameters.txt`, **not** the paper text |

This supersedes the earlier in-house per-class MSFragger reruns, which needed two separate builders and
covered 34 class-I + 39 class-II runs. One search configuration now produces both classes, and every run we
hold predictions for is labelled.

**Search configuration** (the reproduction's own `README.md` is the authority):

| Setting | Value |
|---|---|
| Engine | MSFragger 4.3 + MSBooster + Percolator (FragPipe 23.1) |
| Database | 42,735 entries = 42,505 SwissProt human + isoforms (2024_01) + 230 contaminants |
| Decoys | Philosopher v5.1.2 reverse, exact 1:1, 85,470 total |
| FDR | **1% peptide / ion / PSM, no protein FDR** |
| Fixed mods | **none** |
| Variable mods | oxidation M (max 2), protein N-term acetyl (+42.0106), **carbamidomethyl C — variable** |
| Enzyme | unspecific, `num_enzyme_termini = 0` — immunopeptidome, no protease |
| Length / mass | **8-25 aa**, max peptide mass 4600 Da |
| Tolerance | **6 ppm precursor**, 20 ppm fragment |
| Annotation | metaPTCM `--ppm 20`, spectra read from `.raw` |

Variable rather than fixed carbamidomethyl is deliberate, not an oversight: the IP lysis buffer held only
0.2 mM IAA for protease inhibition, so cysteines are largely unmodified. The reproduction measures 1.2%
carbamidomethylated PSMs (17,737 of 1,458,522) against the paper's 1.2% HLA-I / 1.9% HLA-II.

**Modifications the reproduction does not model.** Phospho, both pyro-Glu forms, deamidation and
**cysteinylation** are all **off**, because the paper never modelled them. Cysteinylation is a real
difference from the superseded class-I ground truth, which *did* model it (along with both pyro-Glu forms),
and it is part of why the two searches do not agree perfectly on shared runs.

**How it compares to the deposit.** On the 90 runs present in both, the reproduction reports 1,337,695 PSMs
/ 226,128 peptides against the deposit's 572,332 / 123,450. It recovers **93.9%** of the deposited peptides
and adds **110,225** — a superset, not a different answer. Collapsing the isobaric I/L pair lifts recovery
to **94.1%**, and only 305 of the 7,547 "theirs-only" peptides are I/L twins. Since FDR, database,
modifications and tolerances were all matched, the residual difference is the engine, and it holds despite
two MaxQuant features we have no equivalent for: match between runs, and second peptides (`MULTI-SECPEP`,
~0.9% of their PSMs).

**Ground-truth extraction (this repo).** A single builder now serves both classes:
`experiments/immunopeptidomics/shared/PXD006939/build_gt.py` (Typer; commands `build` and `verify-offset`).

```bash
uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt build
```

**The reproduction's PSM table is passed through verbatim.** All **1,435,658 rows are kept**, and the output
was verified row-for-row identical to the source HDFs. Nothing is re-searched, re-scored, re-FDR'd,
deduplicated or length-filtered by us. The only values the builder adds are the `scan` offset below, the
per-sample genotype columns copied out of `samples.csv`, and `nAA`.

**There is no class length filter on the ground truth.** Both classes span **8-25 aa**, exactly as searched.
Restricting to the canonical class-I ligand window (8-11 aa) is an *analysis* choice belonging to whichever
figure makes it — `MIN_LEN` / `MAX_LEN` in the per-class path modules carry that window — and is no longer a
property of the ground truth. The old class-II `>= 9 aa` floor is likewise gone.

**Spectrum index convention.** The reproduction's `spec_idx` is one **less** than the `scan` our predictions
are keyed on, so the builder writes **`scan = spec_idx + 1`**. That offset is measured, not assumed: joined
against the previous ground truth over the runs shared with it, in both classes, `+1` reaches **98.6-99.3%**
per-run peptide agreement while offsets `0` and `-1` reach **1.7-5.6%**. The residual ~1% at `+1` is genuine
engine and modification-set disagreement between the two searches (the unmodelled mods above), not
misalignment. Re-run the check with:

```bash
uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt verify-offset \
    --previous $IMMUNO/pxd6939_hla1_bench/pxd6939_hla1_gt_msfragger_rerun.parquet --hla-class I
```

The class label (`HLApI` / `HLApII`) comes from `samples.csv` (`hla_class`, sourced from Nature Suppl. Table
S8) rather than from string-matching the raw filename, and the class-I typing is cross-checked against Chong
2018 supplemental Table S1 — **45/45 agree, 0 differ**. Table S1 quirks are preserved verbatim in the source
(`RA957` printed as `B*39.01`, `CD165`'s second DQB1 as `DQB1:03:01`); the builder repairs them on read so
the emitted allele names are ones NetMHCpan accepts, without editing the provenance.

## 3. Dataset statistics (ground truth)

| | HLA-I | HLA-II | Combined |
|---|---|---|---|
| GT runs | 54 | 43 | 97 |
| Samples | 12 | 11 | 12 (11 paired) |
| **GT PSMs** (1% FDR, verbatim) | **957,626** | **478,032** | **1,435,658** |
| **Unique GT peptides** | **154,611** | **84,287** | — |
| Peptide length (median / range) | 9 / 8-25 | 15 / 8-25 | — |
| share within 8-11 aa | 94.5% | 3.4% | — |
| share within 12-25 aa | 5.5% | 96.6% | — |

The combined PSM count is exact — the two classes are disjoint run sets and together are the reproduction's
full 1,435,658 rows. Combined unique peptides are not summed, because the two classes share sequences.

The class-I total is **not** comparable to the superseded rerun's 711,177 PSMs / 141,506 peptides: that
number had the 8-11 window baked into the ground truth, and this one does not. Restricted to 8-11 aa for the
figures that want it, class I is **905,040 PSMs / 143,970 unique peptides** over the same 54 runs.

Raw MS2 totals and per-class identification rates are deliberately absent here. The previous values were
counted over the in-house 51/39-raw HDF set, which is not the reproduction's 54/43-run set, and no MS2 census
exists for the new run set — so there is no honest denominator to quote. §8 keeps its own measured
population, scoped to the runs it was actually measured on.

**Length distribution (GT PSMs)** — 8-25 aa in *both* classes now, since nothing is length-filtered:

- HLA-I: 8→64,760 · 9→618,090 · 10→149,710 · 11→72,480 · 12→18,557 · 13→9,283 · 14→5,913 · 15→5,797 ·
  16→4,715 · 17→3,534 · 18→2,002 · 19→1,100 · 20→748 · 21→388 · 22→234 · 23→177 · 24→91 · 25→47.
  9-mers are 64.5% of class-I PSMs (textbook class I); the 52,586 PSMs above 11 aa are precisely what the
  old length filter discarded.
- HLA-II: 8→1,068 · 9→7,421 · 10→2,998 · 11→5,000 · 12→15,006 · 13→39,754 · 14→73,966 · 15→93,835 ·
  16→84,838 · 17→60,431 · 18→35,378 · 19→20,850 · 20→13,202 · 21→8,947 · 22→5,805 · 23→4,256 · 24→3,345 ·
  25→1,932 — nested 12-25mers around a 9-mer core, 96.6% at 12 aa or longer, matching the paper's "mainly
  12-19 mer, average 15".

The class split is not redundant: class I is short, anchored 8-11mers; class II is long, ragged, no
terminal cleavage motif. The HLA-I fraction is the cleaner class-I set than the in-house A375 data
(A375's 3 ms gradient carries genuine tryptic contamination; here the only "tryptic-looking" C-termini
are the benign K/R F-pocket anchors of a few A3-supertype / B alleles).

## 4. Per-sample breakdown

### HLA-I (GT runs · GT PSMs · unique peptides · HLA-A/B/C genotype)

| Sample | Runs | PSMs | Unique | HLA-A / B / C |
|---|---|---|---|---|
| 3830-NJF | 3 | 43,524 | 16,139 | A\*02:01; A\*03:01; B\*07:02; C\*07:02 |
| 3849-BR | 2 | 46,934 | 20,289 | A\*01:01; A\*31:01; B\*38:01; B\*44:02; C\*05:01; C\*12:03 |
| 3865-DM | 1 | 20,194 | 14,672 | A\*01:01; A\*03:01; B\*35:01; B\*57:01; C\*04:01; C\*06:02 |
| 3912-BAM | 1 | 20,457 | 16,015 | A\*01:01; A\*29:06; B\*08:01; B\*15:01; C\*03:04; C\*07:01 |
| CD165 | 15 | 186,400 | 26,853 | A\*02:05; A\*24:02; B\*15:01; B\*50:01; C\*03:03; C\*06:02 |
| CM647 | 3 | 71,637 | 23,106 | A\*01:01; A\*24:02; B\*13:02; B\*39:06; C\*06:02; C\*12:03 |
| JY | 6 | 97,590 | 19,932 | A\*02:01; B\*07:02; C\*07:02 |
| PD42 | 3 | 59,533 | 19,948 | A\*02:06; A\*24:02; B\*07:02; B\*55:01; C\*01:02; C\*07:02 |
| RA957 | 6 | 153,061 | 25,674 | A\*02:20; A\*68:01; B\*35:03; B\*39:01; C\*04:01; C\*07:02 |
| TIL1 | 3 | 60,517 | 18,502 | A\*02:01; B\*18:01; B\*38:01; C\*05:01 |
| TIL3 | 3 | 67,843 | 22,319 | A\*01:01; A\*23:01; B\*07:02; B\*15:01; C\*12:03; C\*14:02 |
| UWB1289 | 8 | 129,936 | 21,817 | A\*03:01; A\*68:01; B\*07:02; C\*03:32; C\*07:02 |

`CD165` (15 runs, the 10M/30M/50M/70M loading series) and `UWB1289` (8 runs, ctrl and IFN-γ) dominate the
class-I PSM count on run depth, not on ligandome complexity — their unique-peptide counts are ordinary.

### HLA-II (GT runs · GT PSMs · unique peptides · DRB1 genotype)

DRB1 is used for binder validation (dominant in B-cell ligandomes; the deposit has no DQA1, so DQ pairing
is incomplete). DQB1 is listed in §5 for completeness.

| Sample | Runs | PSMs | Unique | DRB1 |
|---|---|---|---|---|
| 3830-NJF | 3 | 34,648 | 11,006 | DRB1\*04:04; DRB1\*11:01 |
| 3849-BR | 2 | 22,220 | 9,170 | DRB1\*11:04 |
| 3865-DM | 1 | 10,757 | 6,914 | DRB1\*01:01; DRB1\*07:01 |
| 3912-BAM | 1 | 10,051 | 6,825 | DRB1\*03:01; DRB1\*04:01 |
| CD165 | 15 | 131,396 | 16,678 | DRB1\*11:01 |
| CM647 | 3 | 40,071 | 12,365 | DRB1\*07:01; DRB1\*16:01 |
| JY | 6 | 71,520 | 14,471 | DRB1\*04:04; DRB1\*13:01 |
| PD42 | 3 | 43,236 | 12,435 | DRB1\*01:02; DRB1\*15:01 |
| RA957 | 3 | 46,655 | 13,304 | DRB1\*04:01; DRB1\*08:01 |
| TIL1 | 3 | 33,242 | 9,505 | DRB1\*01:01; DRB1\*04:08 |
| TIL3 | 3 | 34,236 | 9,857 | DRB1\*12:01; DRB1\*15:01 |

`UWB1289` has no HLA-II row: it is an ovarian carcinoma line, not a B-cell line, and the deposit carries no
class-II typing or HLA-II fraction for it.

Samples are mono- or bi-allelic per locus (2× A/B/C for class I; 1–2 DRB1 for class II), so class-I binder
scoring uses **best %Rank over the sample's A/B/C alleles**, and class-II is **DR best-rank**.

## 5. Allele inventory (allele → number of samples carrying it)

### HLA class I

- **HLA-A** (11 unique): A\*01:01 (5), A\*02:01 (3), A\*02:05 (1), A\*02:06 (1), A\*02:20 (1), A\*03:01 (3), A\*23:01 (1), A\*24:02 (3), A\*29:06 (1), A\*31:01 (1), A\*68:01 (2)
- **HLA-B** (14 unique): B\*07:02 (5), B\*08:01 (1), B\*13:02 (1), B\*15:01 (3), B\*18:01 (1), B\*35:01 (1), B\*35:03 (1), B\*38:01 (2), B\*39:01 (1), B\*39:06 (1), B\*44:02 (1), B\*50:01 (1), B\*55:01 (1), B\*57:01 (1)
- **HLA-C** (11 unique): C\*01:02 (1), C\*03:03 (1), C\*03:04 (1), C\*03:32 (1), C\*04:01 (2), C\*05:01 (2), C\*06:02 (3), C\*07:01 (1), C\*07:02 (5), C\*12:03 (3), C\*14:02 (1)

**36 unique class-I alleles** (11 A + 14 B + 11 C) over **12 samples**. `C*03:32` is the new one, carried by
`UWB1289`; the per-allele class-I array in `hla_1/alleles_pxd6939_hla1.txt` therefore runs 1-36.

### HLA class II

- **DRB1** (14 unique): DRB1\*01:01 (2), DRB1\*01:02 (1), DRB1\*03:01 (1), DRB1\*04:01 (2), DRB1\*04:04 (2), DRB1\*04:08 (1), DRB1\*07:01 (2), DRB1\*08:01 (1), DRB1\*11:01 (2), DRB1\*11:04 (1), DRB1\*12:01 (1), DRB1\*13:01 (1), DRB1\*15:01 (2), DRB1\*16:01 (1)
- **DQB1** (10 unique, reference only, read from `samples.csv`): DQB1\*02:01 (1), DQB1\*02:02 (1), DQB1\*03:01 (6), DQB1\*03:02 (2), DQB1\*03:03 (1), DQB1\*04:02 (1), DQB1\*05 (1), DQB1\*05:01 (2), DQB1\*05:02 (2), DQB1\*06 (1)

The DRB1 allele count is unchanged at 14 — `UWB1289` adds class-I alleles only. `JY` contributes no DQB1: its
DQ columns in Table S1 hold DQA1 and DPB1 entries, and `PD42`'s are 2-digit only (`DQB1*05`, `DQB1*06`).

## 6. Per-allele NetMHC binder rate

> **Stale basis.** The tables in this section were computed on the superseded in-house rerun ground truth.
> Regeneration against the new GT is running; class I now carries **36** alleles (`C*03:32`, `UWB1289`), not
> 35, and both the sample counts and the peptide / PSM denominators will move. Numbers are left exactly as
> measured until those jobs land.

Because samples are multi-allelic (3–6 class-I alleles; 1–2 DRB1), a GT peptide cannot be attributed to a
single allele from metadata. Instead, for each allele we report the fraction of GT peptides observed in
samples carrying that allele that **NetMHC predicts as binders to that allele** — class I via NetMHCpan-4.2
(%Rank_EL ≤ 2), class II via NetMHCIIpan-4.3 (%Rank_EL ≤ 5). Values sit well below 100% because each allele
explains only its share of a multi-allelic sample's ligandome; `unique peptides` / `PSMs` are the totals
from carrying samples (overlapping across co-expressed alleles). Data:
`pxd6939_hla1_bench/binder_by_allele_hla1.tsv`, `pxd6939_bench/binder_by_allele_hla2.tsv`
(`shared/binder_by_allele.py`).

### Class I (NetMHCpan-4.2, %Rank_EL ≤ 2)

**HLA-A**

| Allele | #samples | Unique peptides | PSMs | %binders |
|---|---|---|---|---|
| A\*01:01 | 5 | 77,744 | 220,891 | 17.2% |
| A\*02:01 | 3 | 41,199 | 163,843 | 24.9% |
| A\*02:05 | 1 | 25,629 | 122,295 | 31.2% |
| A\*02:06 | 1 | 19,657 | 59,827 | 25.0% |
| A\*02:20 | 1 | 23,956 | 144,321 | 14.3% |
| A\*03:01 | 2 | 26,998 | 65,971 | 27.6% |
| A\*23:01 | 1 | 21,647 | 66,455 | 21.3% |
| A\*24:02 | 3 | 59,138 | 250,877 | 14.7% |
| A\*29:06 | 1 | 15,574 | 20,324 | 43.2% |
| A\*31:01 | 1 | 19,406 | 45,742 | 31.0% |
| A\*68:01 | 1 | 23,956 | 144,321 | 36.8% |

**HLA-B**

| Allele | #samples | Unique peptides | PSMs | %binders |
|---|---|---|---|---|
| B\*07:02 | 4 | 51,920 | 227,084 | 39.9% |
| B\*08:01 | 1 | 15,574 | 20,324 | 41.2% |
| B\*13:02 | 1 | 21,883 | 68,755 | 40.3% |
| B\*15:01 | 3 | 49,277 | 209,074 | 39.4% |
| B\*18:01 | 1 | 18,890 | 63,041 | 26.5% |
| B\*35:01 | 1 | 13,985 | 19,615 | 34.9% |
| B\*35:03 | 1 | 23,956 | 144,321 | 19.9% |
| B\*38:01 | 2 | 33,987 | 108,783 | 32.5% |
| B\*39:01 | 1 | 23,956 | 144,321 | 41.2% |
| B\*39:06 | 1 | 21,883 | 68,755 | 38.7% |
| B\*44:02 | 1 | 19,406 | 45,742 | 26.7% |
| B\*50:01 | 1 | 25,629 | 122,295 | 22.9% |
| B\*55:01 | 1 | 19,657 | 59,827 | 53.9% |
| B\*57:01 | 1 | 13,985 | 19,615 | 31.4% |

**HLA-C**

| Allele | #samples | Unique peptides | PSMs | %binders |
|---|---|---|---|---|
| C\*01:02 | 1 | 19,657 | 59,827 | 30.1% |
| C\*03:03 | 1 | 25,629 | 122,295 | 24.2% |
| C\*03:04 | 1 | 15,574 | 20,324 | 26.3% |
| C\*04:01 | 2 | 36,954 | 163,936 | 27.9% |
| C\*05:01 | 2 | 33,987 | 108,783 | 26.0% |
| C\*06:02 | 3 | 55,581 | 210,665 | 28.5% |
| C\*07:01 | 1 | 15,574 | 20,324 | 45.2% |
| C\*07:02 | 4 | 59,083 | 304,950 | 23.2% |
| C\*12:03 | 3 | 57,395 | 180,952 | 20.2% |
| C\*14:02 | 1 | 21,647 | 66,455 | 31.8% |

### Class II (NetMHCIIpan-4.3, %Rank_EL ≤ 5)

| Allele | #samples | Unique peptides | PSMs | %binders |
|---|---|---|---|---|
| DRB1\*01:01 | 2 | 14,701 | 45,453 | 44.5% |
| DRB1\*01:02 | 1 | 11,658 | 42,354 | 44.3% |
| DRB1\*03:01 | 1 | 6,601 | 10,069 | 47.2% |
| DRB1\*04:01 | 2 | 17,391 | 53,165 | 35.2% |
| DRB1\*04:04 | 2 | 19,646 | 76,713 | 33.9% |
| DRB1\*04:08 | 1 | 9,393 | 34,311 | 52.0% |
| DRB1\*07:01 | 2 | 17,492 | 49,995 | 30.7% |
| DRB1\*08:01 | 1 | 12,223 | 43,096 | 57.1% |
| DRB1\*11:01 | 2 | 25,611 | 169,741 | 47.1% |
| DRB1\*11:04 | 1 | 7,273 | 11,728 | 71.1% |
| DRB1\*12:01 | 1 | 9,453 | 34,001 | 16.9% |
| DRB1\*13:01 | 1 | 10,481 | 36,884 | 35.4% |
| DRB1\*15:01 | 2 | 19,291 | 76,355 | 27.9% |
| DRB1\*16:01 | 1 | 11,743 | 38,853 | 33.3% |

The lone fully mono-allelic sample (3849-BR = DRB1\*11:04) tops out at 71.1% — as expected when a single
allele explains the whole ligandome; multi-allelic DRB1s sit lower as their peptides split with the
co-expressed allele (and the DQ pair, not scored here).

## 7. Length-resolved figures

> **Stale basis.** The `298,140`-pair membership count below was measured on the superseded ground truth over
> 35 class-I alleles. Class I now carries **36** (`C*03:32`, `UWB1289`) and the new GT spans 8-25 aa
> unfiltered, so the membership count is being regenerated; the number is left as measured.

Both panel figures put a pale bar behind the metric lines showing the labelled-spectrum population of each
length bin, so a swing on a bin holding a few hundred spectra cannot be mistaken for one that matters (in
class I the 9mers are ~75% of the data).

| Figure | Script | Content |
|---|---|---|
| `pxd6939_hla1_length_recall` | `hla_1/make_pxd6939_hla1_length_recall.py` | recall / precision per exact length (8-11) / search recovery / B\*15:01 and best-powered HLA-B motif mirrors / confidence-matched search-recovery and beyond-search yield curves |
| `pxd6939_hla2_length_recall` | `hla_2/make_pxd6939_length_recall.py` | recall / precision per length bin / search recovery / top two DRB1 predicted binding-register mirrors, marked as open-ended / confidence-matched search-recovery and beyond-search yield curves |
| `pxd6939_hla1_allele_length_{recall,precision}` | `hla_1/make_pxd6939_hla1_allele_length_recall.py` | the same metric, one facet per allele |
| `pxd6939_hla1_motif_mirror_all` | `hla_1/make_pxd6939_hla1_motif_mirror.py` | search-recovered motif (up) vs de novo (down) on the same PSMs, all 36 alleles; the summary row shows the best-powered A, B, and C allele |
| `pxd6939_hla2_motif_mirror_all` | `hla_2/make_pxd6939_hla2_motif_mirror.py` | the same comparison over NetMHCIIpan's predicted 9-mer binding register, with open-groove flank markings, for all 14 typed DRB1 alleles; the summary row shows the three best-powered alleles |

**Per-allele facets.** Peptides are attributed to alleles the same way as the binder-rate table above: to
*every* allele they are predicted to bind (`%Rank_EL ≤ 2`) among the alleles of the samples they were
observed in. Facets therefore overlap and do not sum to the dataset. Attribution is defined on the ground
truth, not on model output, so all models are scored against the same per-allele population.
`hla_1/materialize_hla1_gt_allele_binders.py` (array job `hla_1/hla1_gt_allele_binders.sbatch`, one task per
allele) persists the `(allele, peptide, rank_el)` membership to `pxd6939_hla1_bench/gt_allele_binders.parquet`
— 298,140 pairs over 35 alleles, reproducing the `%binders` column above to within 0.2%. The figure defaults
to 6 well-powered alleles (2 per locus); pass `--alleles` for more.

**Confidence-yield panel.** The last panel of each class row is documented in its own section below.

## 8. Confidence-matched search-space yield

The rightmost panel plots a full precision-yield curve across 101 target minimum precisions from 90.0%
through 100.0% in 0.1 percentage-point steps. At each target it selects the lowest AlphaNovo score
threshold whose cumulative exact agreement on held-out search PSMs attains that precision. The same
threshold is then applied to two deduplicated unique 8--25mer cohorts:

- held-out search peptides recovered exactly; and
- predictions on unidentified spectra that survive a complete-search scan and peptide veto and occur in
  the audited production FASTA additions.

If calibration cannot attain the complete grid, rendering fails rather than silently shortening the curve.

The x-axis is the target minimum exact precision and the y-axis is unique peptide yield. Actual empirical
precision, score threshold, calibration PSM counts, both yields, and all denominators are exported beside
each panel in its CSV. The candidate line measures potential search-space entries at the same calibrated
confidence as the recovered line; it does **not** infer candidate precision or claim new identifications.

FASTA membership comes from the 91 completed databases under
`immunopeptidomics/pxd006939_alphanovo_per_run_fasta`: 51 HLA-I and 40 HLA-II FASTAs, one for every raw
file. Each starts with the exact same 42,735-entry SwissProt-human-plus-isoforms and contaminants FASTA used
by the PXD006939 reproduction. `audit.json` verifies every run identity, input digest, output digest,
measurement setting, record count, and aggregate total before the panel loader accepts the bundle.

These are the databases actually built for searching, not a pooled re-estimate over the model-comparison
intersection. They retain all AlphaNovo scores (`score_filter: null`), regenerate `sequence_with_bags` from
each source HDF, and apply the production filter with anchor-bag and mass-equivalent matching enabled:
normalize I/L, reject noncanonical decoder output, deduplicate within the run, collapse substrings to their
longest representative, remove exact, anchor-bag, and mass-equivalent reference explanations, then append
the remaining candidates. Full fragment coverage is not required. No ground-truth or HLA-length filter is
applied during FASTA construction.

The curve deduplicates additions across all run-specific FASTAs before counting. The per-run audit totals
remain useful provenance; a sequence appended to two databases contributes two records to `Σ added` but
one sequence to the union consumed by the curve.

| Run-specific database set | Σ unique | Σ after substring collapse | Σ reference-explained | **Σ added to FASTA** | Unique addition union | Added/run min / median / max |
|---|---:|---:|---:|---:|---:|---:|
| HLA-I (51 databases) | 1,705,387 | 1,554,002 | 1,118,901 (72.0%) | **435,101 (28.0%)** | 318,711 | 1,476 / 8,688 / 18,488 |
| HLA-II (40 databases) | 855,173 | 584,671 | 382,890 (65.5%) | **201,781 (34.5%)** | 172,036 | 1,566 / 5,296 / 7,779 |

Across all 91 databases, 636,882 candidate records were appended and the output contains 4,525,767 records
including the repeated 42,735-entry reference prefix.

### Historical beyond-search analysis (not shown in Figure 2)

> **Stale basis.** Every funnel number in this subsection was measured on the superseded 31-raw in-house
> rerun ground truth, not on the current reproduction GT. They are retained as measured historical analysis.

A de novo model only adds something on spectra the search engine failed to identify. A peptide missing from
the ground truth but predicted on an *identified* spectrum is a sequencing error, which is why the eval
tables' `novel_peptides` column is not used here: unfiltered it spans ~20x across models and rewards whichever
model emits most (Modanovo leads it with 204k while having the worst recall).

The population, for the 31 searched raw files:

| | spectra |
|---|---|
| MS2 total | 1,799,468 |
| identified by MSFragger at 1% FDR (the GT) | 645,191 (35.9%) |
| **never identified** | **1,154,277 (64.1%)** |

A novel peptide must therefore (a) sit on an unidentified scan of a searched raw file, (b) be absent from the
entire GT peptide set, (c) be a real sequence — decoder tokens leak into the peptide string on exactly these
noisy spectra (`AAAA<MASK>`, `<UNK>GHVVLK`; 11.7% of AlphaNovo's novel predictions) and a `<UNK>` is not a
discovery — and (d) fall in the 8-11mer class-I window, so the yield and its predictor-validated subset are
counted over the same population.

Yield is swept over a score cutoff calibrated per model on the labelled spectra of the same runs: raw scores
are not comparable across models, so the x axis is the exact-match precision the cutoff buys. AlphaNovo, at
≥90% precision: **290,225 novel peptides, of which 151,908 are predicted binders** — more predicted ligands
than the 141,506 peptides the whole MSFragger search reported. Tightening to 95% leaves 160k, and to 98%
30k.

Binder rates put that in context (NetMHCpan-4.2 best `%Rank_EL` over the sample genotype; chance is ~11% at
`≤2` over six alleles):

| peptide set | peptides | `≤2` | `≤0.5` |
|---|---|---|---|
| GT (search engine) | 141,506 | 92.2% | 82.0% |
| AlphaNovo, identified spectra | 141,581 | 94.6% | — |
| AlphaNovo, novel on unidentified | 290,940 | 52.3% | 34.3% |

So the novel set is far above chance but clearly not as clean as the search output: about half of it is not
predicted to bind at all. The panel shows this as a shaded band (validated) inside the solid line (all novel),
never a single number.

### Reading the cross-model comparison

The gap between models in this panel comes from the score gate, not from raw sequencing volume, and saying it
the wrong way round is indefensible. Interim funnel on the 8 raw files CasaNovo had finished first (both models
offered the identical 290,833 unidentified spectra; supersede these with the full 31-raw numbers once the
campaign lands):

| stage | AlphaNovo | CasaNovo |
|---|---|---|
| spectra offered | 290,833 | 290,833 |
| attempted (non-empty prediction) | 290,833 (100%) | 227,729 (**78.3%**) |
| peptide absent from the GT set | 269,239 | 218,840 |
| a real sequence (no decoder tokens) | 231,088 (−14%) | 218,840 (−0%) |
| inside the 8-11mer window | 108,203 | 82,418 |
| **unique peptides, pre-gate** | **70,750** | **64,580** |
| unique peptides at ≥90% precision | 70,470 | 7,743 |
| unique peptides at ≥95% precision | 39,691 | 4,630 |

Three things follow, and all three belong in any claim built on this panel:

1. **Pre-gate the two models are within 10% of each other** (70,750 vs 64,580). The ~9x separation appears only
   after the cutoff: AlphaNovo's pooled precision is 92.6%, so a 90% gate keeps essentially all of its output,
   while CasaNovo's ~70% means reaching 90% costs it ~88% of its own. That is a real advantage — of
   **confidence calibration**, not of finding more peptides. Phrase it as the former.
2. **CasaNovo never attempts 21.7% of the spectra** (internal `min_peaks=20`, and unidentified spectra are
   sparse). Declining to sequence is not the same failure as sequencing wrongly, and AlphaNovo attempts all of
   them.
3. **The calibration is measured on the wrong population by necessity.** Precision is only measurable where the
   search succeeded, so every model's true precision on the harder unidentified residue sits below its nominal
   cutoff — and not necessarily by the same margin for each model. This is the objection to expect first.

Note the decoder-token filter cuts against us: it removes 14% of AlphaNovo's novel predictions and none of
CasaNovo's, which emits no `<UNK>`/`<MASK>`. Model settings are not a caveat here — every model ran at its
published defaults on both populations, the same as the labelled-set runs.

### Pipeline

| Step | Command | Output |
|---|---|---|
| 1. Unidentified MGFs | `hla_1/export_unidentified_mgf.sbatch` (array 1-31) | `mgf_unidentified/` (31 files, 1,154,277 spectra, 5.2 GB) |
| 2. External inference | `SET=unidentified bash hla_1/infer_external.sh` | `unid/{casanovo,instanovo,modanovo,primenovo}/` |
| 3. Adapt + re-stage | `--export=ALL,SET=unidentified hla_1/finalize_external.sbatch` | `predictions_<model>_unid/`, `novel_unidentified.parquet` |
| 4. NetMHCpan-EL | `hla_1/hla1_novel_binders.sbatch` (array 1-11) then `merge` | `novel_predictors.parquet` |
| 5. Other predictors | `hla_1/hla1_novel_predictors.sbatch` (array 1-11) | `novel_{np_ba,mixmhcpred,bigmhc,mhcnuggets}/` |
| 6. Assemble | `hla_1/hla1_novel_predictors_finalize.sbatch` | `novel_all.parquet` (7 predictors) |

Step 2 exists because the external models were run on `mgf_labeled/` and had **zero** coverage of the
unidentified spectra, so a cross-model comparison was impossible until they were re-run. Measured cost for the
1.15M spectra: Casanovo ~1.2 GPU-h, Modanovo ~2.5, π-PrimeNovo ~2.3, InstaNovo+ ~35 (its diffusion refinement
runs at ~33k spectra/GPU-h). RNovA (~35 GPU-h plus a six-step decoy pipeline that needed eight submissions on
the labelled set) is not in the driver; run `hla_2/rnova.sbatch` against `WORK=$BENCH/unid` if wanted. Outputs
land in `predictions_<model>_unid/`, never merged into `predictions_<model>/`, because those define the
labelled-set denominators of every committed eval.

### Input-coverage parity: the 20 unsearched raws

51 raw files were converted to HDF; only **31** have ground truth. AlphaNovo was run on all 51 directly from
the HDFs, the external models on the 31 searched ones, so their input coverage was 30% short of ours. The
second campaign closes that:

| Step | Command | Output |
|---|---|---|
| 1. MGFs (all spectra, no GT to exclude) | `hla_1/export_unsearched_mgf.sbatch` (array 1-20) | `mgf_unsearched/` (20 files, 783,792 spectra, 2.1 GB) |
| 2. External inference | `SET=unsearched bash hla_1/infer_external.sh` | `unsearched/{casanovo,instanovo,modanovo,primenovo}/` |
| 3. Adapt + count | `--export=ALL,SET=unsearched hla_1/finalize_external.sbatch` | `predictions_<model>_unsearched/` |

The 20 are the CD165 10M/30M/50M loading series, UWB1289 ctrl/IFN-γ, and the three JY LC1 runs. Cost ~28
GPU-h, 24 of it InstaNovo+.

**These raws can never enter a recall, precision or beyond-the-search number.** They have no ground truth, so
there is nothing to score against — and more subtly, the search never processed them, so nothing in them was
"missed" by it. `denovo_spectra.novel_on_unidentified` enforces this by restricting to GT raw files, and step 3
for this set therefore stops at adapt-and-count instead of chaining the novel-peptide pipeline. What the set is
good for: coverage parity (nobody can attribute a yield difference to AlphaNovo having seen 60% more runs), and
dataset-level totals over everything that was measured.

### Reference motif matrices

**Per-allele matrices are a class-I thing.** Class-I ligands are 8-11mers on a fixed register with one motif
per allele, and the per-allele figures (`pxd6939_hla1_allele_length_*`, the logo + binder-count grids) are
built on them. Class II is not broken up this way: its ligands are ragged 9-25mers sharing a 9-mer core, one
illustrative reference motif is enough, and the DR-only typing (no DQA1) means most of its alleles could not be
resolved to a molecule anyway.

| set | alleles | artifact | path |
|---|---|---|---|
| PXD006939 HLA-I | **35 / 35** | DTU `.mat`, one per allele | `logo_binder_pipeline/data/reference_generated/HLA-A0101.mat` … |
| A375 HLA-I | **6 / 6** | DTU `.mat`, one per allele | `logo_binder_pipeline/data/reference/` |
| HLA-II | n/a | MHC Motif Atlas eluted-ligand cores, read per figure | `data/mhc_classII_59alleles.zip` (59 alleles: 32 DRB1, 13 DQ pairs, 7 DP, DRB3/4/5) |

Class-I `.mat` files come from `hla_1/generate_reference_motifs.py` (NetMHCpan-scored random 9mers, top 1%,
Motif-Viewer style). Class II reads cores straight from the atlas bundle via `motifs.atlas_reference_cores` and
turns them into logo heights with `cores_to_heights` — no intermediate matrix file.

**A `.mat` is for scoring, not for display.** `build_logodds_pssm` folds L into I (`merge_il`, since mass spec
cannot separate the isobaric pair) and smooths with BLOSUM62 pseudocounts, which is what you want when
comparing against de novo peptides but is not a faithful picture of a published motif: the fold moves every L
to I, BLOSUM mixes near-neighbours like R/K, and per-position information drops. Draw reference logos from
observed frequencies (`cores_to_heights` for class II, `reference_information_matrix` for class I), which is
what the figure panels do.

### Predictor environments

All Python predictors live in one pixi manifest, `experiments/immunopeptidomics/envs/mhc_predictors/pixi.toml`,
with **one environment per predictor** — they cannot share a solve: MHCnuggets pins TensorFlow 2.15 which pins
Python 3.10, MHCflurry and BigMHC are on numpy 2.x/pandas 3.x, peptdeep on numpy 1.26/pandas 2.x.

| environment | python | pins |
|---|---|---|
| `mhcflurry` | 3.11 | mhcflurry 2.2.1, torch 2.12.1, numpy 2.4.6, pandas 3.0.3 |
| `mhcnuggets` | 3.10 | mhcnuggets 2.4.1, tensorflow 2.15.1, keras 2.15.0, numpy 1.26.4 |
| `peptdeep` | 3.11 | peptdeep 1.5.0, alphabase 1.9.0, torch 2.13.0, pydivsufsort 0.0.20 |
| `bigmhc` | 3.11 | torch 2.13.0, numpy 2.4.6, psutil (BigMHC itself is a source checkout) |

```bash
sbatch experiments/immunopeptidomics/envs/mhc_predictors/install.sbatch   # solve + install + fetch weights
pixi run --manifest-path .../pixi.toml -e mhcnuggets python .../add_mhcnuggets.py <sample> <out_dir> <base> <gt>
```

The versions are exactly what the previous ad-hoc venvs (`$IMMUNO/{mhcflurry,mhcnuggets,peptdeep,bigmhc}_env/`)
were running, and the migration was checked by scoring the same 200 JY novel peptides both ways: **peptdeep,
MHCflurry, MHCnuggets and BigMHC all agree to 0.0 absolute difference**. Two dependencies had to be pinned
explicitly because a plain solve omits them — `pydivsufsort` (alphabase declares it only in an extra but imports
it) and `pyarrow` (nothing else pulls a parquet engine, so every table read would fail).

`shared/predictor_envs.py` is the single place that knows how to reach a predictor: `predictor_python(env)`
builds the pixi invocation, and the licence-gated installs that *cannot* be packaged — NetMHCpan-4.2,
NetMHCIIpan-4.3, MixMHCpred, and the BigMHC checkout — are constants there instead of being repeated in each
`add_*` script.

Predictor thresholds for step 6 follow `make_robustness_multi.py`: `np_rank`, `np_ba_rank`, `mf_pct`,
`mixmhcpred_rank` ≤ 2; `bigmhc_el` ≥ 0.5; `mhcnuggets_ic50` ≤ 500; `peptdeep_prob` ≥ 0.5.

`load_beyond` takes the unidentified-spectra frames and the labelled-set frames as **separate** arguments. The
cutoff can only be calibrated on the labelled set, so calibrating on the unidentified frame produces an empty
join, an infinite cutoff and a silent zero yield — for every model whose two populations live in different
directories, which is all of them except AlphaNovo. `_score_thresholds` now raises rather than returning
infinity, because the failure mode was a plausible-looking "the competition adds nothing" panel.

One caveat stood on this whole section as it was measured: the rerun GT kept only 8-11mers, so a spectrum the
search had identified as a *longer* peptide was absent from that GT and is counted here as unidentified,
which makes the yield an upper bound to that extent. The current ground truth removes the cause — it spans
8-25 aa unfiltered — but the numbers above predate it, so the bound still applies to them.

## 9. Paths & provenance

| What | Path |
|---|---|
| Raw / mzML / all-MS2 HDF | `$IMMUNO/PXD006939/` |
| **GT source** (read-only, another group's) | `/fs/pool/pool-mann-projects/Lebedev/immunopeptidomics/benchmarking/` — 97 metaPTCM speclib HDFs + `samples.csv` |
| File→class→allele map | `experiments/immunopeptidomics/shared/PXD006939/{file_mappings_exist,hla_file_to_allele_mapping}.json` |
| HLA-II bench | `$IMMUNO/pxd6939_bench/` (GT `pxd6939_gt.parquet`) |
| HLA-I bench | `$IMMUNO/pxd6939_hla1_bench/` (GT `pxd6939_hla1_gt.parquet`) |
| GT builder (both classes) | `shared/PXD006939/build_gt.py` (`build`, `verify-offset`) |
| Superseded GT (reference only) | `$IMMUNO/pxd6939_hla1_bench/pxd6939_hla1_gt_msfragger_rerun.parquet` (34 runs, 711,177 PSMs), `$IMMUNO/pxd6939_bench/pxd6939_gt_msfragger_rerun.parquet` (39 runs, 432,179 PSMs) — the in-house MSFragger rerun out of `$IMMUNO/PXD006939/msfragger_search/`, preserved for offset verification and diffing; nothing in the pipeline reads them |
| Per-allele GT binders | `$IMMUNO/pxd6939_hla1_bench/gt_allele_binders.parquet` (`hla_1/materialize_hla1_gt_allele_binders.py`) |
| Novel-peptide tables | `$IMMUNO/pxd6939_hla1_bench/{novel_unidentified,novel_predictors,novel_all}.parquet` (`hla_1/materialize_hla1_novel_binders.py`) |
| Unidentified-spectra MGFs / predictions | `$IMMUNO/pxd6939_hla1_bench/{mgf_unidentified,unid,predictions_*_unid}/` (`hla_1/infer_external.sh`, `SET=unidentified`) |
| Unsearched-raw MGFs / predictions | `$IMMUNO/pxd6939_hla1_bench/{mgf_unsearched,unsearched,predictions_*_unsearched}/` (same driver, `SET=unsearched`) |

`$IMMUNO = /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics`. Binder validation uses licensed
NetMHCpan-4.2 (class I) and NetMHCIIpan-4.3 (class II), installed separately.
