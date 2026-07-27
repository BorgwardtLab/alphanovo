# PXD006939 — dataset, search, and per-allele breakdown

The primary immunopeptidomics benchmark. This is the dataset InstaNovo used; unlike InstaNovo (which
treated it as one combined "HLA peptides" set), we split it by **HLA class** and benchmark each class
separately, per allele, against a re-run search ground truth.

## 1. Source

| | |
|---|---|
| Accession | [PXD006939](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD006939) |
| Publication | Chong & Bassani-Sternberg 2018, *Mol. Cell. Proteomics* ([S153594762032260X](https://www.sciencedirect.com/science/article/pii/S153594762032260X)) |
| Assay | IFN-γ–treated HLA ligandome, **sequential immunoaffinity** (HLA-I pull-down, then HLA-II on the flow-through) |
| Instrument | Thermo Q-Exactive HF (Orbitrap) |
| Samples | 11 cell lines / tissues, each with paired HLA-I and HLA-II fractions |
| Class | **dual-class (I + II)** — every sample has both an `HLApI` and an `HLApII` raw set |

The 11 samples: `3830-NJF`, `3849-BR`, `3865-DM`, `3912-BAM`, `CD165`, `CM647`, `JY`, `PD42`, `RA957`,
`TIL1`, `TIL3`.

## 2. How it was searched

The deposited search was not trusted, so the spectra were **re-searched in-house** (FragPipe 23.1,
MSFragger, HLA workflow). We consume the resulting per-run pepXML; the class label (`HLApI`/`HLApII`)
comes from the raw filename (the two immunoaffinity fractions).

**MSFragger / FragPipe configuration** (`$IMMUNO/PXD006939/msfragger_search/fragger.params`,
`fragpipe.workflow`):

| Setting | Value |
|---|---|
| Engine | FragPipe 23.1 · MSFragger · MSBooster v1.2.31 · Percolator |
| Database | Human UP000005640 (reviewed, 2023-01-31) + contaminants + `rev_` decoys |
| Enzyme | **nonspecific** (`num_enzyme_termini = 0`) — immunopeptidome, no protease |
| In-silico digest | length **7–25**, mass 200–5000 Da |
| Precursor tolerance | ±20 ppm search window; 15 ppm true tolerance; `calibrate_mass = 2` |
| Fragment tolerance | 20 ppm; `deisotope = 1`; `isotope_error = 0/1` |
| Fixed mod | Carbamidomethyl C (+57.02146) |
| Variable mods (≤3/pep) | Oxidation M (+15.9949), N-term acetyl (+42.0106), pyro-Glu from Q (−17.0265), pyro-Glu from E (−18.0106), cysteinylation C (+119.0041), N-term Met clip |
| Rescoring / FDR | MSBooster (DL RT+spectra) → Percolator (`--post-processing-tdc`) → **1% PSM FDR**, target-only |

**Ground-truth extraction (this repo).** `experiments/immunopeptidomics/hla_2/build_pxd6939_gt.py`
(class II) and `experiments/immunopeptidomics/hla_1/build_pxd6939_hla1_gt.py` (class I) read the 1%-FDR
pepXML, drop decoys, join on `scan_num` (HDF `spec_idx = scan_num − 1`), tag each PSM with the sample's
genotype, and apply a class length filter:

- **HLA-I GT:** peptides **8–11 aa** (canonical class-I ligands; the nonspecific search also returns
  longer non-ligands that are excluded).
- **HLA-II GT:** peptides **≥9 aa** (open groove, ragged 9–25mers).

## 3. Dataset statistics (ground truth)

| | HLA-I | HLA-II | Combined |
|---|---|---|---|
| Raw files (mapped, on cluster) | 51 | 39 | 90 |
| Runs contributing GT PSMs | 34 | 39 | — |
| Samples | 11 | 11 | 11 (paired) |
| **Total raw MS2 spectra** | **2,583,260** | **1,136,950** | **3,720,210** |
| **GT PSMs** (1% FDR) | **711,177** | **432,179** | **1,143,356** |
| **PSM identification rate** | **27.5%** | **38.0%** | 30.7% |
| **Unique GT peptides** | **141,506** | **78,460** | ~219,966 |
| Peptide length (median / range) | 9 / 8–11 | 16 / 9–25 | — |

Total raw MS2 counted from the built HDF spectral libraries (all MS2 scans exported from the raws, before
search); GT PSMs are the 1%-FDR identified subset. The lower class-I ID rate is expected — the class-I
fraction has ~2.3× more acquired MS2 but the immunoaffinity yield and short-peptide identifiability differ.

**Length distribution (GT PSMs)**

- HLA-I: 8→62,710 · 9→485,560 · 10→109,436 · 11→53,471 (dominant 9-mer, textbook class-I).
- HLA-II: 9→7,036 · 10→2,778 · 11→4,522 · 12→13,183 · 13–15→183,530 · 16–20→194,178 · 21–25→26,952
  (nested 13–25mers around a 9-mer core).

The class split is not redundant: class I is short, anchored 8–11mers; class II is long, ragged, no
terminal cleavage motif. The HLA-I fraction is the cleaner class-I set than the in-house A375 data
(A375's 3 ms gradient carries genuine tryptic contamination; here the only "tryptic-looking" C-termini
are the benign K/R F-pocket anchors of a few A3-supertype / B alleles).

## 4. Per-sample breakdown

### HLA-I (GT PSMs · unique peptides · HLA-A/B/C genotype)

| Sample | PSMs | Unique | HLA-A / B / C |
|---|---|---|---|
| 3830-NJF | 46,356 | 16,304 | A\*02:01; A\*03:01; B\*07:02; C\*07:02 |
| 3849-BR | 45,742 | 19,406 | A\*01:01; A\*31:01; B\*38:01; B\*44:02; C\*05:01; C\*12:03 |
| 3865-DM | 19,615 | 13,985 | A\*01:01; A\*03:01; B\*35:01; B\*57:01; C\*04:01; C\*06:02 |
| 3912-BAM | 20,324 | 15,574 | A\*01:01; A\*29:06; B\*08:01; B\*15:01; C\*03:04; C\*07:01 |
| CD165 | 122,295 | 25,629 | A\*02:05; A\*24:02; B\*15:01; B\*50:01; C\*03:03; C\*06:02 |
| CM647 | 68,755 | 21,883 | A\*01:01; A\*24:02; B\*13:02; B\*39:06; C\*06:02; C\*12:03 |
| JY | 54,446 | 16,492 | A\*02:01; B\*07:02; C\*07:02 |
| PD42 | 59,827 | 19,657 | A\*02:06; A\*24:02; B\*07:02; B\*55:01; C\*01:02; C\*07:02 |
| RA957 | 144,321 | 23,956 | A\*02:20; A\*68:01; B\*35:03; B\*39:01; C\*04:01; C\*07:02 |
| TIL1 | 63,041 | 18,890 | A\*02:01; B\*18:01; B\*38:01; C\*05:01 |
| TIL3 | 66,455 | 21,647 | A\*01:01; A\*23:01; B\*07:02; B\*15:01; C\*12:03; C\*14:02 |

### HLA-II (GT PSMs · unique peptides · DRB1 genotype)

DRB1 is used for binder validation (dominant in B-cell ligandomes; the deposit has no DQA1, so DQ pairing
is incomplete). DQB1 is listed in §5 for completeness.

| Sample | PSMs | Unique | DRB1 |
|---|---|---|---|
| 3830-NJF | 39,829 | 11,239 | DRB1\*04:04; DRB1\*11:01 |
| 3849-BR | 11,728 | 7,273 | DRB1\*11:04 |
| 3865-DM | 11,142 | 6,890 | DRB1\*01:01; DRB1\*07:01 |
| 3912-BAM | 10,069 | 6,601 | DRB1\*03:01; DRB1\*04:01 |
| CD165 | 129,912 | 16,612 | DRB1\*11:01 |
| CM647 | 38,853 | 11,743 | DRB1\*07:01; DRB1\*16:01 |
| JY | 36,884 | 10,481 | DRB1\*04:04; DRB1\*13:01 |
| PD42 | 42,354 | 11,658 | DRB1\*01:02; DRB1\*15:01 |
| RA957 | 43,096 | 12,223 | DRB1\*04:01; DRB1\*08:01 |
| TIL1 | 34,311 | 9,393 | DRB1\*01:01; DRB1\*04:08 |
| TIL3 | 34,001 | 9,453 | DRB1\*12:01; DRB1\*15:01 |

Samples are mono- or bi-allelic per locus (2× A/B/C for class I; 1–2 DRB1 for class II), so class-I binder
scoring uses **best %Rank over the sample's A/B/C alleles**, and class-II is **DR best-rank**.

## 5. Allele inventory (allele → number of samples carrying it)

### HLA class I

- **HLA-A** (11 unique): A\*01:01 (5), A\*02:01 (5), A\*02:05 (1), A\*02:06 (1), A\*02:20 (1), A\*03:01 (2), A\*23:01 (1), A\*24:02 (3), A\*29:06 (1), A\*31:01 (1), A\*68:01 (1)
- **HLA-B** (14 unique): B\*07:02 (6), B\*08:01 (1), B\*13:02 (1), B\*15:01 (3), B\*18:01 (1), B\*35:01 (1), B\*35:03 (1), B\*38:01 (2), B\*39:01 (1), B\*39:06 (1), B\*44:02 (1), B\*50:01 (1), B\*55:01 (1), B\*57:01 (1)
- **HLA-C** (10 unique): C\*01:02 (1), C\*03:03 (1), C\*03:04 (1), C\*04:01 (2), C\*05:01 (3), C\*06:02 (3), C\*07:01 (1), C\*07:02 (6), C\*12:03 (3), C\*14:02 (1)

**35 unique class-I alleles** (11 A + 14 B + 10 C).

### HLA class II

- **DRB1** (14 unique): DRB1\*01:01 (2), DRB1\*01:02 (1), DRB1\*03:01 (1), DRB1\*04:01 (2), DRB1\*04:04 (2), DRB1\*04:08 (1), DRB1\*07:01 (2), DRB1\*08:01 (1), DRB1\*11:01 (3), DRB1\*11:04 (2), DRB1\*12:01 (1), DRB1\*13:01 (1), DRB1\*15:01 (2), DRB1\*16:01 (1)
- **DQB1** (10 unique, reference only): DQB1\*02:01 (1), DQB1\*02:02 (1), DQB1\*03:01 (8), DQB1\*03:02 (2), DQB1\*03:03 (1), DQB1\*04:02 (1), DQB1\*05 (1), DQB1\*05:01 (2), DQB1\*05:02 (2), DQB1\*06 (1)

## 6. Per-allele NetMHC binder rate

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

## 7. Paths & provenance

| What | Path |
|---|---|
| Raw + search | `$IMMUNO/PXD006939/` (search: `PXD006939/msfragger_search/`) |
| File→class→allele map | `experiments/immunopeptidomics/shared/PXD006939/{file_mappings_exist,hla_file_to_allele_mapping}.json` |
| HLA-II bench | `$IMMUNO/pxd6939_bench/` (GT `pxd6939_gt.parquet`) |
| HLA-I bench | `$IMMUNO/pxd6939_hla1_bench/` (GT `pxd6939_hla1_gt.parquet`) |
| GT builders | `hla_2/build_pxd6939_gt.py` (II), `hla_1/build_pxd6939_hla1_gt.py` (I) |

`$IMMUNO = /fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics`. Binder validation uses licensed
NetMHCpan-4.2 (class I) and NetMHCIIpan-4.3 (class II), installed separately.
