# IFN-γ immunopeptidome — AlphaNovo intensity & coverage findings

Reusable conclusions from the HumanP1/DARK IFN-γ analysis. Each block = **the question it answers** → numbers → caveat.

## Context

- **AlphaNovo predictions**: de-novo, on **DDA** runs. `…/Lebedev/dark/HumanP1/benchmark/predictions/*_predictions.csv` (96 files, ~6M beam-0 spectra). Per-spectrum `score` (range −0.69…1.0; "high-conf" = raw `score>0.9`, top ~4%). Run **2026-06-30** (new model).
- **Search**: DIA-NN 2.2, non-enzymatic (HLA), **extended FASTA** = reference proteome + AlphaNovo peptides. `…/benchmark_ifng/search_HumanP1_DIA_ifng_diann/report.parquet` (1.33M precursor rows, 1% FDR).
- **Intensity** = `Precursor.Quantity` (MS2) / `Ms1.Area` (MS1) = integrated, normalized XIC peak **area** of identified precursors — **not TIC**. High % because peptide abundance is power-law: a few abundant peptides carry most of the summed area.
- **Origin** classes: reference = maps to ≥1 reference protein; AlphaNovo = maps to an `alphanovo_*` entry; shared = both; unannotated = detected but absent from the peptide report.
- **Old model** (Maria Wahle `pan_ext_all_plate1/`): DIA search **2025-12-17**. New model: **2026-06-30 / Jul-01-2026**.
- Matching is peptide-set, I/L-collapsed. Predictions (DDA) vs search (DIA) → no per-spectrum correspondence; "agree/covered" = peptide present in both.

## Immunopeptidome composition (pooled, sums to 100%)

**Q: How is the detected immunopeptidome split by peptide origin, and are AlphaNovo peptides abundant?**

| origin | % peptides | % spectra | % MS intensity |
|---|--:|--:|--:|
| Reference | 85.4 | 80.6 | 80.0 |
| Unannotated | 13.6 | 17.4 | 18.2 |
| AlphaNovo-specific | 0.72 | 1.39 | 0.81 |
| Shared | 0.26 | 0.59 | 1.06 |

AlphaNovo-specific = ~1.5% of detections but **0.5× the intensity-per-peptide** of reference → systematically **low-abundance** (novel, near-detection-limit). Unannotated is large (h5ad = old immunopeptidome vs new search mismatch). Figure: `ifngamma_origin_composition.png`.

## AlphaNovo predictions vs reference — intensity explained (DIA)

**Q: How much of the MS intensity do AlphaNovo's predictions explain vs reference, and how much is novel?**

MS2 (`Precursor.Quantity`):

| set | % intensity |
|---|--:|
| AN >0.9 | 82.3 |
| AN all | 83.7 |
| Reference | 85.0 |
| AN+Ref union | 99.5 |
| AN-only (not ref) | 14.5 |

MS1 (`Ms1.Area`): AN>0.9 78.0, AN all 79.9, Reference 83.3, union 99.4, AN-only 16.1.

AlphaNovo explains **~78–82%** of the intensity — nearly as much as the whole reference DB — and adds **~14–16% novel**. **Threshold-insensitive** (>0.9 ≈ all): high-confidence predictions already capture essentially all the intensity AN explains. Caveat: extended-DB search can mis-assign intensity to novel entries; treat 14–16% as an upper bound (validate via `Quantity.Quality`/`Q.Value`).

## Coverage of the DIA search by AN (by metric)

**Q: Does AlphaNovo cover the abundant peptides or the low-abundance long tail?**

| coverage of DIA | AN >0.9 | AN all |
|---|--:|--:|
| % peptides (unique) | 42.7 | 45.5 |
| % precursors (spectra) | 65.7 | 68.2 |
| % MS2 intensity | 82.3 | 83.7 |
| % MS1 intensity | 78.0 | 79.9 |

Gradient 45%→68%→82% = AN hits the **abundant, repeatedly-observed** peptides, misses the low-abundance tail. Not 100% because coverage is scored vs DIA IDs while AN predicted on DDA (peptides never fragmented in DDA / predicted wrong have no match).

## AN-only / Ref-only / Union (DIA, AN>0.9)

**Q: What does each explain uniquely, and together?**

| metric | AN-only | Ref-only | Union |
|---|--:|--:|--:|
| % peptides | 9.4 | 55.2 | 98.0 |
| % precursors | 15.4 | 33.6 | 99.2 |
| % MS2 intensity | 14.5 | 17.2 | 99.5 |
| % MS1 intensity | 16.1 | 21.4 | 99.4 |

Union <100% because a few precursors are neither AN>0.9 nor reference-mapped.

## Same split on DDA raw MS2

**Q: Does the DDA raw signal give the same picture as DIA?**

| (score>0.9) | % of total DDA MS2 | % of confident |
|---|--:|--:|
| ref-mapped | 8.5 | 73.5 |
| AN-only | 3.1 | 26.5 |
| confident total | 11.5 | 100 |

**Flipped vs DIA** (confident = 11.5% not 82%). DDA sums raw MS2 fragment intensity over *all* ~6M spectra (mostly low-quality → low-confidence predictions); DIA sums XIC areas of *identified* precursors only. Metric difference, not a model difference.

## Prediction ↔ search agreement (score>0.9)

**Q: How many high-confidence AlphaNovo predictions does the search confirm?**

236,389 unique high-conf peptides. vs independent `diann_search` (non-extended): **30,004 agree (12.7% of high-conf; 40.2% of that search's peptides)**. vs extended `benchmark_ifng`: 39,814 (16.8%). ~13–17% of confident predictions are confirmed; conversely ~40% of search IDs were independently predicted by AN.

## Why "shared" peptides exist

**Q: If AN peptides map to reference, why aren't they dropped?**

The extend step does **not** dedup; annotation is exact-substring vs the *whole* extended DB. AN entries are 6–34 aa (median 9) and can be **longer** than the identified peptide — e.g. `alphanovo_33593` = `AEAGITGTWIYQIGSTF`; the identified 9-mer `AEAGITGTW` is a substring of it **and** of reference streptavidin (contaminant). So "shared" = an identified peptide is a substring of both a reference protein and an AN entry (annotation-boundary effect; ~335 precursors). AN-specific (`has_ref` false) are genuinely absent from reference.

## Figures (in `figure_data/hla/figures/hla_1/a375/`)

- `ifngamma_origin_composition.png` — composition by origin (peptides/spectra/intensity).
- `ifngamma_twoway_{count,intensity}.png` — AlphaNovo-specific vs Reference-specific, ±IFN-γ.
- `ifngamma_hydrophobic_shift.png` (new model) / `ifngamma_hydrophobic_shift_oldmodel_2025-12.png` (old, Dec-2025). C-term hydrophobic ↑ under IFN-γ in both subsets.
- `ifngamma_venn_{overall,per_sample}.png` — Reference vs AlphaNovo.
