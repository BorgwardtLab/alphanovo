# De Novo-Augmented HLA Analysis: Follow-Up Opportunities

## 1. Current State

### 1.1 The Logo Plot Pipeline

The logo pipeline (`experiments/hla/`) generates per-allele HLA-I binding motif sequence logos from de novo peptide predictions and compares them quantitatively against reference motifs from the DTU MHCMotifViewer. It is a four-step modular pipeline:

1. **00_csv_to_fasta.py** -- Loads AlphaNovo prediction CSVs, applies an optional score threshold, deduplicates, and writes a FASTA file.
2. **01_filter_9mers.py** -- Strips modifications and special tokens, selects 9-mers, applies I/L normalization, deduplicates.
3. **02_predict_binding.py** -- Runs NetMHCpan 4.2 against a panel of HLA alleles (default: A375 genotype) and filters by EL %rank threshold (default 2.0).
4. **03_plot_logos.py** -- Groups binders by allele, builds information-content matrices via logomaker, and renders per-allele logo plots.
5. **04_compare_motifs.py** -- Compares observed position-frequency matrices against reference PSSMs using per-position Pearson correlation and Jensen-Shannon divergence, with IC-weighted aggregate metrics.

A comparison runner (`run_comparison.py`) orchestrates this pipeline across three de novo models (AlphaNovo, InstaNovo, PiPrimeNovo) at percentile-matched confidence thresholds, with optional bootstrapped confidence intervals. The comparison currently uses data from A375 melanoma cells at two injection times (3ms and 10ms).

**Key results** (10ms, AlphaNovo at top-5% confidence):
- HLA-A01:01: Pearson(IC) = 0.93, JSD(IC) = 0.20, n = 1,085 binders
- HLA-A02:01: Pearson(IC) = 0.91, JSD(IC) = 0.21, n = 1,287 binders
- HLA-B44:03: Pearson(IC) = 0.93, JSD(IC) = 0.26, n = 1,403 binders
- Motif quality is comparable across all three de novo models at matched percentile thresholds.

### 1.2 Maria Wahle's Workflow

Maria Wahle's project (`/fs/pool/pool-mann-projects/Maria_Wahle/Projects/deNovo/`) represents a more comprehensive de novo-augmented immunopeptidomics workflow on the same A375 data. Her work includes:

**FASTA-augmented database search.** AlphaNovo de novo predictions are collapsed into pseudo-FASTA databases at multiple score thresholds (0.7, 0.8, 0.9). These collapsed FASTAs augment the UniProt human reference for re-search with MSFragger/FragPipe, yielding augmented peptide identifications. The augmented FASTAs have also been formatted in UniProt style for compatibility with DIA-NN. Results are in `DDA/researchDDA_alphanovo_FASTA/` with combined results across conditions (77K peptides in wide format, 462K rows in long format with per-sample intensities).

**De novo-derived binding peptide filtering.** The file `deNovo_filtered_binding_peptides.csv` (80K rows) contains peptides with binding predictions, protein mappings, sample intensities, gene annotations, and TYW2/WT genotype labels -- enabling differential analysis between genotypes.

**DIA-NN integration.** AlphaNovo collapsed FASTAs have been used as spectral library inputs for DIA-NN searches (`DDA/DIANN_alphnovo/`), producing combined identification reports across all runs.

**Quantification experiments.** Separate quantification runs exist at multiple score thresholds (07, 08, 09) for each condition (10ms CV40, 3ms, noF), enabling analysis of how de novo score thresholds affect downstream quantification.

**Narrow-window DIA.** A separate experiment (`narrow_window_DIA/`) applies AlphaNovo to narrow-window DIA data from A375 cells acquired with four different methods, plus standard DDA controls at various injection times. AlphaNovo predictions exist for all 16 files.

**Extended FASTA databases.** TYW2-mutant and wild-type extended FASTAs have been created (`UP000005640_9606_TYW2_extended.fasta`, `UP000005640_9606_wt_extended.fasta`) that incorporate de novo predictions, and corresponding spectral libraries have been built.

**OpenProt-augmented reference.** A combined human reference FASTA (`New_FASTA/combined_human_reference.fasta`, 191 MB) merges UniProt, OpenProt (altprots, isoforms), and Gencode annotations to maximize non-canonical sequence coverage.

### 1.3 Existing Infrastructure in the Repo

Beyond the logo pipeline, the AlphaNovo repository already contains:

- **External model evaluation framework** (`external_model_evals/`) with standardized evaluation scripts for Casanovo, InstaNovo, and PiPrimeNovo, including SLURM-based inference scripts.
- **Immunopeptidomics benchmark on PXD006939** (`experiments/use_case_benchmarks/immunopeptidomics/PXD006939/`) with HLA allele grouping logic for homozygous cell lines, FDR control using database search as ground truth, and raw file-to-allele mappings.
- **FDR control methods** -- both prediction-level and peptide-level FDR estimation using database search peptide lists as proxy ground truth.
- **Shared immunopeptidomics data** at `/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/` including PXD006939 (multi-allele, 50+ raw files from 7 cell lines), PXD008572 (HLA-B58:01 mono-allelic, MSFragger searched), PXD009850 (HLA-B58:01 MRM validation dataset), UniProt human FASTA, and NetMHCpan 4.2 installation.
- **Metaproteomics benchmark** (`experiments/use_case_benchmarks/metaproteomics/`) with FDR control and dynamic FDR plotting.

## 2. Gaps and Limitations

### 2.1 No Database Search Comparison in the Logo Pipeline

The logo pipeline evaluates de novo predictions in isolation. There is no side-by-side comparison against FragPipe/MSFragger database search results on the same spectra. Maria Wahle's downstream data exists but is not integrated into the automated comparison framework.

### 2.2 Single Cell Line

All current logo analysis uses A375 melanoma (6 HLA-I alleles). This limits generalizability claims. The PXD006939 dataset (7 cell lines, diverse HLA types including homozygous lines) is available but not yet run through the logo pipeline.

### 2.3 No Neoantigen or Non-Canonical Peptide Detection

The pipeline identifies peptides matching known HLA motifs but does not attempt to find peptides absent from reference proteomes. Maria Wahle's FASTA-augmented search addresses this partially, but there is no systematic pipeline for identifying and validating non-canonical peptides (e.g., from lncRNAs, ERVs, or fusion events) that are unique to the de novo approach.

### 2.4 PTM-Blind Motif Analysis

Step 01 strips all modifications before filtering. Phosphorylated, citrullinated, or otherwise modified HLA ligands are mapped to their unmodified parent sequences, losing information about PTM-driven antigenicity. AlphaNovo does predict modifications (`peptide_prediction_detokenized_unmodified` vs the raw prediction column), but this information is discarded.

### 2.5 Fixed Peptide Length

The pipeline filters to exactly 9-mers. HLA-I presents peptides of 8-11 residues (with 9-mers being most common for many alleles but not all). HLA-C alleles in particular present a wider length distribution. The current approach misses length-specific binding motifs.

### 2.6 No HLA-II Coverage

The entire pipeline is HLA class I only. HLA-II immunopeptidomics is increasingly important for CD4+ T-cell epitope discovery, and the PXD006939 dataset contains HLA-II samples. HLA-II motif analysis requires different tools (variable-length binding cores, different anchor positions).

### 2.7 Single Binding Predictor

The pipeline relies exclusively on NetMHCpan 4.2, which is a licensed binary with limited portability. Newer predictors (ImmuneApp, LRMAHpan, ESMCBA, MixMHCpred 3.0) outperform it on recent benchmarks, particularly for rare alleles and multi-allelic deconvolution.

### 2.8 No FDR Control for De Novo Predictions

The logo pipeline applies a fixed score threshold or percentile cutoff. There is no principled FDR estimation. The `fdr_control.py` in the PXD006939 benchmark demonstrates how to do this using database search as proxy ground truth, but this is not integrated into the logo pipeline.

### 2.9 No DIA Support

All current analysis uses DDA data. Maria Wahle has narrow-window DIA data with AlphaNovo predictions ready, but the logo pipeline has no DIA-specific steps or documentation.

### 2.10 No Differential Analysis

The data includes TYW2-mutant and wild-type conditions with replicates, enabling differential HLA ligand presentation analysis. Maria Wahle's `deNovo_filtered_binding_peptides.csv` contains genotype labels and per-sample intensities, but no differential analysis pipeline exists.

## 3. Follow-Up Opportunities

### 3.1 Short-Term (Weeks)

These build directly on existing pipeline code and data.

**a) Add database search baseline to the comparison.**
The FragPipe results already exist at `/fs/pool/pool-mann-projects/Maria_Wahle/Projects/deNovo/DDA/10ms/` (and 3ms). Add a loader in `run_comparison.py` that reads `combined_peptide.tsv` from the FragPipe output, extracts peptide sequences, and runs them through the same steps 01-04. This would produce a direct motif quality comparison: de novo models vs database search on the same spectra. The infrastructure for this is already in place -- only a new loader function and config entry are needed.

**b) Extend to multiple peptide lengths.**
Modify `01_filter_9mers.py` to accept a range (e.g., `--length 8-11`) and produce separate filtered files per length. Adjust `02_predict_binding.py` to pass the correct `-l` flag to NetMHCpan. Generate length-stratified logos to capture length-specific binding motifs, especially important for HLA-C alleles.

**c) Run the logo pipeline on PXD006939 homozygous cell lines.**
The allele grouping logic already exists in `experiments/use_case_benchmarks/immunopeptidomics/PXD006939/allele_groupings.py`. AlphaNovo predictions exist at `/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD009850/alphanovo/`. For PXD006939, predictions need to be generated but the raw files and MSFragger results are available. Running the logo pipeline on mono-allelic cell lines (where the true presenting allele is known) provides a cleaner validation than multi-allelic A375.

**d) Integrate FDR control.**
Port the FDR estimation from `experiments/use_case_benchmarks/immunopeptidomics/PXD006939/fdr_control.py` into the logo pipeline as an optional step between 00 and 01. Use FragPipe peptide lists as proxy ground truth. Report the effective FDR alongside motif metrics. This makes the score thresholds principled rather than arbitrary.

**e) Add a MixMHCpred/ImmuneApp backend.**
MixMHCpred is freely available and excels at multi-allelic deconvolution. Adding it as an alternative to NetMHCpan in `02_predict_binding.py` would both remove the licensing dependency and improve deconvolution accuracy for multi-allelic samples. ImmuneApp (published Nature Communications 2024) is also freely available and achieves AUROC >0.95.

### 3.2 Medium-Term (Months)

These require new analysis code and potentially new data processing.

**f) PTM-aware motif analysis.**
Create a parallel branch of the pipeline that retains modification annotations. AlphaNovo outputs include the modified sequence. Group modified 9-mers by PTM type (phosphorylation at specific positions, oxidation, etc.) and generate PTM-specific logos. Compare against the growing body of PTM-immunopeptidome data (Kacen et al., Nature Communications 2024). This is a direct differentiator for de novo sequencing, since database search requires specifying PTMs a priori.

**g) Non-canonical peptide discovery pipeline.**
Implement the core idea from Maria Wahle's FASTA-augmented workflow as an automated pipeline:
1. Run AlphaNovo de novo on immunopeptidomics data.
2. Filter high-confidence predictions.
3. Search against UniProt reference -- peptides not found are "non-canonical candidates."
4. Search candidates against an expanded reference (OpenProt, 6-frame translation, lncRNA ORFs) -- the `combined_human_reference.fasta` already exists.
5. Validate remaining candidates with binding prediction, retention time prediction, and spectral similarity scoring.
This is the pipeline that makes de novo sequencing uniquely valuable for immunopeptidomics, analogous to what MARS (Ouspenskaia et al., Nature Communications 2024) does but with AlphaNovo instead of PEAKS.

**h) DIA immunopeptidomics analysis.**
Process the narrow-window DIA data from Maria Wahle's experiment through the logo pipeline. The AlphaNovo predictions already exist at `/fs/pool/pool-mann-projects/Maria_Wahle/Projects/deNovo/narrow_window_DIA/alphanovo/`. Compare DIA vs DDA motif quality, peptide overlap, and unique identifications. This directly addresses whether de novo sequencing on DIA data can match or exceed DDA for HLA ligand characterization.

**i) Differential HLA presentation analysis.**
Build on Maria Wahle's `deNovo_filtered_binding_peptides.csv` to create a differential analysis comparing TYW2-mutant vs wild-type A375 cells. Identify allele-specific changes in peptide repertoire, quantify differential presentation using the per-sample intensities, and determine whether de novo-only peptides (not found by database search) are enriched in condition-specific ligands.

**j) Multi-cell-line benchmark with motif recovery curves.**
Run the full pipeline on PXD006939 across all 7 cell lines (JY, PD42, TIL1, TIL3, CD165, CM647, RA957). For each cell line, compute motif recovery as a function of the number of de novo predictions used (top-k analysis). Plot precision-recall style curves: what fraction of the allele-specific anchor positions are recovered at each confidence threshold? Compare AlphaNovo, InstaNovo, PiPrimeNovo, and database search.

**k) Spectral library generation from de novo predictions.**
Extend the existing AlphaNovo-to-DIA-NN workflow (which Maria Wahle has done manually) into an automated pipeline: de novo predictions to collapsed FASTA to DIA-NN spectral library to quantitative DIA analysis. Benchmark the library-free DIA identification rate against conventional approaches. This is a practical application where de novo sequencing has immediate value.

### 3.3 Long-Term (Quarters)

These are research directions requiring significant new methodology.

**l) End-to-end neoantigen prioritization pipeline.**
Combine de novo sequencing, proteogenomic database construction, binding prediction, and immunogenicity scoring into a single pipeline analogous to NeoDisc (Boudousquie et al., Nature Biotechnology 2024) but with de novo sequencing as the primary identification engine rather than database search. This would require integrating WGS/RNA-seq data for personalized proteome construction, which is available for some samples in PXD006939.

**m) Cross-species immunopeptidomics.**
The nine-species benchmark data (`PXD006939` raw files and the species benchmark in `experiments/species_benchmark/`) provides an opportunity to test de novo HLA ligand characterization in non-human species where reference proteomes are incomplete. De novo sequencing is maximally useful when the proteome is poorly annotated, making veterinary/wildlife MHC immunopeptidomics a natural application.

**n) HLA-II de novo immunopeptidomics.**
Extend the pipeline to HLA class II. This requires: variable-length peptide handling (13-25 residues), binding core prediction (e.g., NetMHCIIpan), different motif comparison methods that account for the 9-residue binding core within longer peptides, and appropriate reference PSSMs. The PXD006939 dataset includes HLA-II samples.

**o) Joint de novo and database search scoring (SearchNovo-style).**
Implement a hybrid approach where database search PSMs guide de novo sequencing refinement, similar to SearchNovo (Xia et al., ICLR 2025). For immunopeptidomics specifically, use database-confirmed HLA ligands as retrieval candidates to improve de novo accuracy on ambiguous spectra. This could be implemented as a post-processing step on AlphaNovo predictions.

**p) De novo-powered Pepyrus-style validation.**
The Pepyrus approach (Manakongtreecheep et al., Nature Biotechnology 2026) uses synthetic peptide libraries for MS validation of candidate neoantigens. A de novo sequencing model could prioritize which candidates to synthesize by providing spectral evidence scores. Build a pipeline that: (1) identifies non-canonical candidates via de novo sequencing, (2) ranks them by binding prediction and spectral quality, (3) outputs a prioritized list for synthetic library generation.

## 4. Relevant Literature

### De Novo Sequencing Models

- **InstaNovo/InstaNovo+** (Eloff et al., Nature Machine Intelligence 2025): Transformer + diffusion model for de novo sequencing. Demonstrated 41% increase in HLA peptide identification rate over target-decoy search on immunopeptidomics data. The comparison target in the logo pipeline.
- **pi-PrimeNovo** (Geng et al., Nature Communications 2024): Non-autoregressive transformer achieving up to 89x faster inference. Also compared in the logo pipeline.
- **Casanovo** (Yilmaz et al., Nature Machine Intelligence 2024): Transformer architecture for de novo sequencing, widely used as a baseline.
- **SearchNovo** (Xia et al., ICLR 2025): Hybrid database search + de novo approach that retrieves similar PSMs to guide sequence generation.
- **NovoRank** (J. Proteome Research 2024): Post-processing refinement for de novo sequencing using spectral clustering and deep learning.
- **NovoBench** (2024): Standardized benchmarking framework for deep learning de novo sequencing methods.

### Immunopeptidomics Pipelines

- **NeoDisc/NeoDiscMS** (Boudousquie et al., Nature Biotechnology 2024): End-to-end proteogenomic pipeline integrating MS immunopeptidomics, genomics, and transcriptomics for personalized neoantigen discovery. Gold standard for clinical neoantigen prioritization.
- **MARS** (Ouspenskaia et al., Nature Communications 2024): De novo candidate selection method integrating MHC binding rank, local confidence, and retention time prediction. Achieves 2x improvement over de novo alone for non-canonical peptide identification. Directly relevant to how AlphaNovo predictions could be post-processed.
- **Pepyrus** (Manakongtreecheep et al., Nature Biotechnology 2026): Synthetic peptide library approach for validating candidate neoantigens including lowly abundant targets. Recovers >75% of expected sequences per injection for libraries of >10K peptides.
- **NeoDiscMS** (Nature Communications 2025): Extension enabling real-time mutanome-guided spectral acquisition for maximizing neoantigen detection sensitivity.

### HLA Binding Prediction

- **NetMHCpan 4.1/4.2** (Reynisson et al., NAR 2020): The current pipeline backend. Concurrent motif deconvolution and integration of MS eluted ligand data.
- **ImmuneApp** (Nature Communications 2024): HLA-I epitope prediction and immunopeptidome analysis. Mean AUROC 0.9576, outperforming MHCflurry 2.0 (0.9370).
- **LRMAHpan** (Frontiers in Immunology 2026): ResNet-based multi-allelic presentation predictor. Outperforms NetMHCpan 4.1, MHCflurry 2.0, and TransPHLA on multi-allele data.
- **MixMHCpred 3.0** (2024): Pan-allele MHC-I ligand predictor trained on MS elution data alone. Strong at multi-allelic deconvolution.
- **ESMCBA** (2025): Protein language model (ESM) fine-tuned for binding affinity prediction. Outperforms NetMHCpan (Spearman 0.62 vs 0.56).
- **TransPHLA** (Nature Machine Intelligence 2022): Transformer-based peptide-HLA binding prediction with vaccine design optimization.

### PTM Immunopeptidomics

- **Kacen et al.** (Nature Communications 2024): Comprehensive analysis of PTM-modified immunopeptidome. Shows PTM prevalence depends on sample type and modification class. Phosphorylation at position 4 is a recurring motif.
- **Flender et al.** (Mass Spectrometry Reviews 2025): Review of PTM detection in immunopeptidomics, covering phosphorylation, citrullination, glycosylation, and their impact on antigen presentation.
- **Peri et al.** (Nature Biotechnology 2022): PTMs reshape the antigenic landscape of the MHC-I immunopeptidome in tumors, with several modifications reduced in tumor immunopeptidomes.

### Reviews

- **Vo et al.** (PROTEOMICS -- Clinical Applications 2025): "Artificial Intelligence and the Evolving Landscape of Immunopeptidomics." Comprehensive review of AI methods across all immunopeptidomics steps.
- **Bittremieux et al.** (Mass Spectrometry Reviews 2024): "Deep Learning Methods for De Novo Peptide Sequencing." Systematic review of architectures, benchmarks, and applications.

## 5. Datasets

### Already Available Locally

| Dataset | Location | Description | HLA Types |
|---------|----------|-------------|-----------|
| A375 DDA 10ms/3ms | `/fs/pool/pool-mann-projects/Maria_Wahle/Projects/deNovo/DDA/alphanovo/` | AlphaNovo predictions on A375 melanoma, 6 raw files per condition | A*01:01, A*02:01, B*44:03, B*57:01, C*06:02, C*16:02 |
| A375 DDA FragPipe | `/fs/pool/pool-mann-projects/Maria_Wahle/Projects/deNovo/DDA/10ms/` (and 3ms) | MSFragger/FragPipe database search results | Same |
| A375 FASTA-augmented search | `/fs/pool/pool-mann-projects/Maria_Wahle/Projects/deNovo/DDA/researchDDA_alphanovo_FASTA/` | De novo-augmented database search at 0.7/0.8/0.9 thresholds, with quantification | Same |
| A375 narrow-window DIA | `/fs/pool/pool-mann-projects/Maria_Wahle/Projects/deNovo/narrow_window_DIA/` | 16 DIA files (4 methods x 3 replicates + 4 DDA controls) with AlphaNovo predictions | Same |
| PXD006939 | `/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD006939/` | 50+ raw files from 7 cell lines (HLA-I and HLA-II), MSFragger searched | Multiple (JY, TIL1, TIL3, PD42, CD165, CM647, RA957) |
| PXD008572 | `/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD008572/` | HLA-B58:01 mono-allelic data, MSFragger searched (turbocharged and non-turbocharged) | B*58:01 |
| PXD009850 | `/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/PXD009850/` | HLA-B58:01 MRM validation, AlphaNovo and InstaNovo predictions available | B*58:01 |
| IMBAS results | `/fs/pool/pool-mann-projects/Maria_Wahle/Projects/deNovo/IMBAS/` | Sample preparation optimization results (1ug and 10ug, multiple elution volumes) with FragPipe search | Various |
| OpenProt combined reference | `/fs/pool/pool-mann-projects/Maria_Wahle/Projects/deNovo/New_FASTA/combined_human_reference.fasta` | 191 MB merged UniProt + OpenProt + Gencode reference for non-canonical peptide search | N/A |
| DTU MHCMotifViewer PSSMs | `experiments/hla/data/reference/` | Reference PSSMs for A375 alleles (6 .mat files) | A375 genotype |
| NetMHCpan 4.2 | `/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/netmhcpan4.2/` | Licensed binary installation | N/A |

### Public Datasets for Follow-Up Work

| Dataset | Source | Description | Value for Follow-Up |
|---------|--------|-------------|---------------------|
| HLA Ligand Atlas | [hla-ligand-atlas.org](https://hla-ligand-atlas.org) | 227 benign tissue samples, paired HLA-I/II, recently extended with 946 DIA runs (2025) | Benign reference for tumor-specific antigen filtering |
| IEDB | [iedb.org](https://www.iedb.org) | >440K HLA-I ligands, >160K HLA-II ligands curated from literature | Reference epitope database for validation |
| IEAtlas | [ieatlas.org](https://academic.oup.com/nar/article/51/D1/D409/6696849) | Atlas of HLA-presented epitopes from non-coding regions | Reference for non-canonical peptide validation |
| ProteomeTools | PRIDE | Synthetic peptide reference spectra | Spectral library for de novo model evaluation |
| SysteMHC Atlas | [systemhcatlas.org](https://www.systemhcatlas.org) | Curated MHC ligand MS datasets | Multi-allele benchmark datasets |
| NovoBench | [GitHub](https://arxiv.org/abs/2406.11906) | Standardized de novo sequencing benchmark | Model comparison framework |

### Priority Datasets to Acquire

1. **Mono-allelic cell line panels** (e.g., from Sarkizova et al., 2020 -- the dataset behind NetMHCpan EL training data). These provide unambiguous allele assignment for motif validation.
2. **Patient tumor immunopeptidomes with matched WGS/RNA-seq** for neoantigen discovery validation. NeoDisc datasets from EGA (EGAS50000000228) may be accessible.
3. **TOFIMS immunopeptidomics data** (Tran et al., Nature Communications 2023) for evaluating de novo sequencing on ion mobility-enhanced spectra.

Sources:
- [Vo et al. 2025, AI and Immunopeptidomics](https://onlinelibrary.wiley.com/doi/full/10.1002/prca.70018)
- [Pepyrus, Nature Biotechnology 2026](https://www.nature.com/articles/s41587-026-03003-9)
- [MARS, Nature Communications 2024](https://www.nature.com/articles/s41467-023-44460-z)
- [NeoDisc, Nature Biotechnology 2024](https://www.nature.com/articles/s41587-024-02420-y)
- [NeoDiscMS, Nature Communications 2025](https://www.nature.com/articles/s41467-025-62647-4)
- [InstaNovo, Nature Machine Intelligence 2025](https://www.nature.com/articles/s42256-025-01019-5)
- [SearchNovo, ICLR 2025](https://openreview.net/forum?id=SjMtxqdQ73)
- [ImmuneApp, Nature Communications 2024](https://www.nature.com/articles/s41467-024-53296-0)
- [LRMAHpan, Frontiers in Immunology 2024](https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2024.1478201/full)
- [TransPHLA, Nature Machine Intelligence 2022](https://www.nature.com/articles/s42256-022-00459-7)
- [PTM Immunopeptidome, Nature Communications 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11197725/)
- [PTM in Tumors, Nature Biotechnology 2022](https://www.nature.com/articles/s41587-022-01464-2)
- [PTM Immunopeptidomics Review, Mass Spec Reviews 2025](https://analyticalsciencejournals.onlinelibrary.wiley.com/doi/10.1002/mas.21905)
- [HLA Ligand Atlas, J Proteome Research 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8054196/)
- [HLA Ligand Atlas DIA Extension, 2025](https://pubmed.ncbi.nlm.nih.gov/40887106/)
- [IEAtlas, NAR 2023](https://academic.oup.com/nar/article/51/D1/D409/6696849)
- [pi-PrimeNovo, Nature Communications 2024](https://www.nature.com/articles/s41467-024-55021-3)
- [Bittremieux et al., Deep Learning De Novo Review, Mass Spec Reviews 2024](https://analyticalsciencejournals.onlinelibrary.wiley.com/doi/10.1002/mas.21919)
- [NovoBench, 2024](https://arxiv.org/html/2406.11906v1)
- [MixMHCpred 3.0, 2024](https://www.biorxiv.org/content/10.1101/2024.05.08.593183v1.full)
- [Comprehensive pHLA prediction evaluation, bioRxiv 2025](https://www.biorxiv.org/content/10.1101/2025.04.10.648169v1.full)
