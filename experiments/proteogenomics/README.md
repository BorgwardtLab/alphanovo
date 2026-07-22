# Kaleidoscope: personalized-genome proteogenomic mapping

Maps AlphaNovo peptide predictions from any sample type—including HLA immunopeptidomics, plasma, and
tissue proteomics—to their exact per-sample genomic origin. It searches a personalized genome and
splice-aware transcriptome with a target-decoy FDR ported from Peptide-PRISM (`ecdf_fdr.R`).

Package: `kaleidoscope/`. CLI: `kaleidoscope run`.

## Run

Run one sample:

```bash
kaleidoscope run \
  --sample sample-a \
  --predictions /path/to/predictions.csv \
  --ref-fasta /path/to/reference.fasta \
  --gtf /path/to/annotation.gtf \
  --mutect2-vcf /path/to/variants.vcf \
  --out-dir /path/to/results/sample
```

For a SLURM cohort, create a tab-separated manifest with `sample`, `predictions`, and `mutect2_vcf`
columns. Use `-` for a reference-only sample, then submit one array task per data row:

```bash
sbatch --array=1-N%4 \
  --export=ALL,MANIFEST=/path/to/samples.tsv,REF_FASTA=/path/to/reference.fasta,GTF=/path/to/annotation.gtf,OUT_ROOT=/path/to/results \
  experiments/proteogenomics/run.sbatch

kaleidoscope cohort-sankey \
  --runs /path/to/results \
  --out-html /path/to/results/cohort_sankey.html
```

## Per-sample outputs

| file | contents |
|---|---|
| `provenance.parquet` | one row per (peptide, resolved_seq, locus) realization: `pattern`, `resolved_seq`, `order_unverified`, `Q_realization`, `accepted`; locus coordinates (`locus_type`, `chrom`, `start`, `end`, `strand`, `frame`, `category`); variant info (`variant_ids`, `variant_supported`); `maps_ig`/`maps_nonig`/`ig_exclusive`, `decoy_class` |
| `peptide_candidates.csv` | stable downstream-search handoff: every length-valid normalized peptide with `n_spectra`, `max_score`, genomic `mapped`/`accepted` status, `min_q_realization`, and `ig_exclusive` |
| `category_summary.csv` | accepted realizations per locus × category × `variant_supported` |
| `ig_peptides.csv` | confident IG-exclusive peptides with per-peptide `n_spectra`; consumed by `cohort-sankey` to split shared from sample-exclusive IG peptides |
| `category_split.csv` | accepted spectra+peptides per category split public vs personal, with the personal count under **both** definitions: `category, n_spectra, n_peptides, personal_strict_spectra, personal_strict_peptides, personal_inclusive_spectra, personal_inclusive_peptides` (summed across samples into `cohort_category_split.csv`) |
| `funnel.csv` | spectrum-funnel edges `(source, target, count)` — the input to `cohort-sankey` |
| `sankey.html` | the sample's funnel figure |

## The one Sankey: what maps where

A single figure follows every **acquired spectrum** through the pipeline gates to its genomic origin
(link width = number of spectra):

```text
acquired ─▶ length ─▶ score ─▶ map ─▶ FDR ─▶ origin
            gate      gate     gate    gate    CDS / 5'UTR / 3'UTR / ncRNA /
                                                intronic / intergenic / antisense /
                                                off-frame-CDS / IG
```

The Sankey is a read-only view of mapping and acceptance results; it never filters or feeds back into
pipeline outputs.

- **length gate** — retains predictions inside the `[min_len, max_len]` peptide-length window.
- **score gate** — retains predictions with `Score >= min_score` (`--min-score`, default **0.9**).
  The gate restricts accepted results, not the full-null FDR calibration.
- **map gate** — separates patterns with a personalized genome/transcriptome match from unmapped ones.
- **FDR gate** — separates mapped spectra at `Q_realization <= q_cutoff`.
- **origin** — assigns the highest-priority genomic category. `IG` means the peptide maps to at least
  one `IG_*` locus and no non-IG target locus. The cohort Sankey splits IG-exclusive peptides into
  shared (accepted in at least two samples) and sample-exclusive groups. Other origins split into
  **public** (canonical mapping) and **personal** (variant-dependent mapping) where both occur.

Counts are **spectra (PSMs)**. A PSM belongs to one sample, so summing per-sample funnels does not
double-count spectra. Applying the same `q_cutoff` to every sample keeps each component controlled.

## FDR / decoy model (PRISM-matched)

Decoys = the **reverse** (not reverse-complement, so base composition is preserved) of each
**personalized** genomic window subsequence (the genome is processed in tiled windows), 6-frame
translated; competitive target–decoy at the PSM level (a spectrum is a decoy only if its peptide hits
*only* the reversed genome). FDR is `ecdf_fdr.R` grouped by `(UniqueGenome, length)` with the ≥100-target/≥100-decoy rule
and nearest-length fallback. **`min_len` defaults to 8** so the short-length decoy bins populate (the
length-8 bin anchors the fallback) — otherwise the FDR has no valid group. Isobaric matching collapses
I/L and applies every mass-equivalent 1↔2 and 2↔2 amino-acid substitution generated from the standard
residue masses (for example N↔GG, Q↔AG, W↔AD, R↔GV, and AD↔EG).

## Immunoglobulin controls

The genomic `IG` origin only means that a peptide maps to a germline-encoded `IG_C/V/D/J` locus in
the FASTA/GTF. Rearranged V(D)J junctions and somatic hypermutation require a sample's AIRR repertoire.
Run that comparison independently so its null does not alter the genomic FDR:

```bash
kaleidoscope ig-control \
  --peptides /path/to/peptides.txt \
  --target-airr /path/to/sample/airr.tsv \
  --control-airr /path/to/other-sample-1/airr.tsv \
  --control-airr /path/to/other-sample-2/airr.tsv \
  --out-dir /path/to/results/sample/ig
```

`--peptides` accepts one sequence per line or a CSV/TSV with a `peptide` column. The command searches
productive IGH/IGK/IGL `sequence_alignment_aa` AIRR records using the same complete isobaric
substitution table as the genomic search. A peptide is target-specific only when it occurs in the target repertoire and none
of the supplied controls. Without controls, target matches are reported but specificity is left unset.

The independent control shuffles each peptide's residues while preserving its length and composition.
`ig_null_summary.tsv` reports the run-level null mean, empirical FDR, and permutation p-value; it is a
diagnostic for the target-specific set, not a per-peptide Q-value or an acceptance gate.

| file | contents |
|---|---|
| `ig_matches.tsv` | every target AIRR record/position hit with matched sequence, match type, locus, V/J calls, and CDR3 |
| `ig_peptides.tsv` | every input peptide with target-hit, control-hit, and target-specific status |
| `ig_control_hits.tsv` | controls containing each peptide |
| `ig_null_draws.tsv` | target-specific hit count for every composition-preserving shuffle |
| `ig_null_summary.tsv` | observed count, null distribution summary, empirical FDR, and permutation p-value |
