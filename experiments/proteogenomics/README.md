# Plasma de novo → personalized-genome proteogenomic mapping

Maps confident AlphaNovo plasma de novo peptides to their exact per-donor genomic origin
(SNV + indel + SV, via a personalized genome + splice-aware transcriptome + Manta SV junctions),
with a target–decoy FDR ported from Peptide-PRISM (`ecdf_fdr.R`). Pure Python — no GEDI/Java/R.

Module: `alphanovo/proteogenomics/`. Per-donor CLI: `python -m alphanovo.proteogenomics.cli run-donor`.

## Run

```bash
# all donors (array 1-18; Ind4 is ref-only). Parallelizes within and across chromosomes over a
# copy-on-write fork pool; auto-detects $SLURM_CPUS_PER_TASK workers.
OUT_ROOT=/path/to/results sbatch experiments/proteogenomics/run_donor.sbatch

# then collapse every donor's funnel into ONE cohort figure
python -m alphanovo.proteogenomics.cli cohort-sankey \
  --runs /path/to/results --out-html /path/to/results/cohort_sankey.html
```

## Per-donor outputs

| file | contents |
|---|---|
| `provenance.parquet` | one row per FDR-accepted peptide: locus, category, `variant_supported`, `decoy_class`, `maps_ig`/`maps_nonig`/`bcr_unique`, `Q` |
| `category_summary.csv` | accepted peptides per category × `variant_supported` |
| `funnel.csv` | spectrum-funnel edges `(source, target, count)` — the input to `cohort-sankey` |
| `sankey.html` | the donor's funnel figure |

## The one Sankey: what maps where

A single figure follows every **acquired spectrum** left-to-right through the pipeline gates to its
genomic origin (link width = number of spectra):

```
acquired ─▶ QC gate ─▶ search gate ─▶ origin
            (length-     (mapped &      CDS / 5'UTR / 3'UTR / ncRNA /
             valid)       FDR Q≤cutoff)  intronic / intergenic / antisense /
                                         off-frame-CDS / fusion / BCR
```

- **QC gate** — spectra whose de novo peptide is length-valid (8–40 aa) enter the search; the rest are *QC filtered*.
- **search gate** — a spectrum is a *search hit* if its peptide maps to the personalized genome **and** clears the FDR (`Q ≤ q_cutoff`); otherwise it splits to *unmapped* or *FDR filtered*.
- **origin** — each search hit flows to its top-priority genomic category, with **immunoglobulin pulled out as its own `BCR` origin**: a spectrum is `BCR` iff its peptide is *Ig-exclusive* (maps to ≥1 `IG_*` locus and to **no** non-Ig target locus). This is exactly "spectra that map uniquely to BCR".

Counts are **spectra (PSMs)**. Spectra are donor-private, so the cohort Sankey simply **sums** the
per-donor funnels — no peptide-overlap double-counting, and (because each donor is FDR-thresholded
at the same `q_cutoff`) the pooled set stays FDR-controlled.

## FDR / decoy model (PRISM-matched)

Decoys = the plain **reverse** of the genome nucleotides (per contig), 6-frame translated; competitive
target–decoy at the PSM level (a spectrum is a decoy only if its peptide hits *only* the reversed
genome). FDR is `ecdf_fdr.R` grouped by `(UniqueGenome, length)` with the ≥100-target/≥100-decoy rule
and nearest-length fallback. **`min_len` defaults to 8** so the short-length decoy bins populate (the
length-8 bin anchors the fallback) — otherwise the FDR has no valid group. Isobaric matching reuses
the package's equivalences (`utils.anchor_bag_matcher.normalize_il`, `utils.mass_equivalent`).

## Caveat: germline Ig only

Only **germline-encoded** immunoglobulin peptides (the `IG_C/V/D/J` segments) map here. The
V(D)J-recombined CDR3 + somatically-hypermutated antibody repertoire is somatic in B cells and is in
neither the reference nor the WGS-personalized germline genome, so those peptides do not map. "Maps
uniquely to BCR" therefore means *germline immunoglobulin*, not the donor's antibody repertoire —
that needs a per-donor BCR-seq database.
