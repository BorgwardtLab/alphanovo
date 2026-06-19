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
| `provenance.parquet` | one row per (peptide, resolved_seq, locus) realization: `pattern`, `resolved_seq`, `order_unverified`, `Q_prediction`, `Q_realization`, `accepted`; locus coordinates (`locus_type`, `chrom`, `start`, `end`, `strand`, `frame`, `category`); variant info (`variant_ids`, `sv_id`, `variant_supported`); `maps_ig`/`maps_nonig`/`bcr_unique`, `decoy_class` |
| `category_summary.csv` | accepted realizations per locus × category × `variant_supported` |
| `funnel.csv` | spectrum-funnel edges `(source, target, count)` — the input to `cohort-sankey` |
| `sankey.html` | the donor's funnel figure |

## The one Sankey: what maps where

A single figure follows every **acquired spectrum** left-to-right through the pipeline gates to its
genomic origin (link width = number of spectra):

```
acquired ─▶ QC gate ─▶ search gate ─▶ origin
            (length-     (mapped &      CDS / 5'UTR / 3'UTR / ncRNA /
             valid)       Q_realization   intronic / intergenic / antisense /
                          ≤cutoff)        off-frame-CDS / fusion / BCR
```

- **QC gate** — spectra whose de novo peptide is length-valid (8–40 aa) enter the search; the rest are *QC filtered*.
- **search gate** — a spectrum is a *search hit* if its peptide maps to the personalized genome **and** clears the dual FDR (`Q_prediction ≤ q_cutoff` and `Q_realization ≤ q_cutoff`, `accepted = True`); otherwise it splits to *unmapped* or *FDR filtered*.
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

## Caveat: germline Ig only (and the repertoire branch)

Only **germline-encoded** immunoglobulin peptides (the `IG_C/V/D/J` segments) map in the genome
search above. The V(D)J-recombined CDR3 + somatically-hypermutated antibody repertoire is somatic in
B cells and is in neither the reference nor the WGS-personalized germline genome, so those peptides
do not map. "Maps uniquely to BCR" in the Sankey therefore means *germline immunoglobulin*, not the
donor's antibody repertoire.

To control maps to the **actual repertoire**, run the genome-`bcr_unique` peptides through the
per-donor BCR-seq database instead — the AIRR/IgBLAST pools already built for the `plasma_bcr`
pipeline (`…/figure_data/plasma_bcr/pools_fulldepth/pool_S01..S18.*`, sourced from
`igblast_fulldepth/`). The matcher (`experiments/plasma_bcr/05_match_peptides_to_bcr.py`, Aho-Corasick
I=L; owner-vs-other pool = private/public) and the PRISM-analog null
(`experiments/plasma_bcr/13_matching_null.py`: `decoy` = composition-shuffled peptides,
`repertoire` = composition-shuffled pools) are the target-decoy scheme for a repertoire DB.

**The length floor differs between the two branches.** The repertoire null is composition-dominated
at short lengths; only `min_len ≥ 9` gives a defensible repertoire FDR (200-shuffle null, full-depth
`peptdeep_retrained_2pp`):

| min-len | decoy-null FDR | repertoire-null FDR | observed |
|---|---|---|---|
| 7 | 0.038  | 0.799 | 333 |
| 8 | 0.0084 | 0.677 | 316 |
| 9 | 0.0022 | 0.309 | 294 |

The repertoire cliff is between **8 and 9** (0.68 → 0.31), not 7→8. So: keep the genome-PRISM search
at `min_len=8` (needed to populate the genome decoy bins; its decoy-null FDR is already fine at
0.008), but apply a **`min_len ≥ 9` floor on the repertoire-match branch only**.
