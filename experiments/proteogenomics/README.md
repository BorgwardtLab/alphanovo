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
| `provenance.parquet` | one row per (peptide, resolved_seq, locus) realization: `pattern`, `resolved_seq`, `order_unverified`, `Q_realization`, `accepted`; locus coordinates (`locus_type`, `chrom`, `start`, `end`, `strand`, `frame`, `category`); variant info (`variant_ids`, `sv_id`, `variant_supported`); `maps_ig`/`maps_nonig`/`bcr_unique`, `decoy_class` |
| `category_summary.csv` | accepted realizations per locus × category × `variant_supported` |
| `bcr_peptides.csv` | confident BCR-unique peptides with per-peptide `n_spectra`; consumed by `cohort-sankey` to split BCR into public/private clones |
| `category_split.csv` | accepted spectra+peptides per category split public vs personal, with the personal count under **both** definitions: `category, n_spectra, n_peptides, personal_strict_spectra, personal_strict_peptides, personal_inclusive_spectra, personal_inclusive_peptides` (summed across donors into `cohort_category_split.csv`) |
| `funnel.csv` | spectrum-funnel edges `(source, target, count)` — the input to `cohort-sankey` |
| `sankey.html` | the donor's funnel figure |

## The one Sankey: what maps where

A single figure follows every **acquired spectrum** left-to-right through the pipeline gates to its
genomic origin (link width = number of spectra):

```
acquired ─▶ length ─▶ score ─▶ map ─▶ search ─▶ FDR ─▶ origin
            gate      gate     gate    gate      gate    CDS / 5'UTR / 3'UTR / ncRNA /
                                                         intronic / intergenic / antisense /
                                                         off-frame-CDS / fusion / BCR
```

- **length gate** — spectra whose de novo peptide is length-valid (the `[min_len, max_len]` window, shown on the node, e.g. `length pass (8-40 aa)`) continue; the rest are *length filtered*. (Not a de novo quality filter — that's the score gate next to it.)
- **score gate** — de novo quality (QC): *length pass* splits into *score pass (≥min_score)* vs *low score (<min_score)* (`--min-score`, default **0.9**; shown only when >0). Only score-passing spectra flow on. **This does NOT threshold the FDR**: the decoy null and `Q_realization` are computed upstream over *all* peptides (full null) — the gate only restricts the displayed flow and the accepted set, not the FDR calibration.
- **map gate** — a spectrum is *mapped* if its de novo pattern matches any reference locus on the personalized genome/transcriptome; otherwise *unmapped*.
- **search gate** — spectral-search validation. **Placeholder for now: 0 filtering** (every mapped spectrum is *search pass*, *search filtered* = 0), wired in ahead of a real search step via the optional `search_pass` mask.
- **FDR gate** — *search pass* spectra split into *accepted* (`Q_realization ≤ q_cutoff`) vs *FDR filtered*. Net acceptance is therefore `score ≥ min_score` (score gate) AND `Q_realization ≤ q_cutoff`.
- **origin** — each accepted spectrum flows to its top-priority genomic category, with **immunoglobulin pulled out as its own `BCR` origin** (then split into public/private clones in the cohort Sankey): a spectrum is `BCR` iff its peptide is *Ig-exclusive* (maps to ≥1 `IG_*` locus and to **no** non-Ig target locus). This is exactly "spectra that map uniquely to BCR". Each non-BCR category that has both is further split into **`public`** (the peptide matches the canonical genome) vs **`personal`** (it differs at the DNA level — overlaps a called variant/SV in the donor's VCF). The Sankey fork uses the **strict** personal definition (every realization carries a variant — the peptide has no canonical mapping); all-public/all-personal categories stay single leaves. The full per-category breakdown (spectra + peptides, every category incl. BCR) is written to `category_split.csv` per donor and summed into `cohort_category_split.csv`, reporting the personal count under **both** definitions: `personal_strict_*` (every realization carries a variant) and `personal_inclusive_*` (any realization carries a variant); public = total − personal.

Counts are **spectra (PSMs)**. Spectra are donor-private, so the cohort Sankey simply **sums** the
per-donor funnels — no peptide-overlap double-counting, and (because each donor is FDR-thresholded
at the same `q_cutoff`) the pooled set stays FDR-controlled.

## FDR / decoy model (PRISM-matched)

Decoys = the **reverse** (not reverse-complement, so base composition is preserved) of each
**personalized** genomic window subsequence (the genome is processed in tiled windows), 6-frame
translated; competitive target–decoy at the PSM level (a spectrum is a decoy only if its peptide hits
*only* the reversed genome). FDR is `ecdf_fdr.R` grouped by `(UniqueGenome, length)` with the ≥100-target/≥100-decoy rule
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
