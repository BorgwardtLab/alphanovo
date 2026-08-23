# Plasma BCR-V Peptide Pipeline

Pipeline for matching AlphaNovo de novo plasma peptides to each individual's own
BCR-seq repertoire and retaining the individual-specific, non-canonical hits as
candidate antibody variable-region peptides after screening out contaminants. The
cohort is 18 individuals with paired plasma DDA proteomics and BCR/TCR amplicon
(AIRR-seq) data.

## Figure narrative

**The pitch.** De novo sequencing with AlphaNovo reads peptides straight from
spectra, so it recovers parts of the plasma proteome a reference-database search
structurally cannot — most importantly the *personalized* proteome. The single most
personalized compartment of plasma is the antibody (BCR) repertoire: every
individual's B cells generate immunoglobulin variable-region sequences by V(D)J
recombination and somatic hypermutation, so those peptides exist in no reference
database and are unique to that person. This figure investigates whether AlphaNovo's
de novo plasma peptides actually capture that personalized compartment — and shows
that they do.

**End to end.** Starting from every high-confidence AlphaNovo call (score ≥ 0.9)
across the 18 donors with paired plasma DDA and BCR-seq (AIRR):

1. **Reference vs de novo.** Most calls match the human UniProt proteome (canonical);
   the rest are non-canonical — candidates for personalized sequence.
2. **Map to own repertoire.** Non-canonical peptides are matched against each donor's
   *own* IgBLAST AIRR repertoire: 24,892 donor–peptide pairs land in the owner's
   repertoire.
3. **Filter to personalized.** Pairs also present in *other* donors' repertoires
   (public) are dropped, leaving 272 donor-specific pairs within the 18-person panel;
   a local cRAP contaminant screen and a length ≥ 9 cut leave **252 retained**
   personalized peptides.
4. **Where they map.** Retained peptides localize to antibody variable-region reads —
   by Ig locus (IGH/IGK/IGL) and by CDR vs framework position. They are dominated by
   framework + CDR1/CDR2, with 24 in the hypervariable CDR3 (5 IGH, 14 IGK, 5 IGL).

The point is the demonstration, not the absolute count: AlphaNovo recovers an
individual-specific slice of the proteome — the antibody variable regions — that no
reference search would return. That is the personalized-proteome argument for de novo,
and this figure is one panel of the broader case for de novo sequencing.

The counts in that walkthrough come from the full-depth, ungated, exact-matching tree
(`results_fulldepth_*`), which is the historical comparison population. The canonical population
behind the manuscript panels is narrower — mass-equivalent matching over the 1% DIA-confirmed
AlphaNovo candidates: 72,903 candidate (donor, peptide) pairs, 23,347 landing in the owner's
repertoire, 238 donor-specific, of which 226 are retained after the length and cRAP screens. See
"Canonical population" in `../README.md` for both root paths and for why the any-hit population
was rejected.

**One sankey.** The target figure is a *single* sankey carrying the whole story above:
the original peptide set on the left, the filters that *discard* peptides at each step
(canonical, public, contaminant, too short) draining off, and the retained peptides
resolving on the right into where they map (locus, CDR/framework). Today the repo
renders the two halves as two diagrams — the origin sankey (`11_origin_tree.py`, where
retained peptides map) and the disposition funnel (panel A of `14_main_figure.py`,
what gets discarded). Merging them into the one sankey is the next refinement; the
node definitions and counts for both halves already exist. Statistical support and
interpretation limits for the claims above are in [Caveats](#caveats).

## Pipeline overview

```mermaid
flowchart TD
    A[alphanovo/*_predictions.csv] --> B[01_aggregate_alphanovo.py]
    B --> C[peptides_all.parquet]
    C --> D[02_categorise_peptides.py]
    R[refs/UP000005640_9606*.fasta] --> D
    D --> E[peptide_categories.parquet]
    C --> F[03_per_individual_report.py]
    E --> F
    F --> G[peptides_classified.parquet + non_canonical_candidates.tsv + REPORT.md]
    Q[P1045_BCR_TCR/conc.fastq] --> H[04_igblast.py]
    H --> I[igblast/sample_S*/airr.tsv]
    G --> J[05_match_peptides_to_bcr.py]
    I --> J
    J --> K[peptides_for_blast.tsv]
    K --> L[06_local_blast.py]
    L --> M[blast_summary.tsv]
    M --> N[07_final_report.py]
    N --> O[validated_candidates.tsv]
    O --> P[08_cdr_overlap.py]
    O --> S[09/10/11 visualisation]
```

## Layout

| Module | Role |
|--------|------|
| `plasma_bcr_data.py` | Single source of truth for all paths plus thin data loaders. |
| `bcr.py` | I=L collapse, AIRR pool building/scanning, FR/CDR region helpers. |
| `01`–`08` | Aggregation, categorisation, reporting, IgBLAST, BCR matching, contaminant screen, final report, CDR overlap. |
| `09`–`11` | Track plots, cross-individual overlap, origin sankey. |
| `12`/`13` | Depth rarefaction and matching null (caveat quantification). |
| `panels.py` | Shared figure styling and panel-drawing functions (read tables, draw onto axes). |
| `14`/`15` | Main biological-validation figure and the null/rarefaction supplements. |
| `06b` | Confirmatory human-proteome contaminant screen (E5). |
| `16`/`17`/`18` | Claim-strengthening add-ons: IMGT germline/SHM partition (E2), MS fragment-ion evidence (E3), clonal-lineage check (E4). |
| `peptdeep_predict.py` | AlphaPeptDeep MS2 prediction + per-peptide NCE calibration for the E3 mirror spectra. |
| `collect_claim_results.py` | Consolidate the E1–E5 result tables across all model variants into one markdown summary. |

All scripts are Typer CLIs; run them from the repo root.

## Data layout

Paths are resolved in `plasma_bcr_data.py` and split into a read-only source (read
in place, never copied) and a writable output root (both overridable with
environment variables):

```text
PLASMA_BCR_SOURCE  (read-only)  default /fs/pool/pool-mann-projects/Johannes/Plasma_BCR
├── alphanovo/*_predictions.csv          # AlphaNovo DDA predictions
├── analysis/refs/                       # UniProt + IMGT references, germline DBs
├── analysis/tools/                      # IgBLAST install (Windows build; see below)
└── P1045_BCR_TCR/
    ├── conc.fastq/                       # raw 2x300 BCR/TCR amplicon FASTQs
    └── igblast/sample_S*/airr.tsv        # IgBLAST AIRR output

PLASMA_BCR_OUTPUT  (writable)  default /fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr
├── results_dia_confirmed_no_pxd006939_ptm_holdout_mass_equiv/  # canonical results root (tables, REPORT.md)
│   └── figures/
├── pools_fulldepth/, igblast_fulldepth/ # shared AIRR pools and IgBLAST output (read by every tree)
└── igblast_germline/                    # germline DBs built by `04 build-db`
```

Nothing is written into the source; all outputs go under `PLASMA_BCR_OUTPUT`.

## Usage

```bash
uv run python experiments/plasma/bcr/01_aggregate_alphanovo.py
uv run python experiments/plasma/bcr/02_categorise_peptides.py
uv run python experiments/plasma/bcr/03_per_individual_report.py
uv run python experiments/plasma/bcr/05_match_peptides_to_bcr.py
uv run python experiments/plasma/bcr/06_local_blast.py         # local blastp vs cRAP (needs blastp on PATH)
uv run python experiments/plasma/bcr/07_final_report.py
uv run python experiments/plasma/bcr/08_cdr_overlap.py
uv run python experiments/plasma/bcr/09_visualize_peptide_tracks.py
uv run python experiments/plasma/bcr/10_visualize_overlaps.py
uv run python experiments/plasma/bcr/11_origin_tree.py
uv run python experiments/plasma/bcr/12_depth_rarefaction.py --depths 2000,5000,10000,20000,34000,50000,100000,200000,500000,1000000,2000000
uv run python experiments/plasma/bcr/13_matching_null.py --n-shuffles 100 --workers 8
CANON=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/results_dia_confirmed_no_pxd006939_ptm_holdout_mass_equiv
uv run python experiments/plasma/bcr/14_main_figure.py --results-dir "$CANON" --figures-dir "$CANON/figures"
uv run python experiments/plasma/bcr/15_supplement.py --results-dir "$CANON" --figures-dir "$CANON/figures"
```

`$CANON` is the canonical population — mass-equivalent matching over the 1% DIA-confirmed
AlphaNovo candidates — and the tree every default in this pipeline resolves to, so the commands
above only spell it out for clarity. Stages `05`, `12`, `13` and the WGS stage default to
`--mass-equiv`; `--exact` reproduces the older frozen numbers as a comparison. Stage `15` takes
its rarefaction curve from `--results-dir` unless told otherwise, so the curve and the other
panels always describe one population.

The manuscript-facing figures are a compact set of standalone PNG panels under
`$CANON/figures/`: `panel_A_funnel.png`,
`panel_B_track_gallery.png`, `panel_C_region.png`, `panel_D_individual_common_circle.png`,
`panel_E_retained_by_donor.png`, `supp_null.png`, `supp_rarefaction.png`, and
`supp_upset_bcr_supported.png`. Panel A is a Sankey-style AlphaNovo peptide-disposition
summary that splits the other peptide calls into reference-proteome matches,
lower-confidence/short non-canonical calls, and BCR-supported candidate outcomes. Panel B
is a focused three-example V(D)J gallery showing one clear retained peptide each for
CDR1, CDR2, and CDR3. Steps `14`–`15` read existing result tables and never recompute
matching.

Each script accepts `--help`. Re-running IgBLAST (step 04) requires a Linux IgBLAST
1.22 and pRESTO on `PATH` and a writable `--out-root` (the default AIRR directory is
read-only); the committed `tools/` IgBLAST is a Windows build.

```bash
uv run python experiments/plasma/bcr/04_igblast.py build-db
uv run python experiments/plasma/bcr/04_igblast.py run-all --samples 1-18 --n-reads 0 --out-root <writable>
```

Step 06 runs a local `blastp` (BLAST+ ≥ 2.16, e.g. the `blast+` module or the
experiment `pixi` env) against a cRAP contaminants database. The shared, versioned
BLAST databases live under `PLASMA_BCR_BLASTDB` (default
`/fs/pool/pool-mlsb/blastdb`), with `crap/latest/crap` used by step 06.

## Running via Snakemake

Running the pipeline across one or more AlphaNovo model variants goes through the Snakemake
workflow (`Snakefile` + `config.yaml` + `profiles/slurm/`). It wraps the same `01`–`15` scripts
(no script changes), runs the whole DAG per variant via a `{variant}` wildcard into
`results_fulldepth_<variant>/`, and reuses the shared full-depth pools/IgBLAST. Snakemake
(`workflow` dependency group) handles SLURM submission and inter-step dependencies, replacing the
hand-wired `submit_lab_cohort.sh`. `results_fulldepth_<variant>/` here is the sweep's own
per-variant output naming, not the manuscript population: the sweep is ungated and exact, so its
trees are comparisons and the canonical tree above is what the panels read.

```bash
# Dry-run the whole DAG for every variant in config.yaml (read-only):
uv run --group workflow snakemake -n --forceall

# Lint the workflow:
uv run --group workflow snakemake --lint

# Run on the cluster (keep the controller alive, e.g. under tmux):
uv run --group workflow snakemake --workflow-profile experiments/plasma/bcr/profiles/slurm
```

Paths, variants, and parameters live in `config.yaml` — it is the only thing to edit.
Adding or removing a model variant is a `config.yaml` change only; collapsing to a single
run later means trimming `variants`, with no rule changes. SLURM defaults (partition
`p.hpcl94c`, `mem_mb_per_cpu: 5900`) are in `profiles/slurm/config.yaml`; per-rule
`cpus_per_task`/`runtime` override them in the `Snakefile`. Steps `05`–`08` are grouped
(`group: "chain"`) into one SLURM job per variant; drop that directive to run them
separately. `blastp` (step 06) is taken from the experiment `.pixi` env via the
`pixi_bin` config key.

## CLI options

| Script | Flag | Default | Description |
|--------|------|---------|-------------|
| all data scripts | `--results-dir` | `<DATA>/results` | Results directory (input and output) |
| `03`/`05`/`10`/`11` | `--score-cutoff` | 0.9 | AlphaNovo high-confidence score cutoff |
| `03`/`05`/`10`/`11` | `--min-len` | 7 | Minimum candidate peptide length |
| `06_local_blast.py` | `--min-len` | 9 | Minimum peptide length to BLAST |
| `06_local_blast.py` | `--threads` | 8 | blastp threads |
| `04_igblast.py run-all` | `--samples` | `1-18` | Inclusive sample range |
| `04_igblast.py run-all` | `--n-reads` | 50000 | Reads to subsample per sample (0 = all) |
| `15_supplement.py` | `--rarefaction-results-dir` | `--results-dir` | Results directory used for the depth-caveat plot |
| `14`/`15` | `--formats` | `png` | Output formats (comma list, e.g. `png,pdf,svg`) |
| `14`/`15` | `--panels` | `all` | Render only a subset (14: `A,B,C,D,E`; 15: `null,rarefaction,upset`) |

## Figures

Every plot-producing script in this experiment with its exact output path. Paths
resolve from `RESULTS_DIR` (`plasma_bcr_data.py`): `RESULTS_DIR` = `$PLASMA_BCR_RESULTS_DIR` or the
canonical `results_dia_confirmed_no_pxd006939_ptm_holdout_mass_equiv` root, and `FIGURES_DIR` =
`<RESULTS_DIR>/figures`. Most scripts also accept `--results-dir` / `--figures-dir` to redirect,
which is how a comparison tree gets rendered without touching the canonical one.

### Manuscript panels

| Plot | Script | Output path |
|------|--------|-------------|
| Panel A — peptide-disposition funnel | `14_main_figure.py` | `<FIGURES_DIR>/panel_A_funnel.{png,…}` |
| Panel B — V(D)J track gallery | `14_main_figure.py` | `<FIGURES_DIR>/panel_B_track_gallery.{png,…}` |
| Panel C — CDR region composition | `14_main_figure.py` | `<FIGURES_DIR>/panel_C_region.{png,…}` |
| Panel D — individual/common circle | `14_main_figure.py` | `<FIGURES_DIR>/panel_D_individual_common_circle.{png,…}` |
| Panel E — retained by donor | `14_main_figure.py` | `<FIGURES_DIR>/panel_E_retained_by_donor.{png,…}` |
| Panel F — WGS variant recovery | `wgs_variant_figure.py` | `<RESULTS_DIR>/figures/panel_F_wgs_variant_recovery.{png,pdf,svg}` |
| Supp — matching null | `15_supplement.py` | `<FIGURES_DIR>/supp_null.{png,…}` |
| Supp — depth rarefaction | `15_supplement.py` | `<FIGURES_DIR>/supp_rarefaction.{png,…}` |
| Supp — BCR-supported UpSet | `15_supplement.py` | `<FIGURES_DIR>/supp_upset_bcr_supported.{png,…}` |

`14_main_figure.py` defaults to `--formats png`; `wgs_variant_figure.py` to `png,pdf,svg`.

### Analysis / exploratory plots

| Plot | Script | Output path |
|------|--------|-------------|
| Peptide tracks (per region) | `09_visualize_peptide_tracks.py` | `<FIGURES_DIR>/fig_tracks_{loc}.png`, `fig_tracks_CDR3.png`, `fig_position_density.png` |
| Sharing distribution / Jaccard / UpSets | `10_visualize_overlaps.py` | `<FIGURES_DIR>/fig_share_distribution.png`, `fig_pairwise_jaccard.png`, `fig_upset_validated.png`, `fig_upset_noncanonical.png` |
| Origin sankey | `11_origin_tree.py` | `<FIGURES_DIR>/fig_origin_sankey.{html,png}` |
| Depth rarefaction | `12_depth_rarefaction.py` | `<RESULTS_DIR>/12_depth_rarefaction/depth_rarefaction.png` |
| Matching null | `13_matching_null.py` | `<RESULTS_DIR>/13_matching_null/matching_null.png` |
| Hero / median mirror spectra (E3) | `17_fragment_evidence.py` | `<FIGURES_DIR>/hero_{n}_Ind{NN}_{pep}.{png,pdf,svg}`, `median_{n}_Ind{NN}_{pep}.{png,pdf,svg}` |
| Clonotype-sharing comparison | `clonotype_sharing_explore.py` | `/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/clonotype_sharing_explore/clonotype_sharing_compare.png` (hardcoded) |

`panels.py` holds the shared `draw_*`/`load_*` functions for these panels and produces no
output of its own. Figure scripts for other experiments live with their own code
(`experiments/hla/`, top-level `figures/`).

## Claim-strengthening experiments (E1–E6)

A set of add-on analyses that quantify how strongly the figure's claims can be made
(see `EXPERIMENTS_hyde.md` at the repo root for the claim/decision-rule rationale).
They run on an existing results tree, reuse the shared pools/IgBLAST, and write
self-contained result tables next to them. The tree is `PLASMA_BCR_RESULTS_DIR`, which falls back
to the canonical `results_dia_confirmed_no_pxd006939_ptm_holdout_mass_equiv` root, so a bare run
reports the canonical numbers; pointing them at a `results_fulldepth_<variant>/` tree from the
Snakemake sweep produces the comparison figures.

| # | What | Script(s) | Output (under the results root) |
|---|------|-----------|-----------------------------------------------|
| E1 | Donor-specificity null | `13` (len≥9) | `13_matching_null_len9/null_summary.tsv` |
| E2 | Germline-vs-SHM and framework-vs-CDR partition (descriptive; no null) | `16_imgt_partition.py` | `16_imgt_partition/peptide_strata.tsv` |
| E3 | MS fragment-ion evidence | `17_fragment_evidence.py` | `17_fragment_evidence/fragment_evidence.tsv`, `figures/{hero,median}_*.{png,pdf,svg}` |
| E4 | Clonal-lineage check | `18_clonal_lineage.py` | `19_clonal_lineage/clonal_lineage{,_summary}.tsv` |
| E5 | Human contaminant screen (confirmatory) | `06b_human_screen.py` | `06_blast/human_screen.tsv` |
| E6 | WGS personalized-proteome panel | `wgs_variant_recovery.py`, `wgs_variant_figure.py` | `21_wgs_variants/{recovery_matrix,donor_mapping,recovered_variants,gene_summary}.tsv`, `21_wgs_variants/donor_mapping_stats.json`, `figures/panel_F_wgs_variant_recovery.{png,pdf,svg}` |

E6 recovers per-donor germline variants from the de novo calls, so it is gated the same way the
matching chain is: `wgs_variant_recovery.py` takes `--dia-confirmed-root` (default the canonical
DIA root), `--mass-equiv/--exact` (default `--mass-equiv`), `--min-len` (default 9), plus
`--out-dir` and `--mapping`, all on its `recover` subcommand. It has no `--results-dir`:
candidates come from `load_candidates` against `PLASMA_BCR_RESULTS_DIR`, the one place the
population is decided. On the canonical tree that gate takes 149,114 ungated non-canonical
(donor, peptide) rows at score ≥ 0.9 and length ≥ 9 down to 68,369 DIA-confirmed rows (45.9%),
which dedup to 67,505 distinct (donor, I/L-collapsed peptide) pairs. That is not the funnel's
first bar: stage 05 runs at `min_len: 7`, so its 72,903 counts peptides this length-9 gate
never sees.

`recover` closes by writing `21_wgs_variants/donor_mapping_stats.json`: matched vs off-diagonal
recovery medians, the one-sided paired Wilcoxon test of matched > off-diagonal over donors, and
the number of donors whose matched cell beats every off-diagonal cell in its row. The
`mapping-stats` subcommand recomputes that JSON from an existing `donor_mapping.tsv`
(`wgs_variant_recovery.py mapping-stats --out-dir <results>/21_wgs_variants`), so a finished
recovery run does not have to be repeated to get it.

`22_annotate_variants.py` takes `recovered_variants.tsv` the rest of the way, asking EBI and
UniProt whether a recovered variant carries clinical evidence. It is run by hand and by nothing
else: it queries live endpoints, so it cannot be a Snakemake rule. Note what it does *not* trust.
Three of the eight donor FASTAs are offset from UniProt, because each was built on whichever
transcript the variant caller emitted, and one of them silently matched a real but unrelated
substitution at the same donor-frame position. Every position is therefore re-derived by content
-- revert the variant residue, find a unique window in the canonical sequence, require the landing
residue to be the reference -- and a window that stays ambiguous fails instead of guessing.

E2 uses IgBLAST's per-read `germline_alignment_aa` (pulled for matched reads with a
streaming `awk` pass over the multi-GB AIRR) to count somatic substitutions; E3 reads
the per-run alphabase `*_fragann_*.hdf` SpecLibs (`--hdf-dir`), whose fragment stores
hold the **observed** annotated spectrum (coverage / ions / explained intensity), so no
raw `.raw`/`.d` is needed.

E3 also renders mirror spectra: the observed spectrum upward against the AlphaPeptDeep
(`peptdeep`) predicted b/y spectrum downward, on the shared fragment grid. The SpecLibs
store `nce=0`, so `peptdeep_predict.py` calibrates the collision energy per peptide over
`--nce-grid` (default `20,45,2.5`, instrument `--instrument Lumos`), keeping the value
that maximizes spectral-contrast-angle similarity (`SA` in the title). Two sets are
written: `hero_*` (best b/y coverage, region-diverse) and `median_*` (`--n-median`, the
middle of the composite evidence distribution — representative rather than best, since de
novo score is ~0.99 for every retained peptide and cannot rank them). The pretrained
weights download to `~/peptdeep` on first use, so the first run must be on a login node
(compute nodes have no internet).

E2–E5 run across all four model variants with two SLURM arrays (one task per variant; the
analytic-null array also carries the E2 partition). E6 is a single job against the canonical
tree, not a per-variant array:

```bash
mkdir -p /fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/logs
sbatch experiments/plasma/bcr/run_claim_experiments.sbatch   # E3 + E4 + E5, 4 variants
sbatch experiments/plasma/bcr/run_null_analytic.sbatch       # E1 analytic null + E2 strata, 4 variants
sbatch experiments/plasma/bcr/run_wgs_variants.sbatch        # E6 (WGS variant recovery), canonical tree
uv run python experiments/plasma/bcr/collect_claim_results.py # consolidate E1–E5 -> claim_experiments_summary.md
```

## Caveats

This pipeline reproduces the collaborator's original analysis with idiomatic
structure. Correctness fixes have been applied (funnel numbers in step 07 are
computed from data, all counts are I/L-collapsed, all 18 individuals are shown),
and the original circular nr BLAST "validation" has been replaced by a local
contaminant screen (see *BLAST validation* below). The numbers in this section describe the
full-depth, ungated, exact-matching comparison tree rather than the canonical population, and
they use all available productive AIRR records rather than the historical 50k-read subset: 24,892
candidate donor-peptide pairs match the owner repertoire, 272 remain donor-specific
within the 18-person full-depth panel, and 252 are retained after the contaminant/
length filter. The matching null (`13_matching_null.py`, Fig. S1) remains supportive
but more conservative at full depth: observed 272 donor-specific pairs vs a
shuffled-peptide null mean of 3.29 (p=0.005, FDR=0.012) and a shuffled-repertoire null
mean of 135.42 (p=0.005, empirical FDR≈0.498). The retained peptides are also not
ordinary reference-proteome peptides: they are non-canonical by UniProt search and
localize to antibody variable-region reads, with most retained peptides overlapping
CDR regions. The following interpretation caveats remain open by design and bound how
strongly the results can be claimed:

- **Specificity depends on repertoire depth.** Every figure tree uses all available productive
  AIRR records. The rarefaction panel retains the historical 50k point only as a depth
  sensitivity comparison, showing how deeper repertoires make more public matches
  visible and shrink the donor-specific set.
- **No peptide-level de novo FDR.** There is no peptide-level FDR for the AlphaNovo
  score ≥ 0.9 cutoff. The matching step now has empirical nulls (`13_matching_null.py`,
  Fig. S1: shuffled-peptide and shuffled-repertoire) that bound the background rate of
  donor-specific self-hits, but the de novo calling FDR itself is still not characterised.
- **CDR3 is present but not dominant.** The most clonotype-specific region contributes
  24 retained peptides at full depth (5 IGH, 14 IGK, 5 IGL); the set is dominated by
  framework + CDR1/CDR2 peptides, which supports an antibody-variable-region narrative
  more strongly than a unique-clonotype narrative.
- **Region assignment uses one representative record.** `08_cdr_overlap.py` locates
  each peptide in the first matched record, so the hypervariable/framework split is
  somewhat arbitrary for peptides spanning multiple clonotypes.

### BLAST validation (addressed)

The original step BLASTed candidates against NCBI nr and called a peptide
"validated" when its top hit was an immunoglobulin. That is circular: candidates are
selected *because* they match the individual's antibody repertoire, and nr is
saturated with antibody sequences, so an Ig top hit is near-guaranteed and carries
no independent information (`HITLIST_SIZE=10` also risked hiding the only informative
outcome — a non-Ig match).

This is replaced by a local contaminant screen (`06_local_blast.py`). Candidates are
already non-canonical (no human-proteome match, step 02) and repertoire-matched (step
05), so their antibody origin is established upstream and is not re-asserted. The only
residual failure mode — that a peptide is actually a lab contaminant — is checked with
a local `blastp` against cRAP (all hits, no HITLIST truncation); peptides that match a
contaminant exactly (100% identity, full length) are removed, the rest are retained.

Residual limitation: this does not exclude a novel, uncharacterized non-antibody
protein absent from both the human proteome and cRAP. nr is deliberately not used for
invalidation, because short peptides hit unrelated cross-species proteins in nr by
chance, which would produce false invalidations.

A residual harmless detail: the score-cutoff sweep grids differ between `01`
(`-1, -0.5, 0, 0.5, 0.9`) and `03` (`-1, 0, 0.5, 0.9`).
