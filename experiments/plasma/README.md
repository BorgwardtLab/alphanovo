# Plasma cohort analyses

One cohort, 18 donors, two acquisitions. DDA spectra give AlphaNovo predictions that are
matched against each donor's antibody repertoire; DIA searches give FDR-controlled
identifications whose molecular origin is then assigned. Both halves live here because they
answer one question — how much of a plasma proteome is personal — from two directions.

| Directory | Contents |
|---|---|
| `bcr/` | The DDA/repertoire pipeline: numbered stages `01_aggregate_alphanovo.py` through `22_annotate_variants.py`, the shared matching core (`pipeline_core.py`, `bcr.py`), IgBLAST and pool builders, the Snakefile, and the SLURM runners. Needs `blastp` and IgBLAST, so it carries its own pixi environment. |
| `panels/` | Figure modules. One unlettered panel per file in PDF, PNG and SVG. The claim, encoding, numbers and caveat of every panel live in `plasma_figure_narrative.py`, which `unknown_pool_report.py` builds into the single browsable document. |
| `personal_proteome_panel/` | Per-donor variant proteomes: VEP plus `vcf2maf` turn a Mutect2 VCF into a MAF, then `vcf_to_fasta.py` and `merge_cohort_fasta.py` turn that MAF into per-donor and cohort FASTAs. |
| `tests/` | Tests for the analysis entry points below; panel tests live in `tests/unit/test_plasma_*.py`. |

Top-level entry points: `personal_origins.py` assigns each accepted DIA peptide an origin,
`ig_promiscuity_null.py` measures the repertoire background that origin is read against,
`unknown_pool.py` stratifies the peptides it could not assign, and `airr_to_fasta.py` builds the
per-donor repertoire FASTAs both of them search.

## One population, one floor

A peptide enters the analysis when its prediction resolved at least **9 residues**. The count is
of resolved residues, not of sequence length: a bag stands for a stretch the spectrum did not
order, so those residues carry mass and nothing else, and a peptide with six resolved residues
inside a thirteen-residue call says nothing about which protein it came from. The floor lives in
two places, one per side of the analysis, because the flat `bcr/` scripts cannot import the
plasma package: `fasta_match.MIN_RESOLVED_LENGTH` for the DIA/origin side and
`plasma_bcr_data.MIN_RESOLVED_LENGTH` for the DDA/repertoire side. Both are 9 and must move
together.

The matching relation is `alphanovo.cli.extend_fasta`'s, unchanged: an exact hit, then an
anchor-bag hit, then a mass-equivalent hit. Nothing in this directory adds a layer on top of it.

## What the floor is chosen from

`ig_promiscuity_null.py` measures the background the IG origin is read against. Every queried
peptide is redrawn as a composition-preserving scramble, and both arms are asked the same question
against the same 18 repertoires, per resolved length:

```bash
uv run --frozen python experiments/plasma/ig_promiscuity_null.py run \
  --search-dir $COHORT/combined_search_diann \
  --ig-manifest $DATA/plasma_ig_fasta/ig_fasta_manifest.tsv \
  --predictions-dir $PREDICTIONS \
  --out-dir $COHORT/ig_promiscuity_null
```

It reports two rates per length: the **match rate**, how often a peptide lands in at least one
repertoire, and the **promiscuity rate**, how often a peptide that landed anywhere landed in more
than one donor. The first bounds the IG origin, the second bounds *donor-specific*, which is the
claim the private-IG wedge rests on. Both arms are matched by exact substring, because a scramble
carries no bag pattern and no modified spelling; running the two wider layers on the observed arm
alone would compare a wide relation against a narrow one.

`promiscuity_by_length.tsv` carries the curve and `promiscuity_summary.json` the pooled rates at
the floor. The floor is read off that curve rather than assumed, so moving it means rerunning this
and looking at where the two arms separate.

## Personal proteome generation

Stage 2 of `personal_proteome_panel/` runs on a login node because the faithful generator
fetches RefSeq transcripts from NCBI Entrez, which compute nodes cannot reach. Submit the
SLURM stages from the repository root so `SLURM_SUBMIT_DIR` resolves the script directory.

## Origin assignment

```bash
sbatch experiments/plasma/run_personal_origins.sbatch                 # mass-equivalent
MATCHING=exact sbatch experiments/plasma/run_personal_origins.sbatch  # exact control
```

`run_personal_origins.sbatch` defaults to mass equivalence, the canonical relation for every
number in this experiment; `MATCHING=exact` runs the control. Either way the relation is
recorded in `personal_origins_summary.json`, so a rerun states which question it answered.

Under mass equivalence the relation is the one `alphanovo.cli.extend_fasta` applies when it decides
which predictions the search FASTA receives, asked in the same precedence: an exact substring hit,
then an anchor-bag hit for a prediction whose sequence carries an unresolved region, then a
mass-equivalent hit by swap table and by the carbamidomethyl-to-CG/GC spellings. Any narrower
relation downstream reports peptides as unexplained that the extension had already explained, which
is why the stages share `fasta_match.py` rather than each expanding queries their own way.

Expansion stays on the query side, so the databases are untouched and one scan serves the reference
proteome, the 18 repertoire FASTAs and the variant proteomes; the cost is that each peptide becomes
many search strings, bounded per peptide by `mass_equivalent.VARIANT_FAN_OUT_MAX` so a pathological
sequence is named rather than absorbed into an index that exhausts memory.

The bag and carbamidomethyl layers need the prediction that produced each peptide, which a DIA
report does not carry: it names a stripped sequence only. `--predictions-dir` supplies them and is
required. It must be the predictions this cohort's search FASTA was built from, or the relation
stops matching the one that admitted these peptides.

## The unexplained pool

`personal_origins.py` leaves the majority of the accepted cohort `unassigned` — 26,830 of the
48,995 DIA-confirmed peptides, 54.8%. As one block that class supports no claim, because a novel
protein product and a misread of albumin are both "not in the database". `unknown_pool.py` measures
how far each of those peptides sits from every searched source, and reports every rung beside a
pseudo-reversed copy of the pool that holds length, composition and the cleavage residue fixed.
That measurement is what the origin donut's outer ring now draws: 17,004 of the 26,830 are claimed
by the reference proteome (12,202) or by a donor's own antibody repertoire (4,802), against 670 of
the pseudo-reversed pool, and 9,826 are left unresolved.

```bash
DATA=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data
COHORT=$DATA/dia_search/lab_cohort_holdout_per_run_mass_equiv
DB=runs/plasma/unknown
uv run --frozen python experiments/plasma/unknown_pool.py ladder \
  --origins "$COHORT/personal_origins/peptide_origins.tsv" \
  --search-dir "$COHORT/combined_search_diann" \
  --reference-fasta /fs/pool/pool-mann-projects/Kathrin/Projects/09_Alphanovo/20260302_Lab_cohort/03_DIANN_output/20230606_Human_SwissProt_Isoforms_FASTA.fasta \
  --ig-manifest "$DATA/peptide_prism/plasma_ig_fasta/ig_fasta_manifest.tsv" \
  --source contaminant_uniprot=$DB/contaminants.fasta \
  --source contaminant_curated=$DB/thisp_contaminant.fasta \
  --source ig_germline:nt=$DB/ig_germline_nt.fasta \
  --source isoform_chess=$DB/chess.protein.fa \
  --source ncorf_nuorfdb=$DB/nuorfdb.fasta \
  --source observed_plasma=$DB/apd_plasma.fasta \
  --out-dir $DB/mass_equiv
uv run --frozen python experiments/plasma/unknown_pool.py report --in-dir $DB/mass_equiv
```

`--source label=path` adds any FASTA; suffix the label with `:nt` to translate it in all three
forward frames, which the immunoglobulin germline sets need because they are distributed as
nucleotides with no reading frame declared.

Every peptide is searched as itself and as every string one mass-equivalent substitution away, so
the pool of 26,830 becomes roughly a million search strings per pool. That is the relation the DIA
search itself matched under, and explaining its output under a stricter one would measure the
relation rather than the peptides. Run it with `sbatch experiments/plasma/run_unknown_pool.sbatch`,
which sizes the allocation for those two automata; the sbatch header carries the measured cost.

The extra databases are not in the repository. Fetch them once with
`runs/plasma/unknown/fetch_databases.sh`, which records the URL and release of each.

Three measurement choices govern the ladder and are recorded in
`unknown_ladder_summary.json`:

- `MAX_MISMATCH = 3`. Beyond three substitutions a 14-mer is closer to a random peptide than to
  its source, and the decoy rate confirms it.
- `ANCHOR_RUN_MIN = 10`, on the longest contiguous exact run rather than on the fraction of a
  peptide such runs cover. This is a dominance argument, not a claim that a coverage fraction
  cannot discriminate — it can, at 8x to 83x depending on the threshold. A run of 10 claims 15,043
  of the 26,830 observed peptides against 201 of the null, and a run of 13 claims 6,197 against 1.
  Below ten is where the null lives: 45.6% of it reaches exactly 7 and 49.6% lands in 8-9, against
  13.9% and 30.0% of the pool. A capped seed contributes its seed length without extension, so the
  measurement is a lower bound that a cap can only shrink.
- `COMMON_MODIFICATIONS`, a fixed list of 22 names. The full 2,859-entry UniMod table is not
  specific at any usable tolerance: 1,905 of 1,907 distance-one mass shifts match something in
  it, because amino-acid mass differences *are* modification masses. Residue-specific matching
  against the curated list takes that to 346 with 0 in the decoy. A mass-equivalent swap has zero
  mass shift by construction, so presence and this census are disjoint and the shift is always read
  from the peptide, never from a variant.

The result is two marginal measurements per peptide, not an ordered cascade: a distance to the
nearest source, split at zero into a verbatim and a mass-equivalent hit, and a longest exact run.
The residue is their intersection — further than `MAX_MISMATCH` from every source and carrying no
run of `ANCHOR_RUN_MIN`. `docs/diagrams/unknown-pool-logic.mmd` draws the whole flow.

A fourth choice governs the origin donut's outer ring rather than the ladder, and lives in
`source_explains`/`reassign`: a peptide is claimed by a source class when some member database
reaches it at no more than one substitution, or shares a contiguous exact run of `ANCHOR_RUN_MIN`
residues with it. Classes are assigned by priority — reference proteome (`reference`,
`isoform_chess`), then donor antibody repertoire (`repertoire`, `ig_germline`) — never by which
source is closest, because a `nearest` distance is k-mer seeded and is therefore a lower bound
whose tightness falls as the index grows. Two rungs the ladder measures are deliberately refused,
the pseudo-reversed pool reaching them nearly as often as the pool does: an unanchored
mass-equivalent variant, and an unanchored two- or three-substitution window. Four databases are
refused too. `contaminant_uniprot` and `ncorf_nuorfdb` coincide at only a few fold.
`contaminant_curated` beats its null well, but the reference or a repertoire reaches almost
everything it would claim first, leaving 151 peptides — caption material, not a wedge.
`observed_plasma` is excluded on principle rather than on strength: a peptide list is not a source
of protein, so another lab having published the sequence is independent evidence that the peptide
is real, not a statement of where it came from (715 of the unresolved carry it). Together those
refusals are why the ring claims 17,004 and not more.

### Figures

Eleven panels plus a shared legend into `runs/plasma/panels/unknown`, each `.pdf`/`.png`/standalone
`.html`. Render into a clean directory: the gallery refuses to build when the directory holds a
panel it does not recognise, and `anchor-coverage` and `evidence-by-tier` were removed with the
cascade, so their old rasters would trip that check.

```bash
PANELS=experiments.plasma.panels.unknown_pool_panels
for cmd in explanation-ladder source-reach public-evidence anchor-families misread-family \
           protein-census reassignment-null mass-shift distance-profile anchor-threshold \
           pool-legend; do
  uv run --frozen python -m $PANELS "$cmd"
done
uv run --frozen python -m $PANELS composition --origins "$COHORT/personal_origins/peptide_origins.tsv"
```

Four of these are main-figure panels: `protein-census` is panel c of the composite,
`reassignment-null` panel d, `misread-family` panel g and `explanation-ladder` panel i, so all four
have to be rendered into the composite's own directory as well.
```bash
for cmd in protein-census reassignment-null misread-family explanation-ladder; do
  uv run --frozen python -m $PANELS "$cmd" --out-dir runs/plasma/panels_gated
done
```

`anchor-threshold` went the other way: it was a main-figure panel and is now supplement-only. The
ring's claim rule has two halves, run length and distance, and the main figure draws the distance
ladder alone — two cells arguing for one rule asked the reader to certify the same decision twice,
and the run-length panel is the half whose right-hand ranking the protein census already carries on
a different denominator.

The series writes to a subdirectory rather than beside the manuscript panels because the composite
directory holds exactly the set the composite places, and `plasma_composite.load_blocks` names any
stem it cannot find. The seven panels and the legend the composite does not use would sit in that
directory contributing nothing, and a stale one would be indistinguishable from a current one.

The claim, encoding, numbers and caveat of every panel in both series live in one place,
`panels/plasma_figure_narrative.py`, and `unknown_pool_report.py` builds them into the single
browsable document. The build fails when a rendered data panel has no note, which is what stops
that document quietly going back to partial coverage.

`anchor-families` and `misread-family` index the reference FASTA to recover exact run coordinates,
which the ladder tables store only as a coverage fraction. Every other panel reads the tables alone.

Findings and reading order live in the manuscript, in the "unassigned majority" subsection of
`paper/sections/09_plasma_personalized_proteome_results.tex`. They used to be duplicated in
`docs/plasma_unknown_pool.md` and a figure index beside it; both are deleted, because two copies
of the same prose drifted every time a threshold moved and the paper is the copy that ships.

Every panel plus the standard analysis composes into one self-contained HTML report:

```bash
uv run --frozen python -m experiments.plasma.panels.unknown_pool_report
```

It writes `runs/plasma/unknown/plasma_unknown_pool_report.html` (5.1 MB, no network, no local
assets) and refuses to build if a declared panel has not been rendered or if a declared composite
is missing. The narrative it carries comes from the `PanelNote` entries in
`panels/plasma_figure_narrative.py`, so a claim lives beside the panel it describes rather than in
a document that can fall out of step with it.

## Canonical population

One population carries every panel, table and manuscript number for this experiment:
**mass-equivalent matching over the 1% DIA-confirmed AlphaNovo candidates**, with both halves read
from the same `no_PXD006939_ptm_holdout` checkpoint. It lives in two roots.

```text
/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dia_search/lab_cohort_holdout_per_run_mass_equiv
/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/results_dia_confirmed_no_pxd006939_ptm_holdout_mass_equiv
```

The first is the DIA and origin root, the second the BCR root. `panels/plasma_panel_data.py`
exports them as `DEFAULT_DATA_ROOT` and `DEFAULT_BCR_RESULTS_DIR` and derives
`DEFAULT_BCR_POOLS_DIR` from the BCR root's sibling `pools_fulldepth`; it is the only module that
names a `figure_data` path, and every panel module imports from it. The shared `pools_fulldepth`
and `igblast_fulldepth` inputs are unchanged.

Two other populations were built and are reported further down as comparisons. No code default
points at either, and neither belongs in the manuscript. Both were computed from the superseded
`peptdeep_retrained_2pp` predictions, so they differ from the canonical numbers by checkpoint as
well as by population.

- `results_fulldepth_*` -- all DDA candidates, ungated, exact matching. This is the population the
  manuscript text still quotes, which is why its numbers and the ones here differ.
- `results_any_hit_*_mass_equiv` -- sourced from every DIA-NN identification in the combined
  search, so it drops the requirement that AlphaNovo called the peptide at all. That is
  disqualifying rather than merely wider: the WGS-variant recovery and the score-calibration
  results are claims about de novo sequencing, and a population that admits peptides AlphaNovo
  never called cannot carry them. It stays a prose comparison here and nothing else.

## Panel series

The plotting commands read finalized tables and neither run searches nor alter them.

```bash
uv run --frozen python -m experiments.plasma.panels.ig_panels --help
uv run --frozen python -m experiments.plasma.panels.plasma_bcr_panels --help
uv run --frozen python -m experiments.plasma.panels.plasma_bcr_validation_panels --help
uv run --frozen python -m experiments.plasma.panels.plasma_sample_panels --help
uv run --frozen python -m experiments.plasma.panels.plasma_private_ig_panels --help
uv run --frozen python -m experiments.plasma.panels.plasma_literature_panels --help
uv run --frozen python -m experiments.plasma.panels.plasma_origin_donut --help
uv run --frozen python -m experiments.plasma.panels.plasma_origin_flow --help
uv run --frozen python -m experiments.plasma.panels.plasma_sankey --help
uv run --frozen python -m experiments.plasma.panels.plasma_sankey_plotly --help
uv run --frozen python -m experiments.plasma.panels.unknown_pool_report --help
```

Outputs default to `runs/plasma/panels`. Every cohort panel now defaults to the canonical
mass-equiv roots above, resolved through `panels/plasma_panel_data.py`; nothing defaults to
`lab_cohort_holdout_per_run` any more. That tree carries both the extended and the
canonical-control reports, which is what the matched `search-yield` panel reads.

The search-yield conversion annotation is computed independently for every fixed donor as
the exact `Confirmed AlphaNovo peptides / Novel FASTA entries` ratio from
`Ind*/dia_search_report.txt`, then summarized by the median and min-max range across all 18
donors. Its numerator accepts any AlphaNovo FASTA assignment. The blue search-yield stack is
stricter: every accession in the reported protein group must be AlphaNovo-derived.

`plasma_literature_panels` renders four analyses selected from primary-literature
precedents rather than visual similarity alone:

- AlphaNovo score against independent paired-DIA confirmation adapts Noble et al. (2024),
  Fig. 2a, DOI `10.1038/s41467-024-49731-x`.
- Cumulative peptide discovery over 10,000 random donor orders adapts Schwenk et al. (2017),
  Fig. 1, DOI `10.1021/acs.jproteome.7b00467`.
- Origin-stratified Neat/SPEC overlap adapts Zhang et al. (2020), Fig. 3C,
  DOI `10.1021/acs.jproteome.9b00607`.
- The two BCR specificity nulls apply the decoy-model warning in Boutz et al. (2014),
  Fig. 3D-F, DOI `10.1021/ac4037679`.

```bash
uv run --frozen python -m experiments.plasma.panels.plasma_literature_panels \
  --out-dir runs/plasma/panels
```

The score curve includes only candidates appended to a donor search FASTA; unappended
sequences were never testable. Its interval resamples the 18 donors, not peptide rows. The
rarefaction bands describe donor-order uncertainty and are not a hypothesis-test null. The
preparation panel reports donor-macro fractions. The BCR panel starts from the full length-9
candidate population, before donor-specific retention, so its null comparison is not
conditioned on the reported 294 positives.

### Mass-equivalence status

`personal_origins.py` and `alphanovo.cli.peptide_confirmations` run under either relation, so the
confirmation, origin and sample-overlap panels render mass-equivalent from a tree that carries
both artifacts. The BCR chain runs under either relation too (`bcr/pipeline_core.py`'s
`build_search_index`, `--mass-equiv/--exact` on `05_match_peptides_to_bcr.py`,
`12_depth_rarefaction.py` and `13_matching_null.py`), and the WGS variant-recovery stage takes the
same flag. `--mass-equiv` is the default on all of them, because the canonical population is the
mass-equivalent one and a plain rerun should reproduce it rather than a comparison; pass `--exact`
to reproduce the frozen exact numbers quoted below. See
"Mass-equivalent BCR matching" below for those numbers and for the two comparison populations.
The one stage with no mass-equiv mode is the PRISM dark track, which stays exact because it is
gated on an external Peptide-PRISM run: that gate's peptide set was produced under exact
matching, so expanding the query side here would score against a gate that never saw the
variants.

## DIA-confirmed population

The repertoire analysis can start from de novo predictions alone or from the subset a
paired DIA run independently identified at 1% FDR in the same donor. The gate is keyed on
the (donor, peptide) pair, because a sequence confirmed in one donor says nothing about
another. `load_candidates` in `bcr/plasma_bcr_data.py` is the one place that decides this and the
one place that applies the resolved-residue floor, so owner matching, depth rarefaction and the
IMGT partition cannot drift apart.

```bash
cd experiments/plasma/bcr
DIA=/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/dia_search/lab_cohort_jbd_epoch08_per_run
uv run --frozen python 05_match_peptides_to_bcr.py --dia-confirmed-root "$DIA"
sbatch --cpus-per-task=8 --mem=96G --time=08:00:00 --export=ALL,STAGE=16 run_dia_confirmed.sbatch
```

Stage 05 appends its summary to `RESULTS_DIR/REPORT.md` whatever `--out-dir` says, so a
gated rerun needs its own `PLASMA_BCR_RESULTS_DIR` with the upstream tables symlinked in.
Writing into an existing tree truncates the report of the run that produced its numbers.

## The matching relation in the BCR arm

`bcr/pipeline_core.py`'s `build_search_index(peptides_il, *, mass_equiv, modified, swap_table=None)`
mirrors `personal_origins.py`'s own query-side expansion: under `mass_equiv=True` it expands each
query peptide into its mass-equivalent single-substitution variants and, through `modified`, into the
carbamidomethyl-to-CG/GC spellings (`alphanovo.utils.mass_equivalent.build_variant_index`) before
building the Aho-Corasick automaton, and `membership()` translates a matched variant back to the
peptide(s) it explains. The anchor-bag layer cannot ride that scan, because a bag is a pattern rather
than a string, so it is searched per pool by `relation_hits`; searching it per pool is what keeps a
witness in one individual's repertoire evidence about that individual only.

`sequence_with_bags` and the modified spelling both come from the prediction CSVs and are carried
through `01_aggregate_alphanovo.py`, because neither is recoverable from the sequence afterwards.
The bag column is also what the resolved-residue floor reads, so dropping it would both narrow the
relation and admit peptides the floor exists to remove. `05_match_peptides_to_bcr.py`,
`12_depth_rarefaction.py` and the WGS variant-recovery stage all take the same
`--mass-equiv/--exact` flag, defaulting to `--mass-equiv`; stage 05's second pass
(`collect_records`, which locates the V/J/CDR3 record behind each donor-specific peptide) reuses
the identical `build_search_index` call rather than a second implementation, and stamps a
`matched_spelling` column onto every record naming the literal string the repertoire actually
contained.

The canonical BCR root is `results_dia_confirmed_joint_bidirectional_epoch08_mass_equiv`: the
1%-DIA-confirmed, AlphaNovo-only population from the joint-bidirectional checkpoint, matched under
`--mass-equiv`. Superseded trees from earlier checkpoints remain on disk and no code default points
at them.

Stage 12 and 16 SLURM commands (`MASS_EQUIV=1` appends `--mass-equiv`, `DIA_ROOT=` opts an ungated
population out of the DIA-confirmed gate):

```bash
RESULTS=.../plasma_bcr/results_dia_confirmed_joint_bidirectional_epoch08_mass_equiv
sbatch --cpus-per-task=8 --mem=64G --time=02:00:00 \
  --export=ALL,STAGE=12,MASS_EQUIV=1,RESULTS=$RESULTS experiments/plasma/bcr/run_dia_confirmed.sbatch
sbatch --cpus-per-task=8 --mem=96G --time=08:00:00 \
  --export=ALL,STAGE=16,MASS_EQUIV=1,RESULTS=$RESULTS experiments/plasma/bcr/run_dia_confirmed.sbatch
```

Submit from the repo root (the script resolves its own directory from wherever `sbatch` ran, but
the working directory it needs is `experiments/plasma/bcr` either way). Check status with
`sacct -j <job_id> --format=JobID,State,ExitCode,Elapsed`.

## The one document

```bash
uv run --frozen python -m experiments.plasma.panels.unknown_pool_report
```

`unknown_pool_report` writes `runs/plasma/unknown/plasma_unknown_pool_report.html`, the only
browsable artifact this analysis produces. It carries every rendered data panel with the four
things a reader needs from each: what its axes and colours encode, the numbers printed on it, the
claim it supports, and what it does not show. That text lives in `plasma_figure_narrative.py`, one
note per panel, so the document and the figure cannot disagree.

The build fails when a rendered data panel has no note, naming the stems. Partial coverage is the
failure mode this document is built to avoid, and it is invisible from the outside: a report with
thirty panels and thirty-four on disk reads exactly like a complete one.

It is self-contained. Plates are embedded as data URIs and every other reference is an in-page
anchor, so it can be copied or sent on its own. There was a second combined file, a panels-only
gallery holding the same artwork with half the text; it was redundant rather than complementary and
is gone, along with the per-panel HTML that existed to feed it.

## Composite

```bash
uv run --frozen python -m experiments.plasma.panels.plasma_composite
```

`plasma_composite` pastes the nine lettered manuscript panels and the search-yield legend strip
named in its `BLOCKS` layout into one 183 mm-wide PNG — 164.6 mm tall as the panels are currently
authored — at their native pixel size, and refuses to scale: a block wider than the double-column
canvas, or a stack over the 170 mm height ceiling (`plot_settings.max_figure_height_mm`),
is an error in the panel's authored width. A block is a row of columns rather than a bare row, which
is what lets the figure read left to right around its hinge: what the search bought and how the IG
signal splits on the left, the origin donut in the middle, and what its unassigned block turns out
to be made of on the right. Three blocks carry the nine panels — search yield with its legend
strip, the origin donut, and the protein census over the reassignment null; then the donor-spread
histogram, IG per donor and the misread family; then the antibody-domain coverage track and the
distance ladder. Letters run column-major through that arrangement, `a` to `i`, so a column holding
two panels is lettered top to bottom before the next column begins. Panels are placed flush because
each already carries internal white margin, and that margin reads as the gutter. Panel letters are
stamped here, at the top-left corner of each placed panel in reading order, at the 8 pt bold the
artwork spec exempts from the 5-7 pt band; the panel scripts stay unlettered so the layout owns the
order. A legend stem is placed but never lettered.
`PANEL_LETTERS` maps stem to letter, and the narrative reuses it so the walkthrough and the
figure cannot disagree.

Type inside a panel sits one step below the spec's ceiling, family-wide, and every size comes from
`panels/panel_style.py` rather than from a literal: a panel title is 6 pt
(`plot_settings.axes["label_size"]`), tick labels and x axis labels are 5 pt
(`plot_settings.font_sizes["small"]`), y axis labels stay at 6 pt, and no title, tick or axis label
renders at 7 pt any more. The compactness a 45.75 mm cell needs comes from using the shared
settings one step down, not from redefining them, which is why a panel imports these four constants
and never names a point size of its own.

```bash
uv run --frozen python -m experiments.plasma.panels.unknown_pool_report
```

`plasma_figure_narrative` writes no file of its own: `unknown_pool_report` owns the one HTML
document covering both plasma analyses and calls `narrative_sections` for the standard half of
it — the composite, then every panel with what it encodes, the counts printed on it, the claim it
carries, and what it does not show, followed by the nulls, the provenance of each tree, and the
open items. Panel rasters are inlined as data URIs and each plate is capped at the panel's own
pixel width, so a third-column panel is not blown up to look full-width. The scientific numbers in
the prose are authored, so the panels and the prose are regenerated together or not at all; the
render time and the composite's printed size are measured from the panel files each build reads.
Both the composite and the report default to `runs/plasma/panels_gated`, the directory holding the
gated manuscript panel set.

## Origin flows

```bash
uv run --frozen python -m experiments.plasma.panels.plasma_origin_donut origin-strata-pie
uv run --frozen python -m experiments.plasma.panels.plasma_origin_donut grouped-origins-pie
uv run --frozen python -m experiments.plasma.panels.plasma_origin_flow
uv run --frozen python -m experiments.plasma.panels.plasma_origin_donut alphanovo-origins-pie
```

`plasma_origin_flow` holds one command, and Typer collapses a single-command app onto the module
itself: it takes no subcommand name, and passing one is a stray argument rather than a selection.

`origin-strata-pie` draws two rings, so it reads two files that have to agree: `cohort_division.tsv`
for how many peptides the search left unassigned, and the ladder parquet for the measurement of
that same block. It raises rather than draws when the two disagree, because an outer ring on a
different denominator is the one error here a reader cannot see. `--ladder-dir` overrides the run;
`panel_style.LADDER_DIR` is the shared default, which is what keeps the ring and the pool's own
evidence panels on one run.

The AlphaNovo flow counts cohort-unique, I/L-collapsed sequences from
`peptide_confirmations.tsv`, splits them by whether they survived the canonical FASTA screen
and whether either paired DIA run confirmed them at `Q.Value <= 0.01`, then assigns confirmed
sequences with `personal_origins/peptide_origins.tsv`.

The Plotly Sankey shows coding-sequence, immunoglobulin, and Unknown peptides; Unknown is the
search-validated set with no match in the searched origin sources. The 14 Dark and 15
CDS-variant assignments are omitted because their target/decoy separation is materially
weaker or absent. The panel states the shown/full accepted-peptide denominator and its
hierarchical width encoding: group widths use `log10(group count + 1)`, while children divide
each group in proportion to `log10(child count + 1)`. Node labels retain exact counts.

Plotly static export uses Kaleido and a local Chrome installation. Install its browser once
with `uv run --frozen plotly_get_chrome -y`.
