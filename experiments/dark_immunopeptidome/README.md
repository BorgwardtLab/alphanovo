# Figure 6: noncanonical peptides in MPNST cell lines

The workflow has two commands: regenerate the scientific tables from recorded
search outputs, then render the figure from those tables, flow events and RNA.
Run both from the repository root with system-installed Arimo regular, bold and
italic fonts. Dependencies are pinned by `uv.lock`.

## Regenerate the tables

```bash
uv run --locked --extra dev --extra dark-immunopeptidome python -m experiments.dark_immunopeptidome.tables \
  --binding-predictions /fs/pool/pool-mann-borgwardt/alphanovo/mpnst/episcan_binding/20261008_20261008T153936Z/binding_predictions.csv \
  --source-matches results/beam10_window_bags_source_matches/source_matches.csv \
  --output-dir results/fig6_mpnst_tables
```

`tables.py` retains the peptide population, source assignment, ORF recovery,
interferon response and EpiScan overlap calculations. It produces
`mpnst_detections.csv`, `cell_line_counts.csv`, `orf_categories.csv`,
`c_terminal_response.csv`, `c_terminal_class_response.csv`,
`phase1_orf_hits.csv`, `phase1_orf_recovery.csv`, `screen.csv`,
`screen_overlap.csv`, `screen_reidentified.csv` and `response_screen.csv`.
Reference-header associations in `orf_gene_map.tsv` support RNA source mapping.
`tables.json` records the command, revision and input/code hashes.

Inputs are the recorded DIA-NN report, searched FASTA and extension manifest,
per-well predictions, source matches, contaminant references, phase-1 ORF
catalogue, recorded SNV matches and screen workbook. Their locations remain in
`data.py`, `mpnst_dia.py` and `phase1_orfs.py`; they are read without modification.
The calculation reuses `alphanovo.utils.peptides.normalize_peptide_sequence`
and `alphanovo.utils.mass_equivalent`. It retains canonical precedence,
I/L equivalence, the existing substitution-depth limit, and the original assay
threshold. It does not rerun inference or DIA searches.

Generate the source table from all retained UHGP subjects before rebuilding the
MPNST tables:

```bash
uv run --locked --extra dev --extra dark-immunopeptidome python -m experiments.dark_immunopeptidome.source_screen \
  --analysis /fs/gpfs41/lv07/fileset03/home/b_mann/lebedev/alphanovo/analysis_results/beam10_window_bags_novel_blast \
  --output-dir results/beam10_window_bags_source_matches
```

`--analysis` supplies `per_peptide.tsv` and `reference_gap_per_group.tsv` from the
existing searches. `--package`, `--blast-root` and `--uhgp-metadata` select the
original delivery, retained hit tables/query map and taxonomy, respectively.
The command retains every qualifying subject in the five screened genera,
records reversed-control hits separately, reports missing taxonomy and preserves
bovine/construct evidence. It exports the complete annotated delivery,
`candidate_shortlist.csv` and `source_matches.csv`; input hashes and coverage
counts are recorded alongside them. Original evidence tables are read-only.

The construct / viral protein reference covers the complete cell-line collection.
A matching reference protein does not establish that a construct was introduced
into the particular stock. Interpret these matches within the cell line that
supplied the MS evidence. Source flags come from the screened DIA-confirmed novel
groups and their recorded alternatives; they do not constitute an independent
source search of every sequence in the experimental assay library.

`--source-matches` is required so the old selected-hit annotation is not silently
reused. `--source-manifest` defaults to
`/fs/pool/pool-mann-projects/Lebedev/dark/shared/beam10_window_bags_merged/merged_manifest.json`.
Source accessions expand to their representative and every member's recorded
sequence and predicted sequence, with I/L normalization. This happens after
reading accepted DIA detections and before population counts, ORF annotation and
assay selection. Matches remain visible as `Source match` in the detection matrix;
canonical assignments retain precedence. The complete assay overlap records a
`source_match` flag and prevents an excluded assay sequence from re-entering
through another mass-equivalent DIA sequence. Measured assay values are retained.
The downstream reidentified screen, strong-binder subset and motif inputs follow
these exclusions. The original bacterial screen covers mass-equivalent queries
through depth 1; the MPNST/assay overlap still uses the existing depth-2 rule.

`--binding-predictions` supplies recorded NetMHCpan 4.2 HLA-A02:01 predictions
with `peptide`, `allele`, `score_el` and `rank_el_percent` columns. Its original
command and model records are beside the CSV in `raw/command.json` and
`receipt.json`. Predictions join by exact assay spelling, preserving I and L,
and must cover every retained reidentified peptide once. Predictions generated
before source exclusion can include additional peptides. `response_screen.csv`
selects EL ranks below 0.5% and re-ranks the experimental responses; it retains
the experimental binder cutoff of mean weighted log2 fold change >0.3.
The input CSV is included in the existing provenance hashes.

## Render

```bash
uv run --locked --extra dev --extra dark-immunopeptidome python -m experiments.dark_immunopeptidome.render \
  --flow-root /fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/updates/20260923/inputs/dropbox \
  --flow-samples /fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/updates/20260923/inputs/flow_samples.json \
  --genome-targets /fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/updates/20260923/inputs/genome/target_summary.csv \
  --rna-dir /fs/pool/pool-mann-borgwardt/alphanovo/mpnst/RSEM \
  --gene-reference /fs/pool/pool-mann-projects/Lebedev/dark/pxg/ref/gencode.v42.primary_assembly.annotation.gtf.gz \
  --orf-gene-map results/fig6_mpnst_tables/orf_gene_map.tsv \
  --ms-results results/fig6_mpnst_tables \
  --output-dir results/fig6_mpnst
```

The renderer reads CSVs from `--ms-results` and adds recorded exact
genome/transcriptome assignments without changing detection membership.
The genome scan must cover every retained source-unassigned peptide; extra rows
are allowed only for peptides now explicitly assigned to `Source match`.
`--evidence-dir` selects the recorded DIA extraction; its default is the
`evidence` directory under `data.INPUTS_DIR`.
The mirror, fragment mass errors and chromatograms all use this extraction.
Plot, legend and fragment-label positions use the approved measured layout.
The response and replicate plots use `response_screen.csv`, with thin label
connectors without arrowheads. The response plot matches the replicate plot's
29 mm width. The threshold is documented above rather than printed in the artwork.
The positive nonamer logo still uses the complete `screen_reidentified.csv`.
Calculations and axis scales use the supplied data; canvas overflow fails.
Typography, colours, axes and default legend spacing come from the shared
`alphanovo/utils/figures/defaults.py` settings. The visual baseline is Arimo at
6 pt for body text, titles, axis labels, ticks, annotations, fragment labels and
legends, with explicit 5 pt exceptions for the dense contour and C-terminal
residue-class key. Panel letters are 7 pt, bold and upright. Ticks point outward
with 2 pt major / 1 pt minor lengths, 2 pt padding and 0.25 pt strokes; spines
are 0.33 pt, with top/right spines hidden by default and grids off. Legends use
the shared frameless standard or compact spacing. Chromatograms interpolate
the complete shared blue-to-coral ramp in fragment m/z order; ppm markers use
the shared small marker area in pt².

The explicit 180 × 169.914 mm canvas and measured panel coordinates remain fixed.
Exports retain that canvas at the shared 300 dpi, with editable PDF/SVG text and
no tight cropping. The 88 mm single-column and 180 mm double-column presets in
the shared toolkit do not impose a universal height ceiling. Check the assembled
figure together with its separately maintained manuscript caption against the
shared caption-dependent artwork guidance. This migration covers the shared
toolkit and Figure 6; other figure families can adopt the baseline separately.

Outputs include `figure_6.pdf`, `figure_6.svg`, `figure_6.png`, the scientific
tables, compensated event Parquet files under `flow/`, logo weights/frequencies/
heights under `logos/`, RNA values, source associations and exclusion reasons
under `rna/`, and the supplementary gating artwork under `gating/`.
All DIA plots remain in the assembled figure. Legends are composed in memory;
standalone legend and DIA exports are omitted.
`build.json` records the command, input/code hashes and resolved font hashes.
Outputs default to ignored local directories; input storage is protected.

## Fixed inputs and calculations

`assets/` holds the editable workflow, supplementary gating artwork, sorting
axis ticks and rectangular gate bounds, with source hashes in `provenance.json`.
These are fixed artwork inputs; measured contours are recalculated from events.

- Shared peptide normalization and FASTA search preserve I/L equivalence,
  substitution depth, canonical precedence and deterministic ORF selection.
- Flow events are verified against FCS/workspace records, compensated once,
  and counted including events outside the display. All replicates are retained.
- Logos merge I/L before greedy Hobohm1 weighting, use the pooled assay
  background and calculate signed KL heights without pseudocounts.
- RNA joins accessions to all eligible header gene links, averages every sample
  including zeros, retains overlapping groups, and plots distinct genes with
  mean CPM > 0.
  Exclusion reasons distinguish missing assignments, unresolved genes, missing
  RNA and zero expression. Source records can be recovered from the hashed
  inputs; they are not copied into every RNA association.

## Validation

```bash
uv run --locked --extra dev --extra dark-immunopeptidome python -m pytest \
  tests/unit/test_bacterial_source_annotation.py tests/unit/test_figure6.py tests/unit/test_figure6_flow.py \
  tests/unit/test_figure6_logo.py tests/unit/test_phase1_orfs.py \
  tests/unit/test_figure6_rna.py tests/unit/test_figure_style.py \
  --basetemp=results/fig6_update/pytest_tmp
```

These tests cover all-member source exclusion, canonical precedence, prevention
of assay re-entry through mass equivalence, exact prediction joins and
selection, event verification and compensation, complete event accounting,
coordinate registration, logo weighting, gene averaging, ambiguous mappings,
overlapping groups and RNA exclusions. The shared styling tests in
`tests/unit/test_figure_style.py` check rendered typography, ticks, spines, line widths,
axis-manager access and physical exports. Re-render into an isolated
`--output-dir` with the same recorded inputs. For this intentional styling
change, require identical scientific tables and panel positions, check canvas
overflow and editable PDF/SVG text, and review the final artwork at its physical
size; pixel identity is not required. Subsequent code-only changes should
preserve both pixels and retained values unless a visual change is requested.
