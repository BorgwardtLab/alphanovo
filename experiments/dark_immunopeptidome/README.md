# Figure 6: noncanonical peptides in MPNST cell lines

The workflow has two commands: regenerate the scientific tables from recorded
search outputs, then render the figure from those tables, flow events and RNA.
Run both from the repository root with system-installed Arimo regular, bold and
italic fonts. Dependencies are pinned by `uv.lock`.

## Regenerate the tables

```bash
uv run --locked --extra dev --extra dark-immunopeptidome python -m experiments.dark_immunopeptidome.tables \
  --output-dir results/fig6_mpnst_tables
```

`tables.py` retains the peptide population, source assignment, ORF recovery,
interferon response and EpiScan overlap calculations. It produces
`mpnst_detections.csv`, `cell_line_counts.csv`, `orf_categories.csv`,
`c_terminal_response.csv`, `c_terminal_class_response.csv`,
`phase1_orf_hits.csv`, `phase1_orf_recovery.csv`, `screen.csv`,
`screen_overlap.csv` and `screen_reidentified.csv`. It also extracts the
original reference-header associations into `orf_gene_map.tsv` for RNA source
mapping. `tables.json` records the command, revision and input/code hashes.

Inputs are the recorded DIA-NN report, searched FASTA and extension manifest,
per-well predictions, source matches, contaminant references, phase-1 ORF
catalogue, recorded SNV matches and screen workbook. Their locations remain in
`data.py`, `mpnst_dia.py` and `phase1_orfs.py`; they are read without modification.
The calculation reuses `alphanovo.utils.peptides.normalize_peptide_sequence`
and `alphanovo.utils.mass_equivalent`. It retains canonical precedence,
I/L equivalence, the existing substitution-depth limit, and the original assay
threshold. It does not rerun inference or DIA searches.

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
`--evidence-dir` selects the recorded DIA extraction; its default is the
`evidence` directory under `data.INPUTS_DIR`.
The mirror, fragment mass errors and chromatograms all use this extraction.
Plot, legend and fragment-label positions use the approved measured layout.
Calculations and axis scales use the supplied data; canvas overflow fails.
Typography, colours, axes and default legend spacing come from the shared
`alphanovo/utils/figures/` toolkit. The current appearance is preserved; this
change does not reconcile the different styling in other figure workflows.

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
  tests/unit/test_figure6.py tests/unit/test_figure6_flow.py \
  tests/unit/test_figure6_logo.py tests/unit/test_phase1_orfs.py \
  tests/unit/test_figure6_rna.py \
  --basetemp=results/fig6_update/pytest_tmp
```

These tests cover population and source rules, event verification and
compensation, complete event accounting, coordinate registration, logo
weighting, gene averaging, ambiguous mappings, overlapping groups and RNA
exclusions. For a rendering change, compare regenerated tables and the emitted
figure with the previous render, requiring identical pixels and retained values,
editable PDF/SVG text and unchanged dimensions. View the final artwork at native
resolution. The workflow is specific to this figure; changing its content may
require measuring a new layout.
