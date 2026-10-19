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
mapping. `tables.json` records input/code hashes and table sizes.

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

The renderer adds the recorded exact genome/transcriptome source assignments
without changing detection membership. `--evidence-dir` selects the recorded
DIA extraction; its default is the `evidence` directory under `data.INPUTS_DIR`.
The mirror, fragment mass errors and chromatograms all use this extraction.
The figure layout, labels, measured legend space and editable text are preserved.

Outputs include `figure_6.pdf`, `figure_6.svg`, `figure_6.png`, the scientific
tables, compensated event Parquet files under `flow/`, logo weights/frequencies/
heights under `logos/`, RNA values and source associations under `rna/`,
standalone keys under `legends/`, and the unlettered DIA export under `evidence/`.
`build.json` records the command, input/code hashes and resolved font hashes.
Outputs default to ignored local directories; input storage is protected.

## Fixed artwork

`assets/fig6_schematic.svg` is the prepared editable workflow;
`assets/gating.pdf` preserves the supplementary gating artwork with editable
labels. `assets/sorting_display.json` records the original axis ticks and gate
vertices. `assets/provenance.json` identifies their original sources, hashes and
producing revision. `--schematic` and `--sorting-display` can select replacements.
Artwork is consumed directly, without reconstructing its labels and geometry at
render time. The renderer checks the schematic dimensions and text bounds.
The measured contour is still recalculated from the supplied events and
registered to the recorded display coordinates.

## Calculations retained for the figure

- `flow.py` verifies CSV events against the raw FCS and workspace, checks the
  spillover matrix, compensates once and retains every biological replicate.
  Histograms use the recorded transforms, retain raw counts and account for
  underflow, overflow and nonfinite events. Display smoothing and probability
  contours use the existing settings. `flow_display.py` changes display
  coordinates without changing density, contour levels or event membership.
- `logo.py` uses the shared I/L normalization, spelling the merged residue as L
  for the existing logo. Original assay sequences remain in the exports.
  Pooled background frequencies, greedy Hobohm1 weights, zero pseudocounts and
  signed KL heights are unchanged. Glyph outlines encode heights; labels remain
  editable text.
- `rna.py` averages the supplied gene CPM over all twelve samples, including
  zeros, and plots distinct genes with mean CPM > 0. GENCODE v42 GTF identifiers
  resolve all recorded candidate genes; ambiguous assignments and overlapping
  groups are retained. The RNA tables record source associations and explain
  exclusions caused by missing mappings, missing RNA or zero expression.
  Gene expression is not used as evidence of a particular transcript isoform.

Separate binding analyses, screening/presentation audits, transcript/sample
RNA diagnostics and manuscript/LaTeX automation are outside this workflow.

## Validation

```bash
uv run --locked --extra dev --extra dark-immunopeptidome python -m pytest \
  tests/unit/test_figure6.py tests/unit/test_figure6_flow.py \
  tests/unit/test_figure6_logo.py tests/unit/test_phase1_orfs.py \
  tests/unit/test_figure6_rna.py \
  --basetemp=results/fig6_update/pytest_tmp
```

These tests cover population and source rules, event verification and
compensation, transforms, complete event accounting, replicate displays, logo
weighting, gene averaging, ambiguous mappings, overlapping groups and RNA
exclusions. For a rendering change, compare regenerated tables and the emitted
figure with the previous render, and view the final artwork at native resolution.
