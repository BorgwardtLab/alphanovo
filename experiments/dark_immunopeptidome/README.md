# Figure 6: noncanonical peptides in MPNST cell lines

The renderer preserves the accepted mass-spectrometry measurements and uses a
four-row a–l arrangement in narrative order. Panels a–d show sources, ORF
counts by prior peptide evidence, peptide counts and interferon response. Panel e
compares source-gene RNA to the left of the compact workflow f. Panels g–j show the pooled library,
screen response, screen replicates and the positive 9-mer logo. Panel k shows
peptide pulsing beside l, which shows the recorded DIA extraction. The fixed canvas
is 180 mm wide and at most 170 mm high. Axis labels are 7 pt; panel c's cell-line
sample IDs use 6 pt. Titles, ticks, general annotations and workflow text are 6 pt;
compact sorting labels and ticks use the 5 pt floor. Fragment labels and the
peptide sequence are 7 pt; composite letters are bold 7 pt. Fragment numbers
use full-height digits, and displaced ion labels have gray dashed leaders to
their peaks, visually distinct from the measured sticks. Cleavage marks around
the peptide sequence use physical offsets from the rendered residue positions.
Mirror peaks and fragment-elution curves use the same shared stroke width as Figure 4.
Panel b shows absolute ORF counts without catalogue denominators; “no prior” /
“peptide evidence” appears on two lines and refers to the GENCODE annotation. Plot
edges align within rows, and the two panel-c y-labels share the same horizontal
position. Panel e's
title identifies RNA expression; peptide-to-gene mapping coverage remains in
the RNA audits rather than the title.
The fragment-ion key sits beside the elution curves in panel l and is also
exported as an independent artifact; it is not repeated in the workflow.
Condition keys identify control and treatment within panels g and k, with
separate standalone keys for pooled-library and peptide-pulsing conditions.
The bubble-size key sits beneath d, with a compact class-colour key beside d
and a second class-colour key beside j. All reserve their measured dimensions
in the layout and use the same palette. The compact workflow
resizes construct cells to their rendered labels and keeps complete cell
descriptions within its canvas. Input cytometry records retain their original
e/f/i identifiers; displayed lettering follows the new narrative order.
The workflow uses the `0.725` width preset, with RNA centred vertically beside
it to reduce the gap between panels while preserving readable typography.
The flow-cytometry plot in f uses a square axes box; its recorded density,
outliers and gate coordinates are unchanged.
Panel i retains every observed point and tightens the negative axis margins;
two peptide annotations approach from above the main cluster and the third
from below-right, with arrowheads touching the highlighted circles.
The shared residue key identifies colours without attaching detection counts
to the motif. Exact class detection counts remain in the plotting tables.

## Build

From this checkout, with installed Arimo regular and bold faces, first extract
the existing reference-header associations into an explicit local map. This
reads accepted source IDs and their original headers, without searching
sequences or reconstructing unavailable gene assignments:

```bash
uv run --locked --extra dev --extra dark-immunopeptidome python - <<'PY'
from pathlib import Path

import pandas as pd

from experiments.dark_immunopeptidome import data, rna

rna.extract_orf_gene_map(
    Path("results/fig6_mpnst/inputs/orf_gene_map.tsv"),
    pd.read_csv(data.ARTIFACTS_DIR / "mpnst_detections.csv", keep_default_na=False),
    data.ARTIFACTS_DIR,
)
PY
```

Render with the supplied per-sample CPM and GENCODE v42 reference:

```bash
uv run --locked --extra dev --extra dark-immunopeptidome python -m experiments.dark_immunopeptidome.render \
  --flow-root /fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/updates/20260923/inputs/dropbox \
  --flow-samples /fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/updates/20260923/inputs/flow_samples.json \
  --genome-targets /fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/updates/20260923/inputs/genome/target_summary.csv \
  --rna-dir /fs/pool/pool-mann-borgwardt/alphanovo/mpnst/RSEM \
  --gene-reference /fs/pool/pool-mann-projects/Lebedev/dark/pxg/ref/gencode.v42.primary_assembly.annotation.gtf.gz \
  --orf-gene-map results/fig6_mpnst/inputs/orf_gene_map.tsv \
  --ms-results /fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/outputs \
  --output-dir results/fig6_mpnst
```

`--schematic`, `--evidence-dir` and `--sorting-artwork` select the original
workflow, recorded DIA extraction and vector artwork supplying sorting gates.
Outputs are local and ignored: PDF, editable SVG, 300-dpi PNG, independent
unlettered keys, typography-corrected supplementary gating artwork, plotting
tables, compensated event Parquet files, RNA values/associations/coverage audits
and `build.json` with input/code and resolved regular/bold/italic font hashes.
The unlettered DIA panel is also exported to `evidence/panel_l.pdf`, `.svg` and
`.png` for separate inspection.
Input storage is protected against output writes. No search or
sequence-acceptance step is rerun.

## Shared figure

The current shared publication PDF is
`/fs/pool/pool-mann-borgwardt/alphanovo/mpnst/figures/figure6/figure_6.pdf`.
The same directory holds the editable SVG, 300-dpi PNG, standalone panels and
keys, plotting tables, RNA audits and cytometry display records. `build.json`
records the producer command and input/code hashes; `provenance/` holds the
explicit ORF-to-gene map and publication metadata identifying the producing
Git revision. Render locally, inspect the artwork, then copy the accepted
outputs to this directory and update the manuscript's
`figures/fig6/fig6.pdf`, caption and panel references together.

## Scientific inputs and calculations

- `render.frozen_ms_tables` reads the original PR #287 results, verifies the
  unchanged screen membership/threshold and per-condition measurements, and
  assigns exact I/L genome/transcriptome matches their own source category.
- `flow.py` checks every CSV against its workspace population count, identifies
  the same events in raw FCS by scatter coordinates, verifies raw fluorescence
  at CSV precision, checks the FCS and workspace spillover matrices, and applies
  compensation exactly once. Exported populations are never gated again.
- Histograms use the recorded APC logarithmic transforms and 256 bins. Display
  smoothing uses a Gaussian standard deviation of 0.05 log10 intensity units,
  reflected display boundaries and truncation at four standard deviations.
  Every biological replicate is drawn with its condition colour and solid
  outline, with replicate opacity 1.0/0.72/0.46 and fill opacity 0.12. Artwork
  legends identify conditions only; replicate definitions and gated-cell counts
  are in the manuscript caption and supplementary population table.
  Each smoothed curve is normalized to its own maximum. Raw counts and
  unsmoothed peak-normalized values are retained beside the smoothed values. Underflow, overflow and nonfinite counts are
  separate; values are not clamped into displayed edge bins.
- Contours are calculated using the recorded workspace GFP biexponential and
  APC logarithmic transforms, a 256-square grid, one-bin Gaussian bandwidth and
  10–90% integrated-density levels; exterior events are shown.
  `flow_display.py` registers these coordinates to the original artwork's
  labelled ticks using a calibrated biexponential display, preserving density
  values, outliers, contour levels and histogram processing. The original four
  vector gates are annotated top-to-bottom as 0.5%, 2%, 10% and 20%, with external
  leaders. `flow/display_calibration.json` records the display calibration and
  artwork-derived geometry, without claiming recovered numerical sorter
  thresholds. Contours and outliers use the same shared gray.
- `logo.py` merges I into L before background counting, Hobohm1 clustering
  and position-frequency calculation. Original assay sequences remain in
  `tested_assay_encoded.fa` and the weights tables. One pooled
  residue background covers all tested peptides, regardless of response or
  length. Positive sequences are processed in stable screen-rank order.
  Hobohm1 joins unassigned sequences to the first representative with identity
  strictly greater than 0.63; each sequence has weight 1/cluster size. There are
  no pseudocounts. At position i, D=sum(p log2(p/q)); signed heights are
  D*p*sign(log2(p/q)), with zero height for unobserved residues. Weights,
  frequencies, heights and FASTA/PSSM files are saved.
- This is a repository implementation of the published
  [Seq2Logo method](https://doi.org/10.1093/nar/gks469), not execution of the
  proprietary Seq2Logo 2.2 distribution. Its official download requires an
  academic request and an emailed download link.
- `gating.py` retains the collaborator's original gates, event images, histograms
  and sorting annotations. It replaces selectable labels and their duplicated
  Illustrator glyph outlines with editable Arimo text, preserving scientific
  paint operations. Logo glyph shapes are paths because their heights encode
  data; labels and other text stay editable.

## Provenance

The preceding package at
`/fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/` is unchanged. Its `inputs/`,
`outputs/` and `provenance/` document the existing MS population, source screening,
ORF recovery, selected DIA extraction and original schematic. Large search inputs
remain in place and are referenced by the original upstream manifest.

The update at
`/fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/updates/20260923/` contains the
original Dropbox archive/files, hashes, explicit replicate mapping, small genome
mapping results, local-correction provenance, code snapshot/patch and all derived
values. It records Overleaf commit `611b2b9a101b640e167cfa5ccfd01640f33ab90e`.
The local revision adds RNA and renumbers DIA evidence to l. Manuscript changes
are prepared as a patch and compiled locally before any confirmed external
write. Include the artwork at `width=180mm`, centered inside `breakablefigure`,
so the caption can continue onto the next page without reducing typography.

## RNA comparison and diagnostics

`rna.py` reads the twelve supplied gene CPM tables unchanged, aligns unique
gene identifiers and calculates one arithmetic mean per gene over all twelve
samples, including zeros. Every group applies mean CPM > 0. The groups are all
expressed genes, canonical CDS peptide-producing genes and source-assigned
noncanonical peptide-producing genes. Genes are deduplicated within groups,
every supported ambiguous candidate is retained, and groups may overlap. Gene
sets use the union of peptide detections across both IFNγ conditions; RNA
treatment status is undocumented.

Associations use accepted DIA report rows, original reference headers, the
extension manifest, frozen phase-1 ORF hits and recorded detected SNVs. GENCODE
v42 resolves gene, transcript and protein identifiers. Group membership follows
the frozen accepted peptide populations, including recorded CDS candidates
attached to accepted noncanonical peptides; source types remain visible in the
association audit. Matching relations, recorded spellings and provenance are
retained. Unavailable matched spellings or depths remain empty. Missing mappings
are reported, not reconstructed.

`rna/rna_gene_means.csv` preserves individual CPM values and their mean;
`rna/rna_values.csv` contains the plotting groups. Association, peptide and group
audits report coverage, unresolved identifiers, missing RNA and zero-expression
exclusions. The panel and caption disclose measured noncanonical coverage; the
preliminary planning count is not an acceptance target. Historical significance
stars are not copied and no new significance test is applied.

The supplementary source-gene diagnostic covers every accepted noncanonical
peptide and distinguishes detected source-gene RNA, supported genes with zero
CPM in all supplied samples, and unresolved sources. It also reports positive
sample counts. The supplied files do not establish specific transcript/isoform
expression, which requires transcript-level RNA results and explicit
ORF-to-transcript assignments. An unresolved source or zero CPM does not prove
peptide splicing: the process may join fragments of expressed donor proteins
without a transcript encoding the final peptide contiguously.

## Validation

```bash
uv run --locked --extra dev --extra dark-immunopeptidome python -m pytest \
  tests/unit/test_figure6.py tests/unit/test_figure6_flow.py \
  tests/unit/test_figure6_logo.py tests/unit/test_phase1_orfs.py \
  tests/unit/test_figure6_rna.py \
  --basetemp=results/fig6_update/pytest_tmp
```

Scientific checks cover event matching, compensation, transforms, complete event
accounting, small FCS inputs, all-replicate displays, pooled background frequencies, greedy
Hobohm1 clustering, signed KL heights, calibrated gate registration, gene
averaging, ambiguous identifiers, overlapping groups, missing assignments,
zero filtering and unchanged source/matching behavior.
The build and manuscript validation records in the update package check actual
counts, hashes, figure bounds/fonts, compiled references and reconstruction.
