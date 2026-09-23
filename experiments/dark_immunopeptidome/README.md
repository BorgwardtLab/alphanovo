# Figure 6: noncanonical peptides in MPNST cell lines

The renderer preserves the accepted mass-spectrometry measurements and panel a–k
arrangement while rebuilding cytometry and library-normalized logos from the
collaborator's exported events and assay-encoded sequences. It also incorporates
the recorded exact genome/transcriptome source assignments.

## Build

From this checkout, with system-installed Arimo:

```bash
uv run --locked --extra dev --extra dark-immunopeptidome python -m experiments.dark_immunopeptidome.render \
  --flow-root /fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/updates/20260923/inputs/dropbox \
  --flow-samples /fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/updates/20260923/inputs/flow_samples.json \
  --genome-targets /fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/updates/20260923/inputs/genome/target_summary.csv \
  --ms-results /fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/outputs \
  --output-dir results/fig6_mpnst
```

`--schematic` and `--evidence-dir` can explicitly select the unchanged schematic
and DIA extraction. The default output is local and ignored. Outputs include PDF,
editable SVG, a 300-dpi proof, typography-corrected gating artwork, plotting tables,
compensated event Parquet files and `build.json` with input/code hashes, including
the original gating artwork. No search
or sequence-acceptance step is rerun.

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
- The GFP-positive inset uses the workspace GFP biexponential transform and APC
  logarithmic transform. Contours use a 256-square grid, one-bin Gaussian
  bandwidth and 10–90% integrated-density levels; exterior events are shown.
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
RNA-seq and renumbering are deferred. The manuscript uses the updated figure and
appends the original gating artwork as Supplementary Figure S8.

## Validation

```bash
uv run --locked --extra dev --extra dark-immunopeptidome python -m pytest \
  tests/unit/test_figure6.py tests/unit/test_figure6_flow.py \
  tests/unit/test_figure6_logo.py tests/unit/test_phase1_orfs.py \
  --basetemp=results/fig6_update/pytest_tmp
```

Scientific checks cover event matching, compensation, transforms, complete event
accounting, small FCS inputs, all-replicate displays, pooled background frequencies, greedy
Hobohm1 clustering, signed KL heights and unchanged source/matching behavior.
The build and manuscript validation records in the update package check actual
counts, hashes, figure bounds/fonts, compiled references and reconstruction.
