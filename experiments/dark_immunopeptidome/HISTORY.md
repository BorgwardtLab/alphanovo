# Figure 6 reproduction history

Date: 2026-09-13. Scope: reproduce the existing manuscript figure exactly,
retain only its required runtime code and inputs, and make the data and
provenance accessible from the pool share.

## Starting point

The worktree is `alphanovo/worktrees/fig6_mpnst`, on
`feat/hanjun_figures_repro`, associated with
[PR #287](https://github.com/MannLabs/alphanovo/pull/287).
At the start of this migration, the branch was at `e54e23ab`. The current
Figure 6 renderer and several analysis modules were untracked; the committed
entry points still described the older HL1/HL2 figures.

The required reference was `results/fig6_mpnst/figure_6.pdf`. Its bytes matched
`manuscripts/nature_biotech/figures/fig6/fig6.pdf` in the main checkout, the
artwork included in the current `build/sn-article.pdf`. That reference and the
manuscript files were preserved. The reference SHA-256 is:

```text
3b735c7f588fc4636641672ebe92dc6efd3baf8a8153055894385913091d6614
```

## Shared inputs and provenance

Created `/fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/` with three roles:

| Directory | Reason |
| --- | --- |
| `inputs/` | The workbook, selection tables, digitized cytometry, ORF catalogue, WGS matches, contaminant databases, frozen DIA evidence, editable schematic and exact fonts needed by the build |
| `outputs/` | The reproduced PDF, PNG proof, derived tables and PDF assembly layers |
| `provenance/` | Source paths and hashes, methods, historical derivation scripts, reference artwork, extraction records and verification results |

The existing search report, extended FASTA, extension manifest, source-match
table and eight MPNST prediction CSVs remain in their existing pool locations.
`upstream.json` identifies those 12 files by path, size and SHA-256. Reading
them in place avoids duplicating about 6.26 GB. `inputs.sha256` covers every
packaged input, including the generated Fontconfig configuration.

The old canonical reference FASTA was verified to be recoverable byte-for-byte
from the shared extended FASTA by removing appended AlphaNovo records and
records with full headers from the retained contaminant databases. The original
screen peptide lists were also checked against the workbook and contaminant
selection. `reference_derivation.json` records these checks, avoiding duplicate
reference and peptide-list files.

For panel k, retained the selected DIA-NN report row, fragment intensities,
fragment mass errors, chromatograms and extraction receipt. The run comparison,
selection record, extraction log and extractor source revision explain which
identification was used and how it was extracted. Historical screen, variant
mapping and extraction scripts are preserved in `derivations.tar.gz`, with
source hashes in `derivations.json`. They are provenance, not additional
figure entry points.

The cytometry inputs are digitized outlines of the supplied artwork. Original
per-event measurements were unavailable; the quoted gate fractions were not
recomputed from those outlines. These limits are recorded in `methods.md`.

## Initial code migration

Commit [`d50c6be1`](https://github.com/MannLabs/alphanovo/commit/d50c6be1d7c6b49602b8187a9a1631fcef46a3e7)
made `experiments.dark_immunopeptidome.render` the sole build entry point,
committed the required analysis/drawing modules, removed obsolete figure entry
points and readers, and declared the PDF/SVG dependencies in the locked
project environment. Panel k stopped importing drawing code from a private
results directory.

The original PDF embeds Arimo Regular and Bold. The exact font files were
copied to `inputs/fonts/`; the renderer registers them explicitly and directs
Cairo to their Fontconfig file. This preserves font metrics without depending
on private installed fonts. No home-directory ACL was changed.

Commit [`879ce544`](https://github.com/MannLabs/alphanovo/commit/879ce54417bea2bb2fb357ad7a340328805268da)
clarified where the shared inputs and checkout code live. Both commits were
pushed to PR #287.

## Full code audit

Reviewed the entire active Figure 6 path: data selection, DIA populations,
phase-1 matching, figure layout, motif drawing, DIA evidence and PDF assembly,
including the shared mass-equivalence and plotting utilities they use.

The cleanup made these changes:

- Retained the final editable schematic as `inputs/fig6_schematic.svg` and
  moved its original source to `provenance/fig6_d_original.svg`. Repeated SVG
  palette, label and tick rewriting was removed from the build. `schematic.json`
  links the original committed transformation to the final SVG hash. The
  renderer now only converts and places that artwork.
- Drew panel k's final labels directly, removing its unused dummy style,
  empty panel-letter annotation, later text rewriting and duplicate spine
  styling. Removed duplicate fragment reads, unused receipt fields and
  an unused legend-handle accumulator.
- Removed unused logo return values, repeated information-matrix calculation,
  one-use annotation/color/table-export wrappers and unused cytometry metadata.
- Simplified the ORF substitution-depth state and prediction loading. All
  retained prediction strings were checked before removing unnecessary case,
  whitespace and string coercions.
- Removed the direct `defusedxml` dependency after removing XML rewriting;
  CairoSVG still manages its own dependency. No locked package versions changed.
- Corrected stale module descriptions and removed repeated comments and old
  doctest examples. Corrected the provenance text that incorrectly described
  the C-terminal tables as containing bootstrap intervals.

The scientific population rules and measured layout were retained. In
particular, all 28 appended identifications lacking an exact full-entry spelling
were verified to be subsequences of an appended entry; their existing category
selection is required. Missing-category and layout-overflow errors remain
because silently dropping a category or clipping a panel would change the
figure. No new compatibility layer, rendering framework or alternate build
path was added.

## Verification and access

The final source was exported from the Git index into a clean checkout and
used to rebuild the figure from the shared inputs. The PDF matched the reference
byte-for-byte, all ten derived CSVs matched exactly, and the 300 dpi PNG had
zero different pixels. Both resolved Arimo faces came from the pool share.
All 15 existing Figure 6/phase-1 tests and the focused Ruff checks passed.

A Python file-open audit rejected private analysis and font inputs during the
build. An independent `strace` record confirmed reads of the packaged inputs
and all recorded upstream files, with no successful opens of private analysis
or font files. The compressed trace is retained as
`provenance/runtime_files.trace.gz`; `reproduction.json` records source hashes,
package versions and the comparison results.

The package and the 12 exact upstream files have effective
`group:b_borgwardt:rwx`. Package directories also have default group ACLs.
Directory traversal was checked using the effective POSIX ACLs, including
masks and the collaborator's supplementary groups; this was an ACL evaluation,
not a login as that user. `access.json` records the scope and results.

Automatic approval review rejected a broader proposal to grant write access
to ancestor directories because that would permit changes or deletion outside
the Figure 6 files. The completed change grants `rwx` to the figure package
and exact input files while retaining parent-directory traversal permissions.
The home ACL remains `user::rwx, group::---, other::---`.

The audit changes and this history are versioned in PR #287. The final
published commit and source hashes are recorded in the shared
`provenance/code.json`. Unrelated worktree changes were left uncommitted.
See [README.md](README.md) for the build and exact-comparison commands.

## 2026-09-23: gated flow events and library-normalized logos

Replaced traced cytometry with verified FlowJo CSV populations and raw FCS
compensation checks. Restored both library and all three pulsing replicates,
including the 330-cell population, and removed unsupported positive-fraction
annotations. Rebuilt the GFP-positive contour display without changing the
experimental schematic. Added pooled assay-background normalization, Hobohm1
weights and signed KL logos for the unchanged 37/370 screen population. Integrated
the exact 54/356 genomic source split without changing accepted MS measurements,
the 400 annotated/15 SNV-supported counts or the 110-ORF recovery.

The renderer now takes explicit flow and genome inputs and defaults to local
outputs. FlowKit and PyMuPDF are optional figure dependencies declared and locked
through uv. The gating supplement preserves scientific graphics with updated
editable typography. The previous shared package and unrelated worktree changes
are preserved. Source changes remain local; no commit or push was made.

At the user's subsequent review, changed f/i to continuous, translucent filled
curves with a documented Gaussian display bandwidth of 0.05 log10 intensity
units. Preserved unsmoothed bins, all replicate identities and event accounting.
Merged I into L before every logo calculation, retaining original assay sequences
alongside normalized sequences; screen membership and matching are unchanged.

The follow-up review moved flow replicate identifiers and gated-cell counts
from the artwork into the caption and supplementary table. Curve legends now
identify conditions only; every replicate and measurement is retained. Nature's
reporting summary requires counts to be provided, but does not require them
in each curve label. This placement follows EpiScan and Nature Methods examples.

The code self-review added the original gating artwork to the renderer's input
hashes and corrected raw-event verification for FCS inputs with fewer than four
events. Regression tests exercise those small inputs and reject compensated
exports. The default render and review-output directories are explicitly ignored;
unused style constants from the traced-flow renderer were removed.
