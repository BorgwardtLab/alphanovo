# Hunk review plan

Each numbered changeset groups an implementation with its configuration, tests
and fixtures. Open one changeset at a time:

```bash
bash review.sh --list          # Show the numbered topics
bash review.sh 01 --files      # List the files in a topic
bash review.sh 01              # Open that topic in Hunk
bash review.sh 04 --mode split # Open another topic in split view
```

Append `--print` to inspect the command without opening Hunk. The script also
works when called by its absolute path from another directory.

The existing 25 thematic changesets retain their numbers. Each includes related
tests and compares the fixed PR merge base
`b81ad98b3f01a3070243b763d47d084943f16982` with the current working tree.
This includes current review fixes and matching untracked source files. Hunk
reloads edits automatically. The launcher does not stage, commit or record acceptance.

Figure rendering, styling and layout are reviewed visually. Automated tests
focus on benchmark data and result correctness.

Earlier review evidence in the common Git directory's `hunk-review/` remains
intact (locate it with `git rev-parse --git-common-dir`): the original core
slice in 01 and modification-parser/MGF slice in 02 were accepted; the mzML
converter and MGF-drop-visibility test in 02 remain unconfirmed. Changeset 03
was accepted after its comments were addressed. Parts of 07, 08, 10 and 21 were
reviewed. Those records apply to the earlier slices; newer hunks still need
review. The previous plan recommended resuming at **04**.

The current ownership split changes 02 (generic library precursor fields),
06 (dense spectrum-index alignment), 09 (scoring registry without baseline
launch settings), 13 (HLA reference defaults), 14 (saved-output evaluation
without native preparation), and 21 (workflow documentation). Revisit those
new hunks even where an earlier slice was accepted.

| Changeset | Scope | Review focus |
| --- | --- | --- |
| 01 | Core scoring and evaluation | Metric definitions, peptide tokenization and distributed reductions. |
| 02 | Peptide chemistry and AlphaNovo spectrum converters | Modification sites, library precursor fields and spectrum format round trips. |
| 03 | Acquisition metadata and AlphaNovo inputs | Measured precursor metadata, preprocessing and Results serialization. |
| 04 | Species references and leakage exclusions | Cohort construction, training exclusions and validation overlap. |
| 05 | PTM reference preparation | Holdout assignments, training support and reference chemistry repairs. |
| 06 | Prediction subset derivation and merging | Spectrum alignment when selecting and combining predictions. |
| 07 | Prediction normalization and shared model semantics | Model alphabets, peptide representations and terminal mass conventions. |
| 08 | Saved-output adapters and confidence | Saved prediction readers, peptide normalization and confidence scores. |
| 09 | AlphaNovo inference and benchmark submission | AlphaNovo inference, shared staging, scientific registry and benchmark task submission. |
| 10 | Scoring and result correctness | Shared scoring, reference cross-checks and per-spectrum prediction exports. |
| 11 | Bootstrap uncertainty and precision-recall reporting | Resampling, curve populations and confidence intervals. |
| 12 | Aggregation and report data | Consolidated metric tables and the data consumed by figures. |
| 13 | HLA references and AlphaNovo data staging | PXD006939 source migration, ground truth, holdouts and AlphaNovo HDF construction. |
| 14 | HLA saved-output evaluation | Saved prediction normalization, scientific configuration, evaluation tasks and search recovery. |
| 15 | HLA binding, motifs and panels | Allele binding, motif populations, shared drawing helpers and class-specific panels. |
| 16 | Shared figure toolkit | Fonts, model styles, layout, statistical bands and figure export. |
| 17 | Species figures and publication panels | Species figure data, precision curves and manuscript panels. |
| 18 | PTM figures and uncertainty | PTM comparisons, bootstrap intervals and rendering tasks. |
| 19 | Composite assembly and resumable products | Composite rendering, figure/data/script bundles and partial rebuilds. |
| 20 | Diagnostics and existing experiment migrations | Digest and spectrum profiling, retired peak-coverage experiment removal, and migrated experiment entry points. |
| 21 | Project configuration, documentation and fixtures | Dependencies, CI, methodology, shared test configuration and review tooling. |
| 22 | Shared Submitit workflows, hardware access and cluster tests | Generic job submission, resource presets, hardware fallbacks and distributed test execution. |
| 23 | MN5 training and container workflow migration | Training entry point, container setup and the retired shell launcher. |
| 24 | Remaining test ownership and coverage cleanup | Existing test migrations and removed duplicate or obsolete coverage. |
| 25 | Isolation-window comparison data and acquisition geometry | Spectrum populations, scan geometry, constrained inputs and reference histograms. |

Moved files include both their original and destination paths, so Hunk can show
the rename within its topic. The dataset/model inventories, Submitit helpers and
shared test configuration appear in both topics that need them. Model-specific
fixtures stay with their consuming tests.

This plan covers this AlphaNovo PR. Native baseline input policies, raw-format
converters, HLA preparation/finalization and their runtime tests now live in
the private [baseline repository](https://github.com/BorgwardtLab/alphanovo_baselines).
Their removed branch-only paths are excluded here; deletions of files present
in the PR base remain included. AlphaNovo retains shared chemistry, generic
library conversion, scientific configuration and saved-output scoring without
private imports. The HLA native configuration is `HLA_BASELINE_CONFIG` in the
private repository; scientific evaluation uses `HLA_CAMPAIGN_CONFIG`.

The pool benchmark campaign retains deployed sources and execution artifacts.
Generated outputs and local working documents are excluded unless they are
already tracked in the PR.
