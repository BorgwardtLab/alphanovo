# Hunk review plan

Run `bash review.sh 01` from this worktree to open the first changeset. Use
`bash review.sh --list` for the numbered topics, or append `--print` to inspect
the command. The script also works when called by its absolute path.

The existing 25 thematic changesets retain their numbers. Each includes related
tests and compares the fixed PR merge base
`b81ad98b3f01a3070243b763d47d084943f16982` with the current working tree.
This includes current review fixes and matching untracked source files. Hunk
reloads edits automatically. The launcher does not stage, commit or record acceptance.

Earlier review evidence in the common Git directory's `hunk-review/` remains
intact (locate it with `git rev-parse --git-common-dir`): the original core
slice in 01 and chemistry slice in 02 were accepted; 03 was accepted after its
comments were addressed. Parts of 07, 08, 10 and 21 were reviewed. Those records
apply to the earlier slices; newer hunks still need review. The previous plan
recommended resuming at **04**.

| Changeset | Scope |
| --- | --- |
| 01 | Core scoring and evaluation |
| 02 | Peptide chemistry and spectrum converters |
| 03 | Acquisition metadata and inference inputs |
| 04 | Species references and leakage exclusions |
| 05 | PTM reference preparation |
| 06 | Prediction subset derivation and merging |
| 07 | Prediction normalization and shared model semantics |
| 08 | Model adapters and confidence |
| 09 | Native execution and SLURM submission |
| 10 | Scoring, validation and audits |
| 11 | Bootstrap uncertainty and precision-recall reporting |
| 12 | Aggregation and report data |
| 13 | HLA reference preparation and staging |
| 14 | HLA evaluation and adapters |
| 15 | HLA binding, motifs and panels |
| 16 | Shared figure toolkit |
| 17 | Species figures and publication panels |
| 18 | PTM figures and uncertainty |
| 19 | Composite assembly and resumable products |
| 20 | Diagnostics and existing experiment migrations |
| 21 | Project configuration, documentation and fixtures |
| 22 | Shared Submitit workflows, hardware access and cluster tests |
| 23 | MN5 training and container workflow migration |
| 24 | Remaining test ownership and coverage cleanup |
| 25 | Isolation-window comparison data and acquisition geometry |

The current clean renames (`deleak.py` and `subset_predictions.py`) and new HLA
regression tests are included in their corresponding changesets. Related files
can appear in more than one topic when both reviews need the dependency.

This plan covers this AlphaNovo PR. The separate private baseline source repo
and pool benchmark campaign retain their own source and execution evidence.
Generated outputs and local working documents are excluded unless they are
already tracked in the PR.
