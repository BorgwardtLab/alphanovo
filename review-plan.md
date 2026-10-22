# Hunk review plan

```bash
bash review.sh --list
bash review.sh 01 --files
bash review.sh 01
bash review.sh 04 --mode split
```

Each topic compares the fixed PR base
`b81ad98b3f01a3070243b763d47d084943f16982` with the current working tree.
Append `--print` to inspect the command. Hunk watches edits; this launcher does
not stage changes or record acceptance.

Topics 11 and 12 cover scoring and figures from standardized model predictions.
Data preparation and native prediction formatting remain in the private
[baselines repository](https://github.com/BorgwardtLab/alphanovo_baselines).
Earlier review records under the common Git directory's `hunk-review/` remain
intact, but their topic numbers refer to the previous plan. Accepted earlier
hunks do not imply acceptance of later changes.

| Changeset | Scope |
| --- | --- |
| 01 | Core AlphaNovo metrics and tokenization |
| 02 | AlphaNovo spectrum converters and chemistry |
| 03 | AlphaNovo inference and curated inputs |
| 04 | AlphaNovo serialization and training sequence export |
| 05 | Submitit workflows and hardware tests |
| 06 | MN5 training and containers |
| 07 | Existing AlphaNovo experiments |
| 08 | Legacy benchmark removal |
| 09 | Existing test cleanup |
| 10 | Project documentation and dependencies |
| 11 | Scoring standardized predictions and paired uncertainty |
| 12 | Benchmark figures and HLA scoring from standardized inputs |

AlphaNovo owns native inference, curated-data configuration, scoring, paired
uncertainty and figures. Scoring uses separate reference tables and standardized
model predictions, reusing the existing metric functions. Review model-specific
prediction formatting and execution in the private repository.

Deletions of files present in the PR base remain in topic 08. Branch-only
benchmark files moved out of this repository no longer contribute to this PR.
Frozen campaign source, data and completed results remain on the pool.
