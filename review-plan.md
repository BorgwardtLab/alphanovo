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

Topics are regrouped after moving the shared benchmark workflow to the private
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
| 07 | Existing AlphaNovo experiments and figure utilities |
| 08 | Legacy benchmark removal |
| 09 | Existing test cleanup |
| 10 | Project documentation and dependencies |

AlphaNovo retains its native inference, curated-data configuration, metric
classes and reusable model/library code. Cross-model prediction adapters,
scoring orchestration, aggregation, bootstrap intervals, reports, figures and
their tests are reviewed in the private repository. Existing metrics are reused;
there is no second peptide-matching implementation.

Deletions of files present in the PR base remain in topic 08. Branch-only
benchmark files moved out of this repository no longer contribute to this PR.
Frozen campaign source, data and completed results remain on the pool.
