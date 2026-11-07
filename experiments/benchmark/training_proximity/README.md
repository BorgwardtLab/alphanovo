# Training proximity and peptide performance

This workflow retains the supplement's HLA-I, HLA-II and non-tryptic PSM cohorts
and training reference. It compares AlphaNovo and InstaNovo+ peptide recall and
precision for the original relative categories, their complements, and minimum
edit distance to AlphaNovo training peptides. Both models use the same
reference PSMs and distance bins. Inputs, bootstrap settings and figure dimensions
are in `workflow.yaml`.

Distance uses unmodified, I/L-normalized sequences and unit-cost Levenshtein
insertions, deletions and substitutions. The full training census is retained,
including its O/U-containing sequences. Validated exact and one-edit witnesses
reuse the original census; all remaining queries are compared exhaustively with
every training backbone. Distances through 8 have separate bins; all distances
greater than 8 share a `>8` bin. Counts, rates and bootstrap intervals are computed
from the pooled PSMs. The saved nearest-training distances remain exact.

Performance uses the current benchmark mass-matching rule on saved predictions,
including complete reference modifications. Recall divides matched PSMs by
reference PSMs; precision divides matched PSMs by emitted predictions.
No confidence cutoff is applied. Subset membership comes from the reference
peptide. Relative categories overlap and must not be summed. The unfamiliar
subset excludes exact, one-edit and shared-eight-residue training relatives.

Error bars are 95% percentile confidence intervals from 5,000 paired bootstrap
resamples of I/L-normalized reference peptide backbones within each cohort
(seed 42). Every PSM for a sampled backbone receives its multiplicity, preserving
PSM-weighted rates. Models, overlapping subsets and distance bins share the same
draws. Empty subsets, fewer than two backbones, constant bootstrap estimates and
undefined bootstrap denominators have NaN bounds and explicit status fields.
Hollow markers identify points without an estimable interval. These are pointwise
intervals; no hypothesis tests are performed.

All outputs default to `outputs/benchmark/training_proximity/`. Run from the
repository root:

```bash
uv run --no-sync python -m experiments.benchmark.training_proximity.distances \
  experiments/benchmark/training_proximity/workflow.yaml
uv run --no-sync python -m experiments.benchmark.training_proximity.report \
  analyze experiments/benchmark/training_proximity/workflow.yaml
uv run --no-sync python -m experiments.benchmark.training_proximity.report \
  render experiments/benchmark/training_proximity/workflow.yaml
```

Submit the full distance calculation through SLURM. The configured batch size
and worker count were selected using representative queries against the full
training reference. The bootstrap uses a separate CPU allocation; rendering reads
saved metrics and does not recompute distances or intervals.

```bash
sbatch --job-name=supplement-training-distances --partition=p.hpcl94c \
  --cpus-per-task=16 --mem=12G --time=00:30:00 \
  --output=outputs/benchmark/training_proximity/distances-%j.log \
  --export=ALL,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1 \
  --wrap='uv run --no-sync python -m experiments.benchmark.training_proximity.distances experiments/benchmark/training_proximity/workflow.yaml'
sbatch --job-name=supplement-proximity-intervals --partition=p.hpcl94c \
  --cpus-per-task=2 --mem=6G --time=00:15:00 \
  --output=outputs/benchmark/training_proximity/bootstrap-%j.log \
  --export=ALL,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1 \
  --wrap='uv run --no-sync python -m experiments.benchmark.training_proximity.report analyze experiments/benchmark/training_proximity/workflow.yaml'
```

The saved historical analysis inputs remain under
`outputs/hla1_nontryptic_actual_training_20260917/` and
`outputs/hla2_nontryptic_actual_training_20260917/`. The local reconstruction
producer `outputs/benchmark/training_proximity/score_frozen.py` reads their
recorded label HDFs and native token predictions, checks decoded token identities
against the native peptide strings, and writes `scores.parquet` using the shared
benchmark scorer. This preserves Monodelphis domestica, which is absent from
the current manuscript score export. It does not rerun inference.

`score_instanovoplus.py` aligns the current mass-scored HLA results to the original
reference identities and complete labels. For all three non-tryptic species it
reads the saved native InstaNovo+ predictions, uses the producing model's
vocabulary through the private prediction adapter, and applies the shared public
mass scorer. It writes `scores_instanovoplus.parquet`. Both configured model
inputs must contain every original supplement PSM; missing identities, duplicate
PSMs or changed reference backbones stop the analysis.

```bash
uv run --no-sync python -m outputs.benchmark.training_proximity.score_frozen \
  experiments/benchmark/training_proximity/workflow.yaml
uv run --no-sync python -m outputs.benchmark.training_proximity.score_instanovoplus \
  experiments/benchmark/training_proximity/workflow.yaml
```

Products:

- `subset_metrics.csv`: PSM counts, distinct backbones, emitted and matched
  predictions, recall, precision and confidence intervals for each model, subset
  and complement.
- `edit_distance_metrics.csv`: the same quantities for each cohort and observed
  distance bin, with an explicit bin label and the model's interval availability
  statuses. Bin index 9 represents the pooled `>8` group.
- `nearest_training.parquet`: one exact distance and training witness per query
  backbone.
- `precision_recall_vs_edit_distance.pdf` and `.png`: editable artwork and
  preview, with paired model curves, error bars and gray bars labelled by reference
  PSM count. Each count bar represents the shared population once.
- `methods.json`: input paths and scientific definitions.

Empty subsets have undefined rates. Precision and recall coincide when every
reference PSM has an emitted prediction. The manuscript caption is maintained
separately in `caption.md`.
