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

This worktree analysis retains the original supplement cohort. The current paper
uses Misha’s rebuilt HLA references and five distance bins. The [suite README](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/README.md)
gives its separate reproduction command.

Worktree analysis outputs default to `outputs/benchmark_report/training_proximity/`. Run from the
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
mkdir -p outputs/benchmark_report/training_proximity
distance_job=$(sbatch --parsable --job-name=supplement-training-distances --partition=p.hpcl94c \
  --cpus-per-task=16 --mem=12G --time=00:30:00 \
  --output=outputs/benchmark_report/training_proximity/distances-%j.log \
  --export=ALL,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1 \
  --wrap='uv run --no-sync python -m experiments.benchmark.training_proximity.distances experiments/benchmark/training_proximity/workflow.yaml')
sbatch --job-name=supplement-proximity-intervals --partition=p.hpcl94c \
  --dependency="afterok:$distance_job" \
  --cpus-per-task=2 --mem=6G --time=00:15:00 \
  --output=outputs/benchmark_report/training_proximity/bootstrap-%j.log \
  --export=ALL,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1 \
  --wrap='uv run --no-sync python -m experiments.benchmark.training_proximity.report analyze experiments/benchmark/training_proximity/workflow.yaml'
```

The canonical suite holds the outcomes, training-relative flags and training
backbones in `prepared/training_proximity/worktree/` and
`inputs/training_proximity/worktree/`. The workflow reads both models’ verified
mass scores from `scored/training_proximity/worktree/`. These include
*Monodelphis domestica* from the original non-tryptic cohort.

The suite’s `reproducibility/training_proximity/` directory holds the score
reconstruction scripts. AlphaNovo decoding checks native token identities against
the saved peptide strings. InstaNovo+ aligns the HLA scores to the reference
identities and uses the producing model’s vocabulary to score all three
non-tryptic species. Both models retain every original supplement PSM.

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
