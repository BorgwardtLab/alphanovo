# Experiment workflows

Run from the repository root in a prepared uv environment. Training and
AlphaNovo benchmark inference use Hydra entry points with hardware presets
from `config/hydra/launcher/`. Inspect the composed configuration with
`--cfg job`; submit with `--multirun`.

```bash
uv run python scripts/inference.py +benchmark=run_alphanovo \
  inference.model.checkpoint=/shared/model.ckpt \
  inference.peak_path=/shared/prepared/mouse.hdf --cfg job
uv run python scripts/preprocessing/extract_training_sequences.py \
  training_dir=/shared/training output=outputs/training_sequences.txt
make -n test-cluster SITE=dais
```

For a CLI without a Hydra launcher, submit its command directly:

```bash
mkdir -p logs/slurm_logs
sbatch --partition=gpu1 --gres=gpu:h200:1 --cpus-per-task=12 --mem=120G \
  --job-name=benchmark-evaluate-files --time=08:00:00 --output=logs/slurm_logs/%j_evaluate.out \
  --wrap='uv run --no-sync python scripts/evaluate_per_file.py --checkpoint /shared/model.ckpt --peak-dir /shared/curated_hdf --output-csv outputs/metrics.csv --predictions-dir outputs/predictions --override model.prediction_method=greedy --override model.n_beams=1'
```

Independent submissions run concurrently. The [benchmark execution guide](benchmark/README.md)
walks through preparation, model inference, formatting, scoring and rendering.
Its [SLURM examples](benchmark/README.md#slurm-submissions-and-dependencies) show
concrete commands, retained job IDs and explicit dependencies, including the
fan-in from several formatted models to one comparison.

The DIA and entrapment workflows submit dependent jobs with Submitit.
`workflow.executor` configures the executor and `workflow.stages` sets the
resources for each stage. Errors from the selected partition or GPU request
propagate to the caller. See the [DIA guide](../docs/dia_search_workflow.md),
[entrapment guide](entrapment/README.md), and [benchmark guide](benchmark/README.md).
