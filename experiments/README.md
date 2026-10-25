# Experiment workflows

Run from the repository root in a prepared uv environment. Training and
AlphaNovo benchmark inference use Hydra entry points with hardware presets
from `config/hydra/launcher/`. Inspect the composed configuration with
`--cfg job`; submit with `--multirun`.

```bash
uv run python -m experiments.benchmark.run_alphanovo +benchmark=run_alphanovo \
  inference.model.checkpoint=/shared/model.ckpt \
  inference.species_data_root=/shared/curated_hdf --cfg job
uv run python scripts/preprocessing/extract_training_sequences.py \
  training_dir=/shared/training output=outputs/training_sequences.txt
make -n test-cluster SITE=dais
```

For a CLI without a Hydra launcher, submit its command directly:

```bash
mkdir -p logs/slurm_logs
sbatch --partition=gpu1 --gres=gpu:h200:1 --cpus-per-task=12 --mem=120G \
  --time=08:00:00 --output=logs/slurm_logs/%j_evaluate.out \
  --wrap='uv run --no-sync python scripts/evaluate_per_file.py --checkpoint /shared/model.ckpt --peak-dir /shared/curated_hdf --output-csv outputs/metrics.csv --predictions-dir outputs/predictions --override model.prediction_method=greedy --override model.n_beams=1'
```

Independent submissions run concurrently. When one command consumes another's
outputs, pass the returned job ID explicitly:

```bash
preparation_job=$(sbatch --parsable preparation.sbatch)
sbatch --dependency="afterok:${preparation_job}" inference.sbatch
```

The DIA and entrapment workflows retain their Submitit dependency chains and
native resource presets in `config/submitit/`. Errors from the selected partition
or GPU request propagate to the caller. See the [DIA guide](../docs/dia_search_workflow.md),
[entrapment guide](entrapment/README.md), and [benchmark guide](benchmark/README.md).
