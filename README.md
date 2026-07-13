# alphanovo

## Development - to get started

Here're the instructions for getting this project to run for now:

### Option 1: Using uv (Recommended)

1. Install `uv` if you haven't already:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Clone the repo and change the directory:
```bash
git clone https://github.com/MannLabs/alphanovo.git && cd alphanovo
```

3. Create and activate a virtual environment with Python 3.12:
```bash
uv venv --python 3.12
source .venv/bin/activate
```

4. Install the dependencies:
```bash
uv sync --extra dev && pre-commit install
```
This installs the package and adds hooks to avoid committing dirty code.

### Final setup steps (for both options)

4. Create a directory for the data that Georg provided and copy the files there:
```bash
ln -s /fs/pool/pool-mann-borgwardt/alphapeptseq ./data
```

5. To try out the script you can just run the following command:
```bash
python scripts/running.py
```

6. To run inference, you can run the following command:
```bash
python experiments/species_benchmark/single_species_inference_benchmark.py logs.wandb.enable=false
```

Inference defaults to `inference.precursor_match_mode=window`. Input datasets must
therefore provide all three per-spectrum columns
`isolation_window_target_mz`, `isolation_window_lower_offset`, and
`isolation_window_upper_offset`. For legacy datasets without window metadata, set
`inference.precursor_match_mode=ppm`; the code fails loudly instead of silently
substituting ppm bounds in window mode. Autoregressive inference uses the decoder KV
cache by default. Set `model.use_kv_cache=false` to use full-prefix recomputation,
for example when comparing numerical behavior or performance.

The config for the checkpoint is available at `experiments/species_benchmark/nine_species_benchmark.yaml`

See [Precursor matching](docs/precursor_matching.md) for guidance on choosing
between isolation-window and ppm precursor matching during inference.

To benchmark cached and uncached decoder scaling on a full H100, run:

```bash
uv run python scripts/benchmark_kv_cache.py
```

The command accepts repeated `--batch-size` and `--sequence-length` options plus
`--n-peaks`, `--warmups`, `--repetitions`, and `--output-dir`. JSON and CSV
reports default to `results/kv_cache_benchmark/`.

## Debugging

For debugging the training process, you can use the following command:
 `python scripts/running.py '+debug=debug'`

`config/debug/debug.yaml` only overrides the necessary parameters to reduce the
training time and keep the debugging process as fast as possible.

We recommend running the debugging process in an interactive slurm session, e.g.
for raven GPU partition(a100):
```bash
srun --cpus-per-task=18 --mem=10G --gres=gpu:a100:1 --job-name=interactive --time=23:30:00 --pty /bin/bash  -i
```
for mpib `hyde` partition (H100):
```bash
srun -p p.hpcl94g --cpus-per-task=10 --mem-per-cpu=4G --gres=gpu:h100:1 --job-name=interactive --time 10-00:00:00 --pty /bin/bash  -i
```
for mpib `p.hpcl93` partition (L40S):
```bash
srun -p p.hpcl93 --cpus-per-task=10 --mem-per-cpu=4G --gres=gpu:1 --job-name=interactive --time 10-00:00:00 --pty /bin/bash  -i
```

Note: the job should be called `interactive` for [this reason](https://lightning.ai/docs/fabric/2.4.0/guide/multi_node/slurm.html#interactive-mode).

## Experiments

Similarly for ablations and experiments, you can use the following command **in a login node**:
```bash
python scripts/running.py '+experiment/dec_rev=dec_rev' model.reverse=true hydra/launcher=slurm_raven_a100_gpu1 --multirun
```

`hydra` and its `submitit` launcher plugin will then automatically use the partition
specified in the config file. You can change the partition in the config file to
the desired one, see `config/hydra/launcher` for options.
```yaml
  - override /hydra/launcher: slurm_raven_a100_gpu1 (can be changed to slurm_dais_b200_gpu1, slurm_mpib_h100_hpcl94g, etc.)
```

Paths are also filesystem/cluster dependent, you can override them in the config file, see `config/data`.
```yaml
  - override /data: raven_massivekb_subset (can be changed to mpib_massivekb_subset)
```
