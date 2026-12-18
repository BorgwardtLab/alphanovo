# Development

## Setup

Install the development dependencies and the pre-commit hooks:

```bash
uv sync --extra dev && pre-commit install
```

## Tests and checks

```bash
uv run pytest
uv run ruff check .
uv run ruff format .
uv run ty check
```

`make test` runs the CPU lane. GPU and distributed tests run on SLURM through `make test-cluster`.

## Debugging

For debugging the training process, you can use the following command:
 `uv run python scripts/train.py '+debug=debug'`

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

## Experiments on SLURM

Similarly for ablations and experiments, you can use the following command **in a login node**:
```bash
uv run python scripts/train.py hydra/launcher=slurm_raven_a100_gpu1 --multirun
```

Select a queue preset from [`config/hydra/launcher`](../config/hydra/launcher/README.md).
Use overrides for GPU types, node counts, and experiment resources.
```yaml
  - override /hydra/launcher: slurm_raven_a100_gpu1
```

Paths are also filesystem/cluster dependent, you can override them in the config file, see `config/data`.
```yaml
  - override /data: raven_massivekb_subset (can be changed to mpib_massivekb_subset)
```

## Releases

Releases follow the shared MannLabs [release workflows](https://github.com/MannLabs/alphashared/tree/main/.github/workflows).
Between releases, `__version__` in `alphanovo/__init__.py` is a development version such as `0.0.2-dev0`, in the
scheme of `.bumpversion.toml`. Each step is a GitHub action:

1. "Bump version" opens a pull request that sets the release version (`patch`, `minor` or `major`), and a second one,
   to merge right after the release, that sets the next development version. `prerelease` only raises the
   development number, for example to `0.0.2-dev1`.
2. Once the first pull request is merged, "Create Draft Release" tags `v<version>` and drafts its release page.
3. "Publish on PyPi" uploads that tag to Test-PyPI, and to PyPI as well when its Test-PyPI option is cleared.

PyPI never accepts the same version twice. A development version can be released as it is, as a pre-release.
pip prefers final releases, but installs a pre-release when no final release exists, so keep trial uploads on
Test-PyPI, the default of "Publish on PyPi".

## Data on the MPI of Biochemistry cluster

The lab's training and validation data are linked into `data/`:
```bash
ln -s /fs/pool/pool-mann-borgwardt/alphapeptseq ./data
```
