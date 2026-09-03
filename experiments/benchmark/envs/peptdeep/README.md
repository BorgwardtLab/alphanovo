# AlphaPeptDeep env (HLA presentation / speclib filter)

- Role: HLA-I presentation classifier (IEDB-trained) and the DIA-NN speclib filter. Not a de novo
  competitor, so there is no `model_cmd.yaml` and no row in the benchmark table.
- Install: `pixi install --manifest-path experiments/benchmark/envs/pixi.toml -e peptdeep`. `peptdeep`
  is a named environment in the shared envs workspace: Python 3.11 + `peptdeep>=1.5.0` from PyPI.
- Why its own env: alphabase/numba pin `numpy<2`. Folding this into the uv-managed core as an extra
  forces the whole project's numpy from 2.4 down to 1.26, so it cannot share the core lockfile.
- `pydivsufsort` is declared explicitly: alphabase needs it but does not pull it in, and the import
  fails without it.
- Smoke test: `pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e peptdeep smoke` (imports peptdeep, prints version).
