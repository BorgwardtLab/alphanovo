# BigMHC env (HLA class-I EL predictor)

- Role: eluted-ligand (EL) class-I predictor. Not a de novo competitor, so there is no
  `model_cmd.yaml` and no row in the benchmark table.
- Install: `pixi install --manifest-path experiments/benchmark/envs/pixi.toml -e bigmhc`. Python 3.11
  + torch/pandas/numpy from PyPI. `bigmhc` is a named environment in the shared envs workspace.
- Code is NOT pip-installable: clone `KarchinLab/bigmhc` separately and run its script inside this
  env, e.g. `pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e bigmhc python <bigmhc>/src/predict.py ...`.
  This env supplies only the runtime deps.
- `psutil` is declared explicitly: `bigmhc/src/cli.py` imports it but upstream never declares it.
- Why its own env: the torch stack conflicts with the tensorflow pins that MHCflurry and MHCnuggets
  each require.
- Smoke test: `pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e bigmhc smoke`
  (imports the runtime deps, prints the torch version). It does not
  exercise the clone, which lives outside this dir.
