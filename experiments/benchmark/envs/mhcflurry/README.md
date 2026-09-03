# MHCflurry env (HLA class-I predictor)

- Role: class-I presentation / binding-affinity predictor. Not a de novo competitor, so there is no
  `model_cmd.yaml` and no row in the benchmark table.
- Install: `pixi install --manifest-path experiments/benchmark/envs/pixi.toml -e mhcflurry`. `mhcflurry`
  is a named environment in the shared envs workspace: Python 3.11 + `mhcflurry>=2.2.1` from PyPI.
- Why its own env: MHCflurry pulls its own tensorflow, which conflicts with the tf 2.15 that
  MHCnuggets requires and with BigMHC's torch stack.
- Weights: MHCflurry downloads its own models on first use via `mhcflurry-downloads fetch`; they are
  not vendored here.
- Smoke test: `pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e mhcflurry smoke` (imports mhcflurry, prints version).
