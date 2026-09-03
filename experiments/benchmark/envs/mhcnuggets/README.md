# MHCnuggets env (HLA class-I + class-II predictor)

- Role: LSTM binding predictor covering both class I and class II. Not a de novo competitor, so
  there is no `model_cmd.yaml` and no row in the benchmark table.
- Install: `pixi install --manifest-path experiments/benchmark/envs/pixi.toml -e mhcnuggets`. `mhcnuggets`
  is a named environment in the shared envs workspace: Python 3.10 + `tensorflow==2.15.1`.
- Why its own env: pinned to the legacy keras 2.x API. tf>=2.16 ships keras 3.x, which breaks
  mhcnuggets' `lr=` optimizer call; tf 2.15 in turn has no cp312 wheels, hence Python 3.10. This
  pin is incompatible with MHCflurry's tensorflow and with BigMHC's torch stack.
- Smoke test: `pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e mhcnuggets smoke`
  (imports the `predict` entrypoint; mhcnuggets exposes no `__version__`).
