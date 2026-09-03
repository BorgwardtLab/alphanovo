# FragPipe / MSFragger env (search tool)

- Role: JVM host for the FragPipe / MSFragger proteomics search tools. Not a de novo competitor, so
  there is no `model_cmd.yaml` and no row in the benchmark table.
- Install: `pixi install --manifest-path experiments/benchmark/envs/pixi.toml -e fragpipe`. `fragpipe`
  is a named environment in the shared envs workspace. Provides `openjdk>=17` and nothing else.
- Why pixi: FragPipe needs a JVM, which uv cannot provide. This env exists purely to put a JDK on
  PATH.
- The FragPipe distribution itself is vendored on the pool, not installed here — this env supplies
  the runtime, not the tool.
- Smoke test: `pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e fragpipe smoke` (`java -version`).
