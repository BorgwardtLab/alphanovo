# Casanovo env (de novo benchmark)

- Install: pure pip (`pip install "casanovo>=5.2.1,<5.3"`) on Python 3.11; torch CUDA (cu12) wheels come from PyPI, so no conda/nvidia channel. `casanovo` is a named environment in the shared envs workspace; build it with `pixi install --manifest-path experiments/benchmark/envs/pixi.toml -e casanovo`.
- Weights: `bash fetch.sh <dest_dir>` downloads `casanovo_orbitrap_v5-2-0.ckpt` (public GitHub release asset, no auth/Drive). Casanovo 5.2.1 fixes decoding around N-terminal modifications; the weights did not change.
- Inference CLI: `casanovo sequence -d <out_dir> -o <out_root> --model {ckpt} --config experiments/benchmark/envs/casanovo/sequence.yaml {mgf}`. The checked-in config pins the 5.2.1 values, sets the paper's `n_beams: 10`, and lowers `predict_batch_size` to 512 so beam decoding fits a full H100.
- Casanovo 5.2 renamed/split `--output` into `--output_dir`/`--output_root` and no longer strips the extension. Do not pass the full `.mztab` path to `-o`, which would write `name.mztab.mztab`.
- Output: mzTab. `score_sub: casanovo`, `prediction_column: null`.
- Smoke test: `pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e casanovo smoke` (imports casanovo) or `pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e casanovo version`.
- License: Casanovo is Apache-2.0 (permissive) — usable beyond internal benchmarking. (The non-permissive models InstaNovo/ContraNovo/AdaNovo are internal-use only; that restriction does NOT apply to Casanovo.)
- Reuse: none needed. Casanovo is a standalone pip install and does NOT depend on the ctcdecode build envs (`/fs/pool/pool-mann-borgwardt/alphanovo/envs/piprimenovo_py310`, `/fs/pool/pool-hartout/pixi/ctcbuild`); those are only for the ctc-based models (PiPrimeNovo / RefineNovo).
