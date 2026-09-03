# ContraNovo env

Upstream: https://github.com/BEAM-Labs/ContraNovo (BEAM-Labs). Casanovo-derived (vendored depthcharge); **no LICENSE file → INTERNAL USE ONLY** (same non-permissive caveat as InstaNovo / AdaNovo).

- **Install**: upstream `conda env create -f environment.yml` (python 3.9.17). Reproduced here as the `contranovo` environment of the shared workspace `experiments/benchmark/envs/pixi.toml`: python 3.9 + the upstream pip freeze. Build it with `pixi install --manifest-path experiments/benchmark/envs/pixi.toml -e contranovo`. torch is missing from upstream `environment.yml` but pinned to `2.1.0` (cu121) by its triton/nvidia-cu12/nccl entries.
- **Source + weights**: run `bash setup.sh [DEST]`. It clones the repo to `./src`, **patches the broken denovo writer** (upstream hardcodes `writer = None` then `writer.save()` with no writer module), and `gdown`-fetches the checkpoint. Weights are **Google Drive only** (`ContraNovo.ckpt`, file id `1knNUqSwPf98j388Ds2E6bG8tAXx8voWR`); the large-file virus-scan interstitial may force a **manual** browser download — see the comment in `setup.sh`.
- **Inference CLI** (verified, `python -m ContraNovo.ContraNovo`, click options `--mode/--model/--peak_path/--output`):
  `cd experiments/benchmark/envs/contranovo/src && python -m ContraNovo.ContraNovo --mode=denovo --model={ckpt} --peak_path={mgf} --output={out}`
  `--output` is a base name: ContraNovo strips the extension and writes `<base>.csv` + `<base>.log`, so passing `<species>.csv` yields exactly `<species>.csv`.
- **Output**: CSV (via the injected writer); peptide column is **`prediction`**; scored through `score_sub=instanovo`. Note: ContraNovo emits Casanovo-style residues (e.g. `M+15.995`), so validate the instanovo→casanovo token conversion on first real run.
- **Smoke**: `pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e contranovo version` (core stack) and, after `setup.sh`, `pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e contranovo smoke` (`ContraNovo.ContraNovo --help`).
- **Reuse note**: ctc-family models share envs at `/fs/pool/pool-mann-borgwardt/alphanovo/envs/piprimenovo_py310` and `/fs/pool/pool-hartout/pixi/ctcbuild`; ContraNovo is independent (py3.9 / torch 2.1) and does not reuse them.
