# ModaNovo env

ModaNovo (gagneurlab/Modanovo) is a PTM-focused, Casanovo-v4.0.0-based de novo model.
There is no native 9-species benchmark for it; we generate one.

- **Install (verified):** Python 3.10; `pip install torch`; `pip install git+https://github.com/wfondrie/depthcharge.git@bd2861f` (full SHA `bd2861ffe61092f3d30d96d01d2ee53309812c0a`); clone the repo and `pip install .`. `pixi install --manifest-path experiments/benchmark/envs/pixi.toml -e modanovo` reproduces all of this from source via the git `pypi-dependencies` of the `modanovo` environment in the shared envs workspace (no manual build steps; no ctcdecode/Cython/flash-attn needed, unlike the ctc-env models).
- **Weights:** `bash fetch.sh <dest_dir>` downloads `modanovo_model.ckpt` (~542 MB) from Hugging Face `gagneurlab/Modanovo-model` (public, no auth, no Google Drive).
- **Inference CLI (verified):** `modanovo sequence -o {out} --model {ckpt} {mgf}` — peak files (`.mgf`/`.mzML`/`.mzXML`) are positional (`nargs=-1`); `-o` writes the mzTab, `--model` is the checkpoint.
- **Output format:** mzTab (Casanovo-style); scored with `score_sub: casanovo`, `prediction_column: null`.
- **License:** ModaNovo is Apache-2.0 (permissive — fine to use/redistribute). Note: other suite models InstaNovo / ContraNovo / AdaNovo are non-permissive (internal use only); ModaNovo carries no such restriction.
- **Smoke test:** `pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e modanovo smoke` (runs `modanovo --help`).
