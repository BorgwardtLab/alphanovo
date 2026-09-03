# AdaNovo (NeurIPS 2024) — benchmark competitor env

Verified against `Westlake-OmicsAI/adanovo_v1` (branch `master`). Install is pure pip
into a Python 3.10 env; the `adanovo` environment of the shared workspace
`experiments/benchmark/envs/pixi.toml` mirrors upstream `requirements.txt` verbatim
(`torch==2.1.2`, `pytorch-lightning==1.9.5`, `depthcharge-ms==0.1.0`, `click==8.1.7`).
Build it with `pixi install --manifest-path experiments/benchmark/envs/pixi.toml -e adanovo`.
No ctcdecode / flash-attn / Cython build is needed — unlike the ctc-based PiPrimeNovo /
RefineNovo envs (which reuse `/fs/pool/pool-mann-borgwardt/alphanovo/envs/piprimenovo_py310`
and `/fs/pool/pool-hartout/pixi/ctcbuild`), AdaNovo is a plain pip + script install.

Weights & repo: `bash setup.sh <weights_dest_dir>` clones the application repo to
`./adanovo_v1` (it ships `adanovo.py` + `config.yaml` as a script, not a pip package) and
downloads checkpoint `ckpt_1.ckpt` (GitHub release tag `add_a_ckpt`, ~265 MB, public, no
auth, no Google Drive) into `<weights_dest_dir>`.

Inference CLI (verified — must run from inside `./adanovo_v1` so `config.yaml` and the
top-level relative imports resolve; `{ckpt}`/`{mgf}`/`{out}` must be absolute paths):

    python adanovo.py --mode=denovo --model={ckpt} --peak_path={mgf} --config=config.yaml --output={out}

Output: writes `{out}.mztab` (Casanovo-style mzTab; `--output` strips a trailing `.mztab`,
so passing `<species>.mztab` yields `<species>.mztab`). `score_sub=casanovo`,
`prediction_column=null`.

License: the upstream repo declares **no license**. INTERNAL USE ONLY — do not
redistribute (same non-permissive caveat as InstaNovo / ContraNovo).
