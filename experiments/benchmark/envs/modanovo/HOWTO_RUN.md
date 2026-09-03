# How to run ModaNovo

ModaNovo (`gagneurlab/Modanovo`) is a PTM-focused, Casanovo-v4.0.0-based de novo
peptide sequencing model. This is a practical recipe for running inference with
it in this repo's pixi environment.

- Upstream: https://github.com/gagneurlab/Modanovo (Apache-2.0, permissive)
- Env location: `modanovo`, a named environment in the shared pixi workspace
  `experiments/benchmark/envs/pixi.toml` (sources live in `experiments/benchmark/envs/modanovo/`)
- Output: mzTab (Casanovo-style)

## 1. Environment

The env is a **pixi** environment (not `uv`) because it pulls `modanovo` and
`depthcharge` from pinned git commits. Pixi builds the whole thing
from source — no manual clone/build, no ctcdecode/Cython/flash-attn needed.

All 13 benchmark envs live in one workspace manifest, so every command names the
shared manifest and selects `-e modanovo`. Run from the repo root:

```bash
pixi install --manifest-path experiments/benchmark/envs/pixi.toml -e modanovo   # resolves + builds torch, depthcharge, modanovo
pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e modanovo smoke     # sanity check: runs `modanovo --help`
pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e modanovo version   # prints "modanovo ok; torch <ver>"
```

Pinned in the workspace manifest (do not float these):
- `python = 3.10.*`
- `depthcharge-ms @ bd2861ffe61092f3d30d96d01d2ee53309812c0a`
- `modanovo @ c26008e57144c4b189b3288188eb08a11c826344` — release tag **v1.0.0**, the release the
  paper cites. Deliberately not `main` HEAD: `main` carries one further commit (`7e02cecc`, "treat
  discarded beams as finished") that caches discarded beams as predictions, emitting beams rejected
  for a padding token, invalid N-terminal modification placement, or `min_peptide_len < 6`.
- **`pyteomics >=4.6,<5`** — critical. pyteomics 5.0 changed `proforma.parse`
  to return `[]` (not `None`) for unmodified N-/C-termini, which makes
  ModaNovo emit phantom `-[+0.000]` tokens and raise `KeyError: '-[+0.000]'` on
  **every** prediction. Keep it below 5.

## 2. Weights

The checkpoint (~542 MB) is fetched from Hugging Face (public, no auth, no
Google Drive):

```bash
bash fetch.sh <dest_dir>          # downloads modanovo_model.ckpt into <dest_dir>
```

In this benchmark it already lives at:

```
/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/models/modanovo/modanovo_model.ckpt
```

## 3. Run inference

Verified CLI (from `modanovo/modanovo.py`): the `sequence` subcommand takes peak
files **positionally** (`.mgf` / `.mzML` / `.mzXML`, `nargs=-1` so you can pass
several), `-o` writes the mzTab, `--model` is the checkpoint.

```bash
modanovo sequence -o <out.mztab> --model <ckpt> <input.mgf> [<input2.mgf> ...]
```

Two things are **required** for it to actually load and run:

1. `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` — torch ≥2.6 defaults to
   `weights_only=True` on `torch.load`, which rejects the numpy-scalar objects
   in this checkpoint. This env var restores the old behavior so the ckpt loads.
2. Run it *inside the `modanovo` pixi env* so the pyteomics `<5` pin is in effect.

Putting it together (run from the repo root):

```bash
pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e modanovo bash -lc \
  'TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 modanovo sequence \
     -o /path/to/output.mztab \
     --model /fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/models/modanovo/modanovo_model.ckpt \
     /path/to/spectra.mgf'
```

This is exactly the command the benchmark uses. In `models.yaml`:

```yaml
run_cmd: TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 modanovo sequence -o {out} --model {ckpt} {mgf}
```

The suite runner (`experiments/benchmark/models/competitor_runner.py`) fills
`{mgf}`/`{out}`/`{ckpt}` per species and wraps it in the `pixi run
--manifest-path experiments/benchmark/envs/pixi.toml -e modanovo bash -lc '…'`
shown above, writing one `<species>.mztab` per input MGF.

### GPU

Inference uses CUDA if a GPU is visible (the torch wheel is CUDA-enabled).
On the cluster, submit with `sbatch` requesting one GPU (any partition;
ModaNovo does **not** need flash-attn, so a Turing RTX 5000 works too). It
batches internally, so it is fast — unlike RNoVA it does not need special
tuning.

## 4. Output

- Format: **mzTab** (Casanovo-style). One row per spectrum with the decoded
  peptide + per-AA confidence.
- In this benchmark it is scored with `score_sub: casanovo`,
  `prediction_column: null` (the Casanovo mzTab reader is reused).

## 5. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `KeyError: '-[+0.000]'` on every prediction | pyteomics floated to ≥5. Pin `pyteomics >=4.6,<5` and reinstall. |
| `weights_only` / `UnpicklingError` on load | Missing `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. |
| `unknown environment` / no `modanovo` command from `pixi run` | You MUST pass `-e modanovo` against the shared manifest `experiments/benchmark/envs/pixi.toml`. The workspace's `default` environment is deliberately empty, so omitting `-e` drops you into a bare env with no `modanovo`. |
| Import errors for `modanovo`/`depthcharge` | Run inside the `modanovo` pixi env, not the repo's `uv` venv. |

> Note: `STATUS.md` in this dir records an earlier "DROPPED" state from a
> pyteomics/weights-loading break. Both issues are resolved (the pin + the env
> var above); ModaNovo runs end-to-end and completed all cells in this suite.
