# External-tool pixi environments

One **pixi workspace** — `pixi.toml` in this directory — defines every external tool as a named
pixi environment. A single `pixi.lock` beside it resolves all of them, and it is **tracked in git**.

```bash
pixi install --manifest-path experiments/benchmark/envs/pixi.toml -e <env>   # build one
pixi run     --manifest-path experiments/benchmark/envs/pixi.toml -e <env> smoke
```

`-e <env>` is mandatory. The workspace's `default` environment is deliberately empty, so a
forgotten `-e` fails loudly instead of silently running against the wrong stack.

Each tool keeps its own directory here for the things pixi cannot install: `setup.sh`/`fetch.sh`
drivers, `model_cmd.yaml`, vendored upstream source trees, and per-tool notes.

Two categories live here:

- **De novo competitors** — `adanovo`, `casanovo`, `contranovo`, `ctc`, `helixnovo`, `helixnovo2`,
  `instanovo`, `modanovo`, `rnova`. These carry a `model_cmd.yaml` and produce rows in the benchmark
  table. (`helixnovo2` has no environment of its own: `models.yaml` runs PiHelixNovo2 in the
  `helixnovo` environment with `pixi_as_is: true`.)
- **HLA binding predictors and search tools** — `bigmhc`, `fragpipe`, `mhcflurry`, `mhcnuggets`,
  `peptdeep`. Supporting tooling, no `model_cmd.yaml`, no benchmark row.

## Why pixi (and not the uv-managed core)

- These tools have **mutually incompatible Python stacks**: python ranges from 3.8.16 (helixnovo,
  torch 1.13.1+cu117) through 3.9 (contranovo) and 3.10 (adanovo, ctc, modanovo, mhcnuggets) to
  3.11 (the rest); MHCnuggets needs keras/tf 2.15, BigMHC needs torch, MHCflurry brings its own
  tensorflow, AlphaPeptDeep caps numpy below 2 via numba/alphabase. Folding AlphaPeptDeep into the
  core as a uv extra alone would force the whole project's numpy from 2.4 down to 1.26.
- Some need **conda/system packages uv cannot provide**: Java for FragPipe/MSFragger, the gcc 14
  toolchain and `liblzma-devel` that `ctc` compiles ctcdecode with, the CUDA 12.6 nvcc that `rnova`
  builds flash-attn with. (AlphaPeptDeep additionally needs a .NET runtime for Thermo raw reading
  via pythonnet; that is not declared in its env here, which covers the prediction path only.)

alphanovo core stays on **uv**. This directory owns only the external-tool zoo.

## Why one manifest instead of thirteen

Pixi solves each `[environments]` entry independently unless they share a `solve-group`, and none
of these do. So the incompatible stacks above coexist without any cross-environment unification,
while producing **one** lockfile that pins every competitor's exact resolution. That lockfile — not
the thirteen former `pixi.toml` files — is the reproducibility artifact for the benchmark.

Layout inside `pixi.toml`:

- `[feature.<env>.dependencies]` / `[feature.<env>.pypi-dependencies]` — the pins, transcribed
  verbatim from the standalone manifests. `../PROVENANCE.md` records why each pin exists; do not
  float them.
- `[feature.<env>.tasks]` — the per-tool `version` / `smoke` checks, each with `cwd` pinned to its
  own directory so relative commands (`python adanovo_v1/adanovo.py`, `cd src && …`) still resolve.
- `[feature.<env>.activation.env]` — re-exports `PIXI_PROJECT_ROOT` as
  `experiments/benchmark/envs/<env>`. Pixi would otherwise point it at this directory, but the
  `run_cmd`s in `../config/models.yaml` and the RNoVA sbatch drivers use it to mean "my tool's own
  directory" (`"$PIXI_PROJECT_ROOT/pi-PrimeNovo"`, `"$PIXI_PROJECT_ROOT/run_isolated.sh"`,
  `"$PIXI_PROJECT_ROOT/../../helixnovo_to_csv.py"`). The re-export keeps every one of those
  byte-identical to the standalone layout.

An ad-hoc `pixi run … bash -lc '<cmd>'` inherits the caller's working directory, so `run_cmd`s that
`cd` to a repo-root-relative path are unaffected by the consolidation.

## Lockfiles

`pixi.lock` (this directory) is **tracked**. `.pixi/`, `STATUS.md`, `build.log`, and vendored source
subdirs stay gitignored. Alongside the lock, `pixi.toml`, `README.md`, `model_cmd.yaml`, and the
hand-written `setup.sh`/`fetch.sh` drivers are tracked.

## Not managed here

Precompiled / licensed binaries are vendored on the pool and put on `PATH`, not installed by pixi:
NetMHCpan-4.2, NetMHCIIpan-4.3, MixMHCpred-2.2, MixMHC2pred-2.0, DIA-NN. A pixi `task` can wrap
their invocation, but pixi cannot install them.

## Checking an env

Each environment defines a `smoke` task (most also define `version`):

```bash
pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e <env> smoke
```

There is no per-model test: an env's health depends on weights and hardware that only exist on the
cluster, so it is checked by running the task, not by the pytest suite. Several `smoke` tasks
additionally require that env's `setup.sh` to have cloned/compiled its source tree first; `version`
is the check that passes after the install alone.
