# InstaNovo + InstaNovo+ env

- **Install** (verified from upstream `pyproject.toml`, python `>=3.10,<3.14`): `pip install "instanovo[cu126]>=1.2,<1.3"`. The `instanovo` environment of the shared workspace `experiments/benchmark/envs/pixi.toml` reproduces it: conda-forge python 3.11 + pip `instanovo[cu126]`, with `torch>=2.5,<2.9` pinned to the official `https://download.pytorch.org/whl/cu126` wheelhouse (the cu126 extra's torch index is uv-only and absent from the published wheel). Build it with `pixi install --manifest-path experiments/benchmark/envs/pixi.toml -e instanovo`.
- **Weights**: public GitHub release assets (no Google Drive / auth). Run `bash fetch.sh <dest_dir>` to download `instanovo-v1.2.0.ckpt` (transformer) and `instanovoplus-v1.1.0.ckpt` (diffusion) and link them into `~/.cache/instanovo` so the model-id loader stays offline.
- **Inference CLI (verified from `instanovo/cli.py`):**
  - InstaNovo: `instanovo predict --data-path {mgf} --output-path {out} --instanovo-model {ckpt} --no-refinement use_knapsack=true`
  - InstaNovo+: `instanovo predict --data-path {mgf} --output-path {out} --instanovo-model <instanovo-v1.2.0.ckpt> --instanovo-plus-model {ckpt} --with-refinement use_knapsack=true`
  - `{ckpt}` accepts a model id or a `.ckpt` path. Refinement needs both released checkpoints.
  - `use_knapsack=true` selects the paper's mass-constrained beam search. The package config defaults it to `False`, so it must be explicit for the benchmark.
- **Reproducibility:** the benchmark runners invoke `python -m experiments.benchmark.instanovo_seeded`, which seeds Python, NumPy, and PyTorch from `INSTANOVO_SEED` (default `101`) before dispatching the upstream CLI. Chunk tasks add their zero-based chunk index to that base seed and record it in the manifest.
- **Production sharding:** `python -m experiments.benchmark.instanovo_chunk` creates batch-aligned chunks with UUID run identifiers and restores whole-file identifiers during finalization. Rebuilding with `build-manifest` creates fresh run identifiers to refresh the selected chunks; filtering an existing manifest preserves its run identifiers. These identifiers do not authenticate input or output bytes. Select and record one full-GPU profile throughout a campaign: prior H100-versus-MIG checks changed confidence scores and refined peptides, so outputs must not be mixed across accelerator profiles.
- **Output:** a single CSV; `predictions` is the final prediction column consumed by the scorer.
- **License**: code is Apache-2.0, but per benchmark policy InstaNovo is treated as **non-permissive — internal/research use only** (alongside ContraNovo/AdaNovo); do not redistribute weights or derived predictions externally.
- **Reuse**: self-contained pip install — no ctcdecode/Cython/from-source build, so it does **not** reuse the ctc envs (`/fs/pool/pool-mann-borgwardt/alphanovo/envs/piprimenovo_py310`, `/fs/pool/pool-hartout/pixi/ctcbuild`) used by PiPrimeNovo/RefineNovo.
- **Smoke**: `pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e instanovo smoke` (imports the package) or `pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e instanovo version` (runs the real CLI entrypoint).

## Explicit native knapsack preprocessing

Build reusable graphs in a CPU allocation with private temporary/cache paths and
`CUDA_VISIBLE_DEVICES=""`. Run from an immutable controller snapshot:

```bash
pixi run --frozen --no-install --manifest-path experiments/benchmark/envs/pixi.toml -e instanovo \
  python -B -m experiments.benchmark.instanovo_knapsack_native generate \
  --checkpoint "$TRANSFORMER_CHECKPOINT" --profile default --destination "$CACHE_ROOT/default"
```

Use `--profile instanovo-p` and the phospho transformer checkpoint for a separate
specialist graph. The producer calls the author's `_setup_knapsack` with the
inference configuration's isotope-error setting and saves the native chart,
masses, and parameters. Completion records retain checkpoint paths, profile,
producer, runtime paths, and decoder configuration. The loader checks completion,
required files, selected checkpoint path, profile, and isotope-error/configuration
agreement; it does not authenticate checkpoint, runtime, or cache bytes.

Select each consumer explicitly with `repair_campaign plan --knapsack-cache
"InstaNovo=$CACHE_ROOT/default/manifest.json"`. InstaNovo+ may select that same
manifest only when its **transformer checkpoint path** agrees; its diffusion checkpoint
is not the graph's checkpoint. InstaNovo-P requires its own manifest. The controller
uses `instanovo_knapsack.load_cache` for this explicit selection, does not inherit an
ambient graph path, and never silently rebuilds a missing or incompatible artifact.
To refresh a graph after changing inputs, generate it into a new destination and
select the new manifest. Record cached-versus-uncached native inference checks
before using a new generation in full benchmark runs.

## InstaNovo-P author checkpoint

The specialist registry entry uses this same runtime, not InstaNovo+ refinement.
The [author notebook](https://github.com/instadeepai/InstaNovo/blob/1.2.0/notebooks/InstaNovo-P.ipynb)
requires InstaNovo >=1.1.2 and recommends knapsack decoding with five beams for
maximum recall. The runner sets those options explicitly and uses a graph for
the phospho vocabulary, either freshly built or explicitly selected as above;
it never reuses the generic model's graph.

Acquisition (explicitly separate from inference, run from repository root):

```bash
.venv/bin/python -m experiments.benchmark.specialist_baselines fetch InstaNovo-P
```

The acquisition/receipt CLI uses the project's Python 3.12+ environment and Typer;
the model command still uses the isolated native InstaNovo interpreter.

This stages the [release 1.1.2 asset](https://github.com/instadeepai/InstaNovo/releases/download/1.1.2/instanovo-phospho-v1.0.0.ckpt)
under ignored `outputs/specialist_baselines/`. The release API reports 1,117,397,476
bytes, which the fetcher uses to detect an incomplete download. The adjacent
`.ckpt.acquisition.json` records the source URL, local path/size, and acquisition
time, not byte authentication or training independence. `--destination` may
select another directory within this checkout's `outputs/`; pass that checkpoint
to the runner. To refresh an acquisition, explicitly fetch into a new destination.
Read an existing record with
`.venv/bin/python -m experiments.benchmark.specialist_baselines record InstaNovo-P "$CHECKPOINT"`
(`specialist_baselines.load_acquisition` in Python); record loading does not download.

Authorized GPU smoke run, with a small unannotated MGF and a new output path:

```bash
pixi run --frozen --no-install --manifest-path experiments/benchmark/envs/pixi.toml -e instanovo bash experiments/benchmark/model_runners/instanovo-p/run.sh "$MGF" "$OUT" outputs/specialist_baselines/instanovo-phospho-v1.0.0.ckpt
```

Use one recorded full-GPU profile, not a mixture of accelerator profiles.
Measure specialist runtime and memory in the native campaign; acquisition alone
does not verify that inference completed successfully.
The checkpoint recognizes phospho-S/T/Y; paper and released training-corpus
evidence must still be audited against the benchmark before independence claims.
