# ctc env (pi-PrimeNovo + RefineNovo)

CTC-decoding de novo models. Verified against upstream README: <https://github.com/PHOENIXcenter/pi-PrimeNovo>.

- **Install** (`pixi install --manifest-path experiments/benchmark/envs/pixi.toml -e ctc`, then `bash setup.sh <ckpt_dir>`): python 3.10, torch==2.1.0 (cu121), `cupy-cuda12x==13.6.0`; `pip install -r requirements.txt`; compile `ctcdecode` from the WayenVan fork (`git clone --recursive https://github.com/WayenVan/ctcdecode.git && pip install . --no-build-isolation`) using the conda gcc/gxx 14 toolchain (9.3.0 cannot coexist with current conda-forge `python 3.10`, whose `libgcc >=14` constraint conflicts with `gcc_impl 9.3.0`'s `libgcc-ng <=9.3.0`). The env also pulls `bzip2`/`liblzma-devel` so kenlm's optional zlib/bz2/xz compression support compiles. pi-PrimeNovo is not pip-installable; it is cloned and run from its repo root via `python -m PrimeNovo.PrimeNovo`.
- **Weights**: `model_massive.ckpt` from Google Drive (file id `12IZgeGP3ae3KksI5_82yuSTbk_M9sKNY`); `setup.sh` uses `gdown` and may need a **manual browser click** for the large-file virus-scan interstitial. RefineNovo uses a separate `refineNovo_massivekb.ckpt`.
- **Inference runner**: `experiments/benchmark/model_runners/piprimenovo/run.sh {mgf} {out} {ckpt}`. It stages a real task-local copy, including when the frozen controller references a symlinked author checkout, so enforcing beam width never mutates the shared source. `primenovo_native.py` initializes the unchanged CuPy kernel on the calling thread before the author's per-spectrum threads use it; cold concurrent initialization can segfault. Author CLI arguments, beam width, PMC, and prediction batch size are preserved. The task-local `denovo.tsv` is published atomically.
- **CPU thread limits**: campaign submissions set both `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to the allocated CPU count. Direct native launches must set these explicitly too: the calling-thread kernel bootstrap alone did not prevent a full-input native crash without bounded thread settings. Keep the author beam width, PMC tolerance, and prediction batch size unchanged.
- **Output**: TSV with columns `label, prediction, charge, score` (`prediction` in ProForma, e.g. `TAM[+15.995]TR`); `score_sub=piprimenovo`.
- **License**: pi-PrimeNovo is MIT (permissive). (Note: the InstaNovo / ContraNovo / AdaNovo envs are non-permissive — internal use only.)
- **Reuse**: a prebuilt env exists at `/fs/pool/pool-mann-borgwardt/alphanovo/envs/piprimenovo_py310` (torch 2.1.0+cu121, py3.10), the proven ctcdecode build toolchain at `/fs/pool/pool-hartout/pixi/ctcbuild`, and the checkpoint at `/fs/pool/pool-mann-borgwardt/alphanovo/models/piprimenovo/model_massive.ckpt`. The `ctc` environment in the shared workspace `experiments/benchmark/envs/pixi.toml` is the canonical spec, but the runner may point at the prebuilt env instead of rebuilding.

## RefineNovo prepared imputer

The native runner consumes a separately prepared `imputer_fn.so` selected by the
absolute `REFINENOVO_IMPUTER_LIBRARY` path. This is the only imputer-selection
environment variable; no checksum variable is required. The controller's
`refinenovo_native.load_artifact` reads the build record and checks library layout,
read-only permissions, and CUDA architectures, not historical source/toolchain
metadata or library byte identity. Keep `python -B` or `PYTHONDONTWRITEBYTECODE=1` for native
execution. Refresh explicitly by preparing a new build/artifact directory and
selecting the new library rather than relying on automatic cache invalidation.

## PrimeNovo-PTM phosphorylation specialist

The [author PTM release](https://github.com/PHOENIXcenter/pi-PrimeNovo/blob/3bdb1db911eee571dcc2fbd9f831372331bf4ef1/pi-PrimeNovo-PTM/README.md)
uses the same CTC environment but a **different source package and checkpoint**.
It describes a MassIVE-KB model fine-tuned on LUAD-2020 phosphorylation data.
The InstaNovo-P paper describes the comparison model's training differently;
neither statement certifies independence from this benchmark.

Acquisition (from repository root, no dependency installation):

```bash
.venv/bin/python -m experiments.benchmark.specialist_baselines fetch PrimeNovo-PTM
```

The acquisition/receipt CLI runs under project Python 3.12+ with Typer. Acquisition
invokes `gdown` through the existing isolated CTC environment; inference explicitly
passes that environment's `CONDA_PREFIX/bin/python` to the project orchestrator.

This stages [PTM_Phosphorylation.ckpt](https://drive.google.com/file/d/1YcF9VNE1gFF8T0EfwcFb7v1tiKw25-ai/view)
and author source commit `3bdb1db911eee571dcc2fbd9f831372331bf4ef1` inside
ignored `outputs/specialist_baselines/`. `--destination` may choose another
directory under this checkout's `outputs/`. Drive quota/interstitial failures
remain errors, not a usable checkpoint. The adjacent acquisition record retains
the source URL/revision, checkpoint path/size, and acquisition time. It does not
authenticate source or weight bytes or establish training independence.
Read it with
`.venv/bin/python -m experiments.benchmark.specialist_baselines record PrimeNovo-PTM "$CHECKPOINT"`
(`specialist_baselines.load_acquisition` in Python); record loading does not download.
To refresh an acquisition, explicitly fetch into a new destination.

Authorized GPU smoke run, with a small unannotated MGF and a new output path:

```bash
pixi run --frozen --no-install --manifest-path experiments/benchmark/envs/pixi.toml -e ctc bash experiments/benchmark/model_runners/primenovo-ptm/run.sh "$MGF" "$OUT" outputs/specialist_baselines/PTM_Phosphorylation.ckpt
```

The isolated task directory prevents native `denovo.tsv` append collisions.
The runner uses author-recommended beam width 40, shipped PMC=true / 0.1 Da
and peak filters, and a fixed seed 101 instead of native randomized seed -1.
No label-informed setting or candidate selection is performed. The native `B`
token is a **mass-only +79.9663 token**, translated to `[+79.9663]` while retaining
`prediction_native`; it is not an assertion of residue-specific phosphosite support.
CUDA and the already-built `ctcdecode`/CuPy runtime are required. Allocate one GPU
through `CUDA_VISIBLE_DEVICES` (upstream otherwise uses every visible device).
Require completed native execution receipts before treating specialist inference
as verified. Size host/GPU memory from the campaign's measured runs, and retain
the acquisition and runtime evidence separately from any training-independence claim.
