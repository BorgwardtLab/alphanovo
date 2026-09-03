# RNovA (PathSearcher + SeqFiller) benchmark env

Install: Python 3.11, `torch==2.7.1` (cu126), `triton==3.3.1`; two git submodules
(`RNovA_PathSearcher_Inference`, `RNovA_SeqFiller_Inference`) via `clone --recursive`;
manual `flash-attn` (decoderlayer imports `flash_attn_with_kvcache`; PathSearcher also
ships a vendored Triton `BiasedFlashAttention`, no pip pkg); SeqFiller Cython build
(`python setup.py build_ext --inplace`). `rnova` is a named environment in the shared
workspace `experiments/benchmark/envs/pixi.toml`; `pixi install --manifest-path
experiments/benchmark/envs/pixi.toml -e rnova` builds the toolchain; `bash
setup.sh <ckpt_dest>` clones, builds flash-attn + Cython, and fetches weights.

Weights: Zenodo record 18352464 -> single `RNovA_Checkpoint.zip` (~498 MB, CC-BY-4.0).
Unzip; both modules hardcode-load `save/rnova.pt`, so place one `.pt` per module dir
(setup.sh does a best-effort name match -- VERIFY the two filenames in the zip).

Inference: `bash run_isolated.sh <species.mgf> <output.csv>`. The wrapper stages
one MGF on node-local scratch, injects dense `SCANS=` values, runs the published
pipeline with UniMod naming disabled and the paper's top-three PTM candidates,
and atomically publishes the per-spectrum SeqFiller CSV. It refuses any
SeqFiller config other than `batch_size: 1`; batching changes decode results, so
it is not a throughput-only setting. `run_isolated_pinned.sh` and
`rnova_resumable.sbatch` persist the expensive candidate-generation stage in
restartable chunks without changing those decoding settings.

Output: one CSV row per source spectrum; `prediction_column: sequence`,
`score_sub: instanovo`. `sequence` carries open-PTM `[UniMod:n]` brackets that
the scorer canonicalizes before metric evaluation.

License: RNovA is Apache-2.0 (top) / MIT (submodules) / CC-BY-4.0 (weights) -- permissive.
Standard suite flag: InstaNovo / ContraNovo / AdaNovo are non-permissive (internal use
only); RNovA is not affected. Reuse: RNovA needs its own env (flash-attn + Triton biased
attention); it does NOT reuse the ctcdecode envs
(`/fs/pool/pool-mann-borgwardt/alphanovo/envs/piprimenovo_py310`,
`/fs/pool/pool-hartout/pixi/ctcbuild`), which serve the PiPrimeNovo/RefineNovo `ctc` env.
