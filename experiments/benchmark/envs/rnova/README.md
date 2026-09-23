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

Inference: `bash run_isolated.sh <species.mgf> <output.csv>`. The wrapper invokes
`run_isolated_pinned.sh whole`: it supplies `SCANS=` values where absent, runs stages 1--4
once on the full MGF to pin the candidate vocabulary, then atomically publishes
the raw stage-five per-spectrum SeqFiller target CSV. The final stage-six FDR
script is unused and is not run. The runner refuses any
SeqFiller config other than `batch_size: 1`; batching changes decode results, so
it is not a throughput-only setting. `run_isolated_pinned.sh` persists discovery
once per full input; `rnova_resumable.sbatch` splits only stage five into
restartable chunks without changing those decoding settings.

Output: one CSV row per source spectrum, with native `title`, `sequence`, and
`score` columns. The dedicated scorer uses `prediction_column: null` and
`score_sub: rnova`; it canonicalizes open-PTM `[UniMod:n]` sequence brackets
before metric evaluation. The scorer retains the summed
native token Q-score for PSM and precision-recall diagnostics, but publication
policy excludes a final shared peptide-FDR metric and its bootstrap replicates.

License: RNovA is Apache-2.0 (top) / MIT (submodules) / CC-BY-4.0 (weights) -- permissive.
Standard suite flag: InstaNovo / ContraNovo / AdaNovo are non-permissive (internal use
only); RNovA is not affected. Reuse: RNovA needs its own env (flash-attn + Triton biased
attention); it does NOT reuse the ctcdecode envs
(`/fs/pool/pool-mann-borgwardt/alphanovo/envs/piprimenovo_py310`,
`/fs/pool/pool-hartout/pixi/ctcbuild`), which serve the PiPrimeNovo/RefineNovo `ctc` env.

## Discovery and raw peptide evaluation

The internal target/decoy path-quality filter stays at the native 1% threshold.
It selects evidence for modification discovery; it is not a filter on the final
peptide prediction CSV. Every stage-five spectrum row is retained, including
empty or incorrect predictions. Neither native stage six nor a shared final
peptide-FDR threshold is applied. Native summed token Q-scores remain available
for confidence and precision-recall diagnostics. Publication tables, bootstrap
statistics, and report downloads exclude RNoVA's final FDR statistic by policy.

Candidate retention keeps the author's base residues and numeric top-three
discovery candidates, then retains supported named residues that actually occur
in that same filtered discovery output. The benchmark's reference modification
names are not supplied as candidates. Each pin and prediction artifact records
candidate evidence and filled discovery-row paths alongside model, command,
runtime revision/configuration, input/output paths, and row counts. These records
do not authenticate source, runtime, input, or output bytes.

For pooled PTM discovery, `experiments/benchmark/rnova_discovery_pool.py` combines
the full set of strata without sequence annotations and deduplicates equivalent
model inputs. Existing precursor hypotheses and shared benchmark preprocessing
are preserved. Distinct hypotheses for a physical spectrum remain separate;
their measured peak payload must agree. Run native stages 1–4 once on this pool,
then split only stage five under that fixed vocabulary. All strata in a pooled
comparison must use this same protocol, not a mixture of pooled and historical
per-stratum inference.

## Resumable inference

Use `rnova_resumable.sbatch <manifest> [chunk_size]` with a capped SLURM array
(`--array=0-N%K`); the manifest contains one unique `<cell>|<species>` per line.
Managed run directories are reused until explicitly refreshed by selecting a new
directory or removing the managed run to regenerate it. `check-pin` and
`check-output` check record schema/completion, recorded source and candidate-path
associations, and actual output/source row counts; they do not authenticate files.
The `runtime-manifest` command records paths, revisions, and configuration without
a recursive runtime inventory. `RNOVA_SEQFILL_PROCS` packs independent stage-five
chunks while preserving native decoding settings.

For stage-five sharding across allocations, prepare the full-input pin first,
set `RNOVA_CHUNK_SHARD_COUNT` and `RNOVA_CHUNK_SHARD_INDEX`, then submit
`rnova_finalize.sbatch` with an `afterok` dependency on every shard array.
The finalizer preserves the same vocabulary and clears the required
finalization marker only after publishing the complete prediction and manifest.

## Packed inference

`experiments/benchmark/rnova_packed.py` runs bounded independent batch-one
SeqFiller processes over a completed native pin. It checks chunk completion and
recorded associations and matches native CSV titles to staged MGF `SCANS` values in order before
assembling the full prediction file. Original species scans need not be globally
unique; positional identity, not an assumed dense scan range, is the contract.
The assembled output identifies the packed executor as its producer while the
pin still identifies the native discovery runner.

`experiments/benchmark/rnova_pool_scatter.py` checks pooled prediction row counts
and exact mapping associations before restoring each PTM stratum's original row order. Its
transfer manifest explicitly records pooled discovery; it is not represented
as an independent native discovery run on each original stratum.

GPU sharing is an execution choice, not a decoding-parameter search. On full
GPUs, use a job-private MPS pipe/log directory restricted to the allocated GPU
UUID, as described in [NVIDIA's MPS quick start](https://docs.nvidia.com/deploy/mps/latest/quick-start.html).
Do not alter global compute mode or reuse another job's MPS server. Preserve
native batch size one and the pinned vocabulary, and record hardware alongside
the results. Floating-point behavior can differ across GPU layouts: identical
settings do not promise bitwise-identical peptide strings or scores. Never
select individual predictions or a layout by benchmark correctness.

Measure spectra per minute together with GPU activity, process VRAM, host RSS,
and CPU use before scaling. A busy GPU alone does not establish good throughput.
MIG SM activity may be unavailable; parent-card activity is not an individual
slice measurement. Separate discovery and decoding allocations where practical,
and keep a concurrency cap on every SLURM array.
