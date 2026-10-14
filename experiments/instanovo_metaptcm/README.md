# InstaNovo on MetaPTCM

The selected plan trains two independent native InstaNovo 1.2.2 models from
scratch on the AlphaNovo ablation corpus, using one B200 per run and batch 128.

| Comparison | Configuration | Native batch budget / cosine endpoint | Stop criterion | Planned training |
|---|---|---:|---|---:|
| Primary: equal exposure | `config/equal_exposure.yaml` | 3,721,216 | 476,315,648 presentations / 3,721,216 batches | 108 B200-hours |
| Secondary: published recipe | `config/published_recipe.yaml` | 2,500,000 | 320,000,000 presentations / 2,500,000 batches | 73 B200-hours |

Both retain native Adam, peak LR 5e-5, 100,000-update warmup, FP16, accumulation
one, the released architecture, native peak processing and validation decoding
limit 40. Training labels are not truncated to this decoding limit. The primary adapts
the cosine duration explicitly; the secondary keeps the released duration.
Both count AMP-skipped batches toward their native batch budgets. Native Adam and its LR
scheduler advance only on successful updates, so successful updates can be fewer
than the configured native batch count. Both report actual presentations, updates and skips.
The LR decay curves differ after the shared warmup; each model starts from scratch.

Both use `v0.8.3_ptmsplit/train_peptdeep_bootstrap_5` and the ablation's
9,109 Monodelphis validation records from `holdout10`. Select the **final budget
checkpoint**, not best validation loss. The selected profiles disable best-loss
selection; native validation remains at its released cadence. Other species
remain evaluation inputs.

The [compute budget](compute_budget.md) plans **181 B200-hours of training** and
provisionally reserves **216 B200-hours** across nine 24-hour allocations.
One shared conversion/audit adds **55–105 minutes CPU work**. Reserve **246 GiB
additional scratch** for converted data and two model state sets. Native
validation, full-corpus setup and resume replay remain unmeasured; the reserve
can need extension. Queue time is additional. GPU training follows a complete
input audit, including vocabulary, eligibility and row-count checks.

Historical pilots used sampled `holdout10` inputs to estimate throughput and
memory. They do not complete the selected `ptmsplit` comparison or establish
peptide accuracy/convergence. `config/batch512.yaml` and `config/batch1024.yaml`
retain tested hardware alternatives; the two selected experiments use batch 128.
`run_batch_scaling.sbatch` compares 512 and 1024 twice on one B200 in reverse
order, with equal warmup/measured presentations and synchronized boundary timing.

The experiment has its own pinned dependencies:

```bash
UV_PROJECT_ENVIRONMENT=/dais/fs/scratch/phih/instanovo_metaptcm_trial/venv \
  uv sync --project experiments/instanovo_metaptcm --frozen
```

`convert_data.py` reads Arrow streams, selects deterministic random rows across
evenly spaced shards, and writes Parquet. It uses measured precursor m/z, preserves
residue and terminal modification masses, and normalizes linear intensities by
the original spectrum maximum. The native training processor then applies its
50–2500 m/z window, precursor exclusion, 1% intensity threshold, top 200 peaks,
square root, and L2 normalization. Spectra emptied by those filters retain the
native dummy peak and are counted in the input audit. Paired empty source arrays
remain empty through conversion; their original intensity maximum is nullable.
Residue-specific modification labels retain their explicit source site, even
when a terminal-specificity suffix conflicts with it. Both cases are audited
without dropping or relocating records. Peak arrays use explicit float32 Arrow
types so all-empty and populated shards share a streaming schema.

`native_schema.py` adds Boolean metadata to the pinned native loader's streaming
schema. InstaNovo 1.2.2 otherwise omits these columns and fails at the first
DataLoader batch. The scoped adapter preserves the original Parquet bytes and
native processing, rejects unsupported column types, and restores the native
method after dataset setup. The input audit checks this schema before scanning
each shard; regression tests consume the actual Hugging Face streaming dataset.
`run_native_schema_audit.sbatch` checks every shard's corrected native schema and
consumes training/validation sample rows before replacement GPU jobs start. It
can reuse the complete input audit after a schema-only loader fix.

The historical pilot contains 262,144 training rows from 32 shards and 1,024
rows per validation species. Full conversion must select all 2,048 training
shards and all source rows. Its expected training count is **58,638,697**.
The converter also preserves all five validation cohorts (**82,993** rows);
only `Monodelphis_domestica__*.parquet` enters the selected training validation
and its input audit (**9,109** rows). Use the vocabulary generated from the
complete conversion for both from-scratch models.

Run conversion and input auditing with `sbatch` on DAIS's CPU `small` partition.
`run_corpus_conversion.sbatch` converts all selected records and resumes verified
outputs. Pass the external validation root explicitly for `ptmsplit`.
`run_preflight.sbatch` checks every training row before allocating a GPU; its
additional arguments select the agreed validation cohort. Override its pilot
wall limit to one hour for the full audit. Submit a fresh immutable package
snapshot rather than editing files used by running jobs. Historical flat
snapshots remain unchanged and use their original launchers.

The native trainer counts successful optimizer updates and separately records
mixed-precision skips and consumed presentations. The pilot writes `progress.jsonl`,
local TensorBoard events, a checkpoint and `summary.json`. Training throughput excludes setup, validation, and checkpoint
writes and terminal worker teardown; the estimate reports those costs separately.
Native worker restarts at intermediate epochs remain in the measured time.
Multi-GPU scaling and full
autoregressive validation are not measured by this trial.

`track_trial.py` verifies the W&B username before creating a run under the owner's
personal workspace. It uploads configuration and finite scalar metrics. Code,
Git, console, job creation, machine telemetry, data and checkpoint artifact
uploads are disabled. The native training subprocess runs through `local_only.py`,
which blocks remote Python socket connections before importing the model. The
InstaNovo source checkout is retained as an unchanged upstream reference.

Full training uses `train_resumable.py`, a subclass of the released 1.2.2
`TransformerTrainer`. That version uses Accelerate. The wrapper keeps the native
training loop, Adam, AMP, scheduler, validation, peak processing and `drop_last`
policy. Native `Accelerator.save_state()`, `load_state()` and
`register_for_checkpointing()` handle training state. The generic production profile uses batch 128, learning rate 5e-5, 100,000
warmup iterations and the released transformer architecture, with a target of
2,500,000 successful Adam updates. The selected published-recipe profile instead
preserves the release's exact 2,500,000 attempted-batch budget.
The generic successful-update target excludes AMP skips; both selected profiles
instead stop on consumed presentations, preserving their exact native batch budgets. Native batch counters are saved separately.
Validation retains its native cadence; both selected profiles use the final
budget checkpoint.

Checkpoints go into a temporary generation and are published only after every
native state file is flushed and hashed. An atomic `latest.json` selects the
complete generation. The last two generations and the selected best checkpoint
are retained; abandoned staging is reclaimed under an exclusive lock. A corrupt
checkpoint or a changed dataset, vocabulary, configuration or implementation
stops recovery with an error. Reserve additional checkpoint space beyond the
converted dataset; staging, retained generations and the best checkpoint can
coexist.

Recovery saves the current epoch, consumed batch count, sample digest and
epoch-start RNG state. It recreates the native iterable loader and replays the
consumed batches without optimizer updates, checks their identities, then
restores the native checkpoint RNG before training. This reconstructs the
Hugging Face shuffle buffer. Resume can therefore incur up to one epoch of CPU
data loading and processing; weights-only loading or skipping a batch counter
does not provide the same continuation. The supported production scope is one
GPU process with gradient accumulation one.

Freeze the complete package once before submitting conversion or training.
Choose a fresh run root; existing pilot outputs belong to a different corpus.

```bash
environment_dir=/dais/fs/scratch/phih/instanovo_metaptcm_trial/venv
run_root=/dais/fs/scratch/phih/instanovo_metaptcm_comparison
source_dir="$run_root/source"
data_dir="$run_root/data"
audit_dir="$run_root/audit"
validation_pattern="$data_dir/validation/Monodelphis_domestica__*.parquet"

"$environment_dir/bin/python" -m experiments.instanovo_metaptcm.freeze_source \
  --output-dir "$source_dir"
sbatch --output="$run_root/conversion_%j.log" \
  "$source_dir/experiments/instanovo_metaptcm/run_corpus_conversion.sbatch" \
  "$source_dir" "$environment_dir" "$data_dir" \
  /dais/fs/scratch/mleb/alphanovo/metaptcm/v0.8.3_ptmsplit \
  --validation-root /dais/fs/scratch/mleb/alphanovo/metaptcm/v0.8.3_holdout10/validation_deleaked_by_species
```

After conversion completes, verify its manifest counts and audit the complete
training corpus with only the agreed validation cohort:

```bash
sbatch --time=01:00:00 --output="$run_root/audit_%j.log" \
  "$source_dir/experiments/instanovo_metaptcm/run_preflight.sbatch" \
  "$source_dir" "$environment_dir" "$data_dir" "$audit_dir" \
  --valid-path "$validation_pattern" \
  --config "$source_dir/experiments/instanovo_metaptcm/config/comparison_audit.yaml"
```

After the complete audit receipt verifies 58,638,697 training rows, 9,109
validation rows and the agreed processing, submit the two runs independently.
The input audit is shared; each model needs its own training output and W&B ID.
Pass each profile explicitly; the launcher defaults to the generic successful-update
configuration. The audit and selected training profiles enforce the expected
training and validation counts before admitting GPU work.

```bash
sbatch --array=0-4%1 --output="$run_root/equal_exposure_%A_%a.log" \
  "$source_dir/experiments/instanovo_metaptcm/run_training.sbatch" \
  "$source_dir" "$environment_dir" "$data_dir" "$run_root/equal_exposure" \
  "$audit_dir/preflight.json" 3721216 --batch-size 128 \
  --valid-path "$validation_pattern" \
  --config "$source_dir/experiments/instanovo_metaptcm/config/equal_exposure.yaml"

sbatch --array=0-3%1 --output="$run_root/published_recipe_%A_%a.log" \
  "$source_dir/experiments/instanovo_metaptcm/run_training.sbatch" \
  "$source_dir" "$environment_dir" "$data_dir" "$run_root/published_recipe" \
  "$audit_dir/preflight.json" 2500000 --batch-size 128 \
  --valid-path "$validation_pattern" \
  --config "$source_dir/experiments/instanovo_metaptcm/config/published_recipe.yaml"
```

Each array allows one active task: at most two B200s across both models. Its
next task resumes the same native checkpoint and W&B ID after a normal pause.
These bounded arrays reserve five and four 24-hour slots; the launcher rejects
automatic continuation after the tracking ledger records a failed attempt.
A completed target performs no further optimizer updates, though a remaining
slot can incur setup/checkpoint verification. Inspect failures before manually
resuming. The models can run concurrently on one B200 each. At completion, require
`training_summary.json` to report `status: complete`, inspect presentations and
update/skip counters, then use the checkpoint selected by `checkpoints/latest.json`.
A paused run's latest state is for recovery. Final test evaluation is separate;
the primary endpoint is not a native periodic validation boundary.

Submit the same command with the same frozen source, environment, data and
output paths to resume a paused run. Conversion's `--resume` also accepts a
fresh directory and validates an already completed conversion. The full
conversion launcher requests eight CPUs and 64 GiB; its wall limit includes
headroom for the new source/output hash verification. Earlier conversion timing
predates those verification reads and should not be reused unchanged.

The training launcher requests one B200, twelve CPUs and 64 GiB for up to 24
hours. It requests an advance `SIGUSR1` five minutes before the wall limit and
forwards `SIGUSR1`/`SIGTERM` to the native training process. The trainer stops at
a coherent optimizer/scheduler boundary and saves. Checkpoints are also written
every hour and at completion. The tracking wrapper also requests a save and
pause after 23 hours 45 minutes, leaving headroom before the 24-hour timeout.
A hard kill restores the last published
checkpoint and redoes subsequent work. A graceful pause returns exit 75, so a
SLURM `afterok` dependency cannot mistake partial work for a complete run. The launcher does not
self-requeue; the bounded SLURM arrays above schedule continuation tasks. Without
an array, a paused run requires resubmission.
Stops during lengthy setup or validation can exhaust the parent's checkpoint
grace period; it then terminates its own child process group, and the next attempt
uses the last complete checkpoint.

`track_training.py` retains one W&B ID in `tracking_state.json`, verifies the
authenticated username is `pjhartout`, checks the frozen retry plan, and resumes
the same personal run. It uploads finite scalar metrics and selected scalar
configuration only. Progress uses completed optimizer updates as its global
step and suppresses replayed metric steps after a checkpoint rollback. Code,
data, checkpoints and artifact uploads remain disabled. The training child runs
inside `local_only.py`; all checkpoint and conversion state stays local.

If a startup fix changes frozen source, use a new output directory and W&B run.
Keep the failed run's ledger and receipts; retry identity binding must not be
bypassed. A schema-only loader correction can reuse the existing complete data
audit when converted bytes and processing parameters are unchanged.

Recovery validation uses `run_recovery_cpu.sbatch`, `run_recovery_gpu.sbatch`,
`run_tracking_recovery_smoke.sbatch` and `run_recovery_controls.sbatch`. The CPU
checks compare uninterrupted and resumed Adam/dropout training across epoch
boundaries. The real-data conversion check compares all Parquet and vocabulary
bytes after both graceful stop and process-group kill. The tracking check pauses
and resumes one verified personal W&B ID.

The B200 check compares all native FP16 state files and the next batch, without
a numerical tolerance. Model/Adam save-load roundtrips are exact. Continued GPU
trajectories are not bit-for-bit identical: fresh uninterrupted controls also
differ with the stock kernels, while sample order, RNG, scaler, scheduler and
update counters match. `verify_training_controls.py` reports differences over
every tensor and includes a completed-target resume that saves immediately,
without any optimizer update. A strict trajectory comparison reports
`status: different`; the separate controls report its cause and exact state
roundtrip rather than changing the comparison tolerance. PyTorch documents
possible nondeterministic CUDA attention algorithm selection in its
[SDPA reference](https://docs.pytorch.org/docs/2.10/generated/torch.nn.functional.scaled_dot_product_attention.html).
