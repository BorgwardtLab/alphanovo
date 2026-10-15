# Streaming checkpoints and bounded sessions

Checkpoint continuation preserves the input and random state needed to reproduce
training after a restart. Row assignment follows Hugging Face's native shard,
rank, and worker ordering. This feature does not rebalance rows or change the
optimizer schedule. Materialized training data must already yield compatible
distributed epoch lengths.

Lightning saves and restores the model, optimizer, scheduler, precision state,
and training loops. Its native stateful-loader integration checkpoints
`torchdata.StatefulDataLoader`, which collects state from the loader workers.
A thin training-loader adapter counts its natural complete worker batches, so
Lightning can detect the final batch without consuming an unsaved lookahead
batch. Counting reads Arrow metadata and existing filter columns; it creates no
row index and changes neither assignment nor truncation. Filtered inputs require
the shard count to be divisible by the number of ranks, because post-shuffle
rank stepping cannot be counted from per-shard totals. Evaluation continues to
use native Hugging Face streaming.

Custom handling covers gaps in the installed libraries:

- Hugging Face shuffle checkpoints omit the buffer contents. The Arrow shuffle
  iterator retains the native ordering and adds cursor, compact buffered row
  references, and shuffle RNG state through `state_dict` and `load_state_dict`.
- Torchdata does not collect state across distributed ranks. The checkpoint
  callback gathers each rank's loader cursor, loader generator, augmentation
  RNGs, and process RNGs. Native Lightning restoration receives the state for
  the current rank.
- Lightning can retain stale batch counters after an epoch or mark an
  interrupted partial epoch complete. The callback normalizes these checkpoint
  counters. A checkpoint taken on the final batch finishes pending validation
  and epoch hooks before the next traversal; completed validation is preserved.

Resumption requires unchanged input files, filtering, batch size, gradient
accumulation, rank topology, and worker count. The callback checks scientific
configuration and can verify restored model, optimizer, and scheduler state.
Exact continuation requires a sized training loader; completed training epochs
use the project data module to prepare the next traversal.
Evaluation has a separate loader generator so restarting its workers does not
change later training seeds. This separation can change augmentation seeds
relative to earlier versions that shared a training/evaluation generator;
uninterrupted and resumed comparisons must use the same implementation.

Enable bounded sessions through `training.session`:

```bash
uv run python scripts/train.py \
  training.session.enabled=true \
  training.session.session_seconds=3600 \
  training.resume_from_checkpoint=auto
```

`training.session.session_steps` bounds optimizer updates instead of elapsed
time. Session limits and scheduler signals take effect after a completed
optimizer step. A partial-epoch stop saves through the public batch-end hook,
before native epoch finalization. A stop on the final batch saves after epoch
finalization. `training.session.require_resume=true` requires an existing
checkpoint.

The deferred signal handlers replace Lightning's immediate SLURM checkpoint
handler. They save and stop; they do not call `scontrol requeue`. Submit the
continuation explicitly with the same configuration and checkpoint, or let an
external session launcher resubmit it. Automatic requeue integration remains
separate work.

Disabling `training.session.enabled` disables bounds and deferred signals.
State capture and restoration still run for streaming training, including
periodic saves. Checkpoint discovery excludes saves made during gradient
accumulation. Output directories and checkpoint retention do not change the
scientific configuration checked on restoration.

Verify continuation with matched uninterrupted and restarted runs: keep data,
seed, model, batch geometry, and optimizer schedule fixed; stop one at a completed
optimizer step. Compare subsequent batches, augmentation, state, and losses at
the same optimizer steps. The `resume.jsonl` start event records whether a
checkpoint was loaded. Matching loss curves alone does not verify input order
or RNG restoration. The regression suite exercises these guarantees on tiny
real Arrow inputs; a matched production W&B comparison is still pending.
