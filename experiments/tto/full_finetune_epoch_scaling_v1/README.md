# Full-finetune balanced-epoch scaling

This experiment extends lower-rate full-model configuration 10 on the fixed
score-at-least-0.90, cap-5 support cache. It holds out each of C11, C12, D1,
D2, C7, C8, C9, and C10 and
evaluates one continuous seed-0 optimizer trajectory after 0.5, 1, 2, and 5
balanced support epochs.

One balanced support epoch contains the same number of full 64-spectrum
micro-batches from each training injection. Smaller injections cycle to match
the injection with the most eligible batches. This preserves the weighting of
the original screen; it is not a unique-spectrum epoch.

Each fit task keeps the optimizer live across all four checkpoints and writes
an inference-compatible model snapshot at each one. It does not decode the
held-out condition. After all eight fits finish, a separate 32-task array calls
the standard `scripts/inference.py` entry point for every held-out/epoch pair.
Each inference task uses two L40S GPUs through the normal Lightning DDP path,
with up to eight checkpoint evaluations active concurrently. Inference uses
the shared AlphaNovo environment containing FlashAttention 2 and explicitly
enables packed variable-length attention. A two-batch, two-GPU smoke inference
must succeed before the production inference array is released.

    bash experiments/tto/full_finetune_epoch_scaling_v1/slurm/submit_epochs.sh

The submission script chains fitting and the FA2 smoke test, inference, union
construction, spectral-library generation, and DIA-NN submission. The new
`dia_union_8condition` is separate from the earlier four-condition artifacts.
Its shared search space contains the four epoch arms and the original
eight-condition `vector_config_02` reference. Four-condition-only controls are
excluded because every arm in a common union must cover the same conditions.
Promotion thresholds are read from `vector_config_02` in that same union so
the FDR competition is comparable.

The external artifact root is
`/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_epoch_scaling_v1/`.
