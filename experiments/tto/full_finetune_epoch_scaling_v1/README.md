# Full-finetune balanced-epoch scaling

This experiment extends lower-rate full-model configuration 10 on the fixed
score-at-least-0.90, cap-5 support cache. It holds out C12, C9, C8, or D2 and
evaluates one continuous seed-0 optimizer trajectory after 0.5, 1, 2, and 5
balanced support epochs.

One balanced support epoch contains the same number of full 64-spectrum
micro-batches from each training injection. Smaller injections cycle to match
the injection with the most eligible batches. This preserves the weighting of
the original screen; it is not a unique-spectrum epoch.

Each fit task keeps the optimizer live across all four checkpoints and writes
an inference-compatible model snapshot at each one. It does not decode the
held-out condition. After all four fits finish, a separate 16-task array calls
the standard `scripts/inference.py` entry point for every held-out/epoch pair.
Each inference task uses two L40S GPUs through the normal Lightning DDP path,
with up to eight checkpoint evaluations active concurrently.

    bash experiments/tto/full_finetune_epoch_scaling_v1/slurm/submit_epochs.sh

The submission script makes the inference array depend on the fit array. DIA
union construction must depend on the inference array, never on the fit array.

The external artifact root is
`/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_epoch_scaling_v1/`.
