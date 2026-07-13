# Full-model pseudo-label fine-tuning pilot

This experiment screens direct fine-tuning of the 86.0M-parameter AlphaNovo checkpoint without using the external run-adapter path. It reuses the score-at-least-0.90, cap-5 subset of the existing `support_cache_t070_c5`; no PIF filter is applied.

The fixed screen crosses three paired Muon/AdamW learning rates, 10/30/100 optimizer updates, and `ce_composition`/`full` losses. Each task starts from the checkpoint, uses batch size 64 and seed 0, and omits model and optimizer states. The four held-out conditions are C12, C9, C8, and D2, for 72 tasks with array concurrency 16.

Run the GPU smoke before the screen:

```bash
sbatch experiments/tto/full_finetune_v1/slurm/smoke.sbatch
```

The default smoke is one full-loss update at batch 64. If it fails specifically with CUDA OOM, change the command to `--micro-batch-size 32 --gradient-accumulation-steps 2`; the effective batch remains 64.

After a successful smoke, submit the screen and the fair-union pipeline with SLURM dependencies. The common DIA library contains the zero-adapter baseline, all 18 direct-fine-tuning arms, and the existing vector winner `trajectory_lr010_l2001_e8`.

Promotion is automatic and strict:

- total confirmations must be greater than 18,736;
- confirmations in at least two replicates must be at least 17,905;
- passing arms rank by total confirmations, then two-replicate confirmations, then confirmation rate.

The external artifact root is `/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/tto_runs/batch_pilot_8condition/full_finetune_v1/`.


If the screen promotes an arm, the production scripts read its name directly
from `dia_union/promotion.json`. Run them in dependency order:
`fit_production.sbatch`, `infer_production.sbatch`,
`build_production_union.sbatch`, `generate_production_speclib.sbatch`,
`search_production.sbatch`, `analyze_production.sbatch`, and
`aggregate_production.sbatch`. The production union names the three arms
`baseline`, `vector_config_02`, and `full_config_XX`, and evaluates all
eight DIA conditions.
