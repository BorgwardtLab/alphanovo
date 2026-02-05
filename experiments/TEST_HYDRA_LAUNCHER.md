# Hydra Submitit Launcher Test Plan

Testing checklist for the migration from bash SLURM scripts to Hydra submitit launcher.

## 1. Local Dry Run (no cluster needed)

Verify configs parse correctly:

```bash
# Check multi-GPU config
python scripts/train.py --cfg job +multi_gpu=multi_gpu_8x hydra/launcher=local

# Check context experiment config
python scripts/train.py --cfg job +context=context_decoder_rt_concat hydra/launcher=local
```

- [ ] Configs parse without errors
- [ ] All overrides are applied correctly

## 2. Single-Node Test (1-2 GPUs)

Quick smoke test on cluster with minimal resources:

```bash
python scripts/train.py \
  +multi_gpu=multi_gpu_8x \
  compute.devices=2 \
  training.max_epochs=1 \
  hydra/launcher=slurm_h100 -m
```

- [ ] Job submits successfully
- [ ] Training starts and completes
- [ ] Logs written to correct location
- [ ] WandB/Comet logging works

## 3. Multi-Node Test (2 nodes)

Test the 16-GPU config across nodes:

```bash
python scripts/train.py \
  +multi_gpu=multi_gpu_16x \
  training.max_epochs=1 \
  hydra/launcher=slurm_h100 -m
```

- [ ] Job submits with correct node count
- [ ] DDP initializes across nodes
- [ ] Training completes successfully
- [ ] Metrics synchronized correctly

## 4. Signal Handling & Requeueing

Test graceful shutdown on preemption:

```bash
# Submit job
python scripts/train.py +multi_gpu=multi_gpu_8x hydra/launcher=slurm_h100 -m

# Wait for training to start, then cancel
scancel <job_id>
```

- [ ] Checkpoint saved before exit
- [ ] No corrupted checkpoint files
- [ ] Job requeued (if requeue enabled)

## 5. Checkpoint Resumption

After step 4, verify resume works:

```bash
python scripts/train.py +multi_gpu=multi_gpu_8x hydra/launcher=slurm_h100 -m
```

- [ ] Training resumes from last checkpoint
- [ ] Epoch/step counts continue correctly
- [ ] WandB/Comet run continues (same run ID)

## 6. Context Experiments

Test a context conditioning experiment:

```bash
python scripts/train.py \
  +context=context_decoder_rt_concat \
  training.max_epochs=1 \
  hydra/launcher=slurm_h200 -m
```

- [ ] Context conditioning config applied
- [ ] Model builds with correct settings
- [ ] Training runs without errors

## Cluster-Specific Tests

### H100 (HPCL94G)
```bash
python scripts/train.py +multi_gpu=multi_gpu_8x hydra/launcher=slurm_h100 -m
```

### H200 (DAIS)
```bash
python scripts/train.py +multi_gpu=multi_gpu_8x hydra/launcher=slurm_h200 -m
```

### A100 (Raven)
```bash
python scripts/train.py +multi_gpu=multi_gpu_8x hydra/launcher=slurm_a100 -m
```
