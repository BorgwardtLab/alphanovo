# MareNostrum 5 Training Quickstart

## 1. Build the container (on a machine with Docker + Singularity)

This can't be done on MN5 login nodes — you need a machine with Docker (e.g., your MPIB workstation):

```bash
# On workstation with Docker + Singularity
cd /path/to/alphanovo
./containers/build_sif.sh

# Transfer to MN5
rsync -avP containers/alphanovo.sif mn5:/gpfs/projects/ehpc608/containers/
```

## 2. Set up the project on MN5

Make sure the project code is on the shared filesystem:

```bash
# On MN5
mkdir -p /gpfs/projects/ehpc608/containers
mkdir -p /gpfs/projects/ehpc608/alphanovo

# Either clone or rsync the repo
rsync -avP --exclude='.venv' --exclude='data/' . mn5:/gpfs/projects/ehpc608/alphanovo/
```

## 3. Run the smoke test

```bash
# On MN5 login node
cd /gpfs/projects/ehpc608/alphanovo
sbatch experiments/synthetic/test_mn5.sh
```

This uses `acc_debug` QoS (1h, should start quickly) and verifies:
- GPUs visible inside container
- Network access (wandb reachable or not)
- All Python imports work
- Data files accessible
- Training runs for 10 batches

Check the output:
```bash
# Watch for the job
squeue -u $USER
# Read the log when done
cat logs/mn5/test_<jobid>.out
```

## 4. Submit production training

Once the smoke test passes:

```bash
sbatch experiments/synthetic/train_mn5.sh
```

To pass extra overrides:
```bash
# Resume from checkpoint
sbatch experiments/synthetic/train_mn5.sh \
  training.resume_from_checkpoint=/gpfs/projects/ehpc608/checkpoints/<old_job_id>/last.ckpt

# Multi-node (override nodes + use multinode config)
sbatch --nodes=2 experiments/synthetic/train_mn5.sh \
  +synthetic=synthetic_mn5_multinode
```

## Key things to watch for

- **If wandb is unreachable** (likely on compute nodes), the smoke test will tell you. The training script already defaults to `WANDB_MODE=offline`.
- **If GPU detection fails**, the CUDA driver on the H100 nodes might not match the container's CUDA 12.4. The smoke test catches this.
- **Logs** go to `logs/mn5/train_<jobid>.out` and `logs/mn5/train_<jobid>.err`.
