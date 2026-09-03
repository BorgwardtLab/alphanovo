#!/bin/bash
#SBATCH --job-name=bench_score
#SBATCH --partition=p.hpcl94c
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=04:00:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/score_%x_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/score_%x_%j.err
set -euo pipefail
cd /fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
uv run python -c "
from experiments.benchmark.registry import load_models, load_datasets
from experiments.benchmark.score import score_competitor
from experiments.benchmark.staging import prediction_dir, bench_root, metrics_path
import os
m=load_models('experiments/benchmark/config/models.yaml')[os.environ['MODEL']]
c=load_datasets('experiments/benchmark/config/datasets.yaml')[os.environ['CELL']]
root=bench_root('20260628')
out=metrics_path(root, f'{m.name}_{c.key}')
score_competitor(m, c, prediction_dir(root,m.name,c.key), out)
print('metrics ready ->', out)
"
