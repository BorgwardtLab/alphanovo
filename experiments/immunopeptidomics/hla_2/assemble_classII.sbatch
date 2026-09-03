#!/bin/bash
#SBATCH --job-name=asm2
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/asm2_%j.out

# Join the two independent class-II predictors onto the cores table, in the order the panels expect:
#   nmii_cores_mix.parquet  --(+rank_ba)-->  nmii_cores_ba.parquet  --(+mhcnuggets_ic50)-->  nmii_cores_all.parquet
# nmii_cores_all.parquet is what make_robustness_multi reads. Submit after the two per-allele arrays and
# after whatever produced nmii_cores_mix.parquet:
#   sbatch --dependency=afterok:<BA_ARRAY>,afterok:<MN_ARRAY>,afterok:<MIX_JOB> \
#       experiments/immunopeptidomics/hla_2/assemble_classII.sbatch
set -euo pipefail

IM=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics

uv run python -m experiments.immunopeptidomics.hla_2.add_netmhciipan_ba merge \
    --in-dir "$IM/pxd6939_bench/nmii_ba" \
    --base "$IM/pxd6939_bench/nmii_cores_mix.parquet" \
    --out "$IM/pxd6939_bench/nmii_cores_ba.parquet"
uv run python -m experiments.immunopeptidomics.hla_2.assemble_classII \
    --base "$IM/pxd6939_bench/nmii_cores_ba.parquet" \
    --out "$IM/pxd6939_bench/nmii_cores_all.parquet"
