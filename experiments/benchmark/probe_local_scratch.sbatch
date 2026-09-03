#!/bin/bash
# Report what fast local scratch a compute node actually offers, so TMPDIR
# selection can be based on measurement rather than assumption.
#
# Submit once per partition, e.g.
#   sbatch --partition=p.hpcl93 experiments/benchmark/probe_local_scratch.sbatch
#SBATCH --job-name=scratchprobe
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/scratchprobe_%j.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/scratchprobe_%j.err
set -uo pipefail

echo "=== node $(hostname) partition ${SLURM_JOB_PARTITION:-?} ==="
echo "--- inherited TMPDIR: ${TMPDIR:-<unset>}"
echo "--- SLURM tmp hints: SLURM_TMPDIR=${SLURM_TMPDIR:-<unset>} JOB_SCRATCH_DIR=${JOB_SCRATCH_DIR:-<unset>}"

echo "--- candidate local paths (type, size, writable) ---"
for d in /tmp /var/tmp /scratch /scratch/local /local /localscratch /ssd /nvme "/scratch/$USER" "/local/$USER"; do
  [[ -d "$d" ]] || continue
  fstype=$(stat -f -c %T "$d" 2>/dev/null)
  avail=$(df -BG --output=avail "$d" 2>/dev/null | tail -1 | tr -d ' G')
  size=$(df -BG --output=size "$d" 2>/dev/null | tail -1 | tr -d ' G')
  w=$([[ -w "$d" ]] && echo yes || echo no)
  printf "  %-22s type=%-10s size=%-6sG avail=%-6sG writable=%s\n" "$d" "$fstype" "$size" "$avail" "$w"
done

echo "--- non-network mounts (candidates for real local disk) ---"
df -hT 2>/dev/null | awk 'NR==1 || ($2!="gpfs" && $2!="nfs" && $2!="nfs4" && $2!="autofs" && $2!="squashfs" && $2!="overlay")' | sed 's/^/  /'

echo "--- is /tmp RAM-backed? (tmpfs means it consumes the job memory budget) ---"
stat -f -c '  /tmp fstype=%T blocks_total=%b block_size=%s' /tmp 2>/dev/null
echo "--- write throughput to /tmp (256 MB) ---"
dd if=/dev/zero of=/tmp/_probe_$$ bs=1M count=256 oflag=direct 2>&1 | tail -1 | sed 's/^/  /' \
  || dd if=/dev/zero of=/tmp/_probe_$$ bs=1M count=256 2>&1 | tail -1 | sed 's/^/  /'
rm -f "/tmp/_probe_$$"
