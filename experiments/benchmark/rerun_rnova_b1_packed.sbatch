#!/bin/bash
#SBATCH --job-name=rnova_b1p
#SBATCH --qos=normal
#SBATCH --nice=10000
#SBATCH --nodes=1
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/rnovab1p_%A_%a.out
#SBATCH --error=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628/logs/rnovab1p_%A_%a.err
#
# Oversubscribed batch=1 RNoVA. One species per PROCESS, PPG processes per GPU device.
#
# WHY PACK: a batch=1 process is CPU-bound (knapsack mask) and uses only ~17% of an H100, so
# one-species-per-card wastes ~83% of it. MEASURED on the live rnova_hla job: PACK=6 -> 99%
# GPU util. Packing does NOT slow a process down (each still gets its natural ~17%); it only
# fills the idle remainder. It also does not speed any single species up -- concurrency, not
# latency. Bacillus is still one ~197h process.
#
# SIZING (VRAM is the binding constraint, not compute):
#   PathSearcher (step 2/6) peaks at ~10.6 GB per process -- MEASURED via OOM on a 1g.10gb slice.
#   Do NOT trust a spot `nvidia-smi` reading: between stages it dips to ~1.3 GB and will fool you
#   into overpacking, then OOM in step 2.
#     full H100 80GB     -> PPG=6  (6*10.6=64GB, ~20% headroom; PPG=7 OOMs, per rnova_hla)
#     MIG 2g.20gb 19.5GB -> PPG=1  (10.6GB fits, 45% headroom; validated 166/166 rows)
#     MIG 1g.10gb 9.75GB -> UNUSABLE, OOMs in step 2 (10.6 > 9.75)
#   QOS hpcl91 caps cpu=100 per JOB, and each process wants ~5 cpus -> <=20 processes per job.
#   Hence GPUs-per-job is capped too: request gpu:2 (12 procs) rather than gpu:4 (24 procs).
#
# Usage:
#   MIG  : PPG=1 sbatch --partition=p.hpcl91 --nodelist=hpcl9101 \
#            --gres=gpu:h100_pcie_2g.20gb:6 --cpus-per-task=36 --mem=280G --time=... \
#            --array=0-0 rerun_rnova_b1_packed.sbatch <manifest> <nshards>
#   cards: PPG=6 sbatch --partition=p.hpcl91 --gres=gpu:2 --cpus-per-task=60 --mem=500G \
#            --time=... --array=0-1 rerun_rnova_b1_packed.sbatch <manifest> <nshards>
set -uo pipefail
export PATH=/fs/home/hartout/.pixi/bin:$PATH
REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/benchmark-suite
BENCH=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/suite_20260628
MANIFEST="${1:?usage: sbatch ... <manifest> <nshards>}"
NSHARD="${2:?usage: sbatch ... <manifest> <nshards>}"
PPG="${PPG:?set PPG (procs per GPU device): 6 for a full H100, 1 for a 2g.20gb MIG slice}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
cd "$REPO" || exit 1

IFS=',' read -r -a DEVS <<< "${CUDA_VISIBLE_DEVICES:?no GPUs allocated}"
NDEV=${#DEVS[@]}
NPROC=$((NDEV * PPG))
echo "### node=$(hostname) shard=$SHARD/$NSHARD devices=$NDEV ppg=$PPG procs=$NPROC"
printf '###   device: %s\n' "${DEVS[@]}"

mapfile -t WORK < "$MANIFEST"

run_one() {  # $1=manifest line  $2=device
  local line="$1" dev="$2"
  local cell="${line%%|*}" sp="${line##*|}"
  local mgf_dir out
  mgf_dir=$(python3 -c "
import yaml; d=yaml.safe_load(open('experiments/benchmark/config/datasets.yaml'))
print(d['root']+'/'+d['cells']['$cell']['mgf_dir'])")
  local mgf="$mgf_dir/$sp.mgf"
  out="$BENCH/predictions/RNoVA/$cell/$sp.csv"
  mkdir -p "$(dirname "$out")"

  local want got
  want=$(grep -c '^BEGIN IONS' "$mgf")
  # Skip only a VERIFIED-complete file (one row per spectrum + header). A truncated CSV from an
  # interrupted run is non-empty, so existence alone would silently accept partial results.
  if [ -f "$out" ]; then
    got=$(( $(wc -l < "$out") - 1 ))
    if [ "$got" -eq "$want" ]; then echo "SKIP $cell/$sp (complete $got/$want)"; return 0; fi
    echo "REDO $cell/$sp (incomplete $got/$want)"; rm -f "$out"
  fi

  echo "START $cell/$sp dev=$dev spectra=$want $(date +%T)"
  # run_isolated.sh publishes atomically and refuses to run unless batch_size: 1.
  CUDA_VISIBLE_DEVICES="$dev" pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e rnova bash -lc \
    "CUDA_VISIBLE_DEVICES=$dev bash \"\$PIXI_PROJECT_ROOT/run_isolated.sh\" $(printf %q "$mgf") $(printf %q "$out")" \
    > "$BENCH/logs/rnovab1p_${SLURM_ARRAY_JOB_ID:-0}_${SHARD}_${cell}_${sp}.log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ] && [ -f "$out" ]; then
    got=$(( $(wc -l < "$out") - 1 ))
    echo "DONE  $cell/$sp rows=$got/$want $(date +%T)"
  else
    echo "FAIL  $cell/$sp rc=$rc $(date +%T)"
  fi
  return 0   # one species must never take down its sibling processes
}

# Each process walks the manifest with stride NPROC*NSHARD, so work self-balances: a process that
# finishes a small species immediately picks up the next one instead of idling.
pids=()
for ((p = 0; p < NPROC; p++)); do
  dev="${DEVS[$((p % NDEV))]}"
  (
    for ((i = p + SHARD * NPROC; i < ${#WORK[@]}; i += NPROC * NSHARD)); do
      [ -n "${WORK[$i]}" ] && run_one "${WORK[$i]}" "$dev"
    done
  ) &
  pids+=($!)
done
for pp in "${pids[@]}"; do wait "$pp"; done
echo "### shard $SHARD done $(date +%T)"
