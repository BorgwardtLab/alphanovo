#!/bin/bash
#SBATCH --job-name=mp_unipept_serve_probe
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.log
set -euo pipefail

# Loads the full 131 GB index into RAM (NOT --mmap: suffix-array search is random
# access, and mmap paging it from GPFS per query is catastrophically slow -> a 200G
# resident load keeps queries at RAM speed). Times a 10k-peptide probe to pin the two
# remaining costs: serve peak RSS and query throughput.
UROOT="${UROOT:-/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/unipept}"
REPO="${REPO:-/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/metaproteomics_explorations}"
export PATH="$UROOT/bin:$HOME/.cargo/bin:$PATH:/fs/pool/pool-hartout/.conda/bin"

"$UROOT/src/unipept-index/target/release/sa-server" \
    --database-file "$UROOT/index/index.proteins.bin" \
    --index-file "$UROOT/index/index.sa" \
    --mapping-file "$UROOT/index/index.mapping" &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

echo "waiting for sa-server (pid $SERVER_PID) on :3000 ..."
for _ in $(seq 1 120); do
    curl -sf -o /dev/null -X POST http://localhost:3000/search \
        -H 'Content-Type: application/json' -d '{"peptides":["PING"]}' && break
    sleep 5
done

cd "$REPO"
uv run --no-sync python experiments/metaproteomics_explorations/unipept_query.py \
    --peptides "$UROOT/tables/query_peptides.txt" \
    --out "$UROOT/tables/probe_hits.parquet" \
    --batch-size 250 \
    --limit 10000

echo "sa-server peak RSS (VmHWM): $(grep VmHWM "/proc/$SERVER_PID/status")"
