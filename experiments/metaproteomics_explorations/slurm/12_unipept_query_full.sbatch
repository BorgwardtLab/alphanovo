#!/bin/bash
#SBATCH --job-name=mp_unipept_query_full
#SBATCH --partition=p.hpcl94c
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.log
set -euo pipefail

# Serves the index RAM-resident (NOT --mmap) and queries ALL confident peptides
# (~2.29M) to produce per-peptide taxon hits. At the probed ~2,264 pep/s this is
# ~17 min of querying plus ~2-3 min index load. Output feeds the NCBI-LCA step that
# builds the UHGP-vs-Unipept comparison Sankey.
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
    --out "$UROOT/tables/unipept_hits.parquet" \
    --batch-size 250

echo "sa-server peak RSS (VmHWM): $(grep VmHWM "/proc/$SERVER_PID/status")"
