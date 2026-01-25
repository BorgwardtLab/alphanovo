#!/usr/bin/env bash
# =============================================================================
# Test Requeueing Logic (Simplified)
# =============================================================================
#
# Tests that:
#   1. SIGUSR1 saves a checkpoint
#   2. Requeued job resumes from checkpoint
#
# Usage: ./test_requeue.sh
#
# =============================================================================

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${PROJECT_DIR}"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# =============================================================================
# STEP 1: Submit a debug job with very short time limit (5 min)
# =============================================================================
log_info "Step 1: Submitting debug job with 5-minute time limit..."

OUTPUT=$(DEBUG=1 EXPERIMENT=baseline TIME_OVERRIDE=00:05:00 ./experiments/h_params/h_params.sh 2>&1)
echo "$OUTPUT"

EXPERIMENT_ID=$(echo "$OUTPUT" | grep "Experiment ID:" | awk '{print $NF}')
JOB_ID=$(echo "$OUTPUT" | grep -oP 'Submitted batch job \K\d+')
CHECKPOINT_DIR="${PROJECT_DIR}/logs/experiments/${EXPERIMENT_ID}/checkpoints"
LOG_FILE="logs/slurm_logs/${JOB_ID}_anovo_hparams_baseline_debug.out"

log_info "Experiment ID: $EXPERIMENT_ID"
log_info "Job ID: $JOB_ID"
log_info "Checkpoint dir: $CHECKPOINT_DIR"
log_info "Log file: $LOG_FILE"

# =============================================================================
# STEP 2: Wait for job to start running
# =============================================================================
log_info "Step 2: Waiting for job to start running..."

for i in {1..30}; do
    STATE=$(squeue -j "$JOB_ID" -h -o "%T" 2>/dev/null || echo "UNKNOWN")
    if [[ "$STATE" == "RUNNING" ]]; then
        log_info "Job is running"
        break
    fi
    echo "  Waiting for job to start... ($STATE)"
    sleep 5
done

# Wait a bit for training to initialize
log_info "Waiting 60s for training to initialize..."
sleep 60

# =============================================================================
# STEP 3: Send SIGUSR1 to trigger checkpoint + requeue
# =============================================================================
log_info "Step 3: Sending SIGUSR1 to trigger preemption..."
scancel --signal=USR1 "$JOB_ID"
log_info "Signal sent"

# Wait for checkpoint to be saved
log_info "Waiting 60s for checkpoint to be saved..."
sleep 60

# =============================================================================
# STEP 4: Check if checkpoint was saved
# =============================================================================
log_info "Step 4: Checking for checkpoints..."

if [[ -d "$CHECKPOINT_DIR" ]]; then
    CKPT_FILES=("$CHECKPOINT_DIR"/*.ckpt)
    if [[ -e "${CKPT_FILES[0]}" ]]; then
        log_info "${GREEN}✓ PASS: Checkpoint saved${NC}"
        /bin/ls -la "$CHECKPOINT_DIR"/*.ckpt
    else
        log_error "✗ FAIL: No checkpoint files found"
        exit 1
    fi
else
    log_error "✗ FAIL: Checkpoint directory does not exist"
    exit 1
fi

# =============================================================================
# STEP 5: Wait for requeued job to write "Resuming from:" to log
# =============================================================================
log_info "Step 5: Waiting for requeued job to resume..."

FOUND=false
for i in {1..60}; do
    if [[ -f "$LOG_FILE" ]] && grep -q "Resuming from:" "$LOG_FILE"; then
        FOUND=true
        break
    fi
    STATE=$(squeue -j "$JOB_ID" -h -o "%T" 2>/dev/null || echo "DONE")
    echo "  Waiting for resumption... ($i/60, job: $STATE)"
    sleep 10
done

# =============================================================================
# STEP 6: Verify results
# =============================================================================
log_info "Step 6: Verifying results..."

if [[ "$FOUND" == "true" ]]; then
    log_info "${GREEN}✓ PASS: Job resumed from checkpoint${NC}"
    grep "Resuming from:" "$LOG_FILE" | tail -1
else
    # Check if there are multiple job starts
    if [[ -f "$LOG_FILE" ]]; then
        STARTS=$(grep -c "^=========" "$LOG_FILE" 2>/dev/null || echo 0)
        if [[ "$STARTS" -ge 2 ]]; then
            log_warn "Job was requeued ($STARTS starts) but 'Resuming from:' not found yet"
            log_info "This may be a timing issue. Check manually:"
            echo "  grep 'Resuming from:' $LOG_FILE"
        else
            log_error "✗ FAIL: Job not requeued (only $STARTS start(s))"
        fi
        echo ""
        log_info "Last 10 lines of log:"
        tail -10 "$LOG_FILE"
    else
        log_error "✗ FAIL: Log file not found"
    fi
    exit 1
fi

# =============================================================================
# SUMMARY
# =============================================================================
echo ""
log_info "=========================================="
log_info "${GREEN}ALL TESTS PASSED${NC}"
log_info "  ✓ Checkpoint saved on SIGUSR1"
log_info "  ✓ Job resumed from checkpoint after requeue"
log_info "=========================================="
echo ""
log_info "Job $JOB_ID may still be running. To cancel:"
echo "  scancel $JOB_ID"
