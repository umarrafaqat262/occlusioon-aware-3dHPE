#!/usr/bin/env bash
# Chained stage runner: 2A (already running) → 2B
# Waits for the current stage to finish, picks best_epoch.bin, launches next.
# Usage: bash run_stages.sh   (run inside tmux: tmux new-session -d -s chain 'bash run_stages.sh > run_logs/chain.out 2>&1')

set -euo pipefail
source /home/ubuntu/.wandb_env
cd /home/ubuntu/PoseMamba_fine_occ

STAGE2A_CKPT="checkpoint/occ_realistic_C_head"
STAGE2B_CKPT="checkpoint/occ_realistic_C"

LOG_2B="run_logs/stage2b_C.out"

wait_for_stage() {
    local name="$1"
    local log="$2"
    echo "[chain] Waiting for $name to finish..."
    while tmux has-session -t "$name" 2>/dev/null; do
        sleep 60
    done
    echo "[chain] $name finished."
    # Show final epoch result
    grep -E "^\[|Protocol #1|Protocol #2" "$log" 2>/dev/null | tail -6 || true
}

best_p1_from_log() {
    local log="$1"
    grep "Protocol #1" "$log" 2>/dev/null \
        | grep -oP '[0-9]+\.[0-9]+' \
        | sort -n | head -1
}

# ── Stage 2A ────────────────────────────────────────────────────────────────
wait_for_stage "stage2a" "run_logs/stage2a_C_head.out"

BEST_2A=$(best_p1_from_log "run_logs/stage2a_C_head.out")
echo "[chain] Stage 2A best P1: ${BEST_2A}mm  (Stage1 best was 38.286mm)"

# Find actual checkpoint dir (timestamped subdir under STAGE2A_CKPT pattern)
STAGE2A_DIR=$(ls -td checkpoint/occ_realistic_C_head* 2>/dev/null | head -1)
if [ -z "$STAGE2A_DIR" ] || [ ! -f "$STAGE2A_DIR/best_epoch.bin" ]; then
    echo "[chain] ERROR: Stage 2A best_epoch.bin not found at $STAGE2A_DIR — aborting"
    exit 1
fi
echo "[chain] Stage 2A dir: $STAGE2A_DIR"

# ── Stage 2B ─────────────────────────────────────────────────────────────────
echo "[chain] Launching Stage 2B (vis head + weighted occ loss)..."
tmux new-session -d -s stage2b \
    "conda run -n posemamba bash -c 'source /home/ubuntu/.wandb_env && CUDA_VISIBLE_DEVICES=0 python train.py \
        --config configs/pose3d/PoseMamba_occ_realistic_L_C.yaml \
        --pretrained $STAGE2A_DIR \
        --selection best_epoch.bin \
        --checkpoint $STAGE2B_CKPT \
        > $LOG_2B 2>&1'"
echo "[chain] Stage 2B launched."

wait_for_stage "stage2b" "$LOG_2B"

BEST_2B=$(best_p1_from_log "$LOG_2B")
echo "[chain] Stage 2B best P1: ${BEST_2B}mm"

STAGE2B_DIR=$(ls -td checkpoint/occ_realistic_C* 2>/dev/null | head -1)
if [ -z "$STAGE2B_DIR" ] || [ ! -f "$STAGE2B_DIR/best_epoch.bin" ]; then
    echo "[chain] ERROR: Stage 2B best_epoch.bin not found — aborting"
    exit 1
fi
echo "[chain] Stage 2B dir: $STAGE2B_DIR"

# ── Stage D (Distillation) ───────────────────────────────────────────────────
echo "[chain] Launching Stage D (distillation)..."
tmux new-session -d -s staged \
    "conda run -n posemamba bash -c 'source /home/ubuntu/.wandb_env && CUDA_VISIBLE_DEVICES=0 python train.py \
        --config configs/pose3d/PoseMamba_occ_realistic_L_D.yaml \
        --pretrained $STAGE2B_DIR \
        --selection best_epoch.bin \
        --checkpoint $STAGED_CKPT \
        > $LOG_D 2>&1'"
echo "[chain] Stage D launched."

wait_for_stage "staged" "$LOG_D"

BEST_D=$(best_p1_from_log "$LOG_D")
echo "[chain] Stage D best P1: ${BEST_D}mm  (bar: 38.122mm)"
echo "[chain] All stages complete."
echo ""
echo "=== Final ablation table ==="
echo "Bar (original-L):  P1=38.122  P2=32.517"
echo "Stage 1 best:      P1=38.286  P2=32.461"
echo "Stage 2A best P1:  ${BEST_2A}"
echo "Stage 2B best P1:  ${BEST_2B}"
echo "Stage  D best P1:  ${BEST_D}"
