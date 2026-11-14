#!/usr/bin/env bash
# Queue Alcyone v4 seeds (verified masters + corrected noise model).
# Spec: PLAN_ALCYONE_FIRST.md §12.4. Seeds 11/12/13, M45+M42 v3, sigma=4.0, noise-corr=0.72.
# Run: bash scripts/queue_seeds.sh
set -euo pipefail

MASTERS="D:/tapcode/astro_masters/M45_master_v3.fits D:/tapcode/astro_masters/M42_master_v3.fits"
SEEDS=(11 12 13)
OUT_ROOT="D:/tapcode/astro_models"
SIGMA=4.0
CORR=0.72

for SEED in "${SEEDS[@]}"; do
  OUT_DIR="$OUT_ROOT/run_v4_s${SEED}"
  echo "===== SEED $SEED -> $OUT_DIR =====" | tee -a "$OUT_ROOT/queue.log"
  if [ ! -f "$OUT_DIR/alcyone.onnx" ]; then
    PYTHONPATH=src py -3.13 scripts/train_alcyone.py \
      --real-stacks $MASTERS --real-iters 0 --pretrain-iters 30000 \
      --batch 16 --crop 128 --seed "$SEED" --sigma "$SIGMA" --noise-corr "$CORR" \
      --w-flux 0.5 --w-mf 1.0 \
      --out-dir "$OUT_DIR" --ckpt-every 2500 --status-every 50 \
      --resume \
      >> "$OUT_ROOT/queue.log" 2>&1
  else
    echo "seed $SEED already has model - skip train" | tee -a "$OUT_ROOT/queue.log"
  fi
  PYTHONPATH=src py -3.13 scripts/bench_denoise_battery.py \
    --model "$OUT_DIR/alcyone.onnx" --sidecar "$OUT_DIR/alcyone.json" \
    --sigma "$SIGMA" --noise-corr "$CORR" --seeds 0 1 2 --out "$OUT_DIR/battery.json" \
    >> "$OUT_ROOT/queue.log" 2>&1
  echo "seed $SEED battery done" | tee -a "$OUT_ROOT/queue.log"
done

echo "===== QUEUE HOAN TAT $(date) =====" | tee -a "$OUT_ROOT/queue.log"