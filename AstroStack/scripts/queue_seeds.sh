#!/usr/bin/env bash
# Queue Alcyone seeds 1-4 tuần tự (D7: ≥5 seeds, báo cáo đủ, KHÔNG best-of-k).
# Mỗi seed: train 30k (peak semantics + residual x3 + flat-mix, checkpoint mỗi
# 2500, status mỗi 50) -> export ONNX -> battery G1-G7 -> lưu report.
# Chạy: bash scripts/queue_seeds.sh (chạy nền qua ZCode)
set -euo pipefail

MASTERS="D:/tapcode/astro_masters/M45_master_v2.fits D:/tapcode/astro_masters/Eagle_master_v2.fits D:/tapcode/astro_masters/NGC7293_master_v2.fits D:/tapcode/astro_masters/M42_master_v2.fits"
SEEDS=(1 2 3 4)
OUT_ROOT="D:/tapcode/astro_models"

for SEED in "${SEEDS[@]}"; do
  OUT_DIR="$OUT_ROOT/run_s${SEED}"
  echo "===== SEED $SEED → $OUT_DIR =====" | tee -a "$OUT_ROOT/queue.log"
  if [ ! -f "$OUT_DIR/alcyone.onnx" ]; then
    PYTHONPATH=src py -3.13 scripts/train_alcyone.py \
      --real-stacks $MASTERS --real-iters 0 --pretrain-iters 30000 \
      --batch 16 --crop 128 --seed "$SEED" --sigma 2.8 \
      --w-flux 0.5 --w-mf 1.0 \
      --out-dir "$OUT_DIR" --ckpt-every 2500 --status-every 50 \
      --resume \
      >> "$OUT_ROOT/queue.log" 2>&1
  else
    echo "seed $SEED đã có model — skip train" | tee -a "$OUT_ROOT/queue.log"
  fi
  PYTHONPATH=src py -3.13 scripts/bench_denoise_battery.py \
    --model "$OUT_DIR/alcyone.onnx" --sidecar "$OUT_DIR/alcyone.json" \
    --sigma 2.8 --seeds 0 1 2 --out "$OUT_DIR/battery.json" \
    >> "$OUT_ROOT/queue.log" 2>&1
  echo "seed $SEED battery xong" | tee -a "$OUT_ROOT/queue.log"
done

echo "===== QUEUE HOÀN TẤT $(date) =====" | tee -a "$OUT_ROOT/queue.log"
