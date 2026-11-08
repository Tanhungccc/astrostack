#!/bin/bash
# F50 stepwise isolation ladder — historical stepwise_50.py command shape.
# S1 mean+no-dither -> S2 +addscale -> S3 +dither -> S4 +opt_wmean -> S5 +recovery
# Runs strictly sequentially (GPU exclusive). Telemetry snapshot per stage.
set -u
cd /d/tapcode/AstroStack
OUT=reports/f50_validation_20261108
FRAMES="reports/acceptance_825/frames50"
COMMON='--device cuda --tile-mb 256 --workers 16 --overwrite --register-grbg --cfa-pattern GRBG --registration-model translation'

run_stage() {
  local tag="$1"; shift
  local t0=$(date +%s)
  echo "=== $tag start $(date -Iseconds) ==="
  PYTHONPATH=src PYTHONUTF8=1 py -3.13 -m astrostack.cli stack "$FRAMES" "$OUT/$tag.fits" \
    $COMMON "$@" > "$OUT/_${tag}_stdout.log" 2>&1
  local rc=$?
  local t1=$(date +%s)
  echo "=== $tag rc=$rc wall=$((t1-t0))s ==="
  if [ -f "$OUT/.astrostack-telemetry.jsonl" ]; then
    cp "$OUT/.astrostack-telemetry.jsonl" "$OUT/telemetry_${tag}.jsonl"
  fi
  return $rc
}

run_stage s1_mean_nodither        --combine mean --normalize none --no-virtual-dither || exit 1
run_stage s2_mean_addscale_nodith --combine mean --normalize addscale --no-virtual-dither || exit 1
run_stage s3_mean_addscale_dither --combine mean --normalize addscale || exit 1
run_stage s4_optwmean_addscale    --combine opt_wmean --normalize addscale || exit 1
run_stage s5_optwmean_recovery    --combine opt_wmean --normalize addscale --star-recovery --star-recovery-detect-mode legacy || exit 1
echo "ALL DONE"
