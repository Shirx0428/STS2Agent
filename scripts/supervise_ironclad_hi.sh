#!/bin/bash
# Auto-resume supervisor for Ironclad _hi. Touch $OUT/STOP to stop restarting.
ROOT=/home/shi/project/sts2ai
PY=/home/shi/Software/miniconda/miniconda3/envs/sts2ai/bin/python3
OUT=$ROOT/runs/ironclad_hi
UPDATES=1800
MAX_RESTARTS=30
export PYTHONPATH="$ROOT/train"
export DOTNET_PROCESSOR_COUNT=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DOTNET_ROOT=/home/shi/.dotnet
export PATH="$DOTNET_ROOT:$PATH"
cd "$ROOT"
echo $$ > "$OUT/supervisor.pid"
n=0
while true; do
  if [ -f "$OUT/final.pt" ]; then echo "[supervisor $(date '+%F %T')] final.pt present, done"; break; fi
  if [ -f "$OUT/STOP" ]; then echo "[supervisor $(date '+%F %T')] STOP file, exiting"; break; fi
  if [ "$n" -ge "$MAX_RESTARTS" ]; then echo "[supervisor $(date '+%F %T')] max restarts reached"; break; fi
  n=$((n+1))
  echo "[supervisor $(date '+%F %T')] launch #$n resume from latest.pt"
  nice -n 10 "$PY" -u scripts/train.py a10_release \
    --character ironclad --init "$OUT/latest.pt" --out "$OUT" --seed 20261112 \
    --reserved-seeds "$ROOT/eval/records/reserved_seeds.json" --updates "$UPDATES" \
    -- --asc-max 10 --hp-label-fix 1 --n-envs 6 --steps-per-iter 8192 --fixed-update-rows 8192 \
       --minibatch 4096 --token-budget 16384 --init-mode resume &
  echo $! > "$OUT/train.pid"
  wait $!
  rc=$?
  echo "[supervisor $(date '+%F %T')] trainer exited rc=$rc"
  sleep 60
done
