#!/bin/bash
# Ironclad _hi continuation from released EMA, mixed-ascension recipe, laptop thermal scale.
set -euo pipefail
ROOT=/home/shi/project/sts2ai
PY=/home/shi/Software/miniconda/miniconda3/envs/sts2ai/bin/python3
OUT=${1:-$ROOT/runs/ironclad_hi}
UPDATES=${2:-1800}
export PYTHONPATH="$ROOT/train${PYTHONPATH:+:$PYTHONPATH}"
export DOTNET_PROCESSOR_COUNT=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DOTNET_ROOT=/home/shi/.dotnet
export PATH="$DOTNET_ROOT:$PATH"
cd "$ROOT"
mkdir -p "$OUT"
exec nice -n 10 "$PY" -u scripts/train.py a10_release \
  --character ironclad \
  --init "$ROOT/weights/ironclad_released_ema.pt" \
  --out "$OUT" \
  --seed 20261112 \
  --reserved-seeds "$ROOT/eval/records/reserved_seeds.json" \
  --updates "$UPDATES" \
  -- \
  --asc-max 10 \
  --hp-label-fix 1 \
  --n-envs 6 \
  --steps-per-iter 8192 \
  --fixed-update-rows 8192 \
  --minibatch 4096 \
  --token-budget 16384
