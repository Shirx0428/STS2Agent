#!/bin/bash
set -uo pipefail
cd /home/shi/project/sts2ai
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 eval/stratsearch/critic_paired_readout/stage.py
printf 'exit=%s hkt=%s\n' "$?" "$(date -Iseconds)" > eval/stratsearch/critic_paired_readout/DRIVER_DONE
echo end
