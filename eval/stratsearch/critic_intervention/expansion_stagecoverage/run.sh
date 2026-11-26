#!/bin/bash
set -uo pipefail
cd /home/shi/project/sts2ai
ulimit -c 0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 eval/stratsearch/critic_intervention/expansion_stagecoverage/collect.py
printf 'exit=%s finished_hkt=%s\n' "$?" "$(date -Iseconds)" > eval/stratsearch/critic_intervention/expansion_stagecoverage/DRIVER_DONE
echo end
