#!/bin/bash
set -uo pipefail
cd /home/shi/project/sts2ai
ulimit -c 0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 eval/stratsearch/critic_paired/expansion64/driver.py
exitcode=$?
if [ -f eval/stratsearch/critic_paired/expansion64/summary.json ]; then python3 eval/stratsearch/critic_paired/expansion64/report.py > eval/stratsearch/critic_paired/expansion64/report.log 2>&1; fi
printf 'driver_exit=%s hkt=%s\n' "$exitcode" "$(date -Iseconds)" > eval/stratsearch/critic_paired/expansion64/DRIVER_DONE
echo end
