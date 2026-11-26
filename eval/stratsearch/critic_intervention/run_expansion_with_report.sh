#!/bin/bash
set -uo pipefail
cd /home/shi/project/sts2ai
D=eval/stratsearch/critic_intervention
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
printf 'wrapper_pid=%s started_hkt=%s\n' "$$" "$(date -Iseconds)" > "$D/attempt2/EXPANSION_WRAPPER_RUNNING"
bash "$D/attempt2/run.sh" expansion
python3 "$D/expansion_status.py" > "$D/attempt2/expansion_report.log" 2>&1
python3 "$D/report.py" >> "$D/attempt2/expansion_report.log" 2>&1
printf 'finished_hkt=%s\n' "$(date -Iseconds)" > "$D/attempt2/EXPANSION_AUTO_REPORT_DONE"
echo end
