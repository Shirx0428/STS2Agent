#!/bin/bash
set -uo pipefail
cd /home/shi/project/sts2ai
source eval/stratsearch/env.sh
unset COMPlus_JitNoInline DOTNET_JitNoInline COMPlus_JitMinOpts DOTNET_JitMinOpts
ulimit -c 0
D=eval/stratsearch/visible_counterfactual/stage2
printf 'pid=%s started_hkt=%s\n' "$$" "$(date -Iseconds)" > "$D/RUNNING"
timeout -k 5 360 "$DN" "$SIM" stratplay --visible-boundary 1 --boundary-out "$D/diagnostic" --model "$M" --seeds AX67DW3X0K,WLHSV4VHNZ --quiet > "$D/diagnostic.log" 2>&1
printf 'exit=%s finished_hkt=%s\n' "$?" "$(date -Iseconds)" > "$D/status.txt"
python3 "$D/summarize.py" > "$D/summary.log" 2>&1
printf 'summary_exit=%s finished_hkt=%s\n' "$?" "$(date -Iseconds)" > "$D/DRIVER_DONE"
echo end
