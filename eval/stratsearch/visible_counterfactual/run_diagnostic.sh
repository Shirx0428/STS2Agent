#!/bin/bash
set -uo pipefail
cd /home/shi/project/sts2ai
source eval/stratsearch/env.sh
export COMPlus_JitNoInline=1 DOTNET_JitNoInline=1 COMPlus_JitMinOpts=1 DOTNET_JitMinOpts=1
ulimit -c 0
D=eval/stratsearch/visible_counterfactual
printf 'pid=%s started_hkt=%s\n' "$$" "$(date -Iseconds)" > "$D/RUNNING"
( cd sim && "$DN" build -c Release ) > "$D/build_diagnostic.log" 2>&1
build=$?
echo "build_exit=$build" > "$D/driver_status.txt"
if [ "$build" -eq 0 ]; then
 timeout -k 10 600 "$DN" "$SIM" stratplay --visible-counterfactual 1 --visible-out "$D/diagnostic" --model "$M" --seeds AX67DW3X0K,WLHSV4VHNZ --quiet > "$D/diagnostic.log" 2>&1
 echo "diagnostic_exit=$? finished_hkt=$(date -Iseconds)" >> "$D/driver_status.txt"
fi
python3 "$D/summarize.py" > "$D/summary.log" 2>&1
echo "summary_exit=$? finished_hkt=$(date -Iseconds)" > "$D/DRIVER_DONE"
echo end
