#!/usr/bin/env bash
set -uo pipefail
cd /home/shi/project/sts2ai
source eval/stratsearch/env.sh
RDIR=eval/stratsearch/sampling_fix
printf 'start_hkt=%s pid=%s\n' "$(date -Is)" "$$" > "$RDIR/RUNNING"
timeout --signal=TERM --kill-after=10s 600s "$DN" "$SIM" stratplay --model "$M" --sampling-check 1 --sampling-out "$RDIR/checks" --seeds AX67DW3X0K,WLHSV4VHNZ --nodes 3 --probe-timeout 45 --seed-protocol canonical > "$RDIR/components.log" 2>&1
code=$?
printf 'component_exit=%s finish_hkt=%s\n' "$code" "$(date -Is)" > "$RDIR/DRIVER_DONE"
if [ "$code" = 0 ]; then
 timeout --signal=TERM --kill-after=10s 90s "$DN" "$SIM" stratplay --model "$M" --search 0 --ascension 10 --seeds 234ARH80P0 --seed-protocol canonical > "$RDIR/search0.log" 2>&1
 printf 'search0_exit=%s\n' "$?" >> "$RDIR/DRIVER_DONE"
fi

python3 eval/stratsearch/sampling_fix/summarize_components.py eval/stratsearch/sampling_fix/checks > eval/stratsearch/sampling_fix/summary_preliminary.log 2>&1
