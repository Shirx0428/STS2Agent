#!/usr/bin/env bash
set -uo pipefail
cd /home/shi/project/sts2ai
source eval/stratsearch/env.sh
D=eval/stratsearch/sampling_fix/stage3
if [ -e "$D/DRIVER_DONE" ];then echo Refusing_completed_run;exit 3;fi
printf 'start_hkt=%s pid=%s\n' "$(date -Is)" "$$" > "$D/RUNNING"
for arm in on off;do
 flag=1;if [ "$arm" = off ];then flag=0;fi
 timeout --signal=TERM --kill-after=10s 240s "$DN" "$SIM" stratplay --model "$M" --public-ledger 1 --ledger-enabled "$flag" --predicate-fork-check "$flag" --ledger-out "$D/ledger_$arm" --seeds AX67DW3X0K,WLHSV4VHNZ --seed-protocol canonical --quiet > "$D/ledger_$arm.log" 2>&1
 code=$?;printf '%s_exit=%s finish_hkt=%s\n' "$arm" "$code" "$(date -Is)" >> "$D/arm_status.txt"
 if [ "$code" != 0 ];then break;fi
done
timeout --signal=TERM --kill-after=5s 120s python3 "$D/conditional_events.py" > "$D/event_component.log" 2>&1
printf 'event_component_exit=%s\n' "$?" >> "$D/arm_status.txt"
python3 "$D/summarize.py" > "$D/summary.log" 2>&1
printf 'summary_exit=%s finished_hkt=%s\n' "$?" "$(date -Is)" > "$D/DRIVER_DONE"
