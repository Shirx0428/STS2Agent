#!/usr/bin/env bash
set -uo pipefail
cd /home/shi/project/sts2ai
source eval/stratsearch/env.sh
D=eval/stratsearch/sampling_fix/stage2
R="$D/regression_v2"
mkdir -p "$R"
if [ -e "$R/DRIVER_DONE" ];then echo Refusing_completed_run;exit 3;fi
printf 'start_hkt=%s pid=%s\n' "$(date -Is)" "$$" > "$R/RUNNING"
for arm in on off;do
 flag=1;if [ "$arm" = off ];then flag=0;fi
 timeout --signal=TERM --kill-after=10s 180s "$DN" "$SIM" stratplay --model "$M" --public-ledger 1 --ledger-enabled "$flag" --ledger-out "$R/ledger_$arm" --seeds AX67DW3X0K,WLHSV4VHNZ --seed-protocol canonical --quiet > "$R/ledger_$arm.log" 2>&1
 code=$?
 printf '%s_exit=%s finish_hkt=%s\n' "$arm" "$code" "$(date -Is)" >> "$R/arm_status.txt"
 if [ "$code" != 0 ];then break;fi
done
python3 "$D/validate_stage2.py" "$R" > "$R/validation.log" 2>&1
printf 'validation_exit=%s finished_hkt=%s\n' "$?" "$(date -Is)" > "$R/DRIVER_DONE"
