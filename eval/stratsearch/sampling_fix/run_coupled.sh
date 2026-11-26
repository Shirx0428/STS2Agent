#!/usr/bin/env bash
set -uo pipefail
cd /home/shi/project/sts2ai
source eval/stratsearch/env.sh
D=eval/stratsearch/sampling_fix
if [ -e "$D/checks_coupled/DONE" ]; then echo "Refusing to overwrite completed diagnostics: checks_coupled/DONE"; exit 3; fi
printf 'start_hkt=%s pid=%s\n' "$(date -Is)" "$$" > "$D/COUPLED_RUNNING"
timeout --signal=TERM --kill-after=10s 600s "$DN" "$SIM" stratplay --model "$M" --sampling-check 1 --sampling-out "$D/checks_coupled" --seeds AX67DW3X0K,WLHSV4VHNZ --nodes 3 --probe-timeout 45 --seed-protocol canonical --quiet > "$D/components_coupled.log" 2>&1
code=$?
printf 'component_exit=%s finish_hkt=%s\n' "$code" "$(date -Is)" > "$D/COUPLED_DRIVER_DONE"
python3 "$D/summarize_components.py" "$D/checks_coupled" > "$D/summary_coupled.log" 2>&1
# Search0 must match the pre-change evaluation build, not merely avoid crashing.
for mode in current old; do
 if [ "$mode" = old ]; then DLL=/home/shi/project/sts2ai/sim/bin/Release/net9.0.before_sampling/Sts2Sim.dll; else DLL="$SIM"; fi
 timeout --signal=TERM --kill-after=10s 100s "$DN" "$DLL" stratplay --model "$M" --search 0 --ascension 10 --seeds 234ARH80P0,AX67DW3X0K,WLHSV4VHNZ --seed-protocol canonical --quiet > "$D/search0_$mode.log" 2>&1
 printf 'search0_%s_exit=%s\n' "$mode" "$?" >> "$D/COUPLED_DRIVER_DONE"
done
printf 'finished_hkt=%s\n' "$(date -Is)" >> "$D/COUPLED_DRIVER_DONE"
