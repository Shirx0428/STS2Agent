#!/usr/bin/env bash
set -uo pipefail
cd /home/shi/project/sts2ai
source eval/stratsearch/env.sh
D=eval/stratsearch/sampling_fix
if [ -e "$D/checks_prefixchecked/DONE" ]; then echo "Refusing to overwrite completed diagnostics: checks_prefixchecked/DONE"; exit 3; fi
printf 'start_hkt=%s pid=%s\n' "$(date -Is)" "$$" > "$D/PREFIX_RUNNING"
timeout --signal=TERM --kill-after=10s 300s "$DN" "$SIM" stratplay --model "$M" --sampling-check 1 --sampling-out "$D/checks_prefixchecked" --seeds AX67DW3X0K --nodes 3 --probe-samples 1 --probe-timeout 45 --seed-protocol canonical --quiet > "$D/components_prefixchecked.log" 2>&1
printf 'exit=%s finish_hkt=%s\n' "$?" "$(date -Is)" > "$D/PREFIX_DRIVER_DONE"
python3 "$D/summarize_components.py" "$D/checks_prefixchecked" > "$D/summary_prefixchecked.log" 2>&1
