#!/bin/bash
set -uo pipefail
cd /home/shi/project/sts2ai
D=eval/stratsearch/critic_intervention
printf 'pid=%s started_hkt=%s\n' "$$" "$(date -Iseconds)" > "$D/attempt2/WAITING_FOR_INITIAL"
python3 - <<'PY'
from pathlib import Path
import time,json,datetime
D=Path('eval/stratsearch/critic_intervention');end=time.monotonic()+180
while not (D/'DONE.pilot').exists():
 if time.monotonic()>end:
  (D/'attempt2/WAIT_FAILED').write_text('initial phase did not stop within180s; corrected phase NOT started');raise SystemExit(1)
 time.sleep(2)
print('initial driver terminated', (D/'DONE.pilot').read_text())
PY
if [ "$?" -ne 0 ]; then exit 1; fi
exec bash "$D/attempt2/run.sh" pilot
