
from pathlib import Path
import os, sys, json, time, datetime, signal
OUT = Path(__file__).resolve().parent
TEACHER_DLL = Path("/home/shi/project/sts2ai/eval/stratsearch/multidecision_teacher/binary_teacher_prefix_20261117/Sts2Sim.dll").resolve()
OFFICIAL_DLL = Path("/home/shi/project/sts2ai/sim/bin/Release/net9.0/Sts2Sim.dll").resolve()
parent = int(sys.argv[1])
cfg = json.loads((OUT / "config.json").read_text())
deadline = datetime.datetime.fromisoformat(cfg["hard_game_deadline_hkt"]).timestamp()
while True:
    if (OUT / "DONE").exists() or (OUT / "FAILED").exists():
        break
    alive = Path(f"/proc/{parent}").exists()
    if not alive or time.time() >= deadline:
        try:
            active = json.loads((OUT / "ACTIVE.json").read_text())["active"]
        except Exception:
            active = {}
        for s, rec in active.items():
            pid = int(s)
            try:
                cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
                if os.getpgid(pid) == pid and ("Sts2Sim.dll" in cmd):
                    teacher = str(TEACHER_DLL) in cmd and "teachermulti" in cmd
                    play = str(OFFICIAL_DLL) in cmd and " play " in (" " + cmd + " ") and str(rec.get("world", "")).startswith("canary_")
                    if teacher or play:
                        os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, FileNotFoundError, PermissionError):
                pass
        break
    time.sleep(3)
