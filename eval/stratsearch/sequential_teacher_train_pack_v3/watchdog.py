#!/usr/bin/env python3
"""Kill only this run's owned Sts2Sim process groups, then SIGTERM the driver at the overall deadline."""
from pathlib import Path
import json, os, sys, time, datetime, signal

OUT = Path(__file__).resolve().parent
parent = int(sys.argv[1])
cfg = json.loads((OUT / "config.json").read_text())
deadline = datetime.datetime.fromisoformat(cfg["hard_overall_deadline_hkt"]).timestamp()
teacher_dll = Path(cfg["isolated_teacher_dll"]).resolve()
official_dll = Path(cfg["official_play_dll"]).resolve()
mixed_raw = cfg.get("mixed_play_dll") or ""
mixed_dll = Path(mixed_raw).resolve() if mixed_raw else None


def owned_game_cmd(cmd: str) -> bool:
    if "Sts2Sim.dll" not in cmd:
        return False
    padded = " " + cmd + " "
    teacher = str(teacher_dll) in cmd and "teachermulti" in cmd
    play_official = str(official_dll) in cmd and " play " in padded
    play_mixed = bool(mixed_dll) and str(mixed_dll) in cmd and " play " in padded
    return teacher or play_official or play_mixed


def kill_owned_active():
    try:
        active = json.loads((OUT / "ACTIVE.json").read_text()).get("active") or {}
    except Exception:
        active = {}
    killed = []
    for s, rec in active.items():
        try:
            pid = int(s)
            if os.getpgid(pid) != pid:
                continue
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
            if not owned_game_cmd(cmd):
                continue
            os.killpg(pid, signal.SIGKILL)
            killed.append(pid)
            print(f"watchdog killpg pid={pid} name={rec.get('name')}", flush=True)
        except (ProcessLookupError, FileNotFoundError, PermissionError, ValueError):
            pass
    return killed


def main():
    while True:
        if (OUT / "DONE").exists() or (OUT / "FAILED").exists():
            break
        alive = Path(f"/proc/{parent}").exists()
        expired = time.time() >= deadline
        if not alive or expired:
            kill_owned_active()
            if alive and expired:
                try:
                    os.kill(parent, signal.SIGTERM)
                    print(f"watchdog SIGTERM parent={parent}", flush=True)
                except ProcessLookupError:
                    pass
            break
        time.sleep(3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
