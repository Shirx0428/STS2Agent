#!/usr/bin/env python3
"""Manual new-batch launcher for the already-patched offline teacher.

Place this file next to the patched run_experiment.py:
  ~/project/sts2ai/eval/stratsearch/multidecision_teacher/launch_new_batch.py

This script does not apply a patch, does not train, and does not touch game
weights. It only starts after strict checks. Historical outputs are moved,
never deleted. A new 32-minute budget is frozen at --start time; this is a
new batch, not an extension of the expired 08:02 HKT deadline.

Default canary remains terminal-summary only. Do not pass
--require-full-canary-parity unless an original-play recorder is available.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

SHANGHAI = timezone(timedelta(hours=8))
NEW_BUDGET_SECONDS = 32 * 60
GAME_DEADLINE_SLACK_SECONDS = 5
EXPECTED_CONFIG_SHA256 = "8844d6135f21c69ef7789d2d05df13a3bed96052f96f97213d2f05f0f5588ab0"
EXPECTED_FILE_SHA256 = {
    "run_experiment.py": "ef0d3d258be56136826f3b93c1166c6c03625e4219fba9829272de170b4dd7c4",
    "canary_checks.py": "eb81b19aa5a4031ff0727ca93954f11a7b4995f631b65e159f71217eceaf5019",
}
OPTIONAL_PATCH_SHA256 = "f9d011722d99e6885e1c5dd0e5a1d63ceb191c9065c0088af1be1af857e190e0"
EXPECTED_CANARIES = [
    {"id": "canary_0", "seed": "NAG89EDU3A", "numeric_seed": 614018694097018, "k1": 1, "k2": 2, "role": "canary"},
    {"id": "canary_1", "seed": "L8XKPMB1EH", "numeric_seed": 1057260493559688, "k1": 1, "k2": 2, "role": "canary"},
]
EXPECTED_WORLDS = [
    {"id": "world_0", "seed": "8Y03TATG2C", "numeric_seed": 733058074883216, "k1": 1, "k2": 7, "role": "dev_label_only"},
    {"id": "world_1", "seed": "Q813ZJH15H", "numeric_seed": 1041197493635668, "k1": 1, "k2": 7, "role": "dev_label_only"},
    {"id": "world_2", "seed": "CCSRK1XFPZ", "numeric_seed": 2045569832133860, "k1": 2, "k2": 8, "role": "dev_label_only"},
    {"id": "world_3", "seed": "2E9UH70KBV", "numeric_seed": 1781434808711122, "k1": 3, "k2": 9, "role": "dev_label_only"},
]
REQUIRED_CONFIG_KEYS = [
    "version", "frozen_hkt", "budget_start_hkt", "hard_game_deadline_hkt", "hard_overall_deadline_hkt",
    "main_worlds", "canaries", "seed_exclusion_count", "reserved_overlap",
    "all_prior_local_registered_training4096_including_unused_excluded",
    "unknown_released_pretraining_seed_overlap", "target_nodes", "width", "width_rule",
    "max_game_parents", "max_process_calls_per_world", "max_full_rollouts_per_world",
    "planned_full_rollouts_per_complete_width4_world", "per_process_timeout_seconds",
    "total_canary_game_calls_cap", "retries", "primary", "branch_semantics", "selection",
    "label_isolation", "interpretation", "training", "online_search", "confirm8_used",
    "distribution", "push",
]
# Exact values known from the original prepare printout / source. seed_exclusion_count
# was computed and is not retained on the box; it is pinned by the config SHA only.
EXPECTED_CONFIG_VALUES = {
    "version": "offline-two-cardreward-width4-dev4-v1",
    "frozen_hkt": "2026-11-17T07:25:37.892380+08:00",
    "budget_start_hkt": "2026-11-17T07:17:00+08:00",
    "hard_game_deadline_hkt": "2026-11-17T08:01:55+08:00",
    "hard_overall_deadline_hkt": "2026-11-17T08:02:00+08:00",
    "reserved_overlap": 0,
    "all_prior_local_registered_training4096_including_unused_excluded": True,
    "width": 4,
    "max_game_parents": 2,
    "max_process_calls_per_world": 24,
    "max_full_rollouts_per_world": 24,
    "planned_full_rollouts_per_complete_width4_world": 16,
    "per_process_timeout_seconds": 180,
    "total_canary_game_calls_cap": 8,
    "retries": 0,
    "training": False,
    "online_search": False,
    "confirm8_used": False,
    "distribution": False,
    "push": False,
}
TIME_FIELDS = ("frozen_hkt", "budget_start_hkt", "hard_game_deadline_hkt", "hard_overall_deadline_hkt")
# Only explicit prior-run outputs. Never sources, binaries, contracts, or weights.
MOVABLE_OUTPUTS = (
    "RUNNING.json", "DONE", "FAILED", "EXIT_STATUS.json", "DRIVER.lock",
    "DRIVER_RUNNING.json", "WATCHDOG.lock", "WATCHDOG_RUNNING.json", "WATCHDOG_DONE",
    "ACTIVE.json", "process_results.json", "driver.log", "watchdog.log",
    "CANARY.json", "LAUNCH_STATUS.json", "summary.json", "PROGRESS.json",
    "runs", "worlds", "PRIVATE_LABELS",
)
MUST_STAY = (
    "run_experiment.py", "canary_checks.py", "watchdog.py", "summarize.py",
    "config.json", "config.sha256", "STUDENT_FEATURE_CONTRACT.json",
    "protected.before.json", "binary_teacher", "binary_before",
    "existing_oracle.json", "ppo_drift.json", "source_sha256.json",
    "binary_sha256.json", "prepare.py", "launch_new_batch.py",
)
REQUIRED_PRESENT = (
    "run_experiment.py", "canary_checks.py", "watchdog.py", "summarize.py",
    "config.json", "config.sha256", "STUDENT_FEATURE_CONTRACT.json",
    "protected.before.json", "binary_teacher/Sts2Sim.dll",
)
FORBIDDEN_NAME_PARTS = ("ironclad", "weights", "gamebin", "sts2.dll", ".pt")


class CheckError(Exception):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now_shanghai(clock=None) -> datetime:
    current = (clock or time.time)()
    return datetime.fromtimestamp(current, SHANGHAI)


def resolve_paths(script: Path) -> tuple[Path, Path]:
    d = script.resolve().parent
    if d.name != "multidecision_teacher" or d.parent.name != "stratsearch" or d.parent.parent.name != "eval":
        raise CheckError(f"launcher must sit in eval/stratsearch/multidecision_teacher, not {d}")
    try:
        r = d.parents[2]
    except IndexError as exc:
        raise CheckError("path too shallow for D.parents[2] repo root") from exc
    if r.name == "" or not (r / "weights" / "ironclad.bin").is_file() or not (r / "sim" / "bin" / "Release" / "net9.0" / "Sts2Sim.dll").is_file():
        raise CheckError(f"D.parents[2] is not the expected sts2ai repo root: {r}")
    if (d / "binary_teacher" / "Sts2Sim.dll").resolve() == (r / "sim" / "bin" / "Release" / "net9.0" / "Sts2Sim.dll").resolve():
        raise CheckError("isolated teacher DLL must not be the official play DLL")
    return d, r


def verify_patched_sources(d: Path) -> dict:
    missing = [name for name in REQUIRED_PRESENT if not (d / name).exists()]
    if missing:
        raise CheckError("required files missing: " + ", ".join(missing))
    digest = {name: sha256(d / name) for name in EXPECTED_FILE_SHA256}
    bad = {name: got for name, got in digest.items() if got != EXPECTED_FILE_SHA256[name]}
    if bad:
        raise CheckError(f"patched source SHA mismatch (do not start): {bad}")
    patch = d / "final_driver_fix.patch"
    patch_sha = sha256(patch) if patch.is_file() else None
    if patch_sha is not None and patch_sha != OPTIONAL_PATCH_SHA256:
        raise CheckError(f"optional patch file SHA mismatch: {patch_sha}")
    return {"patched_files": digest, "optional_patch_sha256": patch_sha}


def verify_original_config(d: Path) -> dict:
    path = d / "config.json"
    sidecar = d / "config.sha256"
    digest = sha256(path)
    if digest != EXPECTED_CONFIG_SHA256:
        raise CheckError(
            "config.json SHA mismatch; refusing to start so the original 4-seed "
            f"file is not silently replaced. expected {EXPECTED_CONFIG_SHA256}, got {digest}"
        )
    if sidecar.read_text().strip() != digest:
        raise CheckError("config.sha256 does not match config.json")
    cfg = json.loads(path.read_text())
    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in cfg]
    if missing:
        raise CheckError("config.json missing known keys (box had no full copy to invent): " + ", ".join(missing))
    for key, value in EXPECTED_CONFIG_VALUES.items():
        if cfg[key] != value:
            raise CheckError(f"config field {key} drift: {cfg[key]!r} != {value!r}")
    if not isinstance(cfg["seed_exclusion_count"], int) or cfg["seed_exclusion_count"] < 0:
        raise CheckError("seed_exclusion_count must be a non-negative int; exact value is pinned only by SHA")
    if cfg["canaries"] != EXPECTED_CANARIES or cfg["main_worlds"] != EXPECTED_WORLDS:
        raise CheckError("pre-registered canary/world seeds changed; refusing to start")
    if cfg["training"] or cfg["online_search"] or cfg["distribution"] or cfg["push"]:
        raise CheckError("offline label-only flags were altered")
    return cfg


def list_matching_processes(d: Path, proc_root: Path = Path("/proc")) -> list[dict]:
    needles = (
        str(d / "run_experiment.py"),
        str(d / "watchdog.py"),
        str(d / "launch_new_batch.py"),
        str(d / "binary_teacher") + os.sep,
        "teachermulti",
    )
    found = []
    if not proc_root.is_dir():
        return found
    self_pid = os.getpid()
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == self_pid:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        cmd = raw.replace(b"\0", b" ").decode("utf-8", "replace")
        if any(needle in cmd for needle in needles):
            found.append({"pid": pid, "cmd": cmd.strip()})
    return found


def verify_idle(d: Path, proc_root: Path = Path("/proc")) -> None:
    found = list_matching_processes(d, proc_root)
    if found:
        raise CheckError("refusing to start; related process still running: " + json.dumps(found, ensure_ascii=False))


def verify_immutable_assets(d: Path, r: Path) -> None:
    protected = d / "protected.before.json"
    data = json.loads(protected.read_text())
    for rel, meta in data.items():
        path = r / rel
        if not path.is_file():
            raise CheckError(f"protected asset missing: {rel}")
        if "weights" in Path(rel).parts or rel.endswith(".bin") or rel.endswith(".pt"):
            # Existence + recorded SHA only; this launcher never moves or rewrites them.
            if sha256(path) != meta["sha256"]:
                raise CheckError(f"protected official asset hash changed: {rel}")
        elif sha256(path) != meta["sha256"]:
            raise CheckError(f"protected asset hash changed: {rel}")
    dotnet = Path("/home/shi/.dotnet/dotnet")
    if not os.access(dotnet, os.X_OK):
        raise CheckError(f"dotnet runtime missing or not executable: {dotnet}")


def archive_name() -> str:
    return "historical_outputs/failed_batch_20261117_0717"


def safe_to_move(name: str) -> None:
    lowered = name.lower()
    if any(part in lowered for part in FORBIDDEN_NAME_PARTS) or name in MUST_STAY:
        raise CheckError(f"refusing to move protected path: {name}")


def archive_outputs(d: Path, archive_rel: str = None) -> Path:
    dest = d / (archive_rel or archive_name())
    if dest.exists():
        raise CheckError(f"archive already exists, refusing to overwrite: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=False)
    # Copy config snapshots first so a later failure can be restored by hand.
    (dest / "config.json").write_bytes((d / "config.json").read_bytes())
    (dest / "config.sha256").write_text((d / "config.sha256").read_text())
    moved = []
    for name in MOVABLE_OUTPUTS:
        src = d / name
        if not src.exists():
            continue
        safe_to_move(name)
        target = dest / name
        src.rename(target)
        if src.exists() or not target.exists():
            raise CheckError(f"archive move did not finish cleanly: {name}")
        moved.append(name)
    leftover = [name for name in ("RUNNING.json", "DONE", "FAILED", "runs") if (d / name).exists()]
    if leftover:
        raise CheckError("driver-blocking leftovers remain after archive: " + ", ".join(leftover))
    for name in MUST_STAY:
        if name in ("launch_new_batch.py", "prepare.py") and not (d / name).exists():
            continue
        if not (d / name).exists():
            raise CheckError(f"protected file missing after archive: {name}")
    return dest, moved


def freeze_new_budget(old: dict, clock=None) -> dict:
    start = now_shanghai(clock)
    overall = start + timedelta(seconds=NEW_BUDGET_SECONDS)
    game = overall - timedelta(seconds=GAME_DEADLINE_SLACK_SECONDS)
    new = json.loads(json.dumps(old))  # preserve keys; do not add/remove
    new["frozen_hkt"] = start.isoformat()
    new["budget_start_hkt"] = start.isoformat()
    new["hard_game_deadline_hkt"] = game.isoformat()
    new["hard_overall_deadline_hkt"] = overall.isoformat()
    if set(new) != set(old):
        raise CheckError("refusing to invent or drop config keys")
    unchanged = [k for k in old if k not in TIME_FIELDS and new[k] != old[k]]
    if unchanged:
        raise CheckError("non-budget fields would change: " + ", ".join(unchanged))
    return new


def write_new_config(d: Path, cfg: dict) -> str:
    path = d / "config.json"
    tmp = path.with_name("config.json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2))
    tmp.replace(path)
    digest = sha256(path)
    (d / "config.sha256").write_text(digest)
    return digest


def write_launch_record(d: Path, record: dict) -> None:
    path = d / "NEW_BATCH.json"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2))
    tmp.replace(path)


def start_driver(d: Path, r: Path) -> None:
    log = open(d / "driver.log", "w", encoding="utf-8")
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    os.chdir(r)
    # Fresh process so END is read from the newly frozen config. No full-audit flag.
    os.execv(sys.executable, [sys.executable, "-u", str(d / "run_experiment.py")])


def run(argv: list[str], script: Path = None, clock=None, proc_root: Path = Path("/proc"), start=start_driver) -> dict:
    args = list(argv)
    if args and args[0].endswith("launch_new_batch.py"):
        args = args[1:]
    if args == ["--check"] or args == []:
        action = "check"
    elif args == ["--start"]:
        action = "start"
    else:
        raise CheckError("usage: python3 -u launch_new_batch.py --check| --start")
    d, r = resolve_paths(script or Path(__file__))
    sources = verify_patched_sources(d)
    cfg = verify_original_config(d)
    verify_idle(d, proc_root)
    verify_immutable_assets(d, r)
    report = {
        "action": action,
        "hkt": now_shanghai(clock).isoformat(),
        "experiment_dir": str(d),
        "repo_root": str(r),
        "patched_sources": sources,
        "original_config_sha256": EXPECTED_CONFIG_SHA256,
        "seeds_unchanged": True,
        "validation_scope": "terminal_summary_only unless user later adds --require-full-canary-parity",
        "full_trajectory_verified": False,
        "training": False,
        "online_search": False,
        "old_deadline_not_extended": True,
        "new_budget_seconds": NEW_BUDGET_SECONDS,
        "started": False,
    }
    if action == "check":
        report["status"] = "checks_passed_not_started"
        return report
    dest, moved = archive_outputs(d)
    new_cfg = freeze_new_budget(cfg, clock)
    new_sha = write_new_config(d, new_cfg)
    record = dict(report)
    record.update(
        status="budget_frozen_starting",
        archive=str(dest),
        moved_outputs=moved,
        new_config= {k: new_cfg[k] for k in TIME_FIELDS},
        new_config_sha256=new_sha,
        independent_new_batch=True,
        note="New 32-minute budget frozen at start; not a reuse or silent extension of 08:02 HKT. Restore config.json from the archive if the driver never actually starts.",
    )
    write_launch_record(d, record)
    start(d, r)
    record["started"] = True
    return record


def main() -> None:
    try:
        report = run(sys.argv)
        if report.get("action") == "check":
            print(json.dumps(report, indent=2, ensure_ascii=False))
    except CheckError as exc:
        print("LAUNCH CHECK FAILED; not started:", exc, file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
