#!/usr/bin/env python3
"""DAgger v4 collection + training driver.

Walks 8 fresh seeds with the v3 student (daggerfork DLL: student routes the
nine out-of-combat types, combat frozen official), forking K=2 futures per
candidate at up to 24 student-reached nodes per seed. Labels are expected
wins over forked futures (partial sampler per FutureSampling.cs: event /
relic-posterior caches are shared across forks). Trains the DAgger student
from official weights. No online eval here; a new pre-registered gate
follows separately. Output: eval/stratsearch/dagger_train_v4/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

PACK = Path(__file__).resolve().parent
PACK_V3 = PACK.parent / "sequential_teacher_train_pack_v3"
sys.path.insert(0, str(PACK_V3))
TZ = timezone(timedelta(hours=8))
OUT_NAME = "dagger_train_v4"
N_WORLDS = 8
SAMPLER_SEED = 202611200100
LABEL_NODES = 24
FUTURES = 2
CHILD_TIMEOUT = 150
PARENTS = 2
COLLECTION_SECONDS = 8 * 3600
TRAIN_SECONDS = 20 * 60
SLACK_SECONDS = 20 * 60
MIN_GROUPS = 120
DAGGER_DLL_REL = "eval/stratsearch/multidecision_teacher/binary_teacher_dagger_v4_20261119/Sts2Sim.dll"
STUDENT_V3_REL = "eval/stratsearch/sequential_teacher_train_v3/student/student.bin"
OFFICIAL_WEIGHTS_REL = "weights/ironclad.bin"
OFFICIAL_PLAY_DLL_REL = "sim/bin/Release/net9.0/Sts2Sim.dll"
GATE_PANELS = ("eval/stratsearch/gate_v3_20261119/config.json",
               "eval/stratsearch/gate_v3_replication_20261119/config.json")
PROTECTED = (OFFICIAL_PLAY_DLL_REL, OFFICIAL_WEIGHTS_REL,
             "eval/stratsearch/multidecision_teacher/binary_teacher/Sts2Sim.dll",
             "eval/stratsearch/multidecision_teacher/binary_teacher_prefix_20261117/Sts2Sim.dll",
             "eval/stratsearch/multidecision_teacher/binary_teacher_wide_20261119/Sts2Sim.dll",
             DAGGER_DLL_REL, STUDENT_V3_REL)


class Refuse(RuntimeError):
    pass


def now() -> str:
    return datetime.now(TZ).isoformat()


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def build_exclusions(repo: Path):
    teacher = repo / "eval/stratsearch/multidecision_teacher"
    sys.path.insert(0, str(teacher))
    sys.path.insert(0, str(PACK_V3))
    import prepare_sequential_teacher as prepare
    from run_v3 import add_config_exclusions
    proto = prepare.load_protocol(repo)
    excl = prepare.load_exclusions(repo, proto)
    excl = add_config_exclusions(repo, proto, excl, "eval/stratsearch/sequential_teacher_train/config.json",
                                 reason="round-1 panel")
    excl = add_config_exclusions(repo, proto, excl, "eval/stratsearch/sequential_teacher_train_v2/config.json",
                                 reason="v2 panel")
    excl = add_config_exclusions(repo, proto, excl, "eval/stratsearch/sequential_teacher_train_v3/config.json",
                                 reason="v3 train panel")
    union = set(excl["union"])
    sources = list(excl["sources"])
    for rel in GATE_PANELS:
        cfg = json.loads((repo / rel).read_text())
        rows = cfg.get("panel") or []
        for row in rows:
            seed, numeric = row["seed"], int(row["numeric_seed"])
            if proto.from_number(numeric) != seed:
                raise Refuse(f"gate panel seed failed protocol: {seed}")
            union.add(numeric)
        sources.append({"path": rel, "required": True, "count": len(rows),
                        "sha256": sha256(repo / rel), "reason": "gate eval panel; never train on eval seeds"})
    excl = dict(excl)
    excl["union"] = union
    excl["sources"] = sources
    excl["union_count"] = len(union)
    return proto, excl


def draw_seeds(proto, excluded: set[int]) -> list[dict]:
    rng = random.Random(SAMPLER_SEED)
    used = set(excluded)
    rows = []
    while len(rows) < N_WORLDS:
        n = rng.randrange(1, proto.LIMIT)
        if n in used:
            continue
        seed = proto.from_number(n)
        if proto.to_number(seed) != n:
            raise Refuse("seed protocol roundtrip failed")
        used.add(n)
        rows.append({"id": f"world_{len(rows)}", "seed": seed, "numeric_seed": n, "role": "dagger_train", "split": "train"})
    return rows


def snapshot_protected(repo: Path) -> dict:
    rows = {}
    for rel in PROTECTED:
        p = repo / rel
        rows[rel] = {"exists": p.is_file(), "sha256": sha256(p) if p.is_file() else None}
        if not rows[rel]["exists"]:
            raise Refuse(f"missing input: {rel}")
    return rows


def run_seed(repo: Path, dll: Path, student: Path, row: dict, out_root: Path, deadline: float, log):
    out = out_root / "worlds" / row["id"]
    env = dict(os.environ,
               STS2_GAMEBIN=str(repo / "gamebin" / "v0.107.1"),
               DOTNET_EnableWriteXorExecute="0", DOTNET_TieredCompilation="0",
               DOTNET_ROOT="/home/shi/.dotnet", DOTNET_PROCESSOR_COUNT="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = ["/home/shi/.dotnet/dotnet", str(dll), "daggerfork",
           "--offline-teacher-only", "1", "--seed", row["seed"], "--teacher-out", str(out),
           "--model", str(repo / OFFICIAL_WEIGHTS_REL), "--student-model", str(student),
           "--label-nodes", str(LABEL_NODES), "--futures", str(FUTURES),
           "--child-timeout", str(CHILD_TIMEOUT), "--quiet"]
    log(f"SEED_START {row['id']} {row['seed']} {now()}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with (out_root / f"{row['id']}.stdout.log").open("w") as f, (out_root / f"{row['id']}.stderr.log").open("w") as e:
        p = subprocess.Popen(cmd, cwd=str(repo), env=env, stdout=f, stderr=e, start_new_session=True)
        try:
            p.wait(timeout=max(30, deadline - time.time()))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait(timeout=30)
            log(f"SEED_DEADLINE {row['id']} killed at collection deadline")
            return {"world": row["id"], "status": "deadline_killed", "returncode": p.returncode}
    log(f"SEED_DONE {row['id']} rc={p.returncode} {now()}")
    return {"world": row["id"], "status": "complete" if p.returncode == 0 else "error", "returncode": p.returncode}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--start", action="store_true")
    a = ap.parse_args(argv)
    repo = Path(a.repo or (PACK.parents[2] if PACK.parents[1].name == "stratsearch" else Path.cwd())).resolve()
    if not (repo / "sim" / "Sts2Sim.csproj").is_file():
        raise Refuse(f"{repo} is not the sts2ai repo")
    sys.path.insert(0, str(repo / "train"))
    proto, excl = build_exclusions(repo)
    seeds = draw_seeds(proto, excl["union"])
    if {r["numeric_seed"] for r in seeds} & excl["union"]:
        raise Refuse("panel collided with exclusions")
    for rel in ("STOP", "eval/STOP", "eval/stratsearch/STOP"):
        if (repo / rel).exists():
            raise Refuse(f"STOP marker: {rel}")
    out = repo / "eval" / "stratsearch" / OUT_NAME
    report = {"status": "CHECKED_NOT_STARTED", "hkt": now(), "output_dir": str(out),
              "output_exists": out.exists(), "n_worlds": N_WORLDS, "label_nodes": LABEL_NODES,
              "futures": FUTURES, "parents": PARENTS,
              "budget_seconds": COLLECTION_SECONDS + TRAIN_SECONDS + SLACK_SECONDS,
              "exclusion_union_count": excl["union_count"], "seeds": seeds,
              "student_walk": STUDENT_V3_REL, "dagger_dll": DAGGER_DLL_REL}
    print(json.dumps(report, indent=2), flush=True)
    if a.check:
        return 0
    if out.exists():
        raise Refuse(f"{out} exists; refusing to overwrite")
    protected = snapshot_protected(repo)
    start = datetime.now(TZ)
    deadlines = {"collection": start.timestamp() + COLLECTION_SECONDS,
                 "train": start.timestamp() + COLLECTION_SECONDS + TRAIN_SECONDS,
                 "overall": start.timestamp() + COLLECTION_SECONDS + TRAIN_SECONDS + SLACK_SECONDS}
    out.mkdir(parents=True)
    write_json(out / "config.json", {**report, "status": "RUNNING",
                                     "frozen_hkt": start.isoformat(),
                                     "hard_collection_deadline_hkt": datetime.fromtimestamp(deadlines["collection"], TZ).isoformat(),
                                     "hard_train_deadline_hkt": datetime.fromtimestamp(deadlines["train"], TZ).isoformat(),
                                     "hard_overall_deadline_hkt": datetime.fromtimestamp(deadlines["overall"], TZ).isoformat(),
                                     "protected_before": protected})
    write_json(out / "RUNNING.json", {"driver_pid": os.getpid(), "started_hkt": now(), "mode": OUT_NAME,
                                      "hard_overall_deadline_hkt": datetime.fromtimestamp(deadlines["overall"], TZ).isoformat()})
    logf = (out / "driver.log").open("w")

    def log(msg):
        line = f"{msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    state = {"status": "RUNNING", "success": False}
    lock = threading.Lock()

    def handle(*_a):
        state["stop"] = True
        raise RuntimeError("driver interrupted")

    signal.signal(signal.SIGTERM, handle)
    signal.signal(signal.SIGINT, handle)
    try:
        dll = repo / DAGGER_DLL_REL
        student = repo / STUDENT_V3_REL
        with ThreadPoolExecutor(max_workers=PARENTS) as pool:
            futs = {pool.submit(run_seed, repo, dll, student, row, out, deadlines["collection"], log): row for row in seeds}
            for fut in [f for f in futs]:
                fut.result()
        from train_dagger import harvest_dagger, train_dagger
        harvested = harvest_dagger(out)
        slim = dict(harvested)
        slim["groups"] = [{k: v for k, v in g.items() if k != "obs"} for g in harvested["groups"]]
        write_json(out / "labels_dagger.json", slim)
        log(f"COLLECTION_DONE groups={harvested['n_groups']} worlds={len(harvested['worlds'])}")
        if harvested["n_groups"] < MIN_GROUPS:
            raise RuntimeError(f"only {harvested['n_groups']} groups (<{MIN_GROUPS}); no training")
        report_train = train_dagger(harvested["groups"], repo / OFFICIAL_WEIGHTS_REL, out / "student",
                                    deadline=deadlines["train"])
        state["trained"] = True
        write_json(out / "summary.json", {"hkt": now(), "purpose": OUT_NAME,
                                          "collection": {"n_groups": harvested["n_groups"], "worlds": harvested["worlds"]},
                                          "train": {k: v for k, v in report_train.items() if k != "history"},
                                          "online_eval": "deferred_to_new_preregistered_gate",
                                          "not_a_performance_promise": True})
        state["success"] = True
        (out / "DONE").write_text(json.dumps({"status": "SUCCEEDED", "hkt": now()}, indent=2) + "\n")
        log("DONE")
    except Exception as exc:
        state["error"] = str(exc)
        (out / "FAILED").write_text(json.dumps({"status": "FAILED", "error": str(exc), "hkt": now()}, indent=2) + "\n")
        log(f"FAILED {exc!r}")
    finally:
        after = snapshot_protected(repo)
        write_json(out / "protected.after.json", {"hkt": now(), "protected_unchanged": after == protected, "after": after})
        logf.close()
    return 0 if state.get("success") else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Refuse as exc:
        print("REFUSE:", exc, file=sys.stderr)
        sys.exit(2)
