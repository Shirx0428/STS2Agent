#!/usr/bin/env python3
"""Collect (post-action combat state -> fight outcome) pairs for the combat
value head. Walks 128 fresh seeds with the margin combat search (k=3, n=2,
sample every 2nd decision), recording per-child post-action observations and
fight outcomes. No official arm; labels only. Output: combat_value_data_20261122.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

PACK = Path(__file__).resolve().parent
TZ = timezone(timedelta(hours=8))
OUT_NAME = "combat_value_data_20261122"
N_SEEDS = 128
SAMPLER_SEED = 202611208000
WORKERS = 4
PER_SEED_TIMEOUT = 15 * 60
OVERALL_BUDGET = 5 * 3600
COMBAT_DLL_REL = "eval/stratsearch/multidecision_teacher/binary_combat_search_20261120/Sts2Sim.dll"
OFFICIAL_WEIGHTS_REL = "weights/ironclad.bin"
PANEL_CONFIGS = (
    ("eval/stratsearch/sequential_teacher_train/config.json", ("canaries", "main_worlds", "eval_seeds")),
    ("eval/stratsearch/sequential_teacher_train_v2/config.json", ("canaries", "main_worlds", "eval_seeds")),
    ("eval/stratsearch/sequential_teacher_train_v3/config.json", ("canaries", "main_worlds")),
    ("eval/stratsearch/dagger_train_v4/config.json", ("seeds",)),
    ("eval/stratsearch/gate_v3_20261119/config.json", ("panel",)),
    ("eval/stratsearch/gate_v3_replication_20261119/config.json", ("panel",)),
    ("eval/stratsearch/gate_v4_20261120/config.json", ("panel",)),
    ("eval/stratsearch/oracle_bound_20261120/config.json", ("seeds",)),
    ("eval/stratsearch/combat_gate_pilot_20261120/config.json", ("seeds",)),
    ("eval/stratsearch/combat_gate_margin_20261120/config.json", ("seeds",)),
    ("eval/stratsearch/combat_gate_confirm_20261121/config.json", ("seeds",)),
)


class Refuse(RuntimeError):
    pass


def now() -> str:
    return datetime.now(TZ).isoformat()


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_exclusions(repo: Path):
    teacher = repo / "eval/stratsearch/multidecision_teacher"
    sys.path.insert(0, str(teacher))
    import prepare_sequential_teacher as prepare
    proto = prepare.load_protocol(repo)
    excl = prepare.load_exclusions(repo, proto)
    union = set(excl["union"])
    for rel, keys in PANEL_CONFIGS:
        cfg = json.loads((repo / rel).read_text())
        for key in keys:
            for row in cfg.get(key) or []:
                union.add(int(row["numeric_seed"]))
    excl = dict(excl)
    excl["union"] = union
    excl["union_count"] = len(union)
    return proto, excl


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--start", action="store_true")
    a = ap.parse_args(argv)
    repo = Path(a.repo or PACK.parents[2]).resolve()
    proto, excl = build_exclusions(repo)
    rng = random.Random(SAMPLER_SEED)
    used = set(excl["union"])
    seeds = []
    while len(seeds) < N_SEEDS:
        nn = rng.randrange(1, proto.LIMIT)
        if nn in used:
            continue
        s = proto.from_number(nn)
        if proto.to_number(s) != nn:
            raise Refuse("roundtrip")
        used.add(nn)
        seeds.append({"id": f"vd_{len(seeds)}", "seed": s, "numeric_seed": nn})
    out = repo / "eval/stratsearch" / OUT_NAME
    report = {"status": "CHECKED_NOT_STARTED", "hkt": now(), "n_seeds": N_SEEDS,
              "exclusion_union_count": excl["union_count"], "output_dir": str(out), "output_exists": out.exists()}
    print(json.dumps(report, indent=2), flush=True)
    if a.check:
        return 0
    if out.exists():
        raise Refuse("output exists")
    start = datetime.now(TZ)
    deadline = start.timestamp() + OVERALL_BUDGET
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(report | {"status": "RUNNING", "seeds": seeds,
        "frozen_hkt": start.isoformat(), "combat_dll_sha256": sha256(repo / COMBAT_DLL_REL)}, indent=2) + "\n")
    (out / "RUNNING.json").write_text(json.dumps({"driver_pid": os.getpid(), "started_hkt": now()}, indent=2) + "\n")
    logf = (out / "driver.log").open("w")

    def log(m):
        print(m, flush=True)
        logf.write(m + "\n")
        logf.flush()

    def run_one(row):
        o = out / "runs" / row["id"]
        env = dict(os.environ, STS2_GAMEBIN=str(repo / "gamebin" / "v0.107.1"),
                   DOTNET_EnableWriteXorExecute="0", DOTNET_TieredCompilation="0",
                   DOTNET_ROOT="/home/shi/.dotnet", DOTNET_PROCESSOR_COUNT="1",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        cmd = ["/home/shi/.dotnet/dotnet", str(repo / COMBAT_DLL_REL), "combatsearchplay",
               "--model", str(repo / OFFICIAL_WEIGHTS_REL), "--game-seed", row["seed"],
               "--search-out", str(o), "--k", "3", "--n", "2", "--margin", "3",
               "--sample", "2", "--record", "1", "--child-timeout", "90", "--quiet"]
        o.parent.mkdir(parents=True, exist_ok=True)
        with (out / f"{row['id']}.stdout.log").open("w") as f, (out / f"{row['id']}.stderr.log").open("w") as e:
            p = subprocess.Popen(cmd, cwd=str(repo), env=env, stdout=f, stderr=e, start_new_session=True)
            try:
                p.wait(timeout=min(PER_SEED_TIMEOUT, max(60, deadline - time.time())))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait(timeout=30)
                return {"id": row["id"], "status": "timeout"}
        rj = o / "result.json"
        rec = {"id": row["id"], "rc": p.returncode, "status": "ok" if p.returncode == 0 and rj.is_file() else "error"}
        if rj.is_file():
            r = json.loads(rj.read_text())
            rec.update(won=r.get("won"), floor=r.get("floor"), seconds=r.get("seconds"))
        log(f"RUN_DONE {row['id']} {rec['status']} won={rec.get('won')} floor={rec.get('floor')} sec={rec.get('seconds', 0):.0f}")
        return rec

    ok = 0
    try:
        log(f"MAIN_START {now()} budget_until {datetime.fromtimestamp(deadline, TZ).isoformat()}")
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for rec in pool.map(run_one, seeds):
                ok += rec["status"] == "ok"
        n_rows = sum(1 for _ in (out / "runs").glob("*/CHILDREN/*.postobs.json"))
        (out / "summary.json").write_text(json.dumps({"hkt": now(), "ok_runs": ok, "n_seeds": N_SEEDS,
            "postobs_rows": n_rows}, indent=2) + "\n")
        (out / "DONE").write_text(json.dumps({"status": "SUCCEEDED", "hkt": now()}, indent=2) + "\n")
        log(f"DONE ok={ok} postobs_rows={n_rows}")
    except Exception as exc:
        (out / "FAILED").write_text(json.dumps({"status": "FAILED", "error": str(exc), "hkt": now()}, indent=2) + "\n")
        log(f"FAILED {exc!r}")
    finally:
        logf.close()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Refuse as exc:
        print("REFUSE:", exc, file=sys.stderr)
        sys.exit(2)
