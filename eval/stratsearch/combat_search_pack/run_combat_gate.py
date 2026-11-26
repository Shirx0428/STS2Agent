#!/usr/bin/env python3
"""Pre-registered pilot gate for honest combat fork search (n=32).

Arms (same seed):
  official: sim/bin play + official weights, greedy everywhere.
  combat:   binary_combat_search_20261120 DLL combatsearchplay — every combat
            decision searched by CRN fork rollouts (k candidates x n
            determinizations, fight-local, draw pile reshuffled, run RNG
            re-rolled in children only); ALL out-of-combat decisions frozen
            official greedy. Privilege: none beyond re-sampling unknowns.

Two-stage pre-registered rule: this pilot n=32 uses McNemar two-sided 0.05;
if b>c and p<0.05, a confirmatory fresh panel n=128 follows; otherwise the
result stands as recorded. Panels never re-rolled, never merged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
PACK_V3 = PACK.parent / "sequential_teacher_train_pack_v3"
sys.path.insert(0, str(PACK_V3))
TZ = timezone(timedelta(hours=8))
OUT_NAME = "combat_gate_value_confirm_20261123"
N_SEEDS = 256
SAMPLER_SEED = 202611210000
WORKERS = 4
BUDGET_SECONDS = 4 * 3600
COMBAT_DLL_REL = "eval/stratsearch/multidecision_teacher/binary_combat_search_20261120/Sts2Sim.dll"
OFFICIAL_PLAY_DLL_REL = "sim/bin/Release/net9.0/Sts2Sim.dll"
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
    ("eval/stratsearch/combat_value_data_20261122/config.json", ("seeds",)),
    ("eval/stratsearch/combat_gate_value_20261123/config.json", ("seeds",)),
)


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
    import prepare_sequential_teacher as prepare
    proto = prepare.load_protocol(repo)
    excl = prepare.load_exclusions(repo, proto)
    union = set(excl["union"])
    sources = list(excl["sources"])
    for rel, keys in PANEL_CONFIGS:
        cfg = json.loads((repo / rel).read_text())
        rows = [r for k in keys for r in (cfg.get(k) or [])]
        for row in rows:
            union.add(int(row["numeric_seed"]))
        sources.append({"path": rel, "required": True, "count": len(rows), "sha256": sha256(repo / rel)})
    excl = dict(excl)
    excl["union"] = union
    excl["sources"] = sources
    excl["union_count"] = len(union)
    return proto, excl


def draw_seeds(proto, excluded):
    rng = random.Random(SAMPLER_SEED)
    used = set(excluded)
    rows = []
    while len(rows) < N_SEEDS:
        n = rng.randrange(1, proto.LIMIT)
        if n in used:
            continue
        seed = proto.from_number(n)
        if proto.to_number(seed) != n:
            raise Refuse("roundtrip failed")
        used.add(n)
        rows.append({"id": f"cg_{len(rows)}", "seed": seed, "numeric_seed": n})
    return rows


def combat_run(repo: Path, row: dict, out_root: Path, deadline: float, log):
    out = out_root / "combat_runs" / row["id"]
    env = dict(os.environ, STS2_GAMEBIN=str(repo / "gamebin" / "v0.107.1"),
               DOTNET_EnableWriteXorExecute="0", DOTNET_TieredCompilation="0",
               DOTNET_ROOT="/home/shi/.dotnet", DOTNET_PROCESSOR_COUNT="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = ["/home/shi/.dotnet/dotnet", str(repo / COMBAT_DLL_REL), "combatsearchplay",
           "--model", str(repo / OFFICIAL_WEIGHTS_REL), "--game-seed", row["seed"],
           "--search-out", str(out), "--k", "4", "--n", "1", "--value-model", "/home/shi/project/sts2ai/eval/stratsearch/combat_value_head_v1/combat_value.bin", "--value-margin", "0.01", "--child-timeout", "30", "--quiet"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with (out_root / f"{row['id']}.combat.stdout.log").open("w") as f, (out_root / f"{row['id']}.combat.stderr.log").open("w") as e:
        p = subprocess.Popen(cmd, cwd=str(repo), env=env, stdout=f, stderr=e, start_new_session=True)
        try:
            p.wait(timeout=max(60, deadline - time.time()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait(timeout=30)
            log(f"COMBAT_DEADLINE {row['id']}")
            return {"seed": row["seed"], "error": "deadline"}
    rj = out / "result.json"
    if p.returncode != 0 or not rj.is_file():
        return {"seed": row["seed"], "error": f"exit {p.returncode}"}
    r = json.loads(rj.read_text())
    if not r.get("valid_terminal"):
        return {"seed": row["seed"], "error": "invalid terminal"}
    log(f"COMBAT_DONE {row['id']} won={r['won']} floor={r['floor']} decisions={r['searched_decisions']} sec={r['seconds']:.0f}")
    return {"seed": row["seed"], "won": bool(r["won"]), "floor": r["floor"], "seconds": r["seconds"]}


def official_run(repo: Path, row: dict, out_root: Path):
    out_json = out_root / "official_runs" / f"{row['seed']}.json"
    if out_json.exists():
        return json.loads(out_json.read_text())
    out_json.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, STS2_GAMEBIN=str(repo / "gamebin" / "v0.107.1"),
               DOTNET_ROOT="/home/shi/.dotnet", DOTNET_PROCESSOR_COUNT="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = ["/home/shi/.dotnet/dotnet", str(repo / OFFICIAL_PLAY_DLL_REL), "play",
           "--model", str(repo / OFFICIAL_WEIGHTS_REL), "--character", "Ironclad",
           "--ascension", "10", "--runs", "1", "--game-seed", row["seed"],
           "--seed-protocol", "canonical", "--quiet"]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(repo), timeout=900)
    import re
    m = re.search(r"run 0: won=(True|False) floor=(\d+) act=", p.stdout or "")
    rec = {"seed": row["seed"], "rc": p.returncode}
    if m:
        rec.update(won=m[1] == "True", floor=int(m[2]))
    else:
        rec["error"] = (p.stdout or "")[-200:]
    out_json.write_text(json.dumps(rec))
    return rec


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--start", action="store_true")
    a = ap.parse_args(argv)
    repo = Path(a.repo or PACK.parents[2]).resolve()
    proto, excl = build_exclusions(repo)
    seeds = draw_seeds(proto, excl["union"])
    if {r["numeric_seed"] for r in seeds} & excl["union"]:
        raise Refuse("panel collision")
    out = repo / "eval/stratsearch" / OUT_NAME
    report = {"status": "CHECKED_NOT_STARTED", "hkt": now(), "n_seeds": N_SEEDS,
              "exclusion_union_count": excl["union_count"], "output_dir": str(out), "output_exists": out.exists(),
              "decision_rule": ("pilot n=32: b>c and McNemar exact two-sided p<0.05 -> confirmatory fresh "
                                "n=128; otherwise result stands as recorded; panels never re-rolled or merged"),
              "arms": {"official": "official DLL greedy", "combat": "combat fork search k=3 n=2, out-of-combat greedy"}}
    print(json.dumps(report | {"seeds": seeds}, indent=2), flush=True)
    if a.check:
        return 0
    if out.exists():
        raise Refuse("output exists")
    start = datetime.now(TZ)
    deadline = start.timestamp() + BUDGET_SECONDS
    out.mkdir(parents=True)
    write_json(out / "config.json", report | {"status": "RUNNING", "seeds": seeds, "frozen_hkt": start.isoformat(),
                                              "hard_deadline_hkt": datetime.fromtimestamp(deadline, TZ).isoformat(),
                                              "combat_dll_sha256": sha256(repo / COMBAT_DLL_REL)})
    write_json(out / "RUNNING.json", {"driver_pid": os.getpid(), "started_hkt": now(), "mode": OUT_NAME})
    logf = (out / "driver.log").open("w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    state = {"success": False}
    try:
        log(f"MAIN_START {now()}")
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            combat_rows = list(pool.map(lambda r: combat_run(repo, r, out, deadline, log), seeds))
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            official_rows = list(pool.map(lambda r: official_run(repo, r, out), seeds))
        b = c = 0
        paired = []
        for cb, f in zip(combat_rows, official_rows):
            cw, fw = cb.get("won"), f.get("won")
            if cw is not None and fw is not None:
                if cw and not fw:
                    b += 1
                elif fw and not cw:
                    c += 1
            paired.append({"seed": cb["seed"], "combat": cb, "official": f})
        import statistics
        summary = {
            "hkt": now(), "n_seeds": len(seeds),
            "combat_wins": sum(1 for r in combat_rows if r.get("won")),
            "combat_errors": sum(1 for r in combat_rows if r.get("error")),
            "official_wins": sum(1 for r in official_rows if r.get("won")),
            "official_errors": sum(1 for r in official_rows if r.get("error")),
            "discordant": {"b_combat_only": b, "c_official_only": c},
            "mcnemar_exact_two_sided_p": mcnemar(b, c),
            "mean_floor": {"combat": round(statistics.mean(r["floor"] for r in combat_rows if "floor" in r), 1),
                           "official": round(statistics.mean(r["floor"] for r in official_rows if r.get("floor")), 1)},
            "paired": paired,
            "two_stage_rule": report["decision_rule"],
            "next_action_if_signal": "confirmatory fresh n=128 panel",
        }
        write_json(out / "summary.json", summary)
        log("RESULT " + json.dumps({k: summary[k] for k in ("combat_wins", "official_wins", "discordant", "mcnemar_exact_two_sided_p", "mean_floor")}))
        state["success"] = True
        (out / "DONE").write_text(json.dumps({"status": "SUCCEEDED", "hkt": now()}, indent=2) + "\n")
    except Exception as exc:
        (out / "FAILED").write_text(json.dumps({"status": "FAILED", "error": str(exc), "hkt": now()}, indent=2) + "\n")
        log(f"FAILED {exc!r}")
    finally:
        logf.close()
    return 0 if state["success"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Refuse as exc:
        print("REFUSE:", exc, file=sys.stderr)
        sys.exit(2)
