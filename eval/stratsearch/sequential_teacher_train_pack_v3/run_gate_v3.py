#!/usr/bin/env python3
"""Pre-registered paired gate for the v3 wide-decision student.

Arms (same seed, zero search):
  official: sim/bin Sts2Sim.dll play + official weights, greedy everywhere.
  mixed:    isolated mixed_play_decisions_v3 DLL; official weights on --model;
            the v3 student routes the nine out-of-combat decision types it was
            trained on (--student-decisions); combat always official.

Pre-registered before any panel game runs (config.json): the full seed panel
(fixed sampler seed, exclusion union incl. round-1/v2/v3 panels), arm
definitions, DLL/weight/student hashes, and the decision rule. The decision
rule: signal iff b > c and two-sided exact McNemar p < 0.05 on discordant
pairs (b = mixed-only wins, c = official-only wins). Neutral or negative
outcomes are valid results; this panel is never re-rolled. Errors are counted
separately, never as losses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

PACK = Path(__file__).resolve().parent
PACK_V2 = PACK.parent / "sequential_teacher_train_pack_v2"
TZ = timezone(timedelta(hours=8))
N_PAIRED_SEEDS = 64
SAMPLER_SEED = 202611192100
WORKERS = 6
PER_GAME_TIMEOUT = 900
GATE_BUDGET_SECONDS = 90 * 60
SMOKE_SEED = "5YWR1B6J6Y"  # diagnostic four; never a panel seed
STUDENT_REL = "eval/stratsearch/sequential_teacher_train_v3/student/student.bin"
MIXED_DLL_REL = "eval/stratsearch/mixed_play_decisions_v3/Sts2Sim.dll"
OFFICIAL_PLAY_DLL_REL = "sim/bin/Release/net9.0/Sts2Sim.dll"
OFFICIAL_WEIGHTS_REL = "weights/ironclad.bin"
OUT_NAME = "gate_v3_20261119"
STUDENT_DECISIONS = ("CardReward", "Shop", "Rest", "Event", "Map",
                     "Treasure", "RelicSelect", "BundleSelect", "CardSelect")
ROUND1_DIR_REL = "eval/stratsearch/sequential_teacher_train"
V2_DIR_REL = "eval/stratsearch/sequential_teacher_train_v2"
V3_DIR_REL = "eval/stratsearch/sequential_teacher_train_v3"
PROTECTED_RELATIVE = (
    OFFICIAL_PLAY_DLL_REL,
    OFFICIAL_WEIGHTS_REL,
    "eval/stratsearch/multidecision_teacher/binary_teacher/Sts2Sim.dll",
    "eval/stratsearch/multidecision_teacher/binary_teacher_prefix_20261117/Sts2Sim.dll",
    "eval/stratsearch/multidecision_teacher/binary_teacher_wide_20261119/Sts2Sim.dll",
    STUDENT_REL,
    MIXED_DLL_REL,
)
FORBIDDEN_WRITE_PREFIXES = (
    "sim/bin/", "weights/",
    "eval/stratsearch/sequential_teacher_train/",
    "eval/stratsearch/sequential_teacher_train_v2/",
    "eval/stratsearch/sequential_teacher_train_v3/",
    "eval/stratsearch/pairwise_train_v3/",
)
ROUTING = re.compile(r"\bmixed\.(\w+)\.student=(\d+)\b")
LINE = re.compile(r"run 0: won=(True|False) floor=(\d+) act=(\d+) steps=(\d+) err=(.*?) potions_end=")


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


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value on discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def mixed_v3_play_cmd(dotnet: str, mixed_sim: Path, official_model: Path, student_model: Path,
                      character: str, ascension: int, seed: str) -> list[str]:
    cmd = [dotnet, str(Path(mixed_sim).resolve()), "play",
           "--model", str(Path(official_model).resolve()),
           "--student-model", str(Path(student_model).resolve()),
           "--student-decisions", ",".join(STUDENT_DECISIONS),
           "--character", character, "--ascension", str(ascension),
           "--runs", "1", "--game-seed", seed,
           "--seed-protocol", "canonical", "--quiet"]
    model_idx = cmd.index("--model")
    if Path(cmd[model_idx + 1]).resolve() != Path(official_model).resolve():
        raise Refuse("mixed play would not keep official weights on --model")
    sm_idx = cmd.index("--student-model")
    if Path(cmd[sm_idx + 1]).resolve() != Path(student_model).resolve():
        raise Refuse("student not passed on --student-model")
    if Path(cmd[sm_idx + 1]).resolve() == Path(cmd[model_idx + 1]).resolve():
        raise Refuse("refusing to pass student.bin as --model")
    return cmd


def parse_play(stdout: str, seed: str) -> dict | None:
    line = next((ln for ln in (stdout or "").splitlines() if ln.startswith("run 0:")), "")
    m = LINE.match(line)
    if not m or m[5] != "-" or f"seed_string={seed} " not in line:
        return None
    return {"won": m[1] == "True", "floor": int(m[2]), "act": int(m[3]), "steps": int(m[4]),
            "error": None, "line": line}


def play_one(cmd, gamebin: Path, seed: str, out_json: Path, deadline, extra=None) -> dict:
    if out_json.exists():
        return json.loads(out_json.read_text())
    row = {"seed": seed, "won": False, "error": None, "command": list(map(str, cmd))}
    if extra:
        row.update(extra)
    remaining = min(float(PER_GAME_TIMEOUT), deadline - time.time())
    if remaining <= 0:
        raise TimeoutError("gate deadline; no new game")
    env = dict(os.environ, STS2_GAMEBIN=str(Path(gamebin).resolve()), DOTNET_PROCESSOR_COUNT="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(list(map(str, cmd)), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, env=env, start_new_session=True)
    timed = False
    try:
        stdout, stderr = p.communicate(timeout=max(0.1, remaining))
    except subprocess.TimeoutExpired:
        timed = True
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        stdout, stderr = p.communicate(timeout=5)
    parsed = parse_play(stdout or "", seed)
    stats_line = next((ln for ln in (stdout or "").splitlines() if "mixed." in ln), "")
    routing = {k: int(v) for k, v in ROUTING.findall(stats_line)}
    row["student_routed_decisions"] = sum(routing.values())
    row["routing_by_type"] = routing
    if timed or p.returncode or not parsed:
        row["error"] = ((stdout or "") + "\n" + (stderr or "")).strip()[-300:] or f"exit {p.returncode}"
        if timed:
            row["error"] = "timeout: " + (row["error"] or "")
    else:
        row.update(parsed)
        row.pop("line", None)
    out_json.write_text(json.dumps(row) + "\n")
    return row


def locate_repo(explicit: str | None = None) -> Path:
    if explicit:
        repo = Path(explicit).resolve()
    else:
        here = PACK
        if here.parents[1].name == "stratsearch" and (here.parents[2] / "sim").is_dir():
            repo = here.parents[2]
        elif (Path.cwd() / "sim" / "Sts2Sim.csproj").is_file():
            repo = Path.cwd().resolve()
        else:
            raise Refuse("pass --repo /path/to/sts2ai")
    if not (repo / "sim" / "Sts2Sim.csproj").is_file():
        raise Refuse(f"{repo} does not look like the sts2ai repo")
    return repo


def import_exclusion_builder(repo: Path):
    sys.path.insert(0, str(PACK))
    teacher = repo / "eval" / "stratsearch" / "multidecision_teacher"
    prepare = teacher / "prepare_sequential_teacher.py"
    expected = "38e6709a1a292a613916eeb46c7f0265abb09c9bcbc85b7b1935bbb188835d26"
    if sha256(prepare) != expected:
        raise Refuse("prepare_sequential_teacher.py SHA mismatch")
    sys.path.insert(0, str(teacher))
    import prepare_sequential_teacher as prepare_mod
    from run_v3 import add_config_exclusions
    return prepare_mod, add_config_exclusions


def build_exclusions(repo: Path):
    prepare, add_cfg = import_exclusion_builder(repo)
    proto = prepare.load_protocol(repo)
    excl = prepare.load_exclusions(repo, proto)
    excl = add_cfg(repo, proto, excl, ROUND1_DIR_REL + "/config.json",
                   reason="round-1 panel; read-only")
    excl = add_cfg(repo, proto, excl, V2_DIR_REL + "/config.json",
                   reason="v2 panel; read-only")
    excl = add_cfg(repo, proto, excl, V3_DIR_REL + "/config.json",
                   reason="v3 train canaries+main_worlds; read-only")
    return proto, excl


def draw_seeds(proto, excluded: set[int]) -> list[dict]:
    rng = random.Random(SAMPLER_SEED)
    used = set(excluded)
    rows = []
    while len(rows) < N_PAIRED_SEEDS:
        n = rng.randrange(1, proto.LIMIT)
        if n in used:
            continue
        seed = proto.from_number(n)
        if proto.to_number(seed) != n:
            raise Refuse("seed protocol roundtrip failed")
        used.add(n)
        rows.append({"id": f"gate_{len(rows)}", "seed": seed, "numeric_seed": n, "role": "gate", "split": "gate"})
    return rows


def snapshot_protected(repo: Path) -> dict:
    rows = {}
    for rel in PROTECTED_RELATIVE:
        path = repo / rel
        rows[rel] = {"exists": path.is_file(), "sha256": sha256(path) if path.is_file() else None}
        if not rows[rel]["exists"]:
            raise Refuse(f"gate input missing: {rel}")
    return rows


def check(repo: Path) -> dict:
    if not (repo / STUDENT_REL).is_file():
        raise Refuse("v3 student missing; the gate evaluates the v3 wide student")
    proto, excl = build_exclusions(repo)
    seeds = draw_seeds(proto, excl["union"])
    overlap = {r["numeric_seed"] for r in seeds} & excl["union"]
    if overlap:
        raise Refuse("gate panel collided with the exclusion union")
    for rel in ("STOP", "eval/STOP", "eval/stratsearch/STOP"):
        if (repo / rel).exists():
            raise Refuse(f"STOP marker present: {rel}")
    out = repo / "eval" / "stratsearch" / OUT_NAME
    return {
        "status": "CHECKED_NOT_STARTED",
        "hkt": now(),
        "output_dir": str(out),
        "output_exists": out.exists(),
        "n_paired_seeds": N_PAIRED_SEEDS,
        "sampler_seed": SAMPLER_SEED,
        "panel_first_seeds": [r["seed"] for r in seeds[:4]],
        "exclusion_union_count": excl["union_count"],
        "student": str((repo / STUDENT_REL).resolve()),
        "student_sha256": sha256(repo / STUDENT_REL),
        "mixed_dll_sha256": sha256(repo / MIXED_DLL_REL),
        "protected": snapshot_protected(repo),
        "decision_rule": ("signal iff b>c and two-sided exact McNemar p<0.05 on discordant pairs; "
                          "b=mixed-only wins, c=official-only wins; errors excluded from pairs, "
                          "counted separately; neutral/negative is a valid result; panel never re-rolled"),
        "alpha": 0.05,
        "workers": WORKERS,
        "budget_seconds": GATE_BUDGET_SECONDS,
    }


def run_gate(repo: Path) -> dict:
    from evaluate_online import official_play_cmd  # proven builder from pack_v2

    out = repo / "eval" / "stratsearch" / OUT_NAME
    rel = Path(os.path.relpath(out, repo)).as_posix()
    for prefix in FORBIDDEN_WRITE_PREFIXES:
        if rel.startswith(prefix):
            raise Refuse(f"refusing output under {prefix}")
    if out.exists():
        raise Refuse(f"{out} already exists; refusing to overwrite")
    protected = snapshot_protected(repo)
    proto, excl = build_exclusions(repo)
    seeds = draw_seeds(proto, excl["union"])
    dotnet = shutil_which_dotnet()
    official_model = repo / OFFICIAL_WEIGHTS_REL
    student = repo / STUDENT_REL
    official_sim = repo / OFFICIAL_PLAY_DLL_REL
    mixed_sim = repo / MIXED_DLL_REL
    gamebin = repo / "gamebin" / "v0.107.1"
    start = datetime.now(TZ)
    deadline = start.timestamp() + GATE_BUDGET_SECONDS
    cfg = {
        "preregistered_hkt": start.isoformat(),
        "hard_deadline_hkt": (start + timedelta(seconds=GATE_BUDGET_SECONDS)).isoformat(),
        "n_paired_seeds": N_PAIRED_SEEDS,
        "sampler_seed": SAMPLER_SEED,
        "panel": seeds,
        "exclusion_union_count": excl["union_count"],
        "arms": {
            "official": {"sim": str(official_sim.resolve()), "model": str(official_model.resolve()),
                         "policy": "official_play_greedy_all_decisions"},
            "mixed": {"sim": str(mixed_sim.resolve()), "model": str(official_model.resolve()),
                      "student_model": str(student.resolve()),
                      "student_decisions": list(STUDENT_DECISIONS),
                      "policy": "wide student on nine out-of-combat types; combat always official"},
        },
        "hashes": {"official_play_dll": protected[OFFICIAL_PLAY_DLL_REL]["sha256"],
                   "official_weights": protected[OFFICIAL_WEIGHTS_REL]["sha256"],
                   "student": protected[STUDENT_REL]["sha256"],
                   "mixed_dll": protected[MIXED_DLL_REL]["sha256"]},
        "decision_rule": ("signal iff b>c and two-sided exact McNemar p<0.05 on discordant pairs; "
                          "errors excluded from pairs and counted separately; neutral/negative is "
                          "a valid result; this panel is never re-rolled"),
        "alpha": 0.05,
        "search": False,
        "not_a_deployable_winrate": True,
        "smoke_seed_diagnostic_only": SMOKE_SEED,
    }
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", cfg)
    write_json(out / "protected.before.json", protected)
    logf = (out / "driver.log").open("w")

    def log_print(*args):
        line = " ".join(str(a) for a in args)
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    write_json(out / "RUNNING.json", {"driver_pid": os.getpid(), "started_hkt": now(),
                                      "hard_deadline_hkt": cfg["hard_deadline_hkt"],
                                      "mode": "gate_v3"})
    state = {"status": "RUNNING", "success": False}
    panel_seeds = [r["seed"] for r in seeds]

    def handle_signal(*_):
        state["stopped"] = True
        raise RuntimeError("gate interrupted")

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    try:
        log_print("SMOKE", now(), "diagnostic seed", SMOKE_SEED)
        smoke_off = play_one(official_play_cmd(dotnet, official_sim, official_model, "Ironclad", 10, SMOKE_SEED),
                             gamebin, SMOKE_SEED, out / "smoke" / f"official_{SMOKE_SEED}.json", deadline,
                             extra={"arm": "official_smoke"})
        smoke_mix = play_one(mixed_v3_play_cmd(dotnet, mixed_sim, official_model, student, "Ironclad", 10, SMOKE_SEED),
                             gamebin, SMOKE_SEED, out / "smoke" / f"mixed_{SMOKE_SEED}.json", deadline,
                             extra={"arm": "mixed_smoke"})
        for row in (smoke_off, smoke_mix):
            if row.get("error"):
                raise RuntimeError(f"smoke failed: {row['error'][:200]}")
        if smoke_mix.get("student_routed_decisions", 0) < 1:
            raise RuntimeError("mixed smoke routed zero decisions to the student")
        log_print("SMOKE_OK", json.dumps({"official_won": smoke_off.get("won"), "mixed_won": smoke_mix.get("won"),
                                          "student_routed": smoke_mix.get("student_routed_decisions")}))

        def run_arm(label, cmd_for_seed):
            games = out / label / "games"

            def one(seed):
                return play_one(cmd_for_seed(seed), gamebin, seed, games / f"{seed}.json",
                                deadline, extra={"arm": label})

            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                rows = list(pool.map(one, panel_seeds))
            return rows

        log_print("ARM official", now())
        official_rows = run_arm("official", lambda s: official_play_cmd(
            dotnet, official_sim, official_model, "Ironclad", 10, s))
        log_print("ARM mixed", now())
        mixed_rows = run_arm("mixed", lambda s: mixed_v3_play_cmd(
            dotnet, mixed_sim, official_model, student, "Ironclad", 10, s))

        paired = []
        b = c = 0
        for seed, off, mix in zip(panel_seeds, official_rows, mixed_rows):
            ow = None if off.get("error") else bool(off.get("won"))
            mw = None if mix.get("error") else bool(mix.get("won"))
            if ow is True and mw is False:
                c += 1
            elif mw is True and ow is False:
                b += 1
            paired.append({"seed": seed, "official_won": ow, "mixed_won": mw,
                           "official_floor": off.get("floor"), "mixed_floor": mix.get("floor"),
                           "official_error": off.get("error"), "mixed_error": mix.get("error"),
                           "student_routed": mix.get("student_routed_decisions")})
        p_value = mcnemar_exact_two_sided(b, c)
        n_off_err = sum(1 for r in official_rows if r.get("error"))
        n_mix_err = sum(1 for r in mixed_rows if r.get("error"))
        off_wins = sum(1 for r in official_rows if not r.get("error") and r.get("won"))
        mix_wins = sum(1 for r in mixed_rows if not r.get("error") and r.get("won"))
        signal_found = b > c and p_value < 0.05
        summary = {
            "hkt": now(),
            "purpose": "preregistered_paired_gate_v3",
            "n_seeds": len(panel_seeds),
            "official": {"wins": off_wins, "errors": n_off_err,
                         "win_rate_excl_errors": off_wins / max(1, len(panel_seeds) - n_off_err)},
            "mixed": {"wins": mix_wins, "errors": n_mix_err,
                      "win_rate_excl_errors": mix_wins / max(1, len(panel_seeds) - n_mix_err)},
            "discordant": {"b_mixed_only_wins": b, "c_official_only_wins": c},
            "mcnemar_exact_two_sided_p": p_value,
            "alpha": 0.05,
            "decision_rule": cfg["decision_rule"],
            "signal": signal_found,
            "paired": paired,
            "routing_total_student_decisions": sum(r.get("student_routed_decisions") or 0 for r in mixed_rows),
            "search": False,
            "not_a_deployable_winrate": True,
            "never_rerolled": True,
        }
        write_json(out / "summary.json", summary)
        state["success"] = True
        state.update(signal=signal_found, b=b, c=c, p=p_value,
                     official_wins=off_wins, mixed_wins=mix_wins)
        log_print("GATE_RESULT", json.dumps({k: summary[k] for k in
                                             ("official", "mixed", "discordant", "mcnemar_exact_two_sided_p", "signal")}))
        (out / "DONE").write_text(json.dumps({"status": "SUCCEEDED", "hkt": now(),
                                              "signal": signal_found}, indent=2) + "\n")
    except Exception as exc:
        state["error"] = str(exc)
        (out / "FAILED").write_text(json.dumps({"status": "FAILED", "error": str(exc), "hkt": now()}, indent=2) + "\n")
        log_print("FAILED", repr(exc))
        raise
    finally:
        after = {}
        try:
            for rel_ in PROTECTED_RELATIVE:
                path = repo / rel_
                after[rel_] = {"exists": path.is_file(), "sha256": sha256(path) if path.is_file() else None}
            write_json(out / "protected.after.json", {"hkt": now(), "protected_unchanged": after == protected,
                                                      "after": after})
        except Exception:
            pass
        logf.close()
    return state


def shutil_which_dotnet() -> str:
    import shutil
    return shutil.which("dotnet") or os.path.expanduser("~/.dotnet/dotnet")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--start", action="store_true")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(PACK_V2))
    repo = locate_repo(a.repo or None)
    report = check(repo)
    print(json.dumps(report, indent=2), flush=True)
    if a.check:
        return 0
    if report["output_exists"]:
        raise Refuse("output directory already exists; not starting")
    return 0 if run_gate(repo).get("success") else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Refuse as exc:
        print("REFUSE:", exc, file=sys.stderr)
        sys.exit(2)
