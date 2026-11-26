#!/usr/bin/env python3
"""v3 wide-decision collection + pairwise training driver (user-executed on WSL).

Collects branch-terminal labels across nine out-of-combat decision types
(CardReward, Shop, Rest, Event, Map, Treasure, RelicSelect, BundleSelect,
CardSelect) with the isolated wide teacher DLL, then trains the pairwise/
listwise student (zero-safe KL, final-epoch export) from official weights.
Online evaluation is deliberately NOT run here: it belongs to a future
pre-registered paired gate.

New output directory eval/stratsearch/sequential_teacher_train_v3/. Does not
overwrite official or historical binaries, official weights, round-1, v2, or
pairwise_train_v3 outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import signal
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

PACK = Path(__file__).resolve().parent
TZ = timezone(timedelta(hours=8))
PREPARE_SHA256 = "38e6709a1a292a613916eeb46c7f0265abb09c9bcbc85b7b1935bbb188835d26"
RUN_EXPERIMENT_SHA256 = "ef0d3d258be56136826f3b93c1166c6c03625e4219fba9829272de170b4dd7c4"
CANARY_CHECKS_SHA256 = "eb81b19aa5a4031ff0727ca93954f11a7b4995f631b65e159f71217eceaf5019"
ISOLATED_TEACHER_DLL_REL = "binary_teacher_prefix_20261117/Sts2Sim.dll"
HISTORICAL_TEACHER_DLL_REL = "binary_teacher/Sts2Sim.dll"
WIDE_TEACHER_REL = "eval/stratsearch/multidecision_teacher/binary_teacher_wide_20261119/Sts2Sim.dll"
WIDE_TEACHER_META_REL = "eval/stratsearch/multidecision_teacher/binary_teacher_wide_20261119/wide_teacher.meta.json"
OFFICIAL_PLAY_DLL_REL = "sim/bin/Release/net9.0/Sts2Sim.dll"
OFFICIAL_WEIGHTS_REL = "weights/ironclad.bin"
ISOLATED_TEACHER_DLL_SHA256 = "785c6f7b8b2a7e7499c79dcc250d93749f765a4e72b2ce1e7df7e6b02c930155"
HISTORICAL_TEACHER_DLL_SHA256 = "a1d91654f50bd04360816c34e218b17410d27ac6597f7cff05c9b498ce63b069"
OFFICIAL_PLAY_DLL_SHA256 = "f440a0aa2eb93568a6bbc5049deaa2f3c272b408e6d7ab55f2a1c7c5d06c5d63"
WIDE_TEACHER_DECISIONS = ("CardReward", "Shop", "Rest", "Event", "Map",
                          "Treasure", "RelicSelect", "BundleSelect", "CardSelect")
OUT_NAME = "sequential_teacher_train_v3"
PACK_NAME = "sequential_teacher_train_pack_v3"
ROUND1_DIR_REL = "eval/stratsearch/sequential_teacher_train"
V2_DIR_REL = "eval/stratsearch/sequential_teacher_train_v2"
MIXED_PLAY_DIR_REL = "eval/stratsearch/mixed_play_decisions_v3"
TRAIN_WORLDS = 8
CANARY_COUNT = 2
SAMPLER_SEED = 202611190430
# Collection 5h30m (8 worlds, 2 parents; wide worlds may be cut at the deadline
# and stay incomplete — their finished nodes still contribute labels, terminals
# are never imputed). Train 20m from official weights. Slack 20m. No eval slice.
COLLECTION_SECONDS = 5 * 60 * 60 + 30 * 60
TRAIN_SECONDS = 20 * 60
SLACK_SECONDS = 20 * 60
BUDGET_SECONDS = COLLECTION_SECONDS + TRAIN_SECONDS + SLACK_SECONDS
MIN_GROUPS = 80
MAX_PREFIX_ORDINALS = 32
MAX_PROCESS_CALLS_PER_WORLD = 120
ROUND1_EVAL_SEEDS = (
    "V0476TK719", "PKA8KT55XE", "LXMDP7EQ72", "Q722DRVTMU",
    "TVX463JTFW", "4JUKEHA843", "12CRXHFMER", "76Q5LZ3A25",
)
V2_EVAL_SEEDS = (
    "YB723C46DR", "5CNH0GZYP5", "CEN8JVHF78", "CM57JSLS3U",
    "478VAJYVL2", "A1L8XV781U", "4EWT3F9DUE", "QR1YAJATC7",
    "7BUJ101KWG", "W5UXD5ZATS", "AK2ZB21TLH", "S96T000EKZ",
    "M69ZUX2DJR", "2RKCX573V2", "0GCPG5TM61", "8J1JBVRRA9",
)
PROTECTED_RELATIVE = (
    OFFICIAL_PLAY_DLL_REL,
    OFFICIAL_WEIGHTS_REL,
    f"eval/stratsearch/multidecision_teacher/{HISTORICAL_TEACHER_DLL_REL}",
    f"eval/stratsearch/multidecision_teacher/{ISOLATED_TEACHER_DLL_REL}",
    "eval/stratsearch/multidecision_teacher/binary_teacher/Sts2Sim.dll.bak-20261117",
    "eval/stratsearch/sequential_teacher_train/config.json",
    WIDE_TEACHER_REL,
)
FORBIDDEN_WRITE_PREFIXES = (
    "sim/bin/",
    "weights/",
    "eval/stratsearch/multidecision_teacher/binary_teacher/",
    "eval/stratsearch/multidecision_teacher/binary_teacher_prefix_20261117/",
    "eval/stratsearch/sequential_teacher_pilot/",
    "eval/stratsearch/sequential_teacher_train/",
    "eval/stratsearch/sequential_teacher_train_v2/",
    "eval/stratsearch/pairwise_train_v3/",
    "eval/stratsearch/confirm8",
    "eval/stratsearch/critic_intervention/",
)


class Refuse(RuntimeError):
    pass


def now() -> str:
    return datetime.now(TZ).isoformat()


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class OwnedProcs:
    def __init__(self, E):
        self.E = E

    def register(self, proc, rec):
        with self.E.LOCK:
            self.E.PROCS[proc.pid] = proc
            self.E.ACTIVE[str(proc.pid)] = dict(rec, started_hkt=now(), pid=proc.pid)
            self.E.progress()

    def unregister(self, proc):
        with self.E.LOCK:
            self.E.ACTIVE.pop(str(proc.pid), None)
            self.E.PROCS.pop(proc.pid, None)
            self.E.progress()


def phase_deadlines(start: datetime) -> dict:
    overall = start + timedelta(seconds=BUDGET_SECONDS)
    collection = start + timedelta(seconds=COLLECTION_SECONDS)
    train = collection + timedelta(seconds=TRAIN_SECONDS)
    if train + timedelta(seconds=SLACK_SECONDS) != overall:
        raise Refuse("internal budget slices do not sum to the overall cap")
    return {
        "hard_collection_deadline_hkt": collection.isoformat(),
        "hard_train_deadline_hkt": train.isoformat(),
        "hard_overall_deadline_hkt": overall.isoformat(),
        "hard_game_deadline_hkt": collection.isoformat(),
        "collection_seconds": COLLECTION_SECONDS,
        "train_seconds": TRAIN_SECONDS,
        "slack_seconds": SLACK_SECONDS,
        "budget_seconds": BUDGET_SECONDS,
    }


def locate_repo(explicit: str | None = None) -> Path:
    if explicit:
        repo = Path(explicit).resolve()
    else:
        here = PACK
        if here.name == PACK_NAME and here.parents[1].name == "stratsearch" and (here.parents[2] / "sim").is_dir():
            repo = here.parents[2]
        elif (Path.cwd() / "sim" / "Sts2Sim.csproj").is_file():
            repo = Path.cwd().resolve()
        else:
            raise Refuse("pass --repo /path/to/sts2ai (the WSL repo root)")
    if not (repo / "sim" / "Sts2Sim.csproj").is_file() or not (repo / "train" / "sts2ai").is_dir():
        raise Refuse(f"{repo} does not look like the sts2ai repo")
    return repo


def teacher_dir(repo: Path) -> Path:
    return repo / "eval" / "stratsearch" / "multidecision_teacher"


def import_prepare(repo: Path):
    prepare = teacher_dir(repo) / "prepare_sequential_teacher.py"
    if not prepare.is_file():
        raise Refuse("missing eval/stratsearch/multidecision_teacher/prepare_sequential_teacher.py")
    if sha256(prepare) != PREPARE_SHA256:
        raise Refuse(f"prepare_sequential_teacher.py SHA mismatch: {sha256(prepare)}")
    for name, expected in (("run_experiment.py", RUN_EXPERIMENT_SHA256), ("canary_checks.py", CANARY_CHECKS_SHA256)):
        path = teacher_dir(repo) / name
        if not path.is_file() or sha256(path) != expected:
            raise Refuse(f"{name} is missing or does not match the pinned SHA")
    sys.path.insert(0, str(teacher_dir(repo)))
    sys.path.insert(0, str(PACK))
    sys.path.insert(0, str(repo / "train"))
    import prepare_sequential_teacher as prepare_mod
    return prepare_mod


def read_panel_config(repo: Path, rel: str) -> dict:
    path = repo / rel
    if not path.is_file():
        raise Refuse(f"missing {rel}; its canaries+main_worlds(+eval_seeds) must be excluded")
    cfg = json.loads(path.read_text())
    if not isinstance(cfg, dict):
        raise Refuse(f"{rel} is not an object")
    return cfg


def panel_rows(cfg: dict, rel: str) -> list[dict]:
    rows = []
    for key in ("canaries", "main_worlds", "eval_seeds"):
        block = cfg.get(key)
        if isinstance(block, list):
            rows.extend(block)
    if not rows:
        raise Refuse(f"{rel} panel is empty")
    return rows


def add_config_exclusions(repo: Path, proto, excl: dict, rel: str, reason: str, hardcoded_seeds=()) -> dict:
    cfg = read_panel_config(repo, rel)
    union = set(excl["union"])
    sources = list(excl["sources"])
    extra = []
    for row in panel_rows(cfg, rel):
        seed = row.get("seed")
        numeric = row.get("numeric_seed")
        if not isinstance(seed, str) or not isinstance(numeric, int):
            raise Refuse(f"{rel} panel row missing seed/numeric_seed")
        if proto.from_number(numeric) != seed or proto.to_number(seed) != numeric:
            raise Refuse(f"{rel} panel seed failed protocol: {seed}")
        union.add(numeric)
        extra.append({"seed": seed, "numeric_seed": numeric})
    for seed in hardcoded_seeds:
        numeric = proto.to_number(seed)
        if proto.from_number(numeric) != seed:
            raise Refuse(f"hardcoded seed failed protocol: {seed}")
        union.add(numeric)
    cfg_path = repo / rel
    sources.append({
        "path": rel,
        "required": True,
        "count": len(extra),
        "sha256": sha256(cfg_path),
        "reason": reason,
    })
    if hardcoded_seeds:
        sources.append({
            "path": f"hardcoded:{rel}:eval_seeds",
            "required": True,
            "count": len(hardcoded_seeds),
            "sha256": None,
            "reason": "published eval seeds of that round; never reuse, never merge",
        })
    excl = dict(excl)
    excl["union"] = union
    excl["sources"] = sources
    excl["union_count"] = len(union)
    return excl


def snapshot_protected(repo: Path) -> dict:
    rows = {}
    for rel in PROTECTED_RELATIVE:
        path = repo / rel
        rows[rel] = {"exists": path.is_file(), "sha256": sha256(path) if path.is_file() else None}
    expected = {
        OFFICIAL_PLAY_DLL_REL: OFFICIAL_PLAY_DLL_SHA256,
        f"eval/stratsearch/multidecision_teacher/{HISTORICAL_TEACHER_DLL_REL}": HISTORICAL_TEACHER_DLL_SHA256,
        f"eval/stratsearch/multidecision_teacher/{ISOLATED_TEACHER_DLL_REL}": ISOLATED_TEACHER_DLL_SHA256,
    }
    for rel, digest in expected.items():
        if not rows[rel]["exists"] or rows[rel]["sha256"] != digest:
            raise Refuse(f"protected file missing or hash mismatch: {rel}")
    weights = repo / OFFICIAL_WEIGHTS_REL
    if not weights.is_file() or weights.read_bytes()[:8] != b"STS2NET1":
        raise Refuse("missing official STS2NET1 weights/ironclad.bin")
    return rows


def assert_protected_unchanged(repo: Path, snap: dict) -> None:
    for rel, rec in snap.items():
        path = repo / rel
        cur = {"exists": path.is_file(), "sha256": sha256(path) if path.is_file() else None}
        if cur != rec:
            raise Refuse(f"protected file changed during the run: {rel}")


def refuse_forbidden_destination(repo: Path, path: Path) -> None:
    rel = Path(os.path.relpath(path, repo)).as_posix()
    if rel.startswith("../") or path == repo:
        raise Refuse(f"refusing to write outside a new train output dir: {path}")
    for prefix in FORBIDDEN_WRITE_PREFIXES:
        if rel == prefix.rstrip("/") or rel.startswith(prefix):
            raise Refuse(f"refusing to write into protected/old path: {rel}")
    for name in ("STOP", "DONE", "FAILED"):
        if path.name == name and "sequential_teacher_train" not in rel:
            raise Refuse(f"refusing to touch old {name} marker: {rel}")


def draw_panel(proto, excluded: set[int]):
    rng = random.Random(SAMPLER_SEED)
    used = set(excluded)

    def one(kind, idx, role, split):
        while True:
            n = rng.randrange(1, proto.LIMIT)
            if n in used:
                continue
            seed = proto.from_number(n)
            if proto.to_number(seed) != n:
                raise Refuse("seed protocol roundtrip failed")
            used.add(n)
            return {
                "id": f"{kind}_{idx}",
                "seed": seed,
                "numeric_seed": n,
                "k1": 1,
                "k2": 2,
                "role": role,
                "split": split,
                "purpose": "wide_decision_collection_v3",
                "k_policy": "discover actually reached eligible out-of-combat ordinals; do not invent unreached nodes",
            }

    canaries = [one("canary", i, "canary", "canary") for i in range(CANARY_COUNT)]
    worlds = [one("world", i, "train", "train") for i in range(TRAIN_WORLDS)]
    return canaries, worlds


def require_inspected_dlls(teacher_src: dict) -> None:
    dlls = teacher_src.get("dlls") if isinstance(teacher_src, dict) else None
    if not isinstance(dlls, dict):
        raise Refuse("inspect_teacher_sources() did not return dlls{}")
    expected = {
        "isolated": ("isolated_teacher_dll_matches", ISOLATED_TEACHER_DLL_SHA256),
        "historical": ("historical_teacher_dll_unchanged", HISTORICAL_TEACHER_DLL_SHA256),
        "official": ("official_play_dll_unchanged", OFFICIAL_PLAY_DLL_SHA256),
    }
    problems = []
    for role, (flag, digest) in expected.items():
        rec = dlls.get(role) or {}
        if rec.get("matches_expected") is True and teacher_src.get(flag) is True:
            continue
        problems.append({"role": role, "flag": flag, "flag_value": teacher_src.get(flag),
                         "sha256": rec.get("sha256"), "expected": digest})
    if dlls.get("paths_are_distinct") is not True:
        problems.append({"role": "paths", "error": "DLL paths must be distinct"})
    if problems:
        raise Refuse("isolated/historical/official DLL hash check failed: " + json.dumps(problems, indent=2))


def wide_teacher_state(repo: Path) -> dict:
    dll = repo / WIDE_TEACHER_REL
    meta_path = repo / WIDE_TEACHER_META_REL
    if not dll.is_file() or not meta_path.is_file():
        raise Refuse(f"wide teacher DLL missing under {WIDE_TEACHER_REL}; run build_isolated_v3.ensure_wide_teacher_dll(repo)")
    meta = json.loads(meta_path.read_text())
    digest = sha256(dll)
    if meta.get("dll_sha256") != digest:
        raise Refuse("wide teacher DLL does not match its build metadata; rebuild it")
    return {"path": str(dll), "sha256": digest, "meta": meta}


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def start_watchdog(out: Path, parent_pid: int):
    src = PACK / "watchdog.py"
    if not src.is_file():
        src = Path(__file__).resolve().parent / "watchdog.py"
    dest = out / "watchdog.py"
    dest.write_bytes(src.read_bytes())
    log = (out / "watchdog.log").open("w")
    import subprocess
    proc = subprocess.Popen([sys.executable, str(dest), str(parent_pid)], cwd=str(out),
                            stdout=log, stderr=log, start_new_session=True)
    return proc, log


def check(repo: Path) -> dict:
    prepare = import_prepare(repo)
    teacher_src = prepare.inspect_teacher_sources(repo)
    require_inspected_dlls(teacher_src)
    contract = teacher_dir(repo) / "STUDENT_FEATURE_CONTRACT.json"
    if not contract.is_file():
        raise Refuse("missing STUDENT_FEATURE_CONTRACT.json")
    from features import load_contract
    load_contract(contract)
    proto = prepare.load_protocol(repo)
    excl = prepare.load_exclusions(repo, proto)
    excl = add_config_exclusions(repo, proto, excl, ROUND1_DIR_REL + "/config.json",
                                 hardcoded_seeds=ROUND1_EVAL_SEEDS,
                                 reason="round-1 canaries+main_worlds+eval_seeds; read-only")
    excl = add_config_exclusions(repo, proto, excl, V2_DIR_REL + "/config.json",
                                 hardcoded_seeds=V2_EVAL_SEEDS,
                                 reason="v2 canaries+main_worlds+eval_seeds; read-only")
    protected = snapshot_protected(repo)
    wide = wide_teacher_state(repo)
    if not (repo / "gamebin" / "v0.107.1").is_dir():
        raise Refuse("missing gamebin/v0.107.1")
    for rel in ("STOP", "eval/STOP", "eval/stratsearch/STOP"):
        if (repo / rel).exists():
            raise Refuse(f"repository STOP marker present: {rel}")
    out = repo / "eval" / "stratsearch" / OUT_NAME
    return {
        "status": "CHECKED_NOT_STARTED",
        "hkt": now(),
        "repo_root": str(repo),
        "output_dir": str(out),
        "output_exists": out.exists(),
        "teacher_source": teacher_src,
        "wide_teacher": wide,
        "wide_teacher_decisions": list(WIDE_TEACHER_DECISIONS),
        "protected": protected,
        "exclusion_union_count": excl["union_count"],
        "exclusion_honesty": excl["honesty"],
        "round1_panel_excluded": True,
        "v2_panel_excluded": True,
        "v2_eval16_excluded": list(V2_EVAL_SEEDS),
        "planned_train_worlds": TRAIN_WORLDS,
        "canaries_configured": CANARY_COUNT,
        "budget_seconds": BUDGET_SECONDS,
        "collection_seconds": COLLECTION_SECONDS,
        "train_seconds": TRAIN_SECONDS,
        "slack_seconds": SLACK_SECONDS,
        "online_eval": "deferred_to_preregistered_gate",
        "student_controls": list(WIDE_TEACHER_DECISIONS),
        "training": "pairwise_listwise_from_branch_terminals",
        "min_groups_to_train": MIN_GROUPS,
        "merge_with_exp12": False,
        "merge_with_v2": False,
        "not_a_performance_promise": True,
    }


def build_config(repo: Path, canaries, worlds, start: datetime, official_weights_sha: str, wide_sha: str) -> dict:
    phases = phase_deadlines(start)
    return {
        "version": "wide-decision-collection-v3",
        "frozen_hkt": start.isoformat(),
        "budget_start_hkt": start.isoformat(),
        **phases,
        "main_worlds": [{k: w[k] for k in ("id", "seed", "numeric_seed", "k1", "k2", "role", "split")} for w in worlds],
        "canaries": [{k: c[k] for k in ("id", "seed", "numeric_seed", "k1", "k2", "role")} for c in canaries],
        "eval_seeds": [],
        "wide_teacher_decisions": list(WIDE_TEACHER_DECISIONS),
        "max_game_parents": 2,
        "max_process_calls_per_world": MAX_PROCESS_CALLS_PER_WORLD,
        "max_prefix_ordinals": MAX_PREFIX_ORDINALS,
        "per_process_timeout_seconds": 180,
        "total_canary_game_calls_cap": 8,
        "retries": 0,
        "training": True,
        "online_search": False,
        "distribution": False,
        "push": False,
        "merge_with_exp12": False,
        "merge_with_v2": False,
        "min_groups_to_train": MIN_GROUPS,
        "official_weights_rel": OFFICIAL_WEIGHTS_REL,
        "official_weights_sha256": official_weights_sha,
        "wide_teacher_dll": str((repo / WIDE_TEACHER_REL).resolve()),
        "wide_teacher_dll_sha256": wide_sha,
        "isolated_teacher_dll": str((teacher_dir(repo) / ISOLATED_TEACHER_DLL_REL).resolve()),
        "isolated_teacher_dll_sha256": ISOLATED_TEACHER_DLL_SHA256,
        "official_play_dll": str((repo / OFFICIAL_PLAY_DLL_REL).resolve()),
        "official_play_dll_sha256": OFFICIAL_PLAY_DLL_SHA256,
        "mixed_play_dll_for_future_gate": str((repo / MIXED_PLAY_DIR_REL / "Sts2Sim.dll").resolve()),
        "character": "Ironclad",
        "ascension": 10,
        "purpose": "wide_decision_collection_v3",
        "student_controls": list(WIDE_TEACHER_DECISIONS),
        "online_eval": "deferred_to_preregistered_gate",
        "init_from_official_weights": True,
        "not_using_round1_or_v2_students": True,
    }


def run_pipeline(repo: Path) -> dict:
    prepare = import_prepare(repo)
    from canary_checks import guarded_execution
    from features import load_contract
    from pairwise_labels import groups_without_tensors, harvest_groups
    from train_pairwise import train_pairwise

    out = repo / "eval" / "stratsearch" / OUT_NAME
    refuse_forbidden_destination(repo, out)
    if out.exists():
        raise Refuse(f"{out} already exists; refusing to overwrite")
    protected = snapshot_protected(repo)
    wide = wide_teacher_state(repo)
    proto = prepare.load_protocol(repo)
    excl = prepare.load_exclusions(repo, proto)
    excl = add_config_exclusions(repo, proto, excl, ROUND1_DIR_REL + "/config.json",
                                 hardcoded_seeds=ROUND1_EVAL_SEEDS,
                                 reason="round-1 canaries+main_worlds+eval_seeds; read-only")
    excl = add_config_exclusions(repo, proto, excl, V2_DIR_REL + "/config.json",
                                 hardcoded_seeds=V2_EVAL_SEEDS,
                                 reason="v2 canaries+main_worlds+eval_seeds; read-only")
    canaries, worlds = draw_panel(proto, excl["union"])
    overlap = {r["numeric_seed"] for r in canaries + worlds} & excl["union"]
    if overlap:
        raise Refuse("sampled panel collided with the exclusion union")
    start = datetime.now(TZ)
    cfg = build_config(repo, canaries, worlds, start, protected[OFFICIAL_WEIGHTS_REL]["sha256"], wide["sha256"])
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", cfg)
    write_json(out / "protected.before.json", protected)
    write_json(out / "exclusions.json", {k: excl[k] for k in ("union_count", "sources", "honesty") if k in excl})
    shutil.copyfile(teacher_dir(repo) / "STUDENT_FEATURE_CONTRACT.json", out / "STUDENT_FEATURE_CONTRACT.json")
    shutil.copyfile(teacher_dir(repo) / "canary_checks.py", out / "canary_checks.py")
    load_contract(out / "STUDENT_FEATURE_CONTRACT.json")

    import importlib.util
    spec = importlib.util.spec_from_file_location("run_experiment", teacher_dir(repo) / "run_experiment.py")
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    E.D = out
    E.R = repo
    E.C = cfg
    E.END = datetime.fromisoformat(cfg["hard_collection_deadline_hkt"]).timestamp()
    E.TRAIN_END = datetime.fromisoformat(cfg["hard_train_deadline_hkt"]).timestamp()
    E.OVERALL_END = datetime.fromisoformat(cfg["hard_overall_deadline_hkt"]).timestamp()
    E.DLL = repo / WIDE_TEACHER_REL
    E.OLD = repo / OFFICIAL_PLAY_DLL_REL
    E.MODEL = repo / OFFICIAL_WEIGHTS_REL
    E.DOT = shutil.which("dotnet") or os.path.expanduser("~/.dotnet/dotnet")
    E.ACTIVE = {}
    E.CALLS = {}
    E.RESULTS = []
    E.WORLDS = {}
    E.STOP = False
    E.START = time.time()
    E.PROCS = {}
    owned = OwnedProcs(E)

    def summarize():
        with E.LOCK:
            write_json(out / "COLLECTION_STATUS.json", {"hkt": now(), "worlds": E.WORLDS, "calls": E.CALLS})

    E.summarize = summarize

    logf = (out / "driver.log").open("w")
    stdout, stderr = sys.stdout, sys.stderr

    class TeeBoth:
        def __init__(self, real, log):
            self.real, self.log = real, log

        def write(self, data):
            self.real.write(data)
            self.log.write(data)
            self.log.flush()
            return len(data)

        def flush(self):
            self.real.flush()
            self.log.flush()

        def fileno(self):
            return self.real.fileno()

    sys.stdout = TeeBoth(stdout, logf)
    sys.stderr = TeeBoth(stderr, logf)
    watchdog_proc = watchdog_log = None
    lock = (out / "DRIVER.lock").open("w")
    import fcntl
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    write_json(out / "RUNNING.json", {
        "driver_pid": os.getpid(),
        "started_hkt": now(),
        "absolute_deadline": cfg["hard_overall_deadline_hkt"],
        "collection_deadline": cfg["hard_collection_deadline_hkt"],
        "train_deadline": cfg["hard_train_deadline_hkt"],
        "mode": "wide_decision_collection_v3",
        "teacher_dll": str(E.DLL),
        "teacher_dll_sha256": wide["sha256"],
        "online_eval": "deferred_to_preregistered_gate",
    })
    watchdog_proc, watchdog_log = start_watchdog(out, os.getpid())
    state = {"status": "RUNNING", "success": False, "canary_passed": False, "trained": False}

    def handle_signal(*_):
        E.STOP = True
        try:
            E.kill_owned()
        finally:
            raise RuntimeError("driver interrupted by SIGTERM/SIGINT; owned game groups stopped")

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    def finalize_protected():
        rec = {"hkt": now()}
        try:
            assert_protected_unchanged(repo, protected)
            rec["protected_unchanged"] = True
            rec["after"] = snapshot_protected(repo)
            write_json(out / "protected.after.json", rec)
            state["protected_unchanged"] = True
        except Exception as exc:
            rec["protected_unchanged"] = False
            rec["error"] = str(exc)
            write_json(out / "protected.after.json", rec)
            state["protected_unchanged"] = False
            raise

    def body():
        canary = E.canary()
        state.update(canary_passed=True, canary_id=canary.get("canary"),
                     canary_validation_scope=canary.get("validation_scope"))
        print("MAIN_START", now(), "collection_deadline", cfg["hard_collection_deadline_hkt"], flush=True)
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=cfg["max_game_parents"]) as pool:
            futures = [pool.submit(prepare.study_world, E, row) for row in cfg["main_worlds"]]
            for fut in concurrent.futures.as_completed(futures):
                fut.result()
        harvested = harvest_groups(out)
        write_json(out / "labels_pairwise.json", groups_without_tensors(harvested))
        print(json.dumps({"collection": {"n_groups": harvested["n_groups"],
                                         "n_outcome_pairs": harvested["n_outcome_pairs"],
                                         "n_worlds": harvested["n_worlds"],
                                         "n_complete_worlds": sum(1 for w in harvested["worlds"] if w["complete"])}}), flush=True)
        if harvested["n_groups"] < MIN_GROUPS:
            raise RuntimeError(f"only {harvested['n_groups']} groups (< {MIN_GROUPS}); no training")
        if time.time() >= E.TRAIN_END:
            raise TimeoutError("train reserved window already expired after collection")
        train_dir = out / "student"
        refuse_forbidden_destination(repo, train_dir)
        report = train_pairwise(harvested["groups"], E.MODEL, train_dir, deadline=E.TRAIN_END)
        state["trained"] = True
        summary = {
            "hkt": now(),
            "purpose": "wide_decision_collection_v3",
            "canary_passed": True,
            "collection": {"n_groups": harvested["n_groups"],
                           "n_outcome_pairs": harvested["n_outcome_pairs"],
                           "n_worlds": harvested["n_worlds"],
                           "n_complete_worlds": sum(1 for w in harvested["worlds"] if w["complete"]),
                           "worlds": harvested["worlds"]},
            "train": {k: report[k] for k in report if k != "history"},
            "online_eval": "deferred_to_preregistered_gate",
            "student_controls": list(WIDE_TEACHER_DECISIONS),
            "init_from_official_weights": True,
            "not_using_round1_or_v2_students": True,
            "merge_with_exp12": False,
            "merge_with_v2": False,
            "not_a_deployable_winrate": True,
            "not_a_performance_promise": True,
            "ended_by_absolute_budget": time.time() >= E.OVERALL_END,
        }
        write_json(out / "summary.json", summary)
        state["completed_worlds"] = sum(1 for w in harvested["worlds"] if w["complete"])

    def emit(name, value):
        value.update(hkt=now(), worlds=E.WORLDS,
                     ended_by_absolute_budget=time.time() >= E.OVERALL_END,
                     trained=state.get("trained"),
                     protected_unchanged=state.get("protected_unchanged"),
                     purpose="wide_decision_collection_v3")
        write_json(out / name, value)
        if name != "EXIT_STATUS.json":
            print(name, now(), flush=True)

    try:
        guarded_execution(
            body,
            [("kill_owned", E.kill_owned),
             ("progress", E.progress),
             ("protected", finalize_protected)],
            emit,
            state,
        )
    finally:
        sys.stdout = stdout
        sys.stderr = stderr
        try:
            logf.flush()
            logf.close()
        except Exception:
            pass
        if watchdog_log is not None:
            try:
                watchdog_log.flush()
            except Exception:
                pass
    return state


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="", help="sts2ai repo root in WSL")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="read-only preflight (reuses built DLLs), do not start")
    g.add_argument("--start", action="store_true", help="start the wide collection + training run once")
    a = ap.parse_args(argv)
    repo = locate_repo(a.repo or None)
    report = check(repo)
    print(json.dumps(report, indent=2), flush=True)
    if a.check:
        return 0
    if report["output_exists"]:
        raise Refuse("output directory already exists; not starting")
    return 0 if run_pipeline(repo).get("success") else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Refuse as exc:
        print("REFUSE:", exc, file=sys.stderr)
        sys.exit(2)
