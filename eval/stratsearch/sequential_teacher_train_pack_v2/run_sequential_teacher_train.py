#!/usr/bin/env python3
"""v2 sequential-teacher CardReward training pack (user-executed on WSL).

Expands independent teacher labels. The student is trained from official
weights/ironclad.bin (not the first-round student.bin). Online evaluation uses
an isolated mixed-play DLL: CardReward is the student, every other decision is
the frozen official policy. Search stays off.

New output directory eval/stratsearch/sequential_teacher_train_v2/. Does not
overwrite official or historical binaries, official weights, STOP files, old
reports, or the first-round sequential_teacher_train/ directory.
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
OFFICIAL_PLAY_DLL_REL = "sim/bin/Release/net9.0/Sts2Sim.dll"
OFFICIAL_WEIGHTS_REL = "weights/ironclad.bin"
ISOLATED_TEACHER_DLL_SHA256 = "785c6f7b8b2a7e7499c79dcc250d93749f765a4e72b2ce1e7df7e6b02c930155"
HISTORICAL_TEACHER_DLL_SHA256 = "a1d91654f50bd04360816c34e218b17410d27ac6597f7cff05c9b498ce63b069"
OFFICIAL_PLAY_DLL_SHA256 = "f440a0aa2eb93568a6bbc5049deaa2f3c272b408e6d7ab55f2a1c7c5d06c5d63"
OUT_NAME = "sequential_teacher_train_v2"
PACK_NAME = "sequential_teacher_train_pack_v2"
ROUND1_DIR_REL = "eval/stratsearch/sequential_teacher_train"
MIXED_PLAY_DIR_REL = "eval/stratsearch/mixed_play_cardreward_v2"
TRAIN_WORLDS = 8
CANARY_COUNT = 2
EVAL_SEEDS = 16
SAMPLER_SEED = 202611181945
# Independent overnight cap. 8 worlds, 2 parents, K≈21 ≈ 4 waves × ~70 min
# plus two canaries and a high-K buffer = 5h30m collection. Train 20m from
# official weights. Eval 70m for 16 seeds × 2 arms (official DLL vs isolated
# mixed-play DLL). Slack 20m. Slices cannot eat each other.
COLLECTION_SECONDS = 5 * 60 * 60 + 30 * 60
TRAIN_SECONDS = 20 * 60
EVAL_SECONDS = 70 * 60
SLACK_SECONDS = 20 * 60
BUDGET_SECONDS = COLLECTION_SECONDS + TRAIN_SECONDS + EVAL_SECONDS + SLACK_SECONDS
MIN_EXAMPLES = 80
MAX_PREFIX_ORDINALS = 32
MAX_PROCESS_CALLS_PER_WORLD = 120
DIAGNOSTIC_SEQUENTIAL_PANEL = (
    ("5YWR1B6J6Y", 1954613723229685),
    ("SCHU43LUL6", 401519527361270),
    ("1N2TEDZDL3", 218601248928397),
    ("P765WUKJ20", 4547671881957),
)
ROUND1_EVAL_SEEDS = (
    "V0476TK719",
    "PKA8KT55XE",
    "LXMDP7EQ72",
    "Q722DRVTMU",
    "TVX463JTFW",
    "4JUKEHA843",
    "12CRXHFMER",
    "76Q5LZ3A25",
)
PROTECTED_RELATIVE = (
    OFFICIAL_PLAY_DLL_REL,
    OFFICIAL_WEIGHTS_REL,
    f"eval/stratsearch/multidecision_teacher/{HISTORICAL_TEACHER_DLL_REL}",
    f"eval/stratsearch/multidecision_teacher/{ISOLATED_TEACHER_DLL_REL}",
    "eval/stratsearch/multidecision_teacher/binary_teacher/Sts2Sim.dll.bak-20261117",
    "eval/stratsearch/sequential_teacher_train/config.json",
)
FORBIDDEN_WRITE_PREFIXES = (
    "sim/bin/",
    "weights/",
    "eval/stratsearch/multidecision_teacher/binary_teacher/",
    "eval/stratsearch/multidecision_teacher/binary_teacher_prefix_20261117/",
    "eval/stratsearch/sequential_teacher_pilot/",
    "eval/stratsearch/sequential_teacher_train/",
    "eval/stratsearch/confirm8",
    "eval/stratsearch/critic_intervention/",
)


class Refuse(RuntimeError):
    pass


def now() -> str:
    return datetime.now(TZ).isoformat()


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Tee:
    """Write every print to the console and to driver.log."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()
        return len(data)

    def flush(self):
        for s in self.streams:
            s.flush()

    def fileno(self):
        return self.streams[0].fileno()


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
    ev = train + timedelta(seconds=EVAL_SECONDS)
    if ev + timedelta(seconds=SLACK_SECONDS) != overall:
        raise Refuse("internal budget slices do not sum to the overall cap")
    return {
        "hard_collection_deadline_hkt": collection.isoformat(),
        "hard_train_deadline_hkt": train.isoformat(),
        "hard_eval_deadline_hkt": ev.isoformat(),
        "hard_overall_deadline_hkt": overall.isoformat(),
        "hard_game_deadline_hkt": collection.isoformat(),
        "collection_seconds": COLLECTION_SECONDS,
        "train_seconds": TRAIN_SECONDS,
        "eval_seconds": EVAL_SECONDS,
        "slack_seconds": SLACK_SECONDS,
        "budget_seconds": BUDGET_SECONDS,
    }


def start_watchdog(out: Path, parent_pid: int):
    src = Path(__file__).resolve().parent / "watchdog.py"
    dest = out / "watchdog.py"
    dest.write_bytes(src.read_bytes())
    log = (out / "watchdog.log").open("w")
    import subprocess
    proc = subprocess.Popen([sys.executable, str(dest), str(parent_pid)], cwd=str(out),
                            stdout=log, stderr=log, start_new_session=True)
    return proc, log


def install_stdio_tee(logf):
    stdout, stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(stdout, logf)
    sys.stderr = Tee(stderr, logf)
    return stdout, stderr


def restore_stdio(pair, logf):
    stdout, stderr = pair
    sys.stdout = stdout
    sys.stderr = stderr
    try:
        logf.flush()
        logf.close()
    except Exception:
        pass


def finalize_protected(repo: Path, snap: dict, out: Path, state: dict) -> None:
    rec = {"hkt": now()}
    try:
        assert_protected_unchanged(repo, snap)
        rec["protected_unchanged"] = True
        rec["after"] = snapshot_protected(repo)
        write_json(out / "protected.after.json", rec)
        state["protected_unchanged"] = True
    except Exception as exc:
        rec["protected_unchanged"] = False
        rec["error_type"] = type(exc).__name__
        rec["error"] = str(exc)
        rec["after"] = {}
        for rel in snap:
            path = repo / rel
            rec["after"][rel] = {"exists": path.is_file(), "sha256": sha256(path) if path.is_file() else None}
        write_json(out / "protected.after.json", rec)
        state["protected_unchanged"] = False
        state["protected_check"] = rec
        raise


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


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


def require_gamebin(repo: Path) -> Path:
    path = repo / "gamebin" / "v0.107.1"
    if not path.is_dir():
        raise Refuse("missing local gamebin/v0.107.1 (required for official play; this pack does not ship the game)")
    return path


def teacher_dir(repo: Path) -> Path:
    return repo / "eval" / "stratsearch" / "multidecision_teacher"


def import_prepare(repo: Path):
    prepare = teacher_dir(repo) / "prepare_sequential_teacher.py"
    if not prepare.is_file():
        raise Refuse("missing eval/stratsearch/multidecision_teacher/prepare_sequential_teacher.py")
    digest = sha256(prepare)
    if digest != PREPARE_SHA256:
        raise Refuse(f"prepare_sequential_teacher.py SHA mismatch: {digest}")
    for name, expected in (("run_experiment.py", RUN_EXPERIMENT_SHA256), ("canary_checks.py", CANARY_CHECKS_SHA256)):
        path = teacher_dir(repo) / name
        if not path.is_file() or sha256(path) != expected:
            raise Refuse(f"{name} is missing or does not match the pinned SHA")
    sys.path.insert(0, str(teacher_dir(repo)))
    sys.path.insert(0, str(PACK))
    sys.path.insert(0, str(repo / "train"))
    import prepare_sequential_teacher as prepare_mod
    return prepare_mod



def read_round1_config(repo: Path) -> dict:
    path = repo / ROUND1_DIR_REL / "config.json"
    if not path.is_file():
        raise Refuse(
            "missing first-round eval/stratsearch/sequential_teacher_train/config.json; "
            "v2 must read canaries+main_worlds+eval_seeds from that file and exclude them. "
            "The first-round directory is read-only and will not be overwritten."
        )
    cfg = json.loads(path.read_text())
    if not isinstance(cfg, dict):
        raise Refuse("first-round config.json is not an object")
    return cfg


def round1_panel_rows(cfg: dict) -> list[dict]:
    rows = []
    for key in ("canaries", "main_worlds", "eval_seeds"):
        block = cfg.get(key)
        if not isinstance(block, list):
            raise Refuse(f"first-round config.json missing list {key}")
        rows.extend(block)
    if not rows:
        raise Refuse("first-round config.json panel is empty")
    return rows


def add_round1_exclusions(repo: Path, proto, excl: dict) -> dict:
    cfg = read_round1_config(repo)
    union = set(excl["union"])
    sources = list(excl["sources"])
    extra = []
    for row in round1_panel_rows(cfg):
        seed = row.get("seed")
        numeric = row.get("numeric_seed")
        if not isinstance(seed, str) or not isinstance(numeric, int):
            raise Refuse("first-round panel row missing seed/numeric_seed")
        if proto.from_number(numeric) != seed or proto.to_number(seed) != numeric:
            raise Refuse("first-round panel seed failed protocol: " + seed)
        union.add(numeric)
        extra.append({"seed": seed, "numeric_seed": numeric})
    # Belt and suspenders: the published first-round eval eight are always excluded.
    for seed in ROUND1_EVAL_SEEDS:
        numeric = proto.to_number(seed)
        if proto.from_number(numeric) != seed:
            raise Refuse("hardcoded first-round eval seed failed protocol: " + seed)
        union.add(numeric)
    cfg_path = repo / ROUND1_DIR_REL / "config.json"
    sources.append({
        "path": str(cfg_path.relative_to(repo)),
        "required": True,
        "count": len(extra),
        "sha256": sha256(cfg_path),
        "reason": "first-round sequential_teacher_train canaries+main_worlds+eval_seeds; read-only",
    })
    sources.append({
        "path": "hardcoded:sequential_teacher_train_round1_eval8",
        "required": True,
        "count": len(ROUND1_EVAL_SEEDS),
        "sha256": None,
        "reason": "first-round eight official-play eval seeds; never reuse, never merge",
    })
    excl = dict(excl)
    excl["union"] = union
    excl["sources"] = sources
    excl["union_count"] = len(union)
    excl["round1_config_sha256"] = sha256(cfg_path)
    excl["round1_panel"] = extra
    return excl


def add_train_exclusions(repo: Path, proto, excl: dict) -> dict:
    union = set(excl["union"])
    sources = list(excl["sources"])
    for seed, numeric in DIAGNOSTIC_SEQUENTIAL_PANEL:
        if proto.from_number(numeric) != seed or proto.to_number(seed) != numeric:
            raise Refuse("diagnostic sequential panel failed protocol: " + seed)
        union.add(numeric)
    sources.append({
        "path": "hardcoded:sequential_teacher_pilot_20261117_diagnostic_panel",
        "required": True,
        "count": len(DIAGNOSTIC_SEQUENTIAL_PANEL),
        "sha256": None,
        "reason": "expired diagnostic pilot canary+world seeds; not train, not eval",
    })
    pilot_cfg = repo / "eval/stratsearch/sequential_teacher_pilot/config.json"
    if pilot_cfg.is_file():
        cfg = json.loads(pilot_cfg.read_text())
        extra = []
        for key in ("canaries", "main_worlds"):
            for row in cfg.get(key) or []:
                extra.append(int(row["numeric_seed"]))
        union.update(extra)
        sources.append({"path": str(pilot_cfg.relative_to(repo)), "required": False, "count": len(extra),
                        "sha256": sha256(pilot_cfg), "reason": "existing diagnostic pilot config seeds"})
    excl = dict(excl)
    excl["union"] = union
    excl["sources"] = sources
    excl["union_count"] = len(union)
    return excl


def snapshot_protected(repo: Path) -> dict:
    rows = {}
    for rel in PROTECTED_RELATIVE:
        path = repo / rel
        if path.is_file():
            rows[rel] = {"exists": True, "sha256": sha256(path)}
        else:
            rows[rel] = {"exists": False, "sha256": None}
    expected = {
        OFFICIAL_PLAY_DLL_REL: OFFICIAL_PLAY_DLL_SHA256,
        f"eval/stratsearch/multidecision_teacher/{HISTORICAL_TEACHER_DLL_REL}": HISTORICAL_TEACHER_DLL_SHA256,
        f"eval/stratsearch/multidecision_teacher/{ISOLATED_TEACHER_DLL_REL}": ISOLATED_TEACHER_DLL_SHA256,
    }
    for rel, digest in expected.items():
        if not rows[rel]["exists"] or rows[rel]["sha256"] != digest:
            raise Refuse(
                "protected file missing or hash mismatch: "
                + json.dumps({"path": str(repo / rel), "exists": rows[rel]["exists"],
                              "sha256": rows[rel]["sha256"], "expected": digest}, indent=2)
            )
    weights = repo / OFFICIAL_WEIGHTS_REL
    if not weights.is_file():
        raise Refuse("missing official weights/ironclad.bin (not packaged; must already exist locally)")
    if weights.read_bytes()[:8] != b"STS2NET1":
        raise Refuse("weights/ironclad.bin is not an STS2NET1 official weight file")
    return rows


def assert_protected_unchanged(repo: Path, snap: dict) -> None:
    now_snap = {}
    for rel in snap:
        path = repo / rel
        now_snap[rel] = {"exists": path.is_file(), "sha256": sha256(path) if path.is_file() else None}
        if now_snap[rel] != snap[rel]:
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
                "purpose": "sequential_teacher_supervised_train_v2",
                "k_policy": "discover actually reached CardReward ordinals; do not invent unreached nodes",
            }

    canaries = [one("canary", i, "canary", "canary") for i in range(CANARY_COUNT)]
    worlds = [one("world", i, "train", "train") for i in range(TRAIN_WORLDS)]
    ev = [one("eval", i, "eval", "eval") for i in range(EVAL_SEEDS)]
    return canaries, worlds, ev



def require_inspected_dlls(teacher_src: dict) -> None:
    """Consume the real prepare.inspect_teacher_sources() schema. Do not use verify_sources()."""
    dlls = teacher_src.get("dlls") if isinstance(teacher_src, dict) else None
    if not isinstance(dlls, dict):
        raise Refuse("inspect_teacher_sources() did not return dlls{}; cannot verify isolated/historical/official hashes")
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
        problems.append({
            "role": role,
            "flag": flag,
            "flag_value": teacher_src.get(flag),
            "path": rec.get("path"),
            "exists": rec.get("exists"),
            "sha256": rec.get("sha256"),
            "expected": digest,
            "matches_expected": rec.get("matches_expected"),
        })
    if dlls.get("paths_are_distinct") is not True:
        problems.append({
            "role": "paths",
            "paths_are_distinct": dlls.get("paths_are_distinct"),
            "error": "isolated, historical, and official DLL paths must be distinct files",
        })
    if problems:
        raise Refuse("isolated/historical/official DLL hash check failed: " + json.dumps(problems, indent=2))


def check(repo: Path) -> dict:
    prepare = import_prepare(repo)
    teacher = teacher_dir(repo)
    # verify_sources() returns {contract_keys, protected_ok, isolated_teacher_dll_sha256}
    # and does not carry the match flags. Those flags live on inspect_teacher_sources().
    teacher_src = prepare.inspect_teacher_sources(repo)
    require_inspected_dlls(teacher_src)
    contract = teacher / "STUDENT_FEATURE_CONTRACT.json"
    if not contract.is_file():
        raise Refuse("missing STUDENT_FEATURE_CONTRACT.json next to the teacher driver")
    from features import load_contract
    load_contract(contract)
    proto = prepare.load_protocol(repo)
    excl = add_round1_exclusions(repo, proto, add_train_exclusions(repo, proto, prepare.load_exclusions(repo, proto)))
    protected = snapshot_protected(repo)
    require_gamebin(repo)
    for rel in ("STOP", "eval/STOP", "eval/stratsearch/STOP"):
        if (repo / rel).exists():
            raise Refuse(f"repository STOP marker present: {rel}")
    # Isolated mixed-play build writes only under mixed_play_cardreward_v2/, never official sim/bin.
    from build_isolated_mixed_play import BuildRefuse, ensure_mixed_play_dll, missing_build_inputs
    try:
        mixed_meta = ensure_mixed_play_dll(repo)
    except BuildRefuse as exc:
        missing = missing_build_inputs(repo)
        raise Refuse(f"{exc}\nmissing_build_inputs={json.dumps(missing, indent=2)}") from exc
    out = repo / "eval" / "stratsearch" / OUT_NAME
    report = {
        "status": "CHECKED_NOT_STARTED",
        "hkt": now(),
        "repo_root": str(repo),
        "output_dir": str(out),
        "output_exists": out.exists(),
        "prepare_sha256": PREPARE_SHA256,
        "teacher_source": teacher_src,
        "contract_keys": list(__import__("features").CONTRACT_KEYS),
        "protected": protected,
        "official_weights_sha256": protected[OFFICIAL_WEIGHTS_REL]["sha256"],
        "exclusion_union_count": excl["union_count"],
        "exclusion_honesty": excl["honesty"],
        "diagnostic_pilot_seeds_excluded": True,
        "confirm8_excluded": True,
        "round1_panel_excluded": True,
        "round1_eval8_excluded": list(ROUND1_EVAL_SEEDS),
        "round1_config_sha256": excl.get("round1_config_sha256"),
        "round1_directory_readonly": True,
        "mixed_play": mixed_meta,
        "init_from_official_weights": True,
        "not_using_round1_student_bin": True,
        "planned_train_worlds": TRAIN_WORLDS,
        "planned_eval_seeds": EVAL_SEEDS,
        "canaries_configured": CANARY_COUNT,
        "budget_seconds": BUDGET_SECONDS,
        "collection_seconds": COLLECTION_SECONDS,
        "train_seconds": TRAIN_SECONDS,
        "eval_seconds": EVAL_SECONDS,
        "slack_seconds": SLACK_SECONDS,
        "budget_reason": (
            "Independent 7h20m overnight cap, not an extension of the expired first-round or diagnostic budgets. "
            "Collection is reserved 5h30m (eight worlds, two parents, four ~70min waves at K≈21, plus canaries "
            "and high-K buffer). Train is reserved 20m from official weights. Mixed official-play eval is reserved "
            "70m for 16 seeds × 2 arms. Slack is 20m. Collection cannot consume later reserves."
        ),
        "first_round_scope": (
            "v2 expands labels to eight new train worlds and evaluates 16 new held-out seeds with mixed "
            "CardReward-student / official-elsewhere play. It does not deploy the first-round student.bin, "
            "does not promise a win-rate jump, and does not merge n=16 with the first-round eight or confirm8."
        ),
        "min_examples_to_train": MIN_EXAMPLES,
        "training": True,
        "online_search": False,
        "online_eval": "official_play_vs_mixed_cardreward_same_seed",
        "student_controls": "CardReward only",
        "not_a_new_diagnostic_pilot": True,
        "not_a_performance_promise": True,
        "independent_new_budget": True,
        "merge_with_exp12": False,
        "merge_with_teacher_pilot": False,
    }
    return report


def build_config(repo: Path, canaries, worlds, evals, start: datetime, official_weights_sha: str) -> dict:
    phases = phase_deadlines(start)
    teacher = teacher_dir(repo)
    return {
        "version": "sequential-teacher-supervised-train-v1",
        "frozen_hkt": start.isoformat(),
        "budget_start_hkt": start.isoformat(),
        **phases,
        "main_worlds": [{k: w[k] for k in ("id", "seed", "numeric_seed", "k1", "k2", "role", "split")} for w in worlds],
        "canaries": [{k: c[k] for k in ("id", "seed", "numeric_seed", "k1", "k2", "role")} for c in canaries],
        "eval_seeds": [{k: e[k] for k in ("id", "seed", "numeric_seed", "role", "split")} for e in evals],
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
        "merge_with_teacher_pilot": False,
        "min_examples_to_train": MIN_EXAMPLES,
        "official_weights_rel": OFFICIAL_WEIGHTS_REL,
        "official_weights_sha256": official_weights_sha,
        "isolated_teacher_dll": str((teacher / ISOLATED_TEACHER_DLL_REL).resolve()),
        "official_play_dll": str((repo / OFFICIAL_PLAY_DLL_REL).resolve()),
        "mixed_play_dll": str((repo / MIXED_PLAY_DIR_REL / "Sts2Sim.dll").resolve()),
        "isolated_teacher_dll_sha256": ISOLATED_TEACHER_DLL_SHA256,
        "official_play_dll_sha256": OFFICIAL_PLAY_DLL_SHA256,
        "character": "Ironclad",
        "ascension": 10,
        "purpose": "sequential_teacher_supervised_train_v2",
        "student_controls": "CardReward only",
        "init_from_official_weights": True,
        "not_using_round1_student_bin": True,
        "first_round_scope": "expanded labels; mixed CardReward-student eval; no performance jump is promised",
    }


def run_pipeline(repo: Path) -> dict:
    prepare = import_prepare(repo)
    from canary_checks import guarded_execution
    from features import load_contract
    from labels import examples_without_tensors, harvest_output
    from train_cardreward import train_student
    from evaluate_online import evaluate_models

    teacher = teacher_dir(repo)
    out = repo / "eval" / "stratsearch" / OUT_NAME
    refuse_forbidden_destination(repo, out)
    if out.exists():
        raise Refuse(f"{out} already exists; refusing to overwrite. Use the existing run or a new directory name.")
    protected = snapshot_protected(repo)
    proto = prepare.load_protocol(repo)
    excl = add_round1_exclusions(repo, proto, add_train_exclusions(repo, proto, prepare.load_exclusions(repo, proto)))
    canaries, worlds, ev = draw_panel(proto, excl["union"])
    overlap = {r["numeric_seed"] for r in canaries + worlds + ev} & set(excl["union"])
    if overlap:
        raise Refuse("sampled panel collided with the exclusion union")
    start = datetime.now(TZ)
    cfg = build_config(repo, canaries, worlds, ev, start, protected[OFFICIAL_WEIGHTS_REL]["sha256"])
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", cfg)
    write_json(out / "protected.before.json", protected)
    shutil.copyfile(teacher / "STUDENT_FEATURE_CONTRACT.json", out / "STUDENT_FEATURE_CONTRACT.json")
    shutil.copyfile(teacher / "canary_checks.py", out / "canary_checks.py")
    allowed = tuple(load_contract(out / "STUDENT_FEATURE_CONTRACT.json"))

    import importlib.util
    spec = importlib.util.spec_from_file_location("run_experiment", teacher / "run_experiment.py")
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    E.D = out
    E.R = repo
    E.C = cfg
    E.END = datetime.fromisoformat(cfg["hard_collection_deadline_hkt"]).timestamp()
    E.TRAIN_END = datetime.fromisoformat(cfg["hard_train_deadline_hkt"]).timestamp()
    E.EVAL_END = datetime.fromisoformat(cfg["hard_eval_deadline_hkt"]).timestamp()
    E.OVERALL_END = datetime.fromisoformat(cfg["hard_overall_deadline_hkt"]).timestamp()
    E.DLL = teacher / ISOLATED_TEACHER_DLL_REL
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
    stdio = install_stdio_tee(logf)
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
        "eval_deadline": cfg["hard_eval_deadline_hkt"],
        "mode": "sequential_teacher_supervised_train_v2",
        "merge_with_exp12": False,
    })
    watchdog_proc, watchdog_log = start_watchdog(out, os.getpid())
    state = {"status": "RUNNING", "success": False, "canary_passed": False, "trained": False, "evaluated": False}

    def handle_signal(*_):
        E.STOP = True
        try:
            E.kill_owned()
        finally:
            raise RuntimeError("driver interrupted by SIGTERM/SIGINT; owned game groups stopped")

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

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
        harvested = harvest_output(out, allowed)
        write_json(out / "labels.json", examples_without_tensors(harvested))
        print(json.dumps({"collection": {"n_examples": harvested["n_examples"],
                                         "n_complete_worlds": harvested["n_complete_worlds"],
                                         "n_worlds": harvested["n_worlds"]}}), flush=True)
        if harvested["n_examples"] < MIN_EXAMPLES:
            raise RuntimeError(
                f"only {harvested['n_examples']} CardReward labels (need {MIN_EXAMPLES}); not fabricating terminals; no training"
            )
        if time.time() >= E.TRAIN_END:
            raise TimeoutError("train reserved window already expired after collection")
        train_dir = out / "student"
        refuse_forbidden_destination(repo, train_dir)
        report = train_student(harvested["examples"], E.MODEL, train_dir, deadline=E.TRAIN_END)
        state["trained"] = True
        if time.time() >= E.EVAL_END:
            raise TimeoutError("eval reserved window already expired after training")
        eval_dir = out / "eval_online"
        refuse_forbidden_destination(repo, eval_dir)
        mixed_sim = Path(cfg["mixed_play_dll"])
        if not mixed_sim.is_file():
            raise Refuse("isolated mixed-play DLL missing; --check should have built it under " + MIXED_PLAY_DIR_REL)
        if mixed_sim.resolve() == Path(E.OLD).resolve():
            raise Refuse("mixed-play DLL must not be the official sim/bin Sts2Sim.dll")
        ev_summary = evaluate_models(
            official_model=E.MODEL,
            student_model=Path(report["student_bin"]),
            seeds=[row["seed"] for row in cfg["eval_seeds"]],
            official_sim=E.OLD,
            mixed_sim=mixed_sim,
            gamebin=repo / "gamebin" / "v0.107.1",
            dotnet=E.DOT,
            character=cfg["character"],
            ascension=cfg["ascension"],
            out_dir=eval_dir,
            workers=4,
            deadline=E.EVAL_END,
            owned=owned,
            stop=lambda: E.STOP,
        )
        state["evaluated"] = True
        summary = {
            "hkt": now(),
            "purpose": "sequential_teacher_supervised_train_v2",
            "canary_passed": True,
            "collection": {"n_examples": harvested["n_examples"], "n_complete_worlds": harvested["n_complete_worlds"],
                           "n_worlds": harvested["n_worlds"], "n_changed_from_greedy": harvested["n_changed_from_greedy"]},
            "train": {k: report[k] for k in report if k != "history"},
            "eval_online": ev_summary,
            "init_from_official_weights": True,
            "not_using_round1_student_bin": True,
            "student_controls": "CardReward only",
            "online_search": False,
            "merge_with_exp12": False,
            "merge_with_teacher_pilot": False,
            "not_a_deployable_winrate": True,
            "not_a_performance_promise": True,
            "first_round_scope": cfg["first_round_scope"],
            "ended_by_absolute_budget": time.time() >= E.OVERALL_END,
        }
        write_json(out / "summary.json", summary)
        state["completed_worlds"] = harvested["n_complete_worlds"]

    def emit(name, value):
        value.update(hkt=now(), worlds=E.WORLDS, ended_by_absolute_budget=time.time() >= E.OVERALL_END,
                     trained=state.get("trained"), evaluated=state.get("evaluated"),
                     protected_unchanged=state.get("protected_unchanged"),
                     purpose="sequential_teacher_supervised_train_v2")
        write_json(out / name, value)
        if name != "EXIT_STATUS.json":
            print(name, now(), flush=True)

    def cleanup_watchdog():
        # FAILED/DONE are written after cleanup; stop the watcher only after markers exist is handled by emit.
        # Here we just record that kill_owned already ran; watchdog exits on DONE/FAILED or parent death.
        return None

    try:
        guarded_execution(
            body,
            [("kill_owned", E.kill_owned),
             ("progress", E.progress),
             ("protected", lambda: finalize_protected(repo, protected, out, state)),
             ("watchdog_note", cleanup_watchdog)],
            emit,
            state,
        )
    finally:
        restore_stdio(stdio, logf)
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
    g.add_argument("--check", action="store_true", help="read-only preflight, do not start")
    g.add_argument("--start", action="store_true", help="start the new independent training run once")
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
