#!/usr/bin/env python3
"""Prepare and optionally start a small FULL-RUN constrained sequential teacher pilot.

This is not the withdrawn N=2 stand-in. It requires the variable-length
--teacher-prefix patch to MultiDecisionTeacher.cs and a rebuilt
isolated DLL at binary_teacher_prefix_20261117/Sts2Sim.dll. Do not start until both source copies are patched and
that isolated teacher binary has been rebuilt without overwriting official or historical DLLs.

Place this file next to the patched run_experiment.py:
  ~/project/sts2ai/eval/stratsearch/multidecision_teacher/prepare_sequential_teacher.py

--check is read-only. --start prints the same check JSON, then creates a
SIBLING output directory and execs the driver. It never writes into the
existing two-node pilot, exp12 diagnostic, official weights, or historical
DONE/FAILED/runs.

Independent diagnostic batch: no training, no online search, no extension of
any prior deadline. Stepwise myopic teacher is not globally optimal.
"""
from __future__ import annotations

import hashlib, json, os, random, sys, time, importlib.util, threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.dont_write_bytecode = True

TZ = timezone(timedelta(hours=8))
PIN = {
    "run_experiment.py": "ef0d3d258be56136826f3b93c1166c6c03625e4219fba9829272de170b4dd7c4",
    "canary_checks.py": "eb81b19aa5a4031ff0727ca93954f11a7b4995f631b65e159f71217eceaf5019",
}
ORIGINAL_TEACHER_CS_SHA256 = "8c1bd9db95fe7b5cbc5803a4d79fa3dd3445425251f91ce26034043b13839593"
PATCHED_TEACHER_CS_SHA256 = "cb9b852e75442f1399e5024cabe1da73894801f5314e7e527195a923c917830d"
TEACHER_SIMMAIN_SHA256 = "967d3f4bf413447fb6079dd884f03b4528ffb95d67f7feb27afd6f62f2dba409"
# Isolated rebuild of the prefix-patched teacher; do not overwrite binary_teacher/ or the official play DLL.
ISOLATED_TEACHER_DLL_REL = "binary_teacher_prefix_20261117/Sts2Sim.dll"
HISTORICAL_TEACHER_DLL_REL = "binary_teacher/Sts2Sim.dll"
OFFICIAL_PLAY_DLL_REL = "sim/bin/Release/net9.0/Sts2Sim.dll"
ISOLATED_TEACHER_DLL_SHA256 = "785c6f7b8b2a7e7499c79dcc250d93749f765a4e72b2ce1e7df7e6b02c930155"
HISTORICAL_TEACHER_DLL_SHA256 = "a1d91654f50bd04360816c34e218b17410d27ac6597f7cff05c9b498ce63b069"
OFFICIAL_PLAY_DLL_SHA256 = "f440a0aa2eb93568a6bbc5049deaa2f3c272b408e6d7ab55f2a1c7c5d06c5d63"
TEACHER_CS_RELS = (
    "sim/Engine/MultiDecisionTeacher.cs",
    "eval/stratsearch/multidecision_teacher/source_teacher/MultiDecisionTeacher.cs",
)
TEACHER_SIMMAIN_RELS = (
    "sim/Engine/SimMain.cs",
    "eval/stratsearch/multidecision_teacher/source_teacher/SimMain.cs",
)
ORIGINAL_CONFIG_SHA256 = "8844d6135f21c69ef7789d2d05df13a3bed96052f96f97213d2f05f0f5588ab0"
ORIGINAL_TIMES = {
    "frozen_hkt": "2026-11-17T07:25:37.892380+08:00",
    "budget_start_hkt": "2026-11-17T07:17:00+08:00",
    "hard_game_deadline_hkt": "2026-11-17T08:01:55+08:00",
    "hard_overall_deadline_hkt": "2026-11-17T08:02:00+08:00",
}
SAMPLER_SEED = 202611172120
BUDGET_SECONDS = 60 * 60
GAME_SLACK_SECONDS = 5
OUT_NAME = "sequential_teacher_pilot"
MAIN_WORLDS = 2
CANARY_COUNT = 2
MAX_PREFIX_ORDINALS = 32
MAX_PROCESS_CALLS_PER_WORLD = 100
CANARY_K = (1, 2)
NEW_TERMINAL_SCHEMA = "privileged-prefix-card-node-LABEL-only-v1"
OLD_TERMINAL_SCHEMA = "privileged-two-card-node-LABEL-only-v1"
TIE_BREAK = (
    "lexicographic: higher y_win, then higher floor, then keep the official greedy "
    "action if still tied, then smaller stable action index"
)
PILOT_SEEDS = [
    {"id": "canary_0", "seed": "NAG89EDU3A", "numeric_seed": 614018694097018},
    {"id": "canary_1", "seed": "L8XKPMB1EH", "numeric_seed": 1057260493559688},
    {"id": "world_0", "seed": "8Y03TATG2C", "numeric_seed": 733058074883216},
    {"id": "world_1", "seed": "Q813ZJH15H", "numeric_seed": 1041197493635668},
    {"id": "world_2", "seed": "CCSRK1XFPZ", "numeric_seed": 2045569832133860},
    {"id": "world_3", "seed": "2E9UH70KBV", "numeric_seed": 1781434808711122},
]
EXP12_PANEL = (
    ("YSFYTHCPCB", 690543831755424), ("K46N0MDEW4", 297198152587843),
    ("3UYDUPPEDY", 1966931029675139), ("U9QNSRYCU3", 232834093102622),
    ("JM8VR13THD", 821102247208020), ("27N2VP7Q4T", 1647774438221256),
    ("607KBMYYQA", 651760131926538), ("B6W7QH2JT9", 595618685026087),
    ("FDLG2G3SU3", 233524179445369), ("AZR5LDW0L4", 278630810910040),
    ("D6MJD2CG6D", 800894689623885), ("BQJN23K5MX", 1920020555663091),
    ("Z7KVNQRUEG", 997983393858019), ("M2WCV3TP6G", 983436570031777),
)
CONFIRM8_REGISTRY = "eval/stratsearch/critic_intervention/attempt2/manifest.json"
CONFIRM8_MANIFEST_SHA256 = "4cb465eaa1093c128139377e784adabb7824191f317213bed294853ba1c19a97"
CONFIRM8_SEEDS = (
    ("PQCXSFNQ0G", 972767147873263), ("96UV01PZTG", 1021457167359757),
    ("DC6FU94WKK", 1189135273410965), ("7WJKQ6F7G2", 150397828981731),
    ("83T81EPEGB", 697231118091050), ("WDND1SMAZL", 1273829911779240),
    ("XMLD74F5WE", 903897696325201), ("6SALE031MQ", 1494766675668578),
)

REQUIRED_REGISTRIES = (
    ("eval/records/reserved_seeds.json", "numeric_list", "official/local reserved panel"),
    ("eval/stratsearch/credit_assignment/training_ablation/excluded.numeric.json", "numeric_list", "PPO ablation excluded numerics"),
    ("eval/stratsearch/credit_assignment/training_ablation/train_seed_schedule.json", "numeric_list", "4096 preregistered PPO training seeds, including unused suffix"),
    ("eval/stratsearch/credit_assignment/training_ablation/eval32.seeds.json", "canonical_list", "32 preregistered PPO eval seeds"),
    ("eval/stratsearch/critic_paired/manifest.json", "manifest", "offline paired-root manifest"),
    ("eval/stratsearch/critic_paired/expansion64/manifest.json", "manifest", "64-root paired expansion manifest"),
)
OPTIONAL_REGISTRIES = (
    ("eval/stratsearch/credit_assignment/collection_summary.json", "summary_seeds", "credit-assignment collection actual seeds, if the file still exists"),
    ("eval/stratsearch/ppo_hp_ablation/summary.json", "summary_seeds", "HP-ablation actual seeds, if the file still exists"),
)



class Refuse(RuntimeError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now() -> str:
    return datetime.now(TZ).isoformat()


def atomic(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def load_protocol(repo: Path):
    path = repo / "train/sts2ai/seed_protocol.py"
    if not path.is_file():
        raise Refuse("missing seed protocol: train/sts2ai/seed_protocol.py")
    spec = importlib.util.spec_from_file_location("seed_protocol_seq_teacher", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ("from_number", "to_number", "LIMIT"):
        if not hasattr(mod, name):
            raise Refuse("seed_protocol.py missing " + name)
    return mod


def locate(script: Path) -> tuple[Path, Path, Path]:
    teacher = script.resolve().parent
    if teacher.name != "multidecision_teacher" or teacher.parent.name != "stratsearch" or teacher.parent.parent.name != "eval":
        raise Refuse("place this script beside run_experiment.py; do not move the experiment directory")
    repo = teacher.parents[2]
    out = repo / "eval" / "stratsearch" / OUT_NAME
    if out.parents[2] != repo:
        raise Refuse("output directory depth would break D.parents[2]")
    if teacher == out or out.name in {"multidecision_teacher", "twonode_exp12_diagnostic"}:
        raise Refuse("output directory must be the reserved sibling sequential_teacher_pilot")
    return teacher, repo, out


def numeric_list(path: Path) -> set[int]:
    data = json.loads(path.read_text())
    if not isinstance(data, list) or not all(type(x) is int and not isinstance(x, bool) and x > 0 for x in data):
        raise Refuse(f"{path} must be a JSON list of positive integers (verified prior format)")
    return set(data)


def canonical_list(path: Path, proto) -> set[int]:
    data = json.loads(path.read_text())
    if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
        raise Refuse(f"{path} must be a JSON list of canonical seed strings")
    out = set()
    for seed in data:
        try:
            n = proto.to_number(seed)
        except Exception as exc:
            raise Refuse(f"{path} contains a non-canonical seed {seed!r}: {exc}") from exc
        if proto.from_number(n) != seed:
            raise Refuse(f"{path} seed failed roundtrip: {seed}")
        out.add(n)
    return out


def walk_manifest(value, key, proto, found: set[int]) -> None:
    if isinstance(value, dict):
        for k, x in value.items():
            walk_manifest(x, str(k), proto, found)
    elif isinstance(value, list):
        for x in value:
            walk_manifest(x, key, proto, found)
    elif isinstance(value, str):
        try:
            n = proto.to_number(value)
        except Exception:
            return
        if proto.from_number(n) == value:
            found.add(n)
    elif type(value) is int and not isinstance(value, bool) and "seed" in key.lower() and value > 0:
        found.add(value)


def summary_seeds(path: Path, proto) -> set[int]:
    data = json.loads(path.read_text())
    rows = data.get("actual_seeds", data.get("actual_numeric_seeds"))
    if rows is None:
        raise Refuse(f"{path} has neither actual_seeds nor actual_numeric_seeds")
    found = set()
    for x in rows:
        if isinstance(x, dict):
            if "numeric_seed" in x:
                n = int(x["numeric_seed"])
            elif "seed" in x:
                n = proto.to_number(x["seed"]) if isinstance(x["seed"], str) else int(x["seed"])
            else:
                raise Refuse(f"{path} seed row missing numeric_seed/seed")
        else:
            n = int(x)
        found.add(n)
    return found


def load_confirm8(repo: Path, proto, prior_union: set[int]) -> tuple[set[int], dict]:
    path = repo / CONFIRM8_REGISTRY
    if not path.is_file():
        raise Refuse("required original confirm8 registry missing: " + CONFIRM8_REGISTRY)
    digest = sha256(path)
    if digest != CONFIRM8_MANIFEST_SHA256:
        raise Refuse(
            f"confirm8 manifest sha256 mismatch: got {digest}, expected {CONFIRM8_MANIFEST_SHA256}"
        )
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get("seed_rows"), list):
        raise Refuse("confirm8 manifest must be an object with seed_rows list")
    if any(not isinstance(r, dict) or not isinstance(r.get("phase"), str) for r in data["seed_rows"]):
        raise Refuse("confirm8 seed_rows has malformed row/phase")
    rows = [r for r in data["seed_rows"] if r["phase"] == "confirmation_sealed"]
    if len(rows) != 8:
        raise Refuse(f"confirm8 requires exactly 8 confirmation_sealed rows, got {len(rows)}")
    values, ids, audit_rows = set(), set(), []
    for r in rows:
        seed, run_id = r.get("seed"), r.get("run_id")
        if not isinstance(seed, str) or not isinstance(run_id, str) or not run_id or run_id in {".", ".."} or "/" in run_id or "\\" in run_id:
            raise Refuse("confirm8 seed/run_id missing or unsafe")
        try:
            n = proto.to_number(seed)
        except Exception as exc:
            raise Refuse("confirm8 non-canonical seed: " + repr(seed)) from exc
        if not 0 <= n < proto.LIMIT or proto.from_number(n) != seed:
            raise Refuse("confirm8 seed roundtrip failed: " + seed)
        if "numeric_seed" in r and (type(r["numeric_seed"]) is not int or r["numeric_seed"] != n):
            raise Refuse("confirm8 numeric_seed disagrees with canonical seed")
        if n in values or run_id in ids:
            raise Refuse("confirm8 requires 8 unique seeds and run_ids")
        values.add(n)
        ids.add(run_id)
        audit_rows.append(dict(run_id=run_id, seed=seed, numeric_seed=n))
    expected = {seed for seed, _ in CONFIRM8_SEEDS}
    got = {r["seed"] for r in audit_rows}
    if got != expected:
        raise Refuse("confirm8 sealed seed set does not match the audited eight")
    for seed, numeric in CONFIRM8_SEEDS:
        if proto.to_number(seed) != numeric or proto.from_number(numeric) != seed:
            raise Refuse("confirm8 hardcoded numeric disagrees with seed protocol: " + seed)
        if numeric not in values:
            raise Refuse("confirm8 numeric missing after parse: " + seed)
    present = [r["run_id"] for r in audit_rows if (path.parent / "runs" / r["run_id"]).exists()]
    if present:
        raise Refuse("sealed confirm8 run directories exist; stop for review, not proof of untouched: " + repr(present))
    return values, {
        "path": CONFIRM8_REGISTRY,
        "manifest_sha256": digest,
        "expected_manifest_sha256": CONFIRM8_MANIFEST_SHA256,
        "sha256_matched": True,
        "selector": "seed_rows[phase == confirmation_sealed]",
        "count": 8,
        "unique_seeds": 8,
        "unique_run_ids": 8,
        "seeds": sorted(got),
        "rows": audit_rows,
        "already_in_prior_union": len(values & prior_union),
        "all_in_prior_union": values <= prior_union,
        "historical_run_paths_checked": "critic_intervention/attempt2/runs/<run_id>",
        "historical_run_paths_currently_absent": True,
        "evidence_limit": "Current manifest SHA and current run-directory absence only. This does not prove the file was never replaced with the same bytes after a historical run, or that no execution was later deleted.",
    }


def hardcoded_numeric(rows) -> set[int]:
    return {int(r["numeric_seed"] if isinstance(r, dict) else r[1]) for r in rows}


def load_exclusions(repo: Path, proto) -> dict:
    sources = []
    union: set[int] = set()
    missing = []
    for rel, kind, why in REQUIRED_REGISTRIES:
        path = repo / rel
        if not path.is_file():
            missing.append({"path": rel, "required": True, "reason": why})
            continue
        if kind == "numeric_list":
            values = numeric_list(path)
        elif kind == "canonical_list":
            values = canonical_list(path, proto)
        else:
            values = set()
            walk_manifest(json.loads(path.read_text()), "", proto, values)
            if not values:
                raise Refuse(f"{rel} parsed as a manifest but yielded zero seeds; format may have changed")
        union |= values
        sources.append({"path": rel, "required": True, "count": len(values), "sha256": sha256(path), "reason": why})
    if missing:
        raise Refuse("required seed registries missing or unreadable:\n" + "\n".join(f"  - {m['path']} ({m['reason']})" for m in missing))
    optional_missing = []
    for rel, kind, why in OPTIONAL_REGISTRIES:
        path = repo / rel
        if not path.is_file():
            optional_missing.append({"path": rel, "required": False, "reason": why})
            continue
        values = summary_seeds(path, proto)
        union |= values
        sources.append({"path": rel, "required": False, "count": len(values), "sha256": sha256(path), "reason": why})
    confirm_values, confirm_audit = load_confirm8(repo, proto, union)
    union |= confirm_values
    sources.append({"path": CONFIRM8_REGISTRY, "required": True, "count": 8, "sha256": confirm_audit["manifest_sha256"], "reason": "original sealed confirm8, SHA-pinned historical phase selector"})
    for row in PILOT_SEEDS:
        if proto.from_number(row["numeric_seed"]) != row["seed"] or proto.to_number(row["seed"]) != row["numeric_seed"]:
            raise Refuse("hardcoded original pilot seed failed protocol: " + row["seed"])
        union.add(row["numeric_seed"])
    sources.append({"path": "hardcoded:original_teacher_pilot_seeds", "required": True, "count": len(PILOT_SEEDS), "sha256": None, "reason": "exact 2 canary + 4 world seeds from the 2026-11-17T07:25:37+08:00 freeze printout"})
    for seed, numeric in EXP12_PANEL:
        if proto.from_number(numeric) != seed or proto.to_number(seed) != numeric:
            raise Refuse("hardcoded exp12 seed failed protocol: " + seed)
        union.add(numeric)
    sources.append({"path": "hardcoded:exp12_diagnostic_14", "required": True, "count": len(EXP12_PANEL), "sha256": None, "reason": "exact 2 canary + 12 world seeds frozen at the exp12 2026-11-17T17:39:38+08:00 check"})
    return {
        "sources": sources,
        "confirm8_audit": confirm_audit,
        "optional_missing": optional_missing,
        "union_count": len(union),
        "union": union,
        "honesty": (
            "New seeds are disjoint from every registry this check actually loaded, the SHA-pinned confirm8 eight, "
            "the hardcoded original pilot 6, and the hardcoded exp12 14. That is not proof of disjointness from "
            "unrecorded released pretraining seeds or later local files, or any optional registry that was missing."
        ),
    }



def restore_original_config_sha(teacher: Path) -> dict:
    path = teacher / "config.json"
    if not path.is_file() or not (teacher / "config.sha256").is_file():
        return {"checked": False, "reason": "current pilot config.json or sidecar missing; not used as a seed registry"}
    current = sha256(path)
    sidecar = (teacher / "config.sha256").read_text().strip()
    cfg = json.loads(path.read_text())
    restored = dict(cfg)
    restored.update(ORIGINAL_TIMES)
    restored_sha = hashlib.sha256(json.dumps(restored, indent=2).encode()).hexdigest()
    return {
        "checked": True,
        "current_sha256": current,
        "sidecar_matches_current": sidecar == current,
        "restored_original_times_sha256": restored_sha,
        "matches_original_freeze": restored_sha == ORIGINAL_CONFIG_SHA256,
        "note": "A match supports that non-time fields, including the original 6 seeds, are unchanged. It does not reconstruct the full historical exclusion union by itself.",
    }


class PrefixError(ValueError):
    pass


def parse_prefix(spec: str) -> list[tuple[int, int]]:
    if spec is None or not str(spec).strip():
        raise PrefixError("teacher-prefix must be a non-empty ordinal:action list")
    items: list[tuple[int, int]] = []
    for raw in str(spec).split(","):
        p = raw.strip()
        c = p.find(":")
        if c <= 0 or c != p.rfind(":"):
            raise PrefixError("teacher-prefix entries must be ordinal:action")
        try:
            ord_, act = int(p[:c]), int(p[c + 1 :])
        except ValueError as exc:
            raise PrefixError("teacher-prefix entries must be integer ordinal:action") from exc
        if ord_ < 1 or (items and ord_ <= items[-1][0]):
            raise PrefixError("teacher-prefix ordinals must be strictly increasing and >=1")
        items.append((ord_, act))
    if not items:
        raise PrefixError("teacher-prefix must be a non-empty ordinal:action list")
    return items


def format_prefix(items: list[tuple[int, int]]) -> str:
    return ",".join(f"{o}:{a}" for o, a in items)


def filled_prefix(overrides: dict[int, int], max_ordinal: int = MAX_PREFIX_ORDINALS) -> list[tuple[int, int]]:
    return [(i, int(overrides.get(i, -1))) for i in range(1, max_ordinal + 1)]


def inspect_teacher_sources(repo: Path) -> dict:
    files = []
    all_patched = True
    for rel in TEACHER_CS_RELS:
        path = repo / rel
        rec = {"path": rel, "exists": path.is_file(), "sha256": sha256(path) if path.is_file() else None}
        rec["matches_original"] = rec["sha256"] == ORIGINAL_TEACHER_CS_SHA256
        rec["matches_patched"] = rec["sha256"] == PATCHED_TEACHER_CS_SHA256
        if not rec["matches_patched"]:
            all_patched = False
        files.append(rec)
    sim = []
    for rel in TEACHER_SIMMAIN_RELS:
        path = repo / rel
        rec = {"path": rel, "exists": path.is_file(), "sha256": sha256(path) if path.is_file() else None}
        rec["matches_copied_teacher_simmain"] = rec["sha256"] == TEACHER_SIMMAIN_SHA256
        sim.append(rec)
    def dll_rec(path: Path, expected: str) -> dict:
        rec = {"path": str(path), "exists": path.is_file(), "sha256": sha256(path) if path.is_file() else None}
        rec["matches_expected"] = rec["sha256"] == expected
        return rec
    isolated = dll_rec(repo / "eval/stratsearch/multidecision_teacher" / ISOLATED_TEACHER_DLL_REL, ISOLATED_TEACHER_DLL_SHA256)
    historical = dll_rec(repo / "eval/stratsearch/multidecision_teacher" / HISTORICAL_TEACHER_DLL_REL, HISTORICAL_TEACHER_DLL_SHA256)
    official = dll_rec(repo / OFFICIAL_PLAY_DLL_REL, OFFICIAL_PLAY_DLL_SHA256)
    resolved = []
    for rec in (isolated, historical, official):
        if rec["exists"]:
            resolved.append(str(Path(rec["path"]).resolve()))
    distinct = len(set(resolved)) == len(resolved)
    isolated_ok = isolated["matches_expected"] and distinct
    hist_ok = historical["matches_expected"]
    official_ok = official["matches_expected"]
    return {
        "files": files,
        "simmain": sim,
        "simmain_not_modified_by_this_patch": True,
        "all_teacher_cs_patched": all_patched and all(f["exists"] for f in files),
        "rebuild_required": not isolated_ok,
        "binary_teacher_dll_not_verified": not isolated_ok,
        "dlls": {"isolated": isolated, "historical": historical, "official": official, "paths_are_distinct": distinct},
        "isolated_teacher_dll_matches": isolated_ok,
        "historical_teacher_dll_unchanged": hist_ok,
        "official_play_dll_unchanged": official_ok,
        "note": "Source SHA is not enough. --start also requires the isolated prefix rebuild at binary_teacher_prefix_20261117/Sts2Sim.dll, and that historical binary_teacher/ and official sim/bin DLLs still match their pre-rebuild SHAs.",
    }


def make_row(kind, idx, seed, n):
    return {
        "id": f"{kind}_{idx}",
        "seed": seed,
        "numeric_seed": n,
        "k1": CANARY_K[0],
        "k2": CANARY_K[1],
        "role": "canary" if kind == "canary" else "dev_label_only",
        "split": "canary" if kind == "canary" else "describe",
        "purpose": "diagnostic_full_sequential_teacher_not_training",
        "k_policy": "discover actually reached CardReward ordinals on the path; do not pre-register K; do not invent unreached nodes",
    }


def draw_rows(proto, excluded: set[int]) -> tuple[list, list]:
    rng = random.Random(SAMPLER_SEED)
    canaries, worlds = [], []
    used = set(excluded)

    def one(kind, idx):
        while True:
            n = rng.randrange(1, proto.LIMIT)
            if n in used:
                continue
            seed = proto.from_number(n)
            if proto.to_number(seed) != n:
                raise Refuse("seed protocol roundtrip failed")
            used.add(n)
            return make_row(kind, idx, seed, n)

    for i in range(CANARY_COUNT):
        canaries.append(one("canary", i))
    for i in range(MAIN_WORLDS):
        worlds.append(one("world", i))
    return canaries, worlds


def validate_frozen_panel(proto, canaries, worlds, excluded: set[int]) -> None:
    rows = canaries + worlds
    seeds = [r["numeric_seed"] for r in rows]
    if len(rows) != CANARY_COUNT + MAIN_WORLDS or len(set(seeds)) != len(rows):
        raise Refuse("internal panel is the wrong size or has duplicates")
    overlap = set(seeds) & set(excluded)
    if overlap:
        raise Refuse("frozen panel collision; NO resampling permitted: " + ",".join(sorted(proto.from_number(n) for n in overlap)))
    for r in rows:
        if proto.to_number(r["seed"]) != r["numeric_seed"] or proto.from_number(r["numeric_seed"]) != r["seed"]:
            raise Refuse("panel protocol mismatch: " + r["seed"])


def pick_committed(candidates: list[dict], greedy_action: int) -> dict:
    if not candidates:
        raise Refuse("no valid terminal candidates to commit; cannot fabricate a label")
    best = None
    for row in candidates:
        if row.get("valid") is not True or row.get("win") is None or row.get("floor") is None:
            raise Refuse("refuse to pick among unknown/invalid outcomes")
        key = (int(row["win"]), int(row["floor"]), 1 if row["action"] == greedy_action else 0, -int(row["action"]))
        if best is None or key > best[0]:
            best = (key, row)
    return best[1]


def teacher_prefix(E, row, name, items, expected=None, stop=0):
    out = E.D / "runs" / row["id"] / name
    spec = format_prefix(items)
    cmd = [E.DOT, E.DLL, "teachermulti", "--offline-teacher-only", "1", "--teacher-seed", row["seed"], "--teacher-out", out, "--teacher-prefix", spec, "--teacher-stop", str(stop), "--model", E.MODEL, "--seed-protocol", "canonical", "--quiet"]
    if expected:
        for n, digest in expected.items():
            if digest:
                cmd += [f"--expected-node{int(n)}", digest]
    rec = E.run_cli(row, name, cmd, out)
    E.validate_public(out)
    terminal = rec.get("terminal") or {}
    if terminal.get("schema") != NEW_TERMINAL_SCHEMA:
        raise RuntimeError(f"prefix run used unexpected terminal schema {terminal.get('schema')!r}; rebuilt teacher DLL required")
    return rec


def read_nodes(out, max_n=MAX_PREFIX_ORDINALS):
    found = []
    for n in range(1, max_n + 1):
        node = json.loads((Path(out) / f"PUBLIC/node{n}.candidates.json").read_text()) if (Path(out) / f"PUBLIC/node{n}.candidates.json").is_file() else None
        if node is None:
            break
        found.append((n, node))
    return found


def raw_counts(terminal):
    if not isinstance(terminal, dict):
        return {"visited": None, "eligible": None, "note": "no terminal"}
    return {
        "visited": terminal.get("visited"),
        "eligible": terminal.get("eligible"),
        "changed": terminal.get("changed"),
        "schema": terminal.get("schema"),
        "note": "Raw teacher terminal fields. eligible is the path-local legal CardReward count. Do not impute floors from ordinals.",
    }


def study_world(E, row, max_ordinals=MAX_PREFIX_ORDINALS):
    """Full-run stepwise myopic sequential teacher over actually reached CardRewards."""
    stage = "baseline"
    baseline = None
    committed_overrides: dict[int, int] = {}
    committed = None
    nodes_out = []
    changed = 0
    unreached_first = False
    recording_capped = False
    complete = False
    with E.LOCK:
        E.WORLDS[row["id"]] = dict(status="running", stage=stage)
        E.progress()
    try:
        ref = teacher_prefix(E, row, "baseline_greedy", filled_prefix({}, max_ordinals))
        baseline = ref["terminal"]
        if not baseline or not baseline.get("valid_terminal"):
            raise RuntimeError("baseline invalid terminal; NOT a death0")
        reached = read_nodes(ref["output"], max_ordinals)
        if not reached:
            unreached_first = True
            committed = dict(action_sequence=[], win=baseline["y_win"], floor=baseline["floor"], act=baseline.get("act"), steps=baseline.get("steps"), output=ref["output"], valid=True)
            complete = True
            stage = "unreached_first_cardreward"
        else:
            current_out = ref["output"]
            expected = {}
            t = 1
            while True:
                node_path = Path(current_out) / f"PUBLIC/node{t}.candidates.json"
                if not node_path.is_file():
                    break
                if t > max_ordinals:
                    recording_capped = True
                    break
                node = json.loads(node_path.read_text())
                for key in ("selected_indices", "greedy_action", "public_observation_sha256", "eligible_ordinal"):
                    if key not in node:
                        raise RuntimeError(f"node{t} candidates missing {key}; NOT a fabricated label")
                ordinal = int(node["eligible_ordinal"])
                if ordinal != t:
                    raise RuntimeError(f"expected path-local ordinal {t}, got {ordinal}")
                g = node["greedy_action"]
                expected[t] = node["public_observation_sha256"]
                pref = E.assignment(current_out, t)["prefix_before_sha256"]
                evals = []
                stage = f"eval_ord{t}"
                with E.LOCK:
                    E.WORLDS[row["id"]].update(stage=stage, node=t)
                    E.progress()
                for a in node["selected_indices"]:
                    if a == g:
                        q_out, tterm, seconds = current_out, json.loads((Path(current_out) / "PRIVATE_LABELS/terminal.json").read_text()), None
                    else:
                        overrides = dict(committed_overrides)
                        overrides[ordinal] = a
                        q = teacher_prefix(E, row, f"eval_o{ordinal}_a{a}", filled_prefix(overrides, max_ordinals), expected=expected)
                        if E.assignment(q["output"], t)["prefix_before_sha256"] != pref:
                            raise RuntimeError("true pre-action replay prefix mismatch")
                        if not q["terminal"] or not q["terminal"].get("valid_terminal"):
                            raise RuntimeError(f"ordinal {ordinal} action {a} invalid/timeout/capped; NOT a death0")
                        q_out, tterm, seconds = q["output"], q["terminal"], q.get("seconds")
                    if not tterm.get("valid_terminal") or tterm.get("y_win") is None:
                        raise RuntimeError(f"ordinal {ordinal} action {a} non-terminal; NOT a death0")
                    evals.append(dict(action=a, valid=True, win=tterm["y_win"], floor=tterm["floor"], act=tterm.get("act"), steps=tterm.get("steps"), seconds=seconds, output=q_out, greedy=a == g, ordinal=ordinal))
                chosen = pick_committed(evals, g)
                committed_overrides[ordinal] = chosen["action"]
                if chosen["action"] != g:
                    changed += 1
                current_out = chosen["output"]
                nodes_out.append(dict(
                    n=t, eligible_ordinal=ordinal, floor=node.get("floor"), act_raw=node.get("act"),
                    greedy_action=g, committed_action=chosen["action"], selected_indices=list(node["selected_indices"]),
                    full_action_count=node.get("full_action_count"), width_truncated_vs_full_action_count=isinstance(node.get("full_action_count"), int) and node["full_action_count"] > len(node["selected_indices"]),
                    evals=evals, public_observation_sha256=node["public_observation_sha256"],
                ))
                t += 1
            term = json.loads((Path(current_out) / "PRIVATE_LABELS/terminal.json").read_text())
            if not term.get("valid_terminal"):
                raise RuntimeError("committed path lacks a valid terminal; NOT a death0")
            if len(nodes_out) >= max_ordinals and (Path(current_out) / f"PUBLIC/node{max_ordinals+1}.candidates.json").is_file():
                recording_capped = True
            if t > max_ordinals:
                recording_capped = True
            committed = dict(action_sequence=[n["committed_action"] for n in nodes_out], ordinals=[n["eligible_ordinal"] for n in nodes_out], win=term["y_win"], floor=term["floor"], act=term.get("act"), steps=term.get("steps"), output=current_out, valid=True)
            complete = True
            stage = "committed_full_path_or_recording_cap" if recording_capped else "committed_full_path"
        status = "complete"
    except Exception as e:
        status = "incomplete_or_error"
        complete = False
        import traceback
        traceback.print_exc()
        print("WORLD_INCOMPLETE", row["id"], stage, repr(e), flush=True)
    result = dict(
        row=row, status=status, complete=complete, stage=stage,
        max_prefix_ordinals=max_ordinals, recording_capped=recording_capped,
        tie_break=TIE_BREAK, myopic_not_globally_optimal=True,
        shop_remove_upgrade_included=False, baseline=baseline, committed=committed,
        nodes=nodes_out, unreached_first_cardreward=unreached_first,
        nodes_changed_from_greedy=changed if complete else None,
        intervened_nodes=len(committed_overrides) if complete else None,
        raw_teacher_counts=raw_counts(baseline),
        calls=E.CALLS.get(row["id"], 0) if hasattr(E, "CALLS") else None,
        finished_hkt=E.now(), merge_with_exp12=False, merge_with_teacher_pilot=False,
    )
    if complete and committed and committed.get("output"):
        term_path = Path(committed["output"]) / "PRIVATE_LABELS/terminal.json"
        if term_path.is_file():
            result["raw_teacher_counts"] = raw_counts(json.loads(term_path.read_text()))
    E.write(E.D / "worlds" / row["id"] / "result.json", result)
    with E.LOCK:
        E.WORLDS[row["id"]] = dict(
            status=status, complete=complete,
            greedy_win=baseline["y_win"] if baseline and baseline.get("valid_terminal") else None,
            sequential_win=committed["win"] if complete and committed else None,
            nodes_changed_from_greedy=result["nodes_changed_from_greedy"],
            intervened_nodes=result["intervened_nodes"], calls=result["calls"],
            unreached_first_cardreward=unreached_first, recording_capped=recording_capped,
        )
        E.progress()
    E.summarize()
    print("WORLD", row["id"], status, "sequential_win", result["committed"]["win"] if result.get("committed") else None, "nodes", result["intervened_nodes"], "calls", result["calls"], flush=True)
    return result
def verify_sources(teacher: Path, repo: Path) -> dict:
    missing = [name for name in [*PIN, "watchdog.py", "summarize.py", "STUDENT_FEATURE_CONTRACT.json", "protected.before.json", HISTORICAL_TEACHER_DLL_REL, ISOLATED_TEACHER_DLL_REL] if not (teacher / name).is_file()]
    if missing:
        raise Refuse("required pilot/driver files missing: " + ", ".join(missing))
    bad = {name: sha256(teacher / name) for name, digest in PIN.items() if sha256(teacher / name) != digest}
    if bad:
        raise Refuse(f"patched source SHA mismatch: {bad}")
    contract = json.loads((teacher / "STUDENT_FEATURE_CONTRACT.json").read_text())
    allowed = contract.get("allowed_model_input_keys")
    if not isinstance(allowed, list) or "tok_cat" not in allowed or "act_cat" not in allowed:
        raise Refuse("STUDENT_FEATURE_CONTRACT.json missing verified allowed_model_input_keys")
    protected = json.loads((teacher / "protected.before.json").read_text())
    for rel, meta in protected.items():
        path = repo / rel
        if not path.is_file():
            raise Refuse("protected asset missing: " + rel)
        if sha256(path) != meta["sha256"]:
            raise Refuse("protected asset hash changed: " + rel)
    official = repo / OFFICIAL_PLAY_DLL_REL
    isolated_dll = teacher / ISOLATED_TEACHER_DLL_REL
    historical_dll = teacher / HISTORICAL_TEACHER_DLL_REL
    if official.resolve() == isolated_dll.resolve() or official.resolve() == historical_dll.resolve() or isolated_dll.resolve() == historical_dll.resolve():
        raise Refuse("isolated teacher DLL must stay distinct from official play DLL and historical binary_teacher")
    if sha256(official) != OFFICIAL_PLAY_DLL_SHA256:
        raise Refuse("official play DLL hash changed; refusing to start")
    if sha256(historical_dll) != HISTORICAL_TEACHER_DLL_SHA256:
        raise Refuse("historical binary_teacher DLL hash changed; do not overwrite it")
    if sha256(isolated_dll) != ISOLATED_TEACHER_DLL_SHA256:
        raise Refuse("isolated prefix teacher DLL does not match the rebuilt SHA 785c6f7b...; rebuild binary_teacher_prefix_20261117 without overwriting official or historical DLLs")
    if not os.access("/home/shi/.dotnet/dotnet", os.X_OK):
        raise Refuse("dotnet runtime missing: /home/shi/.dotnet/dotnet")
    return {"contract_keys": allowed, "protected_ok": True, "isolated_teacher_dll_sha256": ISOLATED_TEACHER_DLL_SHA256}


def idle(paths: list[Path]) -> None:
    proc = Path("/proc")
    if not proc.is_dir():
        raise Refuse("Linux /proc required for a live-process check")
    needles = []
    names = {
        "run_experiment.py", "watchdog.py", "resume_world2.py", "launch_new_batch.py",
        "prepare_exp12_diagnostic.py", "run_exp12.py", "prepare_sequential_teacher.py",
        "run_sequential.py",
    }
    for d in paths:
        needles.extend([str(d / name) for name in names])
        needles.append(str(d / "binary_teacher") + os.sep)
        needles.append(str(d / "binary_teacher_prefix_20261117") + os.sep)
    self_pid = os.getpid()
    found = []
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == self_pid:
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        words = cmd.split()
        if not words:
            continue
        if any(n in cmd for n in needles) or "teachermulti" in words or Path(words[0]).name in names:
            found.append({"pid": int(entry.name), "cmd": cmd.strip()})
    if found:
        raise Refuse("related live process, refuse start: " + json.dumps(found))



def feasibility() -> dict:
    return {
        "budget_seconds": BUDGET_SECONDS,
        "max_game_parents": 2,
        "planned_worlds": MAIN_WORLDS,
        "canaries_configured": CANARY_COUNT,
        "canary_execution_note": "The imported old canary() iterates C['canaries'] but returns after the first canary that reaches node1 and passes terminal_summary_only checks. A successful canary therefore executes one of two configured seeds; the second is only used if the first does not reach node1.",
        "max_prefix_ordinals": MAX_PREFIX_ORDINALS,
        "expected_calls_per_complete_world": "1 baseline + up to 3 extra evals per reached CardReward ≈ 1+3K if width 4 and greedy/committed prefixes are reused",
        "historical_basis": "exp12 12 worlds + canaries, about 20 calls/world, 2 parents, ~91 minutes (17:49:35-19:21:18 HKT). Mean full teacher rollouts previously ~40-60s.",
        "projection_minutes": "For K=12 and width 4, about 20-25 minutes per world if both parents evaluate the same node, or about 30 minutes wall if two worlds run in parallel with one parent each. Two worlds plus one executed canary are estimated at 30-45 minutes. Worlds with many CardRewards may hit the 60-minute cap and must be left incomplete.",
        "verdict": "2 worlds are inside a new independent 60-minute cap at typical K, but a long CardReward run can exhaust the budget. Timeout/unreached/incomplete are unknown, never fabricated wins/losses, and never written as success DONE.",
        "shop_remove_upgrade_included": False,
        "shop_reason": "This teacher still only intervenes on legal CardReward callbacks. Shop remove/upgrade is not added.",
        "not_a_joint_two_node_grid": True,
        "not_an_n2_substitute": True,
    }


def build_config(canaries, worlds, start: datetime) -> dict:
    overall = start + timedelta(seconds=BUDGET_SECONDS)
    game = overall - timedelta(seconds=GAME_SLACK_SECONDS)
    return {
        "version": "full-sequential-teacher-pilot-v1",
        "frozen_hkt": start.isoformat(),
        "budget_start_hkt": start.isoformat(),
        "hard_game_deadline_hkt": game.isoformat(),
        "hard_overall_deadline_hkt": overall.isoformat(),
        "main_worlds": [{k: w[k] for k in ("id", "seed", "numeric_seed", "k1", "k2", "role", "split")} for w in worlds],
        "canaries": [{k: c[k] for k in ("id", "seed", "numeric_seed", "k1", "k2", "role")} for c in canaries],
        "max_game_parents": 2,
        "max_process_calls_per_world": MAX_PROCESS_CALLS_PER_WORLD,
        "max_prefix_ordinals": MAX_PREFIX_ORDINALS,
        "tie_break": TIE_BREAK,
        "myopic_not_globally_optimal": True,
        "k_policy": "path-local eligible CardReward ordinals discovered at run time; unreached worlds are kept, not replaced, and no Q/win is fabricated",
        "skip_is_legal": True,
        "shop_remove_upgrade_included": False,
        "per_process_timeout_seconds": 180,
        "total_canary_game_calls_cap": 8,
        "retries": 0,
        "training": False,
        "online_search": False,
        "distribution": False,
        "push": False,
        "merge_with_exp12": False,
        "merge_with_teacher_pilot": False,
        "confirm8_used": False,
        "sampler_seed": SAMPLER_SEED,
        "canary_validation_scope": "terminal_summary_only",
        "full_trajectory_verified": False,
        "canary_execution_note": "Two canaries are configured; canary() returns after the first that reaches node1.",
        "teacher_prefix_schema": NEW_TERMINAL_SCHEMA,
        "old_two_slot_schema_reserved_for_unprefixed_runs": OLD_TERMINAL_SCHEMA,
        "patched_teacher_cs_sha256": PATCHED_TEACHER_CS_SHA256,
        "isolated_teacher_dll": ISOLATED_TEACHER_DLL_REL,
        "isolated_teacher_dll_sha256": ISOLATED_TEACHER_DLL_SHA256,
        "historical_teacher_dll_sha256": HISTORICAL_TEACHER_DLL_SHA256,
        "official_play_dll_sha256": OFFICIAL_PLAY_DLL_SHA256,
    }


def preflight(teacher: Path, repo: Path, out: Path, check_idle=True, require_patched=False) -> tuple:
    if check_idle:
        idle([teacher, out, repo / "eval" / "stratsearch" / "twonode_exp12_diagnostic"])
    sources = verify_sources(teacher, repo)
    teacher_src = inspect_teacher_sources(repo)
    if require_patched and not teacher_src["all_teacher_cs_patched"]:
        raise Refuse("both MultiDecisionTeacher.cs copies must match the prefix patch SHA before --start; also rebuild isolated binary_teacher first")
    if require_patched and not (teacher_src.get("isolated_teacher_dll_matches") and teacher_src.get("historical_teacher_dll_unchanged") and teacher_src.get("official_play_dll_unchanged")):
        raise Refuse("isolated prefix teacher DLL is missing or SHA-mismatched, or historical/official DLLs changed; will not start")
    proto = load_protocol(repo)
    excl = load_exclusions(repo, proto)
    canaries, worlds = draw_rows(proto, excl["union"])
    validate_frozen_panel(proto, canaries, worlds, excl["union"])
    config_sha = restore_original_config_sha(teacher)
    if out.exists() and any(out.iterdir()):
        raise Refuse(f"output directory already exists and is not empty: {out}")
    report = {
        "status": "CHECKED_NOT_STARTED",
        "hkt": now(),
        "teacher_dir": str(teacher),
        "repo_root": str(repo),
        "output_dir": str(out),
        "driver_sha256": PIN,
        "teacher_source": teacher_src,
        "config_sha_restore": config_sha,
        "exclusion": {k: v for k, v in excl.items() if k != "union"},
        "sampler_seed": SAMPLER_SEED,
        "panel_frozen_at_successful_check": True,
        "panel_resampling_permitted": False,
        "canaries": canaries,
        "main_worlds": worlds,
        "planned_worlds": MAIN_WORLDS,
        "canaries_configured": CANARY_COUNT,
        "canary_execution_note": "Two canaries are configured; the imported canary() returns after the first that reaches node1 and passes terminal_summary_only. Do not describe a successful canary as having executed both seeds.",
        "max_prefix_ordinals": MAX_PREFIX_ORDINALS,
        "tie_break": TIE_BREAK,
        "myopic_not_globally_optimal": True,
        "shop_remove_upgrade_included": False,
        "purpose": "diagnostic_full_sequential_teacher_not_training",
        "merge_with_exp12": False,
        "merge_with_teacher_pilot": False,
        "unreached_policy": "keep the predetermined world; do not replace the seed; do not fabricate a Q/win label",
        "canary_validation_scope": "terminal_summary_only",
        "full_trajectory_verified": False,
        "feasibility": feasibility(),
        "budget_seconds": BUDGET_SECONDS,
        "independent_new_batch": True,
        "training": False,
        "online_search": False,
        "not_an_n2_substitute": True,
        "limits": {
            "not_globally_optimal": True,
            "not_joint_two_node_grid": True,
            "not_deployable_policy_winrate": True,
            "binary_rebuild_not_verified": True,
        },
        "sources_verified": sources,
    }
    return report, excl, canaries, worlds
WATCHDOG = r'''
from pathlib import Path
import os, sys, json, time, datetime, signal
OUT = Path(__file__).resolve().parent
TEACHER_DLL = Path(__TEACHER_DLL__).resolve()
OFFICIAL_DLL = Path(__OFFICIAL_DLL__).resolve()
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
'''


SUMMARIZE = r'''
from pathlib import Path
import json, datetime
OUT = Path(__file__).resolve().parent
assert OUT.name == "sequential_teacher_pilot"
C = json.loads((OUT / "config.json").read_text())
rows = []
for row in C["main_worlds"]:
    p = OUT / "worlds" / row["id"] / "result.json"
    if not p.exists():
        rows.append({"id": row["id"], "status": "pending_or_running", "complete": False})
        continue
    w = json.loads(p.read_text())
    b = w.get("baseline") or {}
    c = w.get("committed") or {}
    rec = {
        "id": row["id"],
        "status": w.get("status"),
        "complete": bool(w.get("complete")),
        "greedy_win": b.get("y_win") if b.get("valid_terminal") else None,
        "sequential_win": c.get("win") if w.get("complete") and c else None,
        "nodes_changed_from_greedy": w.get("nodes_changed_from_greedy"),
        "intervened_nodes": w.get("intervened_nodes"),
        "committed_actions": c.get("action_sequence") if c else [],
        "committed_ordinals": c.get("ordinals") if c else [],
        "calls": w.get("calls"),
        "unreached_first_cardreward": w.get("unreached_first_cardreward"),
        "recording_capped": w.get("recording_capped"),
        "root_floors": [n.get("floor") for n in w.get("nodes") or [] if n.get("floor") is not None],
        "root_acts_raw": [n.get("act_raw") for n in w.get("nodes") or [] if n.get("act_raw") is not None],
        "raw_teacher_counts": w.get("raw_teacher_counts"),
    }
    rows.append(rec)
completed = [r for r in rows if r["complete"]]

def tally(group):
    done = [r for r in group if r["complete"]]
    return {
        "n_worlds": len(group),
        "completed": len(done),
        "greedy_wins": sum(r.get("greedy_win") or 0 for r in done),
        "sequential_wins": sum(r.get("sequential_win") or 0 for r in done),
        "worlds_with_any_change": sum(bool(r.get("nodes_changed_from_greedy")) for r in done),
        "nodes_changed_from_greedy_sum": sum(r.get("nodes_changed_from_greedy") or 0 for r in done),
        "unreached_first_cardreward": sum(bool(r.get("unreached_first_cardreward")) for r in group),
        "recording_capped": sum(bool(r.get("recording_capped")) for r in group),
        "calls_sum": sum(r.get("calls") or 0 for r in done),
    }

S = {
    "hkt": datetime.datetime.now().astimezone().isoformat(),
    "purpose": "diagnostic_full_sequential_teacher_not_training",
    "merge_with_exp12": False,
    "merge_with_teacher_pilot": False,
    "planned_worlds": 2,
    "completed_worlds": len(completed),
    "max_prefix_ordinals": C.get("max_prefix_ordinals"),
    "tie_break": C.get("tie_break"),
    "myopic_not_globally_optimal": True,
    "shop_remove_upgrade_included": False,
    "worlds": rows,
    "all_pre_registered_worlds": tally(rows),
    "root_floor_coverage": {
        "definition": "Observed PUBLIC candidate floor fields, NOT inferred from CardReward ordinal. Missing floor is unknown/unreached, never imputed.",
        "floors": [f for r in rows for f in r.get("root_floors") or []],
    },
    "canary_validation_scope": "terminal_summary_only",
    "full_trajectory_verified": False,
    "canary_execution_note": "Two canaries may be configured; canary() returns after the first that reaches node1.",
    "interpretation": (
        "Full-run constrained stepwise myopic teacher: walk actually reached CardRewards in order, enumerate legal "
        "actions including Skip, force the current prefix plus that action, then official greedy to a true terminal, "
        "and commit by the frozen lexicographic rule. This is not globally optimal, not the earlier joint two-node "
        "grid, not an N=2 substitute, not an online policy win rate, and must not be merged with exp12 or the original "
        "teacher pilot. A win/loss gap is not a pure card-synergy effect because actions change RNG consumption and routes. "
        "Incomplete/timeout worlds stay in the denominator and are not labelled wins or losses."
    ),
    "training": False,
    "ended_by_absolute_budget": False,
}
deadline = datetime.datetime.fromisoformat(C["hard_overall_deadline_hkt"]).timestamp()
S["ended_by_absolute_budget"] = datetime.datetime.now().astimezone().timestamp() >= deadline
(OUT / "summary.json").write_text(json.dumps(S, indent=2))
print("SUMMARY", S["hkt"], "completed", S["completed_worlds"], "of2", S["all_pre_registered_worlds"], flush=True)
'''

RUNNER = r'''
from pathlib import Path
import os, sys, json, time, datetime, hashlib, fcntl, signal, importlib.util
OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
TEACHER = REPO / "eval/stratsearch/multidecision_teacher"
assert OUT.name == "sequential_teacher_pilot" and OUT.parents[2] == REPO
sys.path.insert(0, str(TEACHER))
spec = importlib.util.spec_from_file_location("run_experiment", TEACHER / "run_experiment.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
import prepare_sequential_teacher as P
C = json.loads((OUT / "config.json").read_text())
E.D = OUT
E.R = REPO
E.C = C
E.END = datetime.datetime.fromisoformat(C["hard_game_deadline_hkt"]).timestamp()
E.DLL = TEACHER / "binary_teacher_prefix_20261117/Sts2Sim.dll"
E.OLD = REPO / "sim/bin/Release/net9.0/Sts2Sim.dll"
E.MODEL = REPO / "weights/ironclad.bin"
E.ACTIVE = {}
E.CALLS = {}
E.RESULTS = []
E.WORLDS = {}
E.STOP = False
E.START = time.time()
E.PROCS = {}
if any((OUT / name).exists() for name in ["RUNNING.json", "DONE", "FAILED", "runs"]):
    raise FileExistsError("sequential output already has run artifacts; refusing to overwrite")
if time.time() >= E.END:
    raise TimeoutError("frozen sequential deadline already expired")
lock = (OUT / "DRIVER.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
E.write(OUT / "RUNNING.json", dict(driver_pid=os.getpid(), started_hkt=E.now(), absolute_deadline=C["hard_overall_deadline_hkt"], config_sha256=hashlib.sha256((OUT / "config.json").read_bytes()).hexdigest(), mode="full_sequential_teacher_pilot", merge_with_exp12=False, max_prefix_ordinals=C["max_prefix_ordinals"]))
for rel, meta in json.loads((OUT / "protected.before.json").read_text()).items():
    assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == meta["sha256"]
wdlog = (OUT / "watchdog.log").open("w")
import subprocess
subprocess.Popen([sys.executable, str(OUT / "watchdog.py"), str(os.getpid())], cwd=REPO, stdout=wdlog, stderr=wdlog, start_new_session=True)

def handle(*_):
    E.kill_owned()
    raise RuntimeError("sequential pilot interrupted; owned game groups stopped")

signal.signal(signal.SIGTERM, handle)
signal.signal(signal.SIGINT, handle)
state = dict(status="RUNNING", success=False, canary_passed=False, merge_with_exp12=False, max_prefix_ordinals=C["max_prefix_ordinals"])

def body():
    canary = E.canary()
    state.update(canary_passed=True, canary_validation_scope=canary["validation_scope"], full_trajectory_verified=canary["full_trajectory_verified"], canary_id=canary.get("canary"), canary_execution_note="canary() returns after the first configured canary that reaches node1")
    print("MAIN_START", E.now(), flush=True)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=C["max_game_parents"]) as pool:
        futures = [pool.submit(P.study_world, E, row) for row in C["main_worlds"]]
        for f in concurrent.futures.as_completed(futures):
            f.result()
    expected = {row["id"] for row in C["main_worlds"]}
    if set(E.WORLDS) != expected or any(w.get("status") != "complete" for w in E.WORLDS.values()):
        raise RuntimeError("not all preregistered worlds complete; no success DONE")
    state["completed_worlds"] = len(expected)

def emit(name, value):
    value.update(hkt=E.now(), worlds=E.WORLDS, ended_by_absolute_budget=time.time() >= E.END, merge_with_exp12=False, purpose="diagnostic_full_sequential_teacher_not_training")
    E.write(OUT / name, value)
    if name != "EXIT_STATUS.json":
        print(name, E.now(), flush=True)

from canary_checks import guarded_execution
guarded_execution(body, [("kill_owned", E.kill_owned), ("progress", E.progress), ("summarize", E.summarize)], emit, state)
'''


def write_helpers(teacher: Path, repo: Path, out: Path) -> None:
    teacher_dll = json.dumps(str((teacher / ISOLATED_TEACHER_DLL_REL).resolve()))
    official_dll = json.dumps(str((repo / "sim/bin/Release/net9.0/Sts2Sim.dll").resolve()))
    watchdog = WATCHDOG.replace("Path(__TEACHER_DLL__)", "Path(%s)" % teacher_dll).replace("Path(__OFFICIAL_DLL__)", "Path(%s)" % official_dll)
    (out / "watchdog.py").write_text(watchdog)
    (out / "summarize.py").write_text(SUMMARIZE)
    (out / "run_sequential.py").write_text(RUNNER)
    (out / "STUDENT_FEATURE_CONTRACT.json").write_bytes((teacher / "STUDENT_FEATURE_CONTRACT.json").read_bytes())
    (out / "protected.before.json").write_bytes((teacher / "protected.before.json").read_bytes())
    (out / "canary_checks.py").write_bytes((teacher / "canary_checks.py").read_bytes())


def start(teacher: Path, repo: Path, out: Path, report: dict, canaries, worlds, starter) -> dict:
    if not report.get("teacher_source", {}).get("all_teacher_cs_patched"):
        raise Refuse("refuse to start: MultiDecisionTeacher.cs is not prefix-patched; rebuild isolated binary_teacher after applying the patch")
    src = report.get("teacher_source") or {}
    if not (src.get("isolated_teacher_dll_matches") and src.get("historical_teacher_dll_unchanged") and src.get("official_play_dll_unchanged")):
        raise Refuse("refuse to start: isolated prefix teacher DLL not verified, or historical/official DLLs changed")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise Refuse("output directory is not empty; refusing to overwrite")
    stamp = datetime.now(TZ)
    cfg = build_config(canaries, worlds, stamp)
    atomic(out / "config.json", cfg)
    (out / "config.sha256").write_text(sha256(out / "config.json"))
    write_helpers(teacher, repo, out)
    record = dict(report)
    record.update(
        status="STARTING",
        started_hkt=stamp.isoformat(),
        output_dir=str(out),
        config_sha256=sha256(out / "config.json"),
        hard_game_deadline_hkt=cfg["hard_game_deadline_hkt"],
        hard_overall_deadline_hkt=cfg["hard_overall_deadline_hkt"],
        independent_new_batch=True,
        merge_with_exp12=False,
        merge_with_teacher_pilot=False,
        training=False,
    )
    atomic(out / "SEQUENTIAL_BATCH.json", record)
    starter(out, repo)
    return record


def default_starter(out: Path, repo: Path) -> None:
    log = open(out / "driver.log", "w", encoding="utf-8")
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    os.chdir(repo)
    os.execv(sys.executable, [sys.executable, "-u", str(out / "run_sequential.py")])


def main(argv=None, script=None, check_idle=True, starter=default_starter):
    argv = list(sys.argv if argv is None else argv)
    if argv and argv[0].endswith(".py"):
        argv = argv[1:]
    if argv not in (["--check"], ["--start"]):
        raise Refuse("usage: python3 -u prepare_sequential_teacher.py --check|--start")
    teacher, repo, out = locate(script or Path(__file__))
    report, excl, canaries, worlds = preflight(teacher, repo, out, check_idle=check_idle, require_patched=(argv == ["--start"]))
    print(json.dumps(report, indent=2, default=str), flush=True)
    if argv == ["--check"]:
        return 0
    start(teacher, repo, out, report, canaries, worlds, starter)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("REFUSED / NOT STARTED:", repr(exc), file=sys.stderr)
        sys.exit(2)
