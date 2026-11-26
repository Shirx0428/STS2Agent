#!/usr/bin/env python3
"""Prepare and optionally start a 12-world diagnostic two-node oracle expansion.

Place this file next to the patched run_experiment.py:
  ~/project/sts2ai/eval/stratsearch/multidecision_teacher/prepare_exp12_diagnostic.py

--check is read-only. --start creates a SIBLING output directory and never writes
into the existing pilot (DONE/FAILED/summary/runs). Do not rerun launch_new_batch.py.
This is a new independent diagnostic batch, not training and not an extension of
any prior deadline.
"""
from __future__ import annotations
import hashlib, json, os, sys, time, importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Keep --check read-only even when seed_protocol.py has no existing bytecode cache.
sys.dont_write_bytecode = True
TZ = timezone(timedelta(hours=8))
PIN = {
    "run_experiment.py": "ef0d3d258be56136826f3b93c1166c6c03625e4219fba9829272de170b4dd7c4",
    "canary_checks.py": "eb81b19aa5a4031ff0727ca93954f11a7b4995f631b65e159f71217eceaf5019",
}
ORIGINAL_CONFIG_SHA256 = "8844d6135f21c69ef7789d2d05df13a3bed96052f96f97213d2f05f0f5588ab0"
ORIGINAL_TIMES = {
    "frozen_hkt": "2026-11-17T07:25:37.892380+08:00",
    "budget_start_hkt": "2026-11-17T07:17:00+08:00",
    "hard_game_deadline_hkt": "2026-11-17T08:01:55+08:00",
    "hard_overall_deadline_hkt": "2026-11-17T08:02:00+08:00",
}
# Exact seeds printed when the original 4-world config was frozen.
PILOT_SEEDS = [
    {"id": "canary_0", "seed": "NAG89EDU3A", "numeric_seed": 614018694097018},
    {"id": "canary_1", "seed": "L8XKPMB1EH", "numeric_seed": 1057260493559688},
    {"id": "world_0", "seed": "8Y03TATG2C", "numeric_seed": 733058074883216},
    {"id": "world_1", "seed": "Q813ZJH15H", "numeric_seed": 1041197493635668},
    {"id": "world_2", "seed": "CCSRK1XFPZ", "numeric_seed": 2045569832133860},
    {"id": "world_3", "seed": "2E9UH70KBV", "numeric_seed": 1781434808711122},
]
SAMPLER_SEED = 202611171726
BUDGET_SECONDS = 120 * 60
GAME_SLACK_SECONDS = 5
OUT_NAME = "twonode_exp12_diagnostic"
# CardReward ordinal bands only. These do NOT establish act/floor or whole-run stage coverage.
FROZEN_K = [
    (1, 4), (2, 6), (3, 7), (4, 8),
    (5, 8), (6, 9), (7, 11), (8, 12),
    (9, 11), (10, 12), (11, 12), (9, 12),
]
# Fourth world in each ordinal band is a diagnostic holdout; NOT the historical sealed confirm8.
CONFIRM_INDEXES = {3, 7, 11}
CANARY_K = (1, 2)

# Exact panel already printed to the user at 2026-11-17 17:39:38 HKT.
# sampler_seed is provenance only: a registry update must REFUSE a collision, never redraw.
FROZEN_PANEL = (
    ("YSFYTHCPCB", 690543831755424), ("K46N0MDEW4", 297198152587843),
    ("3UYDUPPEDY", 1966931029675139), ("U9QNSRYCU3", 232834093102622),
    ("JM8VR13THD", 821102247208020), ("27N2VP7Q4T", 1647774438221256),
    ("607KBMYYQA", 651760131926538), ("B6W7QH2JT9", 595618685026087),
    ("FDLG2G3SU3", 233524179445369), ("AZR5LDW0L4", 278630810910040),
    ("D6MJD2CG6D", 800894689623885), ("BQJN23K5MX", 1920020555663091),
    ("Z7KVNQRUEG", 997983393858019), ("M2WCV3TP6G", 983436570031777),
)
CONFIRM8_REGISTRY = "eval/stratsearch/critic_intervention/attempt2/manifest.json"


def load_confirm8(repo: Path, proto, prior_union: set[int]) -> tuple[set[int], dict]:
    """Exact path/schema from the retained critic_readout/stage.py audit, not a guess."""
    path = repo / CONFIRM8_REGISTRY
    if not path.is_file():
        raise Refuse("required original confirm8 registry missing: " + CONFIRM8_REGISTRY)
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
        values.add(n); ids.add(run_id)
        audit_rows.append(dict(run_id=run_id, seed=seed, numeric_seed=n))
    # Repeat exactly the historical audit's limited directory-existence check.
    present = [r["run_id"] for r in audit_rows if (path.parent / "runs" / r["run_id"]).exists()]
    if present:
        raise Refuse("sealed confirm8 run directories exist; stop for review, not proof of untouched: " + repr(present))
    return values, {
        "path": CONFIRM8_REGISTRY, "manifest_sha256": sha256(path),
        "selector": "seed_rows[phase == confirmation_sealed]", "count": 8,
        "unique_seeds": 8, "unique_run_ids": 8, "rows": audit_rows,
        "already_in_prior_union": len(values & prior_union),
        "all_in_prior_union": values <= prior_union,
        "historical_run_paths_checked": "critic_intervention/attempt2/runs/<run_id>",
        "historical_run_paths_currently_absent": True,
        "evidence_limit": "Current manifest and current run-directory absence only. No retained original manifest SHA; this does not prove the manifest never changed or that no historical execution/deletion occurred.",
    }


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
    spec = importlib.util.spec_from_file_location("seed_protocol_exp12", path)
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
    if teacher == out:
        raise Refuse("output directory must be a sibling, not the pilot directory")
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


# Paths actually used by prior audited local prepare scripts; original confirm8 has a separate strict selector.
REQUIRED_REGISTRIES = (
    ("eval/records/reserved_seeds.json", "numeric_list", "official/local reserved panel, including whatever confirm/eval seeds that file contains"),
    ("eval/stratsearch/credit_assignment/training_ablation/excluded.numeric.json", "numeric_list", "PPO ablation excluded numerics (prior local experiments + reserved + historical-hi prefix as of that freeze)"),
    ("eval/stratsearch/credit_assignment/training_ablation/train_seed_schedule.json", "numeric_list", "4096 preregistered PPO training seeds, including unused suffix"),
    ("eval/stratsearch/credit_assignment/training_ablation/eval32.seeds.json", "canonical_list", "32 preregistered PPO eval seeds"),
    ("eval/stratsearch/critic_paired/manifest.json", "manifest", "offline paired-root manifest"),
    ("eval/stratsearch/critic_paired/expansion64/manifest.json", "manifest", "64-root paired expansion manifest"),
)
OPTIONAL_REGISTRIES = (
    ("eval/stratsearch/credit_assignment/collection_summary.json", "summary_seeds", "credit-assignment collection actual seeds, if the file still exists"),
    ("eval/stratsearch/ppo_hp_ablation/summary.json", "summary_seeds", "HP-ablation actual seeds, if the file still exists"),
)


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
    for row in PILOT_SEEDS:
        union.add(row["numeric_seed"])
    sources.append({"path": "hardcoded:original_teacher_pilot_seeds", "required": True, "count": len(PILOT_SEEDS), "sha256": None, "reason": "exact 2 canary + 4 world seeds from the 2026-11-17T07:25:37+08:00 freeze printout"})
    confirm_values, confirm_audit = load_confirm8(repo, proto, union)
    union |= confirm_values
    sources.append({"path": CONFIRM8_REGISTRY, "required": True, "count": 8,
                    "sha256": confirm_audit["manifest_sha256"], "reason": "original sealed confirm8, exact historical phase selector"})
    return {
        "sources": sources,
        "confirm8_audit": confirm_audit,
        "optional_missing": optional_missing,
        "union_count": len(union),
        "union": union,
        "honesty": (
            "New seeds are disjoint from every registry this check actually loaded and from the hardcoded pilot 6. "
            "That is not proof of disjointness from unrecorded released pretraining seeds, later local files, or any optional registry that was missing. "
            "Original confirm8 is checked separately using its historical manifest/phase selector. Current run-directory absence is not proof of all-time non-use; no retained original manifest SHA is available."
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


def draw_rows(proto, excluded: set[int]) -> tuple[list, list]:
    # Fixed user-visible panel, not adaptive sampling. Any new overlap is fatal.
    canaries, worlds, used = [], [], set(excluded)
    for j, (seed, n) in enumerate(FROZEN_PANEL):
        if proto.to_number(seed) != n or proto.from_number(n) != seed:
            raise Refuse("frozen panel protocol/numeric mismatch: " + seed)
        if n in used:
            raise Refuse("frozen panel collision; NO resampling permitted: " + seed)
        used.add(n)
        is_canary = j < 2
        i = j if is_canary else j - 2
        k1, k2 = CANARY_K if is_canary else FROZEN_K[i]
        row = dict(id=f"canary_{i}" if is_canary else f"world_{i}", seed=seed,
                   numeric_seed=n, k1=k1, k2=k2,
                   role="canary" if is_canary else "dev_label_only",
                   split="canary" if is_canary else "confirm" if i in CONFIRM_INDEXES else "describe",
                   purpose="diagnostic_privileged_oracle_not_training")
        if is_canary:
            canaries.append(row)
        else:
            row["k1_ordinal_band"] = "reward_1_4" if k1 <= 4 else "reward_5_8" if k1 <= 8 else "reward_9_12"
            worlds.append(row)
    return canaries, worlds


def stage_counts(worlds):
    counts = {"reward_1_4": 0, "reward_5_8": 0, "reward_9_12": 0}
    for row in worlds:
        counts[row["k1_ordinal_band"]] += 1
    return counts


def verify_sources(teacher: Path, repo: Path) -> dict:
    missing = [name for name in [*PIN, "watchdog.py", "summarize.py", "STUDENT_FEATURE_CONTRACT.json", "protected.before.json", "binary_teacher/Sts2Sim.dll"] if not (teacher / name).is_file()]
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
    official = repo / "sim/bin/Release/net9.0/Sts2Sim.dll"
    teacher_dll = teacher / "binary_teacher/Sts2Sim.dll"
    if official.resolve() == teacher_dll.resolve():
        raise Refuse("isolated teacher DLL must not be the official play DLL")
    if not os.access("/home/shi/.dotnet/dotnet", os.X_OK):
        raise Refuse("dotnet runtime missing: /home/shi/.dotnet/dotnet")
    return {"contract_keys": allowed, "protected_ok": True}


def idle(paths: list[Path]) -> None:
    proc = Path("/proc")
    if not proc.is_dir():
        raise Refuse("Linux /proc required for a live-process check")
    needles = []
    for d in paths:
        needles.extend([
            str(d / "run_experiment.py"),
            str(d / "watchdog.py"),
            str(d / "resume_world2.py"),
            str(d / "launch_new_batch.py"),
            str(d / "prepare_exp12_diagnostic.py"),
            str(d / "run_exp12.py"),
            str(d / "binary_teacher") + os.sep,
        ])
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
        if any(n in cmd for n in needles) or "teachermulti" in words or Path(words[0]).name in {"run_experiment.py", "resume_world2.py", "prepare_exp12_diagnostic.py", "run_exp12.py"}:
            found.append({"pid": int(entry.name), "cmd": cmd.strip()})
    if found:
        raise Refuse("related live process, refuse start: " + json.dumps(found))


def feasibility() -> dict:
    return {
        "budget_seconds": BUDGET_SECONDS,
        "max_game_parents": 2,
        "planned_worlds": 12,
        "canaries": 2,
        "historical_basis": "The 4-world pilot reached MAIN_START 15:28:52 and FAILED 15:58:57 HKT (~30 minutes) with 2 parents; 3 worlds complete and world_2 unfinished at the 32-minute cap. After a missing-only resume, all 4 were complete (world_2: 16 cells, 20 cumulative calls). Mean full teacher rollouts previously ~40-60s.",
        "projection_minutes": "about 90-110 for 12 worlds plus 2 early canaries, if throughput stays similar",
        "verdict": "12 worlds are tight but inside a new independent 120-minute cap at similar speed. Incomplete/timeout/unreached are unknown or natural greedy outcomes, never fabricated wins/losses. If mid-batch speed is worse, the run must stop at the frozen deadline rather than extend it.",
    }


def build_config(canaries, worlds, start: datetime) -> dict:
    overall = start + timedelta(seconds=BUDGET_SECONDS)
    game = overall - timedelta(seconds=GAME_SLACK_SECONDS)
    return {
        "version": "twonode-exp12-diagnostic-v1",
        "frozen_hkt": start.isoformat(),
        "budget_start_hkt": start.isoformat(),
        "hard_game_deadline_hkt": game.isoformat(),
        "hard_overall_deadline_hkt": overall.isoformat(),
        "main_worlds": [{k: w[k] for k in ("id", "seed", "numeric_seed", "k1", "k2", "role")} | {"split": w["split"]} for w in worlds],
        "canaries": [{k: c[k] for k in ("id", "seed", "numeric_seed", "k1", "k2", "role")} for c in canaries],
        "max_game_parents": 2,
        "max_process_calls_per_world": 24,
        "max_full_rollouts_per_world": 24,
        "planned_full_rollouts_per_complete_width4_world": 16,
        "per_process_timeout_seconds": 180,
        "total_canary_game_calls_cap": 8,
        "width": 4,
        "retries": 0,
        "training": False,
        "online_search": False,
        "confirm8_used": False,
        "distribution": False,
        "push": False,
        "merge_with_pilot4": False,
    }


def preflight(teacher: Path, repo: Path, out: Path, check_idle=True) -> dict:
    if check_idle:
        idle([teacher, out])
    sources = verify_sources(teacher, repo)
    proto = load_protocol(repo)
    excl = load_exclusions(repo, proto)
    canaries, worlds = draw_rows(proto, excl["union"])
    drawn = [r["numeric_seed"] for r in canaries + worlds]
    if len(set(drawn)) != 14 or set(drawn) & excl["union"]:
        raise Refuse("internal sampler collided with exclusions or itself")
    confirm_numbers = {r["numeric_seed"] for r in excl["confirm8_audit"]["rows"]}
    overlap = set(drawn) & confirm_numbers
    if overlap:
        raise Refuse("frozen 14 overlap original confirm8; NO resampling permitted")
    excl["confirm8_audit"].update(new_frozen_panel_size=14, new_frozen_panel_overlap=0,
                                 new_frozen_panel_disjoint=True)
    stages = stage_counts(worlds)
    if stages != {"reward_1_4": 4, "reward_5_8": 4, "reward_9_12": 4}:
        raise Refuse(f"pre-registered K schedule must cover 4 worlds per reward ordinal band, got {stages}")
    if any(w["k2"] <= w["k1"] or w["k1"] < 1 or w["k2"] > 12 for w in worlds):
        raise Refuse("invalid predetermined K")
    config_sha = restore_original_config_sha(teacher)
    if out.exists() and any(out.iterdir()):
        raise Refuse(f"output directory already exists and is not empty: {out}")
    for name in ("DONE", "FAILED", "summary.json", "runs", "worlds"):
        # The check only refuses to use the pilot dir as output; it does not modify these.
        if not (teacher / name).exists() and name in {"DONE", "FAILED"}:
            pass
    report = {
        "status": "CHECKED_NOT_STARTED",
        "hkt": now(),
        "teacher_dir": str(teacher),
        "repo_root": str(repo),
        "output_dir": str(out),
        "driver_sha256": PIN,
        "config_sha_restore": config_sha,
        "exclusion": {k: v for k, v in excl.items() if k != "union"},
        "sampler_seed": SAMPLER_SEED,
        "canaries": canaries,
        "main_worlds": worlds,
        "k1_ordinal_band_counts": stages,
        "ordinal_band_definition": "CardReward ordinal only; NOT actual floor/act/stage coverage. Report observed root floors separately.",
        "panel_frozen_from_user_check_hkt": "2026-11-17T17:39:38.622076+08:00",
        "panel_resampling_permitted": False,
        "diagnostic_confirm3_is_not_original_confirm8": True,
        "describe_worlds": sum(w["split"] == "describe" for w in worlds),
        "confirm_worlds": sum(w["split"] == "confirm" for w in worlds),
        "purpose": "diagnostic_privileged_oracle_not_training",
        "merge_with_pilot4": False,
        "unreached_policy": "keep the predetermined world and K; do not replace the seed; do not fabricate a Q/win label",
        "canary_validation_scope": "terminal_summary_only",
        "full_trajectory_verified": False,
        "feasibility": feasibility(),
        "budget_seconds": BUDGET_SECONDS,
        "independent_new_batch": True,
        "training": False,
        "online_search": False,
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
assert OUT.parents[2] / "eval/stratsearch/twonode_exp12_diagnostic" == OUT or OUT.name == "twonode_exp12_diagnostic"
C = json.loads((OUT / "config.json").read_text())
rows = []
for row in C["main_worlds"]:
    p = OUT / "worlds" / row["id"] / "result.json"
    if not p.exists():
        rows.append({"id": row["id"], "split": row.get("split"), "k1": row["k1"], "k2": row["k2"], "status": "pending_or_running", "complete": False})
        continue
    w = json.loads(p.read_text())
    cs = [c for c in w.get("cells", []) if c.get("valid")]
    b = w.get("baseline") or {}
    g = b.get("y_win") if b.get("valid_terminal") else None
    first = [c["win"] for c in cs if c.get("first_only")]
    second = [c["win"] for c in cs if c.get("second_only")]
    best1 = max(first + second) if (first or second) else g
    best2 = max((c["win"] for c in cs), default=g)
    node1_missing = w.get("baseline") and w.get("cells") and len(w["cells"]) == 1 and w["cells"][0].get("a1") is None
    node1_path = OUT / "runs" / row["id"] / "baseline_greedy/PUBLIC/node1.candidates.json"
    node1 = json.loads(node1_path.read_text()) if node1_path.is_file() else None
    root2 = [dict(a1=p.get("a1"), floor=p["node2"].get("floor"), act_raw=p["node2"].get("act"))
             for p in w.get("plans", []) if isinstance(p.get("node2"), dict)]
    rec = {
        "root1_observed_floor": node1.get("floor") if isinstance(node1, dict) else None,
        "root1_observed_act_raw": node1.get("act") if isinstance(node1, dict) else None,
        "root2_observed_per_first_action": root2,
        "id": row["id"], "split": row.get("split"), "k1": row["k1"], "k2": row["k2"],
        "status": w.get("status"), "complete": bool(w.get("complete")),
        "greedy_win": g, "best_at_most_one": best1, "best_two_node": best2,
        "additional_win_requiring_two_changes": (int(best2 > best1) if w.get("complete") and best1 is not None and best2 is not None else None),
        "valid_grid_cells": len(cs), "unreached_first_node": bool(node1_missing),
        "calls": w.get("calls"),
    }
    rows.append(rec)
completed = [r for r in rows if r["complete"]]

def tally(group):
    return {
        "n_worlds": len(group),
        "completed": sum(r["complete"] for r in group),
        "unreached_first_node": sum(bool(r.get("unreached_first_node")) for r in group),
        "greedy_wins": sum(r.get("greedy_win") or 0 for r in group if r["complete"]),
        "best_at_most_one_wins": sum(r.get("best_at_most_one") or 0 for r in group if r["complete"]),
        "best_two_node_wins": sum(r.get("best_two_node") or 0 for r in group if r["complete"]),
        "wins_requiring_two_changes": sum(r.get("additional_win_requiring_two_changes") or 0 for r in group if r["complete"]),
    }

S = {
    "hkt": datetime.datetime.now().astimezone().isoformat(),
    "purpose": "diagnostic_privileged_oracle_not_training",
    "merge_with_pilot4": False,
    "planned_worlds": 12,
    "completed_worlds": len(completed),
    "worlds": rows,
    "root_floor_coverage": {
        "definition": "Observed PUBLIC candidate metadata, NOT inferred from CardReward ordinal. Node2 entries are branch-prefix dependent, not independent worlds. Missing floor is unknown/unreached, never imputed.",
        "root1_floors": [r["root1_observed_floor"] for r in rows if r.get("root1_observed_floor") is not None],
        "root2_floors_by_prefix": [p["floor"] for r in rows for p in r.get("root2_observed_per_first_action", []) if p.get("floor") is not None],
    },
    "all_pre_registered_worlds": tally(rows),
    "describe_split": tally([r for r in rows if r.get("split") == "describe"]),
    "confirm_split": tally([r for r in rows if r.get("split") == "confirm"]),
    "by_k1_reward_ordinal_band": {
        "reward_1_4": tally([r for r in rows if r.get("k1") is not None and r["k1"] <= 4]),
        "reward_5_8": tally([r for r in rows if r.get("k1") is not None and 5 <= r["k1"] <= 8]),
        "reward_9_12": tally([r for r in rows if r.get("k1") is not None and r["k1"] >= 9]),
    },
    "canary_validation_scope": "terminal_summary_only",
    "full_trajectory_verified": False,
    "interpretation": (
        "Privileged hindsight over at most two predetermined CardReward nodes, then frozen greedy. "
        "Unreached predetermined worlds stay in the 12-world denominator and are not replaced. "
        "This is not an online policy win rate, not a legal student performance claim, and not evidence of card-synergy. "
        "Changed actions consume RNG and routes differently, so a win/loss gap is not a direct semantic interaction effect. "
        "Do not merge these rates with the earlier 4-world pilot. Do not treat 3/12 or similar figures as 25% deployable win rate."
    ),
    "training": False,
}
(OUT / "summary.json").write_text(json.dumps(S, indent=2))
print("SUMMARY", S["hkt"], "completed", S["completed_worlds"], "of12", S["all_pre_registered_worlds"], flush=True)
'''

RUNNER = r'''
from pathlib import Path
import os, sys, json, time, datetime, hashlib, fcntl, signal, importlib.util
OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
TEACHER = REPO / "eval/stratsearch/multidecision_teacher"
assert OUT.name == "twonode_exp12_diagnostic" and OUT.parents[2] == REPO
sys.path.insert(0, str(TEACHER))
spec = importlib.util.spec_from_file_location("run_experiment", TEACHER / "run_experiment.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
C = json.loads((OUT / "config.json").read_text())
E.D = OUT
E.R = REPO
E.C = C
E.END = datetime.datetime.fromisoformat(C["hard_game_deadline_hkt"]).timestamp()
E.DLL = TEACHER / "binary_teacher/Sts2Sim.dll"
E.OLD = REPO / "sim/bin/Release/net9.0/Sts2Sim.dll"
E.MODEL = REPO / "weights/ironclad.bin"
E.ACTIVE = {}
E.CALLS = {}
E.RESULTS = []
E.WORLDS = {}
E.STOP = False
E.START = time.time()
E.PROCS = {}
# Re-open lock / running in the NEW directory only.
if any((OUT / name).exists() for name in ["RUNNING.json", "DONE", "FAILED", "runs"]):
    raise FileExistsError("expansion output already has run artifacts; refusing to overwrite")
if time.time() >= E.END:
    raise TimeoutError("frozen expansion deadline already expired")
lock = (OUT / "DRIVER.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
E.write(OUT / "RUNNING.json", dict(driver_pid=os.getpid(), started_hkt=E.now(), absolute_deadline=C["hard_overall_deadline_hkt"], config_sha256=hashlib.sha256((OUT / "config.json").read_bytes()).hexdigest(), mode="twonode_exp12_diagnostic", merge_with_pilot4=False))
for rel, meta in json.loads((OUT / "protected.before.json").read_text()).items():
    assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == meta["sha256"]
wdlog = (OUT / "watchdog.log").open("w")
import subprocess
subprocess.Popen([sys.executable, str(OUT / "watchdog.py"), str(os.getpid())], cwd=REPO, stdout=wdlog, stderr=wdlog, start_new_session=True)

def handle(*_):
    E.kill_owned()
    raise RuntimeError("expansion interrupted; owned game groups stopped")

signal.signal(signal.SIGTERM, handle)
signal.signal(signal.SIGINT, handle)
state = dict(status="RUNNING", success=False, canary_passed=False, merge_with_pilot4=False)

def body():
    canary = E.canary()
    state.update(canary_passed=True, canary_validation_scope=canary["validation_scope"], full_trajectory_verified=canary["full_trajectory_verified"])
    print("MAIN_START", E.now(), flush=True)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=C["max_game_parents"]) as pool:
        futures = [pool.submit(E.study, row) for row in C["main_worlds"]]
        for f in concurrent.futures.as_completed(futures):
            f.result()
    expected = {row["id"] for row in C["main_worlds"]}
    if set(E.WORLDS) != expected or any(w.get("status") != "complete" for w in E.WORLDS.values()):
        raise RuntimeError("not all preregistered worlds complete; no success DONE")
    state["completed_worlds"] = len(expected)

def emit(name, value):
    value.update(hkt=E.now(), worlds=E.WORLDS, ended_by_absolute_budget=time.time() >= E.END, merge_with_pilot4=False, purpose="diagnostic_privileged_oracle_not_training")
    E.write(OUT / name, value)
    if name != "EXIT_STATUS.json":
        print(name, E.now(), flush=True)

from canary_checks import guarded_execution
guarded_execution(body, [("kill_owned", E.kill_owned), ("progress", E.progress), ("summarize", E.summarize)], emit, state)
'''


def write_helpers(teacher: Path, repo: Path, out: Path) -> None:
    teacher_dll = json.dumps(str((teacher / "binary_teacher/Sts2Sim.dll").resolve()))
    official_dll = json.dumps(str((repo / "sim/bin/Release/net9.0/Sts2Sim.dll").resolve()))
    watchdog = WATCHDOG.replace("Path(__TEACHER_DLL__)", "Path(%s)" % teacher_dll).replace("Path(__OFFICIAL_DLL__)", "Path(%s)" % official_dll)
    (out / "watchdog.py").write_text(watchdog)
    (out / "summarize.py").write_text(SUMMARIZE)
    (out / "run_exp12.py").write_text(RUNNER)
    (out / "STUDENT_FEATURE_CONTRACT.json").write_bytes((teacher / "STUDENT_FEATURE_CONTRACT.json").read_bytes())
    (out / "protected.before.json").write_bytes((teacher / "protected.before.json").read_bytes())
    (out / "canary_checks.py").write_bytes((teacher / "canary_checks.py").read_bytes())


def start(teacher: Path, repo: Path, out: Path, report: dict, canaries, worlds, starter) -> dict:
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
        merge_with_pilot4=False,
        training=False,
    )
    atomic(out / "EXP12_BATCH.json", record)
    starter(out, repo)
    return record


def default_starter(out: Path, repo: Path) -> None:
    log = open(out / "driver.log", "w", encoding="utf-8")
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    os.chdir(repo)
    os.execv(sys.executable, [sys.executable, "-u", str(out / "run_exp12.py")])


def main(argv=None, script=None, check_idle=True, starter=default_starter):
    argv = list(sys.argv if argv is None else argv)
    if argv and argv[0].endswith(".py"):
        argv = argv[1:]
    if argv not in (["--check"], ["--start"]):
        raise Refuse("usage: python3 -u prepare_exp12_diagnostic.py --check|--start")
    teacher, repo, out = locate(script or Path(__file__))
    report, excl, canaries, worlds = preflight(teacher, repo, out, check_idle=check_idle)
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
