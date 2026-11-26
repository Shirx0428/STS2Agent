"""Harvest CardReward supervision from sequential-teacher world results.

Only public observations plus the committed legal action index are training
targets. Incomplete worlds may contribute already-finished prefix nodes.
Their terminals are never filled in as wins or losses.
"""
from __future__ import annotations

import json
from pathlib import Path

from features import CONTRACT_KEYS, decode_observation, load_observation


def _read_json(path: Path):
    return json.loads(Path(path).read_text())


def harvest_world(result_path: Path, allowed=CONTRACT_KEYS) -> dict:
    result_path = Path(result_path)
    result = _read_json(result_path)
    row = result.get("row") or {}
    world_id = row.get("id") or result_path.parent.name
    seed = row.get("seed")
    complete = bool(result.get("complete"))
    status = result.get("status")
    examples = []
    skipped = []
    for node in result.get("nodes") or []:
        ordinal = node.get("eligible_ordinal") or node.get("n")
        committed = node.get("committed_action")
        greedy = node.get("greedy_action")
        evals = node.get("evals") or []
        if ordinal is None or committed is None or not evals:
            skipped.append({"ordinal": ordinal, "reason": "missing committed action or evals"})
            continue
        try:
            committed = int(committed)
            source = Path(evals[0]["output"])
            obs_path = source / "PUBLIC" / f"node{int(ordinal)}.observation.json"
            obs = load_observation(obs_path, allowed)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            skipped.append({"ordinal": ordinal, "reason": f"observation unusable: {exc}"})
            continue
        if not (0 <= committed < obs["num_actions"]):
            skipped.append({"ordinal": ordinal, "reason": "committed action not in legal action range"})
            continue
        examples.append({
            "world_id": world_id,
            "seed": seed,
            "ordinal": int(ordinal),
            "floor": node.get("floor"),
            "committed_action": committed,
            "greedy_action": None if greedy is None else int(greedy),
            "changed_from_greedy": None if greedy is None else int(committed) != int(greedy),
            "observation_path": str(obs_path),
            "source_run": str(source),
            "world_complete": complete,
            "world_status": status,
            "label_kind": "prefix_committed_action",
            "privileged_target": "committed_legal_action_index_only",
            "terminal_win_used": False,
            "obs": obs,
        })
    terminal = None
    if complete and result.get("committed") and result["committed"].get("valid"):
        terminal = {
            "win": result["committed"].get("win"),
            "floor": result["committed"].get("floor"),
            "recorded": True,
            "used_as_training_target": False,
        }
    return {
        "world_id": world_id,
        "seed": seed,
        "status": status,
        "complete": complete,
        "n_examples": len(examples),
        "n_skipped": len(skipped),
        "examples": examples,
        "skipped": skipped,
        "terminal_for_record_only": terminal,
        "baseline_y_win_recorded_only": (result.get("baseline") or {}).get("y_win") if (result.get("baseline") or {}).get("valid_terminal") else None,
        "note": "Incomplete worlds keep finished prefix action labels only; terminals are never imputed.",
    }


def harvest_output(out_dir: Path, allowed=CONTRACT_KEYS) -> dict:
    out_dir = Path(out_dir)
    worlds = []
    examples = []
    for path in sorted((out_dir / "worlds").glob("*/result.json")):
        harvested = harvest_world(path, allowed)
        worlds.append({k: v for k, v in harvested.items() if k != "examples"} | {"n_examples": harvested["n_examples"]})
        examples.extend(harvested["examples"])
        worlds[-1]["examples"] = harvested["examples"]
    # keep examples both nested and flat; callers may drop tensors when writing json
    return {
        "n_worlds": len(worlds),
        "n_complete_worlds": sum(1 for w in worlds if w["complete"]),
        "n_examples": len(examples),
        "n_changed_from_greedy": sum(1 for e in examples if e.get("changed_from_greedy")),
        "worlds": worlds,
        "examples": examples,
        "split": "train",
        "privileged_targets": ["committed_legal_action_index_only"],
        "unused_privileged_fields": ["terminal y_win/floor of incomplete worlds", "teacher value/pwin"],
    }


def examples_without_tensors(bundle: dict) -> dict:
    out = dict(bundle)
    slim = []
    for ex in bundle.get("examples") or []:
        row = {k: v for k, v in ex.items() if k != "obs"}
        obs = ex.get("obs") or {}
        row["num_tokens"] = obs.get("num_tokens")
        row["num_actions"] = obs.get("num_actions")
        slim.append(row)
    out["examples"] = slim
    worlds = []
    for w in bundle.get("worlds") or []:
        ww = dict(w)
        if "examples" in ww:
            ww["n_examples"] = len(ww["examples"])
            ww.pop("examples", None)
        worlds.append(ww)
    out["worlds"] = worlds
    return out
