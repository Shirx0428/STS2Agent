"""Harvest listwise CardReward groups from a sequential-teacher collection.

Each group is one teacher node: the public observation plus the rolled-out
terminal outcome of every candidate the teacher evaluated. Outcomes come from
privileged single-future rollouts; invalid or missing terminals are dropped,
never imputed. This reuses an existing collection (e.g. sequential_teacher_
train_v2) so pairwise/listwise training needs no new game calls.
"""
from __future__ import annotations

import json
from pathlib import Path

from features import CONTRACT_KEYS, load_observation


def _read_json(path: Path):
    return json.loads(Path(path).read_text())


def harvest_groups(collection_dir: Path, allowed=CONTRACT_KEYS) -> dict:
    collection_dir = Path(collection_dir)
    worlds_dir = collection_dir / "worlds"
    if not worlds_dir.is_dir():
        raise FileNotFoundError(f"no worlds/ under {collection_dir}; pass the run output dir")
    groups = []
    worlds = []
    for path in sorted(worlds_dir.glob("*/result.json")):
        result = _read_json(path)
        row = result.get("row") or {}
        world_id = row.get("id") or path.parent.name
        n_nodes = n_pairs = 0
        for node in result.get("nodes") or []:
            ordinal = node.get("eligible_ordinal") or node.get("n")
            committed = node.get("committed_action")
            greedy = node.get("greedy_action")
            evals = node.get("evals") or []
            if ordinal is None or committed is None or not evals:
                continue
            candidates = []
            obs = obs_path = None
            for ev in evals:
                if not ev.get("valid") or ev.get("win") not in (0, 1):
                    continue
                out = ev.get("output")
                if not out:
                    continue
                if obs is None:
                    p = Path(out) / "PUBLIC" / f"node{int(ordinal)}.observation.json"
                    try:
                        obs = load_observation(p, allowed)
                        obs_path = str(p)
                    except (OSError, ValueError, KeyError):
                        obs = False
                candidates.append({
                    "index": int(ev["action"]),
                    "win": int(ev["win"]),
                    "floor": ev.get("floor"),
                    "steps": ev.get("steps"),
                    "greedy": bool(ev.get("greedy")) or int(ev["action"]) == int(greedy or -1),
                })
            if obs is None or obs is False or len(candidates) < 2:
                continue
            if not all(0 <= c["index"] < obs["num_actions"] for c in candidates):
                continue
            committed = int(committed)
            if not (0 <= committed < obs["num_actions"]):
                continue
            wins = {c["win"] for c in candidates}
            n_pairs += sum(candidates[i]["win"] != candidates[j]["win"]
                           for i in range(len(candidates)) for j in range(i + 1, len(candidates)))
            groups.append({
                "world_id": world_id,
                "seed": row.get("seed"),
                "ordinal": int(ordinal),
                "floor": node.get("floor"),
                "committed_action": committed,
                "greedy_action": None if greedy is None else int(greedy),
                "changed_from_greedy": None if greedy is None else int(committed) != int(greedy),
                "observation_path": obs_path,
                "full_action_count": node.get("full_action_count"),
                "candidates": candidates,
                "obs": obs,
            })
            n_nodes += 1
        worlds.append({
            "world_id": world_id,
            "seed": row.get("seed"),
            "complete": bool(result.get("complete")),
            "n_groups": n_nodes,
            "n_outcome_pairs": n_pairs,
        })
    return {
        "collection_dir": str(collection_dir),
        "n_worlds": len(worlds),
        "n_groups": len(groups),
        "n_outcome_pairs": sum(w["n_outcome_pairs"] for w in worlds),
        "n_changed_from_greedy": sum(1 for g in groups if g["changed_from_greedy"]),
        "worlds": worlds,
        "groups": groups,
        "label_kind": "branch_terminal_listwise",
        "note": "single-future privileged rollouts; ties are downweighted at training time, never imputed",
    }


def groups_without_tensors(bundle: dict) -> dict:
    out = dict(bundle)
    out["groups"] = [{k: v for k, v in g.items() if k != "obs"} for g in bundle["groups"]]
    return out
