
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
