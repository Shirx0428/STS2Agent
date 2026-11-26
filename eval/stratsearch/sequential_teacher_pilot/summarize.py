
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
