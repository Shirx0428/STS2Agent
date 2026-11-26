"""Patch a *copy* of MultiDecisionTeacher.cs so eligibility covers more than
CardReward. The repo original (SHA-pinned, protected) is never modified.

Protocol compatibility is preserved on purpose: same prefix semantics over
eligible ordinals, same PUBLIC/nodeN files, same terminal.json fields — but
"eligible" now counts every in-scope out-of-combat decision type, and the
wide set is the DEFAULT so the pinned prepare/study_world orchestrator drives
the wide teacher without modification. Candidate width stays <= 4 and ties
still keep greedy.
"""
from __future__ import annotations

ALLOWED_TEACHER_DECISIONS = (
    "CardSelect", "CardReward", "Rewards", "Map", "Event", "Rest",
    "Shop", "Treasure", "RelicSelect", "BundleSelect", "Other",
)
DEFAULT_TEACHER_DECISIONS = ("CardReward", "Shop", "Rest", "Event", "Map",
                             "Treasure", "RelicSelect", "BundleSelect", "CardSelect")

OLD_LEGAL = ("bool legal=d.Type==DecisionType.CardReward"
             "&&!CombatManager.Instance.IsInProgress"
             "&&enc.B.NumActions==d.Actions.Count"
             "&&d.Actions.Count>=2"
             "&&d.Actions.Any(a=>Skip(a.Label))"
             "&&d.Actions.Any(a=>a.Type==ActionType.SelectCard);")

NEW_LEGAL = ("bool typeEligible=teacherDecisions.Contains(d.Type);"
             "bool rewardShape=d.Type!=DecisionType.CardReward"
             "||(d.Actions.Any(a=>Skip(a.Label))&&d.Actions.Any(a=>a.Type==ActionType.SelectCard));"
             "bool legal=typeEligible&&rewardShape"
             "&&!CombatManager.Instance.IsInProgress"
             "&&enc.B.NumActions==d.Actions.Count"
             "&&d.Actions.Count>=2&&d.Actions.Count<=16;")

ARG_INJECT = ('string seed=arg("--teacher-seed",""),output=arg("--teacher-out",""),model=arg("--model","weights/ironclad.bin"),prefixSpec=arg("--teacher-prefix","");')
ARG_REPLACEMENT = (ARG_INJECT + '\n  string decisionsSpec=arg("--teacher-decisions","'
                   + ",".join(DEFAULT_TEACHER_DECISIONS)
                   + '");var teacherDecisions=new HashSet<DecisionType>(decisionsSpec.Split(\',\',System.StringSplitOptions.RemoveEmptyEntries|System.StringSplitOptions.TrimEntries).Select(s=>(DecisionType)System.Enum.Parse(typeof(DecisionType),s,true)));'
                   '  if(teacherDecisions.Contains(DecisionType.Combat)||teacherDecisions.Contains(DecisionType.None))throw new ArgumentException("--teacher-decisions may never include Combat or None");')

OLD_KIND = 'kind=Skip(d.Actions[i].Label)?"true_skip":d.Actions[i].Type==ActionType.SelectCard?"card":"other"'
NEW_KIND = 'kind=Skip(d.Actions[i].Label)?"true_skip":d.Actions[i].Type==ActionType.SelectCard?"card":d.Actions[i].Type.ToString()'

SCHEMA_RENAMES = (
    ("official frozen greedy except forced prefix at specified CardReward ordinals; offline forced actions only",
     "official frozen greedy except forced prefix at specified eligible out-of-combat decision ordinals; offline forced actions only"),
)

# The prefix terminal schema string "privileged-prefix-card-node-LABEL-only-v1"
# is validation-pinned by the frozen prepare teacher_prefix(); the wide teacher
# keeps that exact schema (the wire protocol is unchanged) and instead ADDS a
# teacher_decisions field so runs are self-describing.
RUNNING_INJECT_OLD = "new{pid=Environment.ProcessId,seed,prefix=prefixSpec,prefix_length=prefixItems.Count,"
RUNNING_INJECT_NEW = "new{pid=Environment.ProcessId,seed,teacher_decisions=decisionsSpec,prefix=prefixSpec,prefix_length=prefixItems.Count,"
PREFIX_RESULT_OLD = 'new{schema="privileged-prefix-card-node-LABEL-only-v1",seed,'
PREFIX_RESULT_NEW = 'new{schema="privileged-prefix-card-node-LABEL-only-v1",teacher_decisions=decisionsSpec,seed,'
TWOSLOT_RESULT_OLD = 'new{schema="privileged-two-card-node-LABEL-only-v1",seed,'
TWOSLOT_RESULT_NEW = 'new{schema="privileged-two-card-node-LABEL-only-v1",teacher_decisions=decisionsSpec,seed,'


class PatchError(ValueError):
    pass


def parse_teacher_decisions(spec: str) -> list[str]:
    names = [s.strip() for s in spec.split(",") if s.strip()]
    if not names:
        raise PatchError("teacher decisions spec is empty")
    for name in names:
        if name not in ALLOWED_TEACHER_DECISIONS:
            raise PatchError(f"decision type not allowed for the teacher: {name}")
    return names


def apply_wide_teacher_patch(src: str) -> str:
    if "teacherDecisions" in src:
        raise PatchError("teacher source already looks wide-patched; refusing twice")
    if src.count(OLD_LEGAL) != 1:
        raise PatchError("eligibility anchor not found exactly once; refusing to invent semantics")
    if src.count(ARG_INJECT) != 1:
        raise PatchError("arg-parsing anchor not found exactly once")
    if src.count(OLD_KIND) != 1:
        raise PatchError("candidate kind anchor not found exactly once")
    for anchor, _ in ((RUNNING_INJECT_OLD, None), (PREFIX_RESULT_OLD, None), (TWOSLOT_RESULT_OLD, None)):
        if src.count(anchor) != 1:
            raise PatchError(f"terminal/running anchor not found exactly once: {anchor[:60]}")
    out = src.replace(ARG_INJECT, ARG_REPLACEMENT, 1)
    out = out.replace(OLD_LEGAL, NEW_LEGAL, 1)
    out = out.replace(OLD_KIND, NEW_KIND, 1)
    out = out.replace(RUNNING_INJECT_OLD, RUNNING_INJECT_NEW, 1)
    out = out.replace(PREFIX_RESULT_OLD, PREFIX_RESULT_NEW, 1)
    out = out.replace(TWOSLOT_RESULT_OLD, TWOSLOT_RESULT_NEW, 1)
    for old, new in SCHEMA_RENAMES:
        if old not in out:
            raise PatchError(f"schema string missing: {old[:60]}")
        out = out.replace(old, new)
    return out
