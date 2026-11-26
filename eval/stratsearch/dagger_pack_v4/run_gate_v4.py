#!/usr/bin/env python3
"""Pre-registered gate for the v4 DAgger student (n=256, fresh panel).

Same arms/rule as gate_v3: official DLL+weights vs isolated mixed DLL with
the v4 student routing the nine out-of-combat types. New sampler seed;
excludes the entire prior union, both gate panels, and the v4 DAgger train
seeds. Decision rule identical; never re-rolled, never merged.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PACK_V3 = Path(__file__).resolve().parent.parent / "sequential_teacher_train_pack_v3"
sys.path.insert(0, str(PACK_V3))

import run_gate_v3 as g

PACK = Path(__file__).resolve().parent

g.N_PAIRED_SEEDS = 256
g.SAMPLER_SEED = 202611203000
g.OUT_NAME = "gate_v4_20261120"
g.GATE_BUDGET_SECONDS = 150 * 60
g.STUDENT_REL = "eval/stratsearch/dagger_train_v4/student/student.bin"
g.PROTECTED_RELATIVE = tuple(
    p if p != "eval/stratsearch/sequential_teacher_train_v3/student/student.bin" else g.STUDENT_REL
    for p in g.PROTECTED_RELATIVE)
g.FORBIDDEN_WRITE_PREFIXES = g.FORBIDDEN_WRITE_PREFIXES + (
    "eval/stratsearch/gate_v3_20261119/",
    "eval/stratsearch/gate_v3_replication_20261119/",
    "eval/stratsearch/dagger_train_v4/",
)

_original_build = g.build_exclusions


def build_exclusions_v4(repo: Path):
    proto, excl = _original_build(repo)
    union = set(excl["union"])
    sources = list(excl["sources"])
    for rel, panel_key in (("eval/stratsearch/gate_v3_20261119/config.json", "panel"),
                           ("eval/stratsearch/gate_v3_replication_20261119/config.json", "panel"),
                           ("eval/stratsearch/dagger_train_v4/config.json", "seeds")):
        cfg = json.loads((repo / rel).read_text())
        rows = cfg.get(panel_key) or []
        for row in rows:
            seed, numeric = row["seed"], int(row["numeric_seed"])
            if proto.from_number(numeric) != seed:
                raise g.Refuse(f"panel seed failed protocol: {seed}")
            union.add(numeric)
        sources.append({"path": rel, "required": True, "count": len(rows),
                        "sha256": g.sha256(repo / rel), "reason": "prior gate/train panel; excluded"})
    excl = dict(excl)
    excl["union"] = union
    excl["sources"] = sources
    excl["union_count"] = len(union)
    return proto, excl


g.build_exclusions = build_exclusions_v4


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--start", action="store_true")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(g.PACK_V2))
    repo = g.locate_repo(a.repo or None)
    report = g.check(repo)
    report["gate_for"] = "dagger_train_v4 student"
    print(json.dumps(report, indent=2), flush=True)
    if a.check:
        return 0
    if report["output_exists"]:
        raise g.Refuse("output directory already exists; not starting")
    return 0 if g.run_gate(repo).get("success") else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except g.Refuse as exc:
        print("REFUSE:", exc, file=sys.stderr)
        sys.exit(2)
