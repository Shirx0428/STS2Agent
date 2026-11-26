#!/usr/bin/env python3
"""Pre-registered replication of gate_v3 with a fresh, larger panel.

Same arms, same DLLs, same student, same decision rule as gate_v3 — only the
panel differs: n=256 new seeds drawn with a new fixed sampler seed, excluding
the entire prior union PLUS the 64 seeds of gate_v3_20261119. Purpose:
estimate the effect size and confirm the signal is not single-panel luck.
This panel is also never re-rolled and never merged with gate_v3.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import run_gate_v3 as g

PACK = Path(__file__).resolve().parent

N_REPLICATION = 256
SAMPLER_SEED_REPLICATION = 202611192300
OUT_NAME_REPLICATION = "gate_v3_replication_20261119"
GATE_V3_CONFIG_REL = "eval/stratsearch/gate_v3_20261119/config.json"

g.N_PAIRED_SEEDS = N_REPLICATION
g.SAMPLER_SEED = SAMPLER_SEED_REPLICATION
g.OUT_NAME = OUT_NAME_REPLICATION
g.GATE_BUDGET_SECONDS = 150 * 60
g.WORKERS = 6
g.FORBIDDEN_WRITE_PREFIXES = g.FORBIDDEN_WRITE_PREFIXES + (
    "eval/stratsearch/gate_v3_20261119/",
)

_original_build = g.build_exclusions


def build_exclusions_with_gate(repo: Path):
    proto, excl = _original_build(repo)
    cfg = json.loads((repo / GATE_V3_CONFIG_REL).read_text())
    union = set(excl["union"])
    sources = list(excl["sources"])
    added = []
    for row in cfg.get("panel") or []:
        seed, numeric = row["seed"], int(row["numeric_seed"])
        if proto.from_number(numeric) != seed or proto.to_number(seed) != numeric:
            raise g.Refuse(f"gate_v3 panel seed failed protocol: {seed}")
        union.add(numeric)
        added.append(seed)
    sources.append({
        "path": GATE_V3_CONFIG_REL,
        "required": True,
        "count": len(added),
        "sha256": g.sha256(repo / GATE_V3_CONFIG_REL),
        "reason": "gate_v3 first panel; never reused, never merged",
    })
    excl = dict(excl)
    excl["union"] = union
    excl["sources"] = sources
    excl["union_count"] = len(union)
    return proto, excl


g.build_exclusions = build_exclusions_with_gate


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
    report["replication_of"] = "gate_v3_20261119"
    report["n_paired_seeds"] = N_REPLICATION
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
