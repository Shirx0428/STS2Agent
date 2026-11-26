"""Isolated build of the combat fork-search DLL (combatsearchplay mode)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

PACK = Path(__file__).resolve().parent
sys.path.insert(0, str(PACK.parent / "dagger_pack_v4"))
sys.path.insert(0, str(PACK.parent / "sequential_teacher_train_pack_v3"))

from build_isolated_v3 import BuildRefuse, _isolated_build, snapshot_protected  # noqa: E402

COMBAT_DIR_REL = "eval/stratsearch/multidecision_teacher/binary_combat_search_20261120"
ANCHOR = 'case "teachermulti":'
CASE = 'case "combatsearchplay":\n                CombatForkSearch.Run(Arg, pump, vocab, print);\n                break;\n            '


def patch_simmain(src: str) -> str:
    if "combatsearchplay" in src:
        raise BuildRefuse("already patched")
    if src.count(ANCHOR) != 1:
        raise BuildRefuse("anchor not found exactly once")
    return src.replace(ANCHOR, CASE + ANCHOR, 1)


def build_combat_search_dll(repo: Path) -> dict:
    repo = Path(repo)
    before = snapshot_protected(repo)
    simmain = patch_simmain((repo / "sim/Engine/SimMain.cs").read_text())
    src = (PACK / "CombatForkSearch.cs").read_text()
    root = repo / COMBAT_DIR_REL
    meta = _isolated_build(repo, root, simmain, {"CombatForkSearch.cs": src},
                           engine_excludes="$(RepoRoot)/sim/Engine/SimMain.cs",
                           meta_name="combat_search.meta.json")
    meta["source"] = str(PACK / "CombatForkSearch.cs")
    (root / "combat_search.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    snapshot_protected(repo)
    return meta


if __name__ == "__main__":
    print(json.dumps(build_combat_search_dll(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()), indent=2))
