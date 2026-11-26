"""Isolated build of the DAgger fork-teacher DLL.

Compiles the repo tree (minus SimMain.cs) plus a SimMain.cs copy with one
added dispatch case ("daggerfork") and the pack's DaggerForkTeacher.cs.
Never writes official or historical binaries; the 4-level-deep output dir
matches the prefix-teacher layout so SimBoot's gamebin fallback resolves.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PACK = Path(__file__).resolve().parent
sys.path.insert(0, str(PACK.parent / "sequential_teacher_train_pack_v3"))

from build_isolated_v3 import (  # noqa: E402
    BuildRefuse, _isolated_build, snapshot_protected,
)

DAGGER_DIR_REL = "eval/stratsearch/multidecision_teacher/binary_teacher_dagger_v4_20261119"
ANCHOR = 'case "teachermulti":'
CASE = 'case "daggerfork":\n                DaggerForkTeacher.Run(Arg, pump, vocab, print);\n                break;\n            '


def patch_simmain(src: str) -> str:
    if "daggerfork" in src:
        raise BuildRefuse("SimMain.cs already has a daggerfork case; refusing twice")
    if src.count(ANCHOR) != 1:
        raise BuildRefuse("teachermulti anchor not found exactly once")
    return src.replace(ANCHOR, CASE + ANCHOR, 1)


def build_dagger_teacher_dll(repo: Path) -> dict:
    repo = Path(repo)
    before = snapshot_protected(repo)
    src = (repo / "sim/Engine/SimMain.cs").read_text()
    simmain = patch_simmain(src)
    teacher_src = (PACK / "DaggerForkTeacher.cs").read_text()
    root = repo / DAGGER_DIR_REL
    meta = _isolated_build(repo, root, simmain,
                           {"DaggerForkTeacher.cs": teacher_src},
                           engine_excludes="$(RepoRoot)/sim/Engine/SimMain.cs",
                           meta_name="dagger_teacher.meta.json")
    meta["dagger_teacher_source"] = str(PACK / "DaggerForkTeacher.cs")
    meta["simmain_patch"] = "insert daggerfork dispatch case before teachermulti"
    (root / "dagger_teacher.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    snapshot_protected(repo)
    return meta


def ensure_dagger_teacher_dll(repo: Path) -> dict:
    repo = Path(repo)
    root = repo / DAGGER_DIR_REL
    meta_path = root / "dagger_teacher.meta.json"
    if (root / "Sts2Sim.dll").is_file() and meta_path.is_file():
        snapshot_protected(repo)
        return {**json.loads(meta_path.read_text()), "reused_existing": True}
    return build_dagger_teacher_dll(repo)


if __name__ == "__main__":
    print(json.dumps(ensure_dagger_teacher_dll(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()), indent=2))
