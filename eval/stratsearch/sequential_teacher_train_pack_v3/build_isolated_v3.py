"""Isolated builds for v3: the generalized mixed-play DLL and the wide
decision teacher DLL. Both write only into new eval/stratsearch/ dirs and
verify official/historical/prefix binaries are untouched before and after.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

from mixed_play_patch_v3 import apply_mixed_play_patch_v3
from wide_teacher_patch import apply_wide_teacher_patch

MIXED_DIR_REL = "eval/stratsearch/mixed_play_decisions_v3"
# 4 levels deep so AppContext.BaseDirectory/../../../../ resolves to the repo
# root exactly like binary_teacher_prefix_20261117 (SimBoot gamebin fallback).
WIDE_TEACHER_DIR_REL = "eval/stratsearch/multidecision_teacher/binary_teacher_wide_20261119"
OFFICIAL_PLAY_DLL_REL = "sim/bin/Release/net9.0/Sts2Sim.dll"
OFFICIAL_PLAY_DLL_SHA256 = "f440a0aa2eb93568a6bbc5049deaa2f3c272b408e6d7ab55f2a1c7c5d06c5d63"
ISOLATED_TEACHER_DLL_REL = "eval/stratsearch/multidecision_teacher/binary_teacher_prefix_20261117/Sts2Sim.dll"
HISTORICAL_TEACHER_DLL_REL = "eval/stratsearch/multidecision_teacher/binary_teacher/Sts2Sim.dll"
ISOLATED_TEACHER_DLL_SHA256 = "785c6f7b8b2a7e7499c79dcc250d93749f765a4e72b2ce1e7df7e6b02c930155"
HISTORICAL_TEACHER_DLL_SHA256 = "a1d91654f50bd04360816c34e218b17410d27ac6597f7cff05c9b498ce63b069"
OFFICIAL_TEACHER_SOURCE_REL = "sim/Engine/MultiDecisionTeacher.cs"
OFFICIAL_TEACHER_SOURCE_SHA256 = "cb9b852e75442f1399e5024cabe1da73894801f5314e7e527195a923c917830d"

REQUIRED_REPO_FILES = (
    "sim/Sts2Sim.csproj",
    "sim/Program.cs",
    "sim/Engine/SimMain.cs",
    "sim/Engine/RunDriver.cs",
    "sim/Engine/SimBoot.cs",
    "sim/Engine/GamePatches.cs",
    "shared/Inference/PolicyNet.cs",
    OFFICIAL_TEACHER_SOURCE_REL,
)

TARGETS_XML = """<Project>
  <PropertyGroup>
    <DefaultItemExcludes>$(DefaultItemExcludes);$(MSBuildProjectDirectory)/obj/**;$(MSBuildProjectDirectory)/bin/**;$(MSBuildProjectDirectory)/../shared/obj/**;$(MSBuildProjectDirectory)/../shared/bin/**</DefaultItemExcludes>
  </PropertyGroup>
  <ItemGroup>
    <Compile Remove="$(MSBuildProjectDirectory)/obj/**" />
    <Compile Remove="$(MSBuildProjectDirectory)/bin/**" />
    <Compile Remove="$(RepoRoot)/sim/obj/**" />
    <Compile Remove="$(RepoRoot)/sim/bin/**" />
    <Compile Remove="$(RepoRoot)/shared/obj/**" />
    <Compile Remove="$(RepoRoot)/shared/bin/**" />
  </ItemGroup>
</Project>
"""

GAME_REFS_XML = """    <Reference Include="sts2"><HintPath>$(GameBin)/sts2.dll</HintPath></Reference>
    <Reference Include="GodotSharp"><HintPath>$(GameBin)/GodotSharp.dll</HintPath></Reference>
    <Reference Include="0Harmony"><HintPath>$(GameBin)/0Harmony.dll</HintPath></Reference>
    <Reference Include="SmartFormat"><HintPath>$(GameBin)/SmartFormat.dll</HintPath></Reference>
    <Reference Include="SmartFormat.ZString"><HintPath>$(GameBin)/SmartFormat.ZString.dll</HintPath></Reference>
    <Reference Include="MonoMod.Backports"><HintPath>$(GameBin)/MonoMod.Backports.dll</HintPath></Reference>
    <Reference Include="MonoMod.ILHelpers"><HintPath>$(GameBin)/MonoMod.ILHelpers.dll</HintPath></Reference>
    <Reference Include="Sentry"><HintPath>$(GameBin)/Sentry.dll</HintPath></Reference>
    <Reference Include="Steamworks.NET"><HintPath>$(GameBin)/Steamworks.NET.dll</HintPath></Reference>
    <Reference Include="JetBrains.Annotations"><HintPath>$(GameBin)/JetBrains.Annotations.dll</HintPath></Reference>
    <Reference Include="System.IO.Hashing"><HintPath>$(GameBin)/System.IO.Hashing.dll</HintPath></Reference>
"""

CSPROJ_TEMPLATE = """<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net9.0</TargetFramework>
    <Nullable>enable</Nullable>
    <ImplicitUsings>enable</ImplicitUsings>
    <AllowUnsafeBlocks>true</AllowUnsafeBlocks>
    <LangVersion>13.0</LangVersion>
    <ServerGarbageCollection>false</ServerGarbageCollection>
    <ConcurrentGarbageCollection>false</ConcurrentGarbageCollection>
    <TieredPGO>true</TieredPGO>
    <InvariantGlobalization>false</InvariantGlobalization>
    <NoWarn>$(NoWarn);CS8500;CS0436</NoWarn>
    <EnableDefaultCompileItems>false</EnableDefaultCompileItems>
    <EnableDefaultEmbeddedResourceItems>false</EnableDefaultEmbeddedResourceItems>
    <GameVersion Condition="'$(GameVersion)' == ''">v0.107.1</GameVersion>
    <RepoRoot Condition="'$(RepoRoot)' == ''">{repo_root}</RepoRoot>
    <GameBin>$(RepoRoot)/gamebin/$(GameVersion)</GameBin>
  </PropertyGroup>
  <ItemGroup>
    <Compile Include="$(RepoRoot)/sim/Program.cs" />
    <Compile Include="$(RepoRoot)/sim/Engine/**/*.cs" Exclude="{engine_excludes}" />
    <Compile Include="$(MSBuildProjectDirectory)/SimMain.cs" />
{extra_compiles}    <Compile Include="$(RepoRoot)/sim/GodotShim/**/*.cs" />
    <Compile Include="$(RepoRoot)/shared/**/*.cs" />
  </ItemGroup>
  <ItemGroup>
    <Reference Include="sts2"><HintPath>$(GameBin)/sts2.dll</HintPath></Reference>
    <Reference Include="GodotSharp"><HintPath>$(GameBin)/GodotSharp.dll</HintPath></Reference>
    <Reference Include="0Harmony"><HintPath>$(GameBin)/0Harmony.dll</HintPath></Reference>
    <Reference Include="SmartFormat"><HintPath>$(GameBin)/SmartFormat.dll</HintPath></Reference>
    <Reference Include="SmartFormat.ZString"><HintPath>$(GameBin)/SmartFormat.ZString.dll</HintPath></Reference>
    <Reference Include="MonoMod.Backports"><HintPath>$(GameBin)/MonoMod.Backports.dll</HintPath></Reference>
    <Reference Include="MonoMod.ILHelpers"><HintPath>$(GameBin)/MonoMod.ILHelpers.dll</HintPath></Reference>
    <Reference Include="Sentry"><HintPath>$(GameBin)/Sentry.dll</HintPath></Reference>
    <Reference Include="Steamworks.NET"><HintPath>$(GameBin)/Steamworks.NET.dll</HintPath></Reference>
    <Reference Include="JetBrains.Annotations"><HintPath>$(GameBin)/JetBrains.Annotations.dll</HintPath></Reference>
    <Reference Include="System.IO.Hashing"><HintPath>$(GameBin)/System.IO.Hashing.dll</HintPath></Reference>
  </ItemGroup>
</Project>
"""


class BuildRefuse(RuntimeError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot_protected(repo: Path) -> dict:
    expected = {
        OFFICIAL_PLAY_DLL_REL: OFFICIAL_PLAY_DLL_SHA256,
        HISTORICAL_TEACHER_DLL_REL: HISTORICAL_TEACHER_DLL_SHA256,
        ISOLATED_TEACHER_DLL_REL: ISOLATED_TEACHER_DLL_SHA256,
        OFFICIAL_TEACHER_SOURCE_REL: OFFICIAL_TEACHER_SOURCE_SHA256,
    }
    rows = {}
    for rel, digest in expected.items():
        path = repo / rel
        rec = {"exists": path.is_file(), "sha256": sha256(path) if path.is_file() else None,
               "expected": digest, "matches_expected": False}
        rec["matches_expected"] = rec["sha256"] == digest
        if not rec["exists"] or not rec["matches_expected"]:
            raise BuildRefuse(f"protected file missing or changed: {rel}")
        rows[rel] = rec
    return rows


def assert_protected_unchanged(repo: Path, before: dict, stage: str) -> None:
    after = snapshot_protected(repo)
    if after != before:
        raise BuildRefuse(f"protected file changed during {stage}")


def find_dotnet() -> str:
    return shutil.which("dotnet") or os.path.expanduser("~/.dotnet/dotnet")


def _check_inputs(repo: Path):
    missing = [rel for rel in REQUIRED_REPO_FILES if not (repo / rel).is_file()]
    if missing:
        raise BuildRefuse("missing repo sources: " + json.dumps(missing))
    if not (repo / "gamebin" / "v0.107.1" / "sts2.dll").is_file():
        raise BuildRefuse("missing gamebin/v0.107.1/sts2.dll")


def _isolated_build(repo: Path, root: Path, simmain_src: str, extra_files: dict[str, str],
                    engine_excludes: str, meta_name: str, timeout=900) -> dict:
    before = snapshot_protected(repo)
    _check_inputs(repo)
    root.mkdir(parents=True, exist_ok=True)
    (root / "SimMain.cs").write_text(simmain_src)
    for name, text in extra_files.items():
        (root / name).write_text(text)
    csproj_text = CSPROJ_TEMPLATE.format(
        repo_root=str(repo.resolve()).replace("\\", "/"),
        engine_excludes=engine_excludes,
        extra_compiles="".join(f'    <Compile Include="$(MSBuildProjectDirectory)/{name}" />\n' for name in extra_files),
    )
    (root / "Sts2Sim.csproj").write_text(csproj_text)
    (root / "exclude-generated.compile.targets").write_text(TARGETS_XML)
    dotnet = find_dotnet()
    cmd = [dotnet, "build", str(root / "Sts2Sim.csproj"), "-c", "Release", "-o", str(root),
           f"-p:RepoRoot={repo.resolve()}",
           f"-p:BaseIntermediateOutputPath={root}/obj/",
           f"-p:BaseOutputPath={root}/bin-build/",
           f"-p:CustomBeforeMicrosoftCommonTargets={root}/exclude-generated.compile.targets"]
    proc = subprocess.run(cmd, cwd=str(repo), text=True, capture_output=True, timeout=timeout)
    log = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    (root / "build.log").write_text(log)
    assert_protected_unchanged(repo, before, "dotnet build")
    dll = root / "Sts2Sim.dll"
    if proc.returncode != 0 or not dll.is_file():
        raise BuildRefuse("isolated build failed; log tail:\n" + log[-4000:])
    meta = {"dll": str(dll), "dll_sha256": sha256(dll), "isolated_output": str(root),
            "command": cmd, "protected_unchanged": True}
    (root / meta_name).write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def build_mixed_play_dll_v3(repo: Path) -> dict:
    """Mixed-play DLL: student routes a configurable decision set; the
    privileged teacher cases are stripped from the play build."""
    repo = Path(repo)
    before = snapshot_protected(repo)
    src = (repo / "sim/Engine/SimMain.cs").read_text()
    patched = apply_mixed_play_patch_v3(src)
    root = repo / MIXED_DIR_REL
    meta = _isolated_build(repo, root, patched, {},
                           engine_excludes=f"$(RepoRoot)/sim/Engine/SimMain.cs;$(RepoRoot)/sim/Engine/MultiDecisionTeacher.cs",
                           meta_name="mixed_play_v3.meta.json")
    meta["simmain_source"] = "sim/Engine/SimMain.cs + apply_mixed_play_patch_v3"
    (root / "mixed_play_v3.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    assert_protected_unchanged(repo, before, "mixed v3 final")
    return meta


def build_wide_teacher_dll(repo: Path) -> dict:
    """Wide decision teacher DLL: unmodified SimMain dispatch (teachermulti
    kept) plus a patched *copy* of MultiDecisionTeacher.cs."""
    repo = Path(repo)
    before = snapshot_protected(repo)
    simmain = (repo / "sim/Engine/SimMain.cs").read_text()
    if sha256(repo / OFFICIAL_TEACHER_SOURCE_REL) != OFFICIAL_TEACHER_SOURCE_SHA256:
        raise BuildRefuse("teacher source hash drifted from the pinned value")
    teacher_src = (repo / OFFICIAL_TEACHER_SOURCE_REL).read_text()
    patched_teacher = apply_wide_teacher_patch(teacher_src)
    root = repo / WIDE_TEACHER_DIR_REL
    meta = _isolated_build(repo, root, simmain,
                           {"MultiDecisionTeacher.cs": patched_teacher},
                           engine_excludes=f"$(RepoRoot)/sim/Engine/SimMain.cs;$(RepoRoot)/sim/Engine/MultiDecisionTeacher.cs",
                           meta_name="wide_teacher.meta.json")
    meta["teacher_source"] = "sim/Engine/MultiDecisionTeacher.cs + apply_wide_teacher_patch (copy)"
    meta["teacher_source_sha256_pinned"] = OFFICIAL_TEACHER_SOURCE_SHA256
    (root / "wide_teacher.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    assert_protected_unchanged(repo, before, "wide teacher final")
    return meta


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def ensure_mixed_play_dll_v3(repo: Path) -> dict:
    return _ensure(repo, MIXED_DIR_REL, build_mixed_play_dll_v3, "mixed_play_v3.meta.json")


def ensure_wide_teacher_dll(repo: Path) -> dict:
    return _ensure(repo, WIDE_TEACHER_DIR_REL, build_wide_teacher_dll, "wide_teacher.meta.json")


def _ensure(repo: Path, dir_rel: str, builder, meta_name: str) -> dict:
    root = repo / dir_rel
    dll = root / "Sts2Sim.dll"
    meta_path = root / meta_name
    if dll.is_file() and meta_path.is_file():
        snapshot_protected(repo)
        return {**json.loads(meta_path.read_text()), "reused_existing": True}
    return builder(repo)
