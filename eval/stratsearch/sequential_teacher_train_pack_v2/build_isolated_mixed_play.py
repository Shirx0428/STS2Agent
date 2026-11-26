"""Isolated build of a mixed-play Sts2Sim.dll. Never writes official or historical binaries."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from mixed_play_patch import PatchError, apply_mixed_play_patch

MIXED_DIR_REL = "eval/stratsearch/mixed_play_cardreward_v2"
OFFICIAL_PLAY_DLL_REL = "sim/bin/Release/net9.0/Sts2Sim.dll"
OFFICIAL_PLAY_DLL_SHA256 = "f440a0aa2eb93568a6bbc5049deaa2f3c272b408e6d7ab55f2a1c7c5d06c5d63"
ISOLATED_TEACHER_DLL_REL = "eval/stratsearch/multidecision_teacher/binary_teacher_prefix_20261117/Sts2Sim.dll"
HISTORICAL_TEACHER_DLL_REL = "eval/stratsearch/multidecision_teacher/binary_teacher/Sts2Sim.dll"
ISOLATED_TEACHER_DLL_SHA256 = "785c6f7b8b2a7e7499c79dcc250d93749f765a4e72b2ce1e7df7e6b02c930155"
HISTORICAL_TEACHER_DLL_SHA256 = "a1d91654f50bd04360816c34e218b17410d27ac6597f7cff05c9b498ce63b069"

# Source files that must already exist in the WSL repo to compile. This pack
# does not ship the game or unpublished weights. If any are missing, copy the
# listed paths from the existing sts2ai checkout into Windows Downloads only as
# a transfer bag for the WSL repo — never distribute gamebin or weights.
REQUIRED_REPO_FILES = (
    "sim/Sts2Sim.csproj",
    "sim/Program.cs",
    "sim/Engine/SimMain.cs",
    "sim/Engine/RunDriver.cs",
    "sim/Engine/SimBoot.cs",
    "sim/Engine/GamePatches.cs",
    "shared/Inference/PolicyNet.cs",
)
REQUIRED_REPO_GLOBS = (
    "sim/Engine/*.cs",
    "sim/GodotShim/*.cs",
    "shared/**/*.cs",
)
REQUIRED_LOCAL_GAMEBIN = "gamebin/v0.107.1"
FORBIDDEN_OUTPUTS = (
    OFFICIAL_PLAY_DLL_REL,
    HISTORICAL_TEACHER_DLL_REL,
    ISOLATED_TEACHER_DLL_REL,
    "eval/stratsearch/multidecision_teacher/binary_teacher/Sts2Sim.dll.bak-20261117",
    "weights/ironclad.bin",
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
    <Compile Include="$(RepoRoot)/sim/Engine/**/*.cs" Exclude="$(RepoRoot)/sim/Engine/SimMain.cs;$(RepoRoot)/sim/Engine/MultiDecisionTeacher.cs" />
    <Compile Include="$(MSBuildProjectDirectory)/SimMain.cs" />
    <Compile Include="$(RepoRoot)/sim/GodotShim/**/*.cs" />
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
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def missing_build_inputs(repo: Path) -> dict:
    missing_files = [rel for rel in REQUIRED_REPO_FILES if not (repo / rel).is_file()]
    # Engine/GodotShim/shared must have at least the named files; also list empty dirs.
    empty_or_missing_dirs = []
    if not (repo / "sim/Engine").is_dir():
        empty_or_missing_dirs.append("sim/Engine/")
    if not (repo / "sim/GodotShim").is_dir():
        empty_or_missing_dirs.append("sim/GodotShim/")
    if not (repo / "shared").is_dir():
        empty_or_missing_dirs.append("shared/")
    gamebin = repo / REQUIRED_LOCAL_GAMEBIN
    gamebin_ok = gamebin.is_dir() and (gamebin / "sts2.dll").is_file()
    return {
        "missing_source_files": missing_files,
        "missing_source_dirs": empty_or_missing_dirs,
        "gamebin_present": gamebin_ok,
        "gamebin": REQUIRED_LOCAL_GAMEBIN,
        "downloads_transfer_list": missing_files + [d + "*.cs" for d in empty_or_missing_dirs],
        "note": (
            "This pack does not ship gamebin or official weights. If sim/ or shared/ sources "
            "are missing from the WSL repo, copy only those listed source files into Windows "
            "Downloads and then into the WSL checkout. Do not copy or share gamebin/ or weights/."
        ),
    }


def snapshot_protected_bins(repo: Path) -> dict:
    rows = {}
    expected = {
        OFFICIAL_PLAY_DLL_REL: OFFICIAL_PLAY_DLL_SHA256,
        HISTORICAL_TEACHER_DLL_REL: HISTORICAL_TEACHER_DLL_SHA256,
        ISOLATED_TEACHER_DLL_REL: ISOLATED_TEACHER_DLL_SHA256,
    }
    for rel, digest in expected.items():
        path = repo / rel
        rec = {"path": str(path), "exists": path.is_file(), "sha256": sha256(path) if path.is_file() else None,
               "expected": digest}
        rec["matches_expected"] = rec["sha256"] == digest
        rows[rel] = rec
    return rows


def assert_protected_bins(repo: Path, before: dict, stage: str) -> None:
    after = snapshot_protected_bins(repo)
    problems = []
    for rel, rec in after.items():
        old = before.get(rel) or {}
        if rec != old or not rec.get("matches_expected"):
            problems.append({"stage": stage, "rel": rel, "before": old, "after": rec})
    if problems:
        raise BuildRefuse("protected official/historical/teacher DLL changed or mismatched during isolated mixed-play build: "
                          + json.dumps(problems, indent=2))


def find_dotnet() -> str:
    return shutil.which("dotnet") or os.path.expanduser("~/.dotnet/dotnet")


def isolated_paths(repo: Path) -> dict:
    root = repo / MIXED_DIR_REL
    return {
        "root": root,
        "simmain": root / "SimMain.cs",
        "csproj": root / "Sts2Sim.csproj",
        "targets": root / "exclude-generated.compile.targets",
        "obj": root / "obj",
        "bin_build": root / "bin-build",
        "dll": root / "Sts2Sim.dll",
        "meta": root / "mixed_play.meta.json",
    }


def write_isolated_sources(repo: Path) -> dict:
    missing = missing_build_inputs(repo)
    if missing["missing_source_files"] or missing["missing_source_dirs"] or not missing["gamebin_present"]:
        raise BuildRefuse("cannot isolate-build mixed play; missing inputs: " + json.dumps(missing, indent=2))
    official_simmain = repo / "sim/Engine/SimMain.cs"
    try:
        patched = apply_mixed_play_patch(official_simmain.read_text())
    except PatchError as exc:
        raise BuildRefuse(f"refusing to patch sim/Engine/SimMain.cs: {exc}") from exc
    paths = isolated_paths(repo)
    root = paths["root"]
    root.mkdir(parents=True, exist_ok=True)
    # Never place outputs under official sim/bin or teacher binary dirs.
    for rel in FORBIDDEN_OUTPUTS:
        if root.resolve() == (repo / rel).resolve() or str(root.resolve()).startswith(str((repo / rel).parent.resolve()) + os.sep) and "sim/bin" in rel:
            raise BuildRefuse(f"refusing mixed-play output path that would collide with {rel}")
    paths["simmain"].write_text(patched)
    repo_root = str(repo.resolve()).replace("\\", "/")
    paths["csproj"].write_text(CSPROJ_TEMPLATE.format(repo_root=repo_root))
    paths["targets"].write_text(TARGETS_XML)
    return {"simmain_sha256_original": sha256(official_simmain), "patched_simmain": str(paths["simmain"])}


def build_mixed_play_dll(repo: Path, *, dotnet: str | None = None, timeout=600) -> dict:
    repo = Path(repo)
    before = snapshot_protected_bins(repo)
    written = write_isolated_sources(repo)
    paths = isolated_paths(repo)
    dotnet = dotnet or find_dotnet()
    if not os.path.isfile(dotnet) and shutil.which(dotnet) is None:
        # os.path.isfile works for ~/.dotnet/dotnet; which may be None if we used expanduser path
        if not Path(dotnet).is_file():
            raise BuildRefuse(f"dotnet not found: {dotnet}")
    cmd = [
        dotnet, "build", str(paths["csproj"]),
        "-c", "Release",
        "-o", str(paths["root"]),
        f"-p:RepoRoot={repo.resolve()}",
        f"-p:BaseIntermediateOutputPath={paths['obj']}/",
        f"-p:BaseOutputPath={paths['bin_build']}/",
        f"-p:CustomBeforeMicrosoftCommonTargets={paths['targets']}",
    ]
    proc = subprocess.run(cmd, cwd=str(repo), text=True, capture_output=True, timeout=timeout)
    log = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    (paths["root"] / "build.log").write_text(log)
    try:
        assert_protected_bins(repo, before, "after_dotnet_build")
    except BuildRefuse:
        raise
    if proc.returncode != 0 or not paths["dll"].is_file():
        raise BuildRefuse("isolated mixed-play build failed; official/historical DLLs were left unchanged. log tail:\n" + log[-4000:])
    # Confirm we did not write the official path
    if paths["dll"].resolve() == (repo / OFFICIAL_PLAY_DLL_REL).resolve():
        raise BuildRefuse("mixed-play output resolved to official sim/bin; refusing")
    meta = {
        "mixed_play_dll": str(paths["dll"]),
        "mixed_play_dll_sha256": sha256(paths["dll"]),
        "simmain_sha256_original": written["simmain_sha256_original"],
        "isolated_output": str(paths["root"]),
        "official_play_dll_unchanged": True,
        "historical_teacher_dll_unchanged": True,
        "isolated_teacher_dll_unchanged": True,
        "command": cmd,
    }
    paths["meta"].write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def ensure_mixed_play_dll(repo: Path, *, force=False, dotnet=None) -> dict:
    paths = isolated_paths(repo)
    if paths["dll"].is_file() and paths["meta"].is_file() and not force:
        meta = json.loads(paths["meta"].read_text())
        if Path(meta.get("mixed_play_dll") or "") == paths["dll"] and paths["dll"].is_file():
            snapshot_protected_bins(repo)  # still report
            return {**meta, "reused_existing": True}
    return build_mixed_play_dll(repo, dotnet=dotnet)
