# STS2Agent

基于 [sts2ai](https://github.com/HalfVulpes/sts2ai)（zero-search STS2 agent）的研究续作：在原始 v1.0 代码之上，于 2026-11 进行了一条完整的教师监督 / 干预面 / 战斗门控实验线，目标是将铁甲（Ironclad）A10 的在线胜率从官方基线（约 **15.59%**，399/2560）向 50% 推进。

## 原始工作（Original work）

本仓库 fork 自 [HalfVulpes/sts2ai](https://github.com/HalfVulpes/sts2ai)，其原始代码为论文
**Zero-Search Reinforcement Learning for Slay the Spire 2 with Failure-Driven Restarts**
（Xiangqin Chen、Zhengxuan Xie，滑铁卢大学，2026-11；[arXiv:2611.12088](https://arxiv.org/abs/2611.12088)）
的 v1.0 发布代码，许可证 **GPL-2.0-only**（随仓库继承）。

- 原始内容即 git 历史中的两个提交：`d667489`（STS2 AI v1.0 代码）与 `ab06220`（引用信息），本 fork **未改动其中任何文件**（`sim/`、`train/`、`shared/`、`mod/`、`tools/`、`tests/` 及根级 `LICENSE`/`CITATION.cff` 等全部保持原样）。
- 原始 README 全文见下方分隔线之后；引用请按 [CITATION.cff](CITATION.cff) 引用原论文。
- 游戏文件不分发：使用前需按原始 README 导入自己的《Slay the Spire 2》v0.107.1 副本。

## 本 fork 的修改（2026-11-13 → 11-23）

### 1. 机制源码（`sim/Engine/`，15 个新文件 + 宿主接线）

| 文件 | 用途 |
|---|---|
| `MultiDecisionTeacher.cs` | 特权多决策教师：在每个决策点以重采样未来取期望，产出逐决策教师标签（离线上界研究，不直接部署） |
| `CardInterventionCollector.cs` / `OfflinePairedCollector.cs` | CardReward 干预采集；同 seed 配对的离线数据采集 |
| `CriticDataCollector.cs` / `PublicCriticRecord.cs` | critic 训练数据采集；仅含公开特征的 critic 记录 |
| `PublicObservationLedger.cs` | 冻结"玩家可见信息"边界：特征导出只允许读公开 ObsBuilder 数组 |
| `VisibleCounterfactual.cs` / `VisibleBoundaryDiagnostics.cs` | 可见信息反事实与边界诊断 |
| `AuditedEventPredicates.cs` / `EventPredicateForkChecks.cs` / `PosteriorReferenceChecks.cs` / `SamplingUnitChecks.cs` | 事件谓词与采样单元的分叉审计，保证无隐藏信息渗漏 |
| `FutureSampling.cs` / `InterventionDraw.cs` | 未来重采样；与游戏 RNG 完全隔离的实验专用 RNG |
| `StratSearch.cs` | `stratsearch` 宿主子命令（`SimMain.cs`/`RunDriver.cs` 各接线数行） |

另有 `scripts/launch_ironclad_hi.sh`、`scripts/supervise_ironclad_hi.sh`（`_hi` 续训的启动/看护）与 `weights/` 元数据（`SHA256SUMS`、`bin_to_pt.py`；权重二进制不入库）。

### 2. 实验驱动与记录（`eval/stratsearch/`）

各轮实验的驱动脚本（顺序教师训练包 v1/v2/v3、DAgger v4、配对门控、combat gate / 价值头采集与训练、critic / 干预 / 采样审计）及其 `config.json`、`summary.json`、状态文件与小型 driver 日志已入库；局级原始输出、构建产物、反编译源码快照与训练权重（合计 ~9.4G）不入库。

### 3. 实验方法纪律

预注册新鲜种子面板（绝不复用/合并/重掷面板）、同 seed 配对评估、McNemar 精确检验、两阶段规则（pilot 有信号才在**全新**面板上跑 confirm）、全历史种子排除注册表、可见/隐藏信息边界的事前审计。

## 结果（诚实记录）

**所有实验均未在预注册面板上显著超过官方基线 15.59%。** 时间线（同 seed 配对，a vs b 为胜局数）：

| 时间 | 实验 | 结果 |
|---|---|---|
| 11-13~16 | `_hi` 续训（released EMA 起，1544 updates 后停） | ext512 面板 74/512 vs 官方 75/512，无提升 |
| 11-14~16 | v3 在线 search（24 seed） | official 2 / v2search 2 / v3search 3；事后审计发现预生成队列未隔离（隐藏信息污染）→ **在线多房间 search 全面弃用** |
| 11-15~17 | 轻量 critic / ranker；战略 GAE λ=0.99 vs 0.999 | 均无可靠提升（GAE A/B p=1.0） |
| 11-16~17 | 特权教师离线上界（单节点 / 双节点 / exp12） | 单节点 18/64 vs 贪心 7/64；exp12 贪心 3 / 单次改选 6 / 双节点 7 —— **仅为离线上界，非在线胜率** |
| 11-17 | 顺序教师 pilot | 2 局均 60 分钟超时中断，无有效终局 |
| 11-17~18 | 首轮顺序教师监督训练 | 在线 1/8 vs 官方 1/8，配对净增 0，未部署 |
| 11-18~19 | v2：扩大标签 + 混合 CardReward 策略（16 held-out seed） | 官方臂 2/16、混合臂 2/16 |
| 11-19 | v3 | FAILED |
| 11-20 | DAgger v4 + gate_v4（n=256 配对） | mixed 27 vs official 32（10.5% vs 12.5%） |
| 11-20 | oracle 上界（n=16，一步偏离、期望语义、冻结官方战斗） | oracle 1 vs official 5；死亡楼层 32.5 vs 42.8（运行中途 bug 中断，方向性参考：**当前干预面的天花板可能很低**） |
| 11-20~21 | combat gate pilot / margin / confirm（n=32/32/128） | 8v7（p=1.0）、4v1（p=0.25）；confirm 10v19 且 combat 臂 65 局超时 —— combat 搜索臂有害 |
| 11-22~23 | combat 价值头 v1（fightWon 目标，holdout AUC 0.979）+ 门控 n=256 | 52 vs 37（p=0.0026，表观 +5.9pp）→ **新鲜 confirm 面板 n=256：29 vs 39（p=0.031，反向）**，未复现；两面板合并 81/512 vs 76/512，净效应为零 |

### 结论与当前方向

- 在"冻结官方战斗、仅接管 CardReward"的干预面上，监督信号（顺序教师、DAgger、critic）与一步偏离 oracle 均未能产生可靠的在线增益；combat 搜索/价值头臂未能在新鲜面板复现 pilot 信号。诚实的判读是：该干预面 + 该类零搜索监督方法的天花板大概率远低于 50%。
- 本线的方法论资产（可见边界审计、无泄漏采样单元检查、预注册面板纪律、两阶段 confirm 规则）为后续实验提供了防假阳性基础设施——价值头一例正是靠它拦下的。
- **下一步（2026-11-24 起）已转向**：借鉴 [spire-mentor](https://tfriedel.github.io/spire-mentor/index.html) 的 Instinct 路线（单网络端到端 PPO、零搜索、位精确快速模拟器），主攻其表现最弱的角色 **Necrobinder**（其官方五角色网 4.5B 决策时 A10 胜率 52.8%，六角色中最低）。

---

# 以下为原始仓库 README（内容保持原样）

# STS2 AI: zero-search reinforcement learning for Slay the Spire 2

Code for the paper **Zero-Search Reinforcement Learning for Slay the Spire 2 with Failure-Driven Restarts**
(Xiangqin Chen and Zhengxuan Xie, University of Waterloo, November 2026; [arXiv:2611.12088](https://arxiv.org/abs/2611.12088)).

The agent chooses every action with one forward pass of a 6.6M-parameter entity transformer, without lookahead.
Training and evaluation run the game's own compiled assembly (Steam v0.107.1) in a headless .NET host, which replays
a run exactly from its seed and action sequence; a failure-driven curriculum restarts training episodes where
complete runs are lost. The same C# inference runs inside the game as a mod.

**No game files are distributed.** You need your own Steam copy of Slay the Spire 2 v0.107.1. The importer
verifies it and stages its assemblies locally; nothing derived from game data is shipped.

## What is where

| Place | Contents |
|---|---|
| This repository | Source code and short docs: headless host, encoder and C# inference, trainer with its restart curricula, mod source and installer, two entry scripts |
| [GitHub release `v1.0`](https://github.com/HalfVulpes/sts2ai/releases/tag/v1.0) | `sts2ai-mod-v1.0.zip`: the playable mod with the five released policies. `ironclad.bin`, `silent.bin`, `defect.bin`, `necrobinder.bin`, `regent.bin`: each released policy's exported network, for quick evaluation. `sts2ai-weights-released-five.tar.gz`: the same five policies as `.bin` and as PyTorch weights, with `MANIFEST.json` (hashes and the records that state them). `SHA256SUMS` for these files |
| [Records bundle](https://drive.google.com/drive/folders/1OP9IzFIYPuyR97eg1XZru6bpZDSh87Oz) | Frozen protocols and seed panels, per-game results behind every table and figure, training-update logs of the released runs, the language-model game logs and the Discussion records, with an index from each paper table to its files |

The released Regent and Necrobinder policies are the base policies of the paper's development history. The
released Ironclad, Defect and Silent policies are the final EMA weights of the release continuation: 1,800 A10
updates from their base policies (preset `a10_release` below).

## Setup

Linux, Python 3.11+, a C compiler, the .NET 9 SDK (`dotnet` on `PATH`), and for training a CUDA build of
PyTorch (`train/requirements.txt`).

```bash
python3 tools/import_game.py --game-dir "/path/to/steamapps/common/Slay the Spire 2"
dotnet build sim/Sts2Sim.csproj -c Release
dotnet sim/bin/Release/net9.0/Sts2Sim.dll vocab --out gamebin/v0.107.1/vocab.json --quiet
```

The importer checks the version and all 11 assembly hashes (`tools/game_v0.107.1_manifest.json`), copies the
assemblies and localization files into `gamebin/v0.107.1/` (ignored by git) and downloads nothing. The vocabulary
is generated from your installation; the released policies expect size 2650.

## Play in the game

Download `sts2ai-mod-v1.0.zip` from the release and run
`tools/install_release_mod.sh sts2ai-mod-v1.0.zip ["/path/to/Slay the Spire 2"]`. It runs the setup steps above if
needed and installs the mod into `<game>/mods/sts2ai/`. F8 toggles autoplay, F9 plays one step, F10 hides the panel.
See [`mod/README.md`](mod/README.md).

## Evaluate a released policy

After the setup above, one `.bin` from the release is enough:

```bash
python3 scripts/evaluate.py --model ironclad.bin --character ironclad \
    --ascension 10 --seeds CHECK00001,CHECK00002,CHECK00003,CHECK00004 --out eval/ironclad
```

Each game is one greedy run of the host's `play` command, which you can also call directly:
`dotnet sim/bin/Release/net9.0/Sts2Sim.dll play --model ironclad.bin --character ironclad --ascension 10 --runs 1
--game-seed CHECK00001 --quiet`. The script accepts a `.pt` too (exported first), takes a panel file from the
records bundle with `--panel <file> --panel-key <name>`, writes one JSON per game and prints the wins with a
Wilson 95% interval. Every game counts; engine errors are reported.

## Train

`scripts/train.py` runs the trainer with the flags of a reported run and prints the exact command
(`python -m sts2ai.ppo ...`, run from `train/`):

| Preset | Reproduces | Starts from | Updates (65,536 rows each) |
|---|---|---|---|
| `a10_release` | Release continuation: the released Ironclad, Defect and Silent policies | a base policy | 1,800 at A10 |
| `a10_longer` | Longer continuation (Ironclad, Regent) | a base policy | 600 at A10 |
| `a10_boss2` | Second-boss practice (Ironclad, Regent) | a base policy | 600 at A10 |
| `a10_push` | Long A10 training (Silent, Defect, Necrobinder) | a base policy | 3,072 at A10 |
| `a0_failure`, `a0_uniform`, `a0_fresh` | The three arms of the controlled study (Regent, Silent) | a random initialization | 763 at A0 |

The A10 presets use a learning rate of 1e-4 and failure-driven restarts with uncertainty-weighted prefix choice;
`a10_boss2` adds the second-boss situation, entry-HP strata, the per-fight outcome and four repeats of each
practiced fight (`--boss2-situation 1 --boss2-hp-stratified 1 --fight-outcome 1 --practice-repeats 4`). The
controlled study uses 2e-4 at A0. Each preset sets the training seed of the reported run where the paper reports
one run per character, and `--hp-label-fix 0` for the runs that used the original end-of-combat HP label (all but
second-boss practice). `--updates`, `--device`, `--seed` and `--reserved-seeds` override the preset; pass the
protocol's `reserved_seeds.json` from the records bundle with `--reserved-seeds` so that training never draws an
evaluation seed, as the reported runs did. Arguments after `--` go to the trainer unchanged.

```bash
python3 scripts/train.py a10_release --character ironclad --init base_ironclad.pt \
    --reserved-seeds protocols/release_continuation_g4_20261108/reserved_seeds.json --out runs/ironclad_release
python3 scripts/train.py a10_longer --character regent \
    --init sts2ai-weights-released-five/training_inputs/regent.pt \
    --reserved-seeds protocols/route1_ab_20261107/reserved_seeds.json --out runs/regent_longer
python3 scripts/train.py a0_failure --character regent --seed 41001 --out runs/regent_a0
```

The released Regent and Necrobinder policies are their own base policies (`training_inputs/<character>.pt` in the
weights archive). The base Ironclad, Defect and Silent policies are not part of the release; the protocols record
their tensor hashes, which the trainer can check with `-- --expected-initial-sha256 <hash>`. Several reported runs
ran in resumed segments; a preset runs the same trainer flags in one process (a resume restarts the simulator pools,
so a segmented run is not bit-identical to an unbroken one).

Code revisions: the controlled study, the short continuation and long A10 training ran the trainer revision
before route 1, which this trainer reproduces with the route-1 options off and `--hp-label-fix 0` (the presets set
both). The longer continuation, second-boss practice and the release continuation ran route-1 revision `1325776`,
whose trainer, worker and curriculum code this repository contains (`train/sts2ai/curriculum.py`,
`sim/Engine/Worker.cs`).

## Layout

| Path | Contents |
|---|---|
| `sim/` | Headless host: Godot shim, run driver, `play`, `vocab`, `mapcheck`, training worker with the restart pools |
| `shared/` | State/action encoding, decision building and C# inference shared by host and mod |
| `train/` | PPO trainer, environment pool, native collector, restart samplers and curricula, exporter |
| `mod/` | In-game mod source |
| `tools/` | Game importer, mod installer and packer, native stub generator |
| `scripts/` | `train.py`, `evaluate.py` |
| `tests/` | Source tests; they need no game files (`python3 -m pytest -q tests`) |

## Results from code outside this release

The Spire Mentor in-host comparison and the swapped-layer, final-boss search and distillation experiments used an
adapter between Spire Mentor and our host and separate scripts; that code is not part of this release, and their
records are in the records bundle.

## Licence and citation

Original code is licensed under **GPL-2.0-only** ([LICENSE](LICENSE)); see
[third-party notices](THIRD_PARTY_NOTICES.md) and [contribution notes](CONTRIBUTING.md). This repository grants no
licence to Slay the Spire 2 or to third-party material, and the project is not affiliated with or endorsed by
Mega Crit. Please cite the paper; [CITATION.cff](CITATION.cff) describes the software. Contact: Xiangqin Chen,
University of Waterloo, xiangqin.chen@uwaterloo.ca.

```bibtex
@misc{chen2026zerosearch,
  title         = {Zero-Search Reinforcement Learning for Slay the Spire 2 with Failure-Driven Restarts},
  author        = {Chen, Xiangqin and Xie, Zhengxuan},
  year          = {2026},
  eprint        = {2611.12088},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2611.12088},
  url           = {https://arxiv.org/abs/2611.12088}
}
```
