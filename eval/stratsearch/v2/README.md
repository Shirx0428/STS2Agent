# stratsearch v2：战略节点搜索的核查与 PlayerRng 修复

目录：`/home/shi/project/sts2ai/eval/stratsearch/v2/`  
源码在工作副本里就地修改：`sim/Engine/StratSearch.cs`（在 `sim/Engine/SimMain.cs` 注册为 `stratplay`）。  
这是本地探索性修改。不要 git push、不要开 PR、不要分发游戏文件、`weights/` 或作者未公开的文件。训练检查点 `runs/ironclad_hi` 和官方评估目录 `eval/ironclad-table1` 未改动。

## v1 在做什么（超参本轮未改）

`stratplay` 只搜索选牌奖励（CardReward）、休息处（Rest）、商店（Shop）以及战斗外的 CardSelect（删牌 / 升级 / 变换）。顶层动作概率低于 `--conf`（0.95）时，对概率至少 `--min-p`（0.02）的 top `--k` 个动作，各 fork `--n` 个确定化子进程。同一样本 j 对所有候选使用同一套确定化（common random numbers）。子进程用贪心策略打到再赢 `--horizon` 场战斗、换幕、或本局结束。得分：死亡 0，通关 100，否则在视野结束后的第一个决策上取价值头的 `100 * P(win)`（PWin 是 `v_win` 的 sigmoid，见 `shared/Inference/PolicyNet.cs`）；精确分数经 `/dev/shm` 回传（exit code 只有 1% 分辨率，v1 已用文件补上）。父进程选平均分最高的候选；平局以及增益小于 `--margin`（默认 0）时保留策略原顺序。同时存活的子进程不超过 `--par`。

v1 的 100 局配对（`eval/stratsearch/cmp_k3n8h2/`，`--k 3 --n 8 --horizon 2 --par 8`，官方铁甲武士 A10，权重 `weights/ironclad.bin`）：贪心 11/100，搜索 11/100，平均楼层 40.78 / 40.17，只贪心赢 10、只搜索赢 10，精确 McNemar p = 1。共搜索 1014 次、改动作 461 次，无卡死、无子进程错误、无引擎错误。

## 诊断（v1 名单里的 2 个种子，只作核查，不作结论）

命令（环境见 `eval/stratsearch/env.sh`：`DOTNET_EnableWriteXorExecute=0`、`DOTNET_TieredCompilation=0`、`STS2_GAMEBIN`、官方模型）：

```
cd /home/shi/project/sts2ai/eval/stratsearch && . ./env.sh
$DN $SIM stratplay --model $M --character ironclad --ascension 10 \
  --seeds 0PS30QSGP2 --k 3 --n 8 --horizon 2 --par 8 --trace 1 --diag 1 --quiet
```

`234ARH80P0` 同样跑一遍。日志：`v2/diag/0PS30QSGP2.log`、`v2/diag/234ARH80P0.log`。

### 1. PWin 缩放、终局、候选是否真的打出不同 rollout

PWin = `1/(1+exp(-v_win))`，分数是 100 倍概率，不是 0–100 的原始头。诊断里的数值（前期约 6–13，后期约 1–4，死亡 0，通关 100）与此相符。v1 已用 `/dev/shm` 传浮点，不再被 1% 量化绑死。

`234ARH80P0` 共 240 次 fork：horizon 208、换幕 16、死亡 15、通关 1。死亡记 0 分（例如终局 boss AEONGLASS_BOSS 血量为 0）。同一 j 下不同候选的血量 / 牌组 / 金币 / PWin 不同，说明 rollout 不是同一条轨迹复制出来的。0 hung、0 child_err、0 no_file。

### 2. Common random numbers 与 Reroll（本轮修复点）

`Diagnose.Reroll` 会用一份新的 `RunRngSet` 覆盖已有的全部 run 流，并更新 run Seed（之后新建的实体 RNG 从此派生）。战略节点上：`run_before=12`，`fresh=12`，**leftover=0**，run 流没有漏网。不同样本 j 的战斗结果会变，说明 run 层骰子确实被重掰了。

**错误（已修）：** `PlayerRngSet`（类型 `MegaCrit.Sts2.Core.Random.PlayerRngSet`，键为 `Rewards`、`Shops`、`Transformations`）不在 `RunRngSet` 里。v1 把它留在真实种子上：240 个子进程的 `pseed` 完全相同，`changed=0`。视野里后续的选牌、商店、变换因此是这局真实的隐藏未来——对各个候选是同一套（CRN 仍公平），但不是“采样多种可能的未来”，等于偷看了真实种子。官方战斗内 `searchplay` 也有同样的缺口；本方案视野跨越多场战斗、多个房间，这个问题更严重。

**修复：** 在 `Determinize` 里，`Diagnose.Reroll` 之后对玩家身上的 `PlayerRngSet` 调用 `RerollObject(playerSet, key + "_p")`。该类型构造函数是 `uint`（不是 string），用 CRN 键的 FNV-1a 作为种子。修复后在 `0PS30QSGP2` 上复核：16 个不同的 player seed、16 个不同的 run seed（= 2 个节点 × 8 个样本）；同一 (节点, j) 下各候选共用一对种子（CRN 成立）；`child_err=0`。`--search 0` 在 `234ARH80P0` 上仍与官方 `play` 一致：won=False，floor=49，steps=655，err=-。

说明：诊断里对 run 流内容的 hash 只抓到了类型名、没有计数器，不能当证据；判断依据是 seed 值以及同一候选在不同 j 上的血量差异。

### 3. top-k、min-p、高置信跳过、两阶段选择

v1：73.6% 的战略节点因 top p ≥ 0.95 被跳过；26.4% 被搜索；其中 45.5% 改了动作。`234ARH80P0`（46 个战略节点，33 个高置信跳过，13 次搜索，6 次改动作）：

- CardSelect F11：16 张牌，策略本身把质量放在两张上（0.87 + 0.13），其余约 0，这里 top-k 并没有把有概率的动作挡在外面。
- 商店删牌服务经常是 p=0，从未被搜到。
- Skip / 离开商店有时刚好低于 `--min-p` 0.02（例如 0.017）被丢掉；概率更高时会被纳入（F35 skip 0.29，F45 skip 0.47，F21 leave 0.05）。
- 休息处是 HEAL vs SMITH。商店/休息的第一段和随后的 CardSelect，在未高置信跳过时两段都会搜。

### 4. 两场战斗后的价值头输入

子进程几乎都在战后第一个 **Rewards** 决策停下来（`in_combat=false`，token 数正常，血量/牌组/金币齐全）。这是网络训练过的决策类型，此时奖励尚未领取。240 次里有 16 次因换幕提前结束。例如 F45：拿 Pommel Strike 是 1/8 通关、7 次死亡（均分 12.5，SE 12.5）；跳过是 0/8——视野打到终局时会用死亡/通关分，而不是强行打 PWin。

### 噪声（本轮试点不改这条）

不少改动作的分差小于样本标准误，例如：

- F3 商店：ANCHOR 12.36 vs PANIC_BUTTON 12.42，领先 0.06，SE 0.17–0.24（翻了）
- F21 商店：离开商店（p=0.05）8.41 vs 遗物 7.04，领先 1.38，SE 1.56（翻了）
- F36 商店：药水 3.45 vs 离开 3.51，领先 0.07，SE 0.65（翻了）
- F38 选牌：ANGER+ 1.99 vs TWIN_STRIKE+ 2.12，领先 0.12，SE 0.14（翻了）

也有看起来更扎实的（F23 买 Fisticuffs vs Red Skull，领先 3.14，SE 0.42 / 1.01）。`--margin` 已经实现，但默认是 0，所以噪声均值也会覆盖策略。这是 v1「改了 461 次动作、胜率却不动」的重要原因。本轮试点只修 PlayerRng，把 margin / SE 门槛留给下一次单独实验。

## 试点（探索性，不能当作确认，更不能宣称显著提升）

与 v1 相同超参：`--k 3 --n 8 --horizon 2 --par 8`，3 个 strat 父进程、2 个 greedy。  
24 个新的 canonical 种子在 `v2/pilot24.seeds`，由 `random.Random(20261116)` 生成，并排除了 `eval/records/reserved_seeds.json`（13632 个编号）、`eval/panels/**` 与 `eval/records/**` 中的 canonical 字符串（2560 个），以及 v1 的 `seeds.txt`（诊断用的两个种子已在该名单中）。官方 `play --game-seed` 对 `stratplay`。模型 `weights/ironclad.bin`，铁甲武士 A10。

```
cd /home/shi/project/sts2ai/eval/stratsearch
. ./env.sh
./run_compare.sh v2/pilot24.seeds v2/cmp_k3n8h2 "--k 3 --n 8 --horizon 2 --par 8" 3 2
python3 v2/summarize.py v2/cmp_k3n8h2 v2/pilot24.seeds > v2/cmp_k3n8h2/summary.txt
```

完成时间约 2026-11-16 17:57（Asia/Hong_Kong）。`v2/cmp_k3n8h2/DONE` 已出现。

### 24 局配对结果

- 贪心：1/24 胜（4.2%），平均楼层 39.38，引擎错误 0
- 搜索：4/24 胜（16.7%），平均楼层 39.88，引擎错误 0
- 只贪心赢 0 局，只搜索赢 3 局；精确 McNemar（双侧二项）p = 0.250
- 楼层差（搜索 − 贪心）：平均 +0.50；搜索更高 7 局，更低 5 局，持平 12 局
- 搜索侧合计：strategic=931，confident=656，searched=275，changed=119，forks=5112，hung=0，child_err=0，no_file=0；平均每局约 3.6 分钟（各局 strat 用时合计 86.3 分钟）

逐局（gW/sW 为贪心/搜索是否获胜，dF 为楼层差）：

```
seed         gW sW   gF  sF  dF  searched changed minutes  备注
ZKX7M4Y8KP   F  F    33  33  +0     6       0      1.4
YZKWNA3GSX   F  F    14  17  +3     4       1      0.7
88VB2FCCHC   F  F    49  49  +0    16       3      4.4
9D49Y0CYZP   T  T    49  49  +0    15       8      5.0     双方都赢
YC3CPYGNAM   F  F    17  17  +0     7       4      1.2
EHPQT5BYRJ   F  F    48  48  +0     6       4      2.2
6JVK2061HR   F  F    49  49  +0    15       7      6.6
9EMAJARF6U   F  F    49  49  +0    23      12      6.9
B751ZDCYLJ   F  F    33  49 +16    15       3      5.7
66056NX9AM   F  F    48  48  +0    17       7      5.8
74T9LQW2HD   F  F    49  31 -18    12       4      3.1
L9MSMSNHWL   F  T    31  49 +18    13       5      4.5     只搜索赢
4Y1BUK067G   F  F    49  30 -19    13       5      3.9
NTD7V1KX7D   F  F    13  49 +36    15       8      5.3
042S30BFJ9   F  F    27  33  +6     8       6      2.1
PSXNHMXLEY   F  F    49  17 -32     3       1      0.5
MPN2Y906C1   F  T    49  49  +0    10       5      3.6     只搜索赢
6ZG9Y6T88M   F  F    49  49  +0    14       9      5.1
R2MELSWAYE   F  F    33  48 +15    11       3      5.0
KARP6FVSUP   F  F    44  44  +0    16       7      4.5
BQ1CGZ7BZU   F  T    49  49  +0    11       5      3.3     只搜索赢
6SWA4G1FAZ   F  F    49  31 -18     6       4      1.6
1R2M1XFZT6   F  F    48  45  -3    13       4      2.9
5H2ZV5VK9W   F  F    17  25  +8     6       4      1.0
```

只搜索赢的三局：`L9MSMSNHWL`、`MPN2Y906C1`、`BQ1CGZ7BZU`。没有只贪心赢的局。双方都赢：`9D49Y0CYZP`。

### 局限（必须一起读）

- 只有 24 局，McNemar p = 0.250，不能拒绝“胜率无差”的零假设，**不能宣称显著提升**。
- 贪心这边 1/24（4.2%），明显低于 v1 那 100 局的 11% 和论文大约 15% 的 A10 水平，说明这组种子偏难或波动很大；搜索 16.7% 可能有一部分来自对照偏弱，而不是修复本身稳定有效。
- 楼层差很大（例如 +36 与 -32），杀戮尖塔单局方差本来就高。
- 搜索仍然改了 119/275 次决策（约 43%），与 v1 的 45.5% 相近；噪声翻动作的问题还在。
- 诊断种子与 `pilot24.seeds` 不得再当作独立验证集。

## 备份与补丁

- 官方、搜索加入前的评估编译：`sim/bin/Release/net9.0.orig/`
- v1 搜索编译：`sim/bin/Release/net9.0.v1/`
- v1 源码备份：`v2/StratSearch.v1.cs`
- 相对 v1 备份的补丁（含当前 `StratSearch.cs`，以及 `SimMain.cs` 相对 git HEAD 的 stratplay 注册，v2 修复未再改 SimMain）：`v2/stratsearch.v2.patch`
- 仅 StratSearch v1→v2：`v2/StratSearch.v1-to-v2.patch`

## 下一步建议（先不要开 100 局，也不要同时改超参长跑）

保留 PlayerRng 修复，单独做一件事：只有当某个候选的均分领先超过样本标准误的若干倍（或固定 `--margin`，例如 2 个 PWin 点）时，才偏离贪心。用一组全新的、未用过的非 reserved 种子做小规模配对；不要复用 `pilot24.seeds`、v1 的 `seeds.txt` 或诊断种子作为确认集。确认有稳定方向之后，再考虑更大样本或改视野。
