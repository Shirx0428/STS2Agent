# Stage2 — public observation ledger + exact small-pool reference
Started2026-11-16 21:45 HKT. Laptop reachable; no leftover experiments/training. Corrected stage1 summary search0 err parsing: independent token err=- for all3 cases.

Scope: implement a real read-only PUBLIC observation ledger, and exact small-pool kernels tested against official RoomSet/RelicGrabBag methods. NOT a full sampler, NO strategic search/training/performance experiment.

Critical audit findings:
* LuminousChoir.IsAllowed calls Player.RelicGrabBag.HasAvailableRelics. HasAvailableRelics calls GetAvailableDeque, which prunes disallowed entries and can REFRESH. Evaluating every event.IsAllowed to build an eligibility table would mutate hidden generation state and can reveal hidden bag availability. Ledger must use tri-state audited public predicates and never blanket-call IsAllowed.
* RefreshRarity appends _originalRelics in original order, NOT a fresh random shuffle. Reference kernel must reproduce this exact rule. Whether repeat acquired relics are excluded depends actual game removals/allowance; no invented universal constraint.

Plan: snapshot public scalar/owned inventory/visible choices, event public pool and safe tri-state eligibility BEFORE pull, commit only actual event reveal at RoomEntered; never record eventsVisited/skipped IDs or bag draws as observations. Unknown predicates prevent exact production posterior rather than being silently imputed. Exact reference tests use isolated artificial small pools, not real hidden histories. Preserve stage1 backups; before_stage2 binary saved.

## Interrupted small regression attempt (preserved, not silently discarded)
At21:53:41 HKT first AX67DW3X0K instrumented greedy run completed F39/449 steps/error=null,8 event pulls,11 reveals,0 observer mutation audits failed. Harness then failed before the second seed: creating a second RunDriver attempts a second active CardSelectCmd selector. Fixed harness to reuse one driver across StartRun seeds, as original stratplay does. All attempt1 logs/directories preserved. This was harness registration, not a gameplay/sampling outcome. Repeat observer-on/off regression uses the SAME predeclared seeds in regression_v2/, not seed replacement. Renamed an ambiguous readiness field to eligibilityTableComplete; it is not full posterior certification.

## Exact reference caught a fixture mistake (not declared passed)
The first reference comparison had24 mismatches, ALL HasAvailableRelics boolean checks. The automatically selected exclusion relic MassiveScroll belongs to a nonstandard rarity; HasAvailableRelics only probes Common/Uncommon/Rare/Shop, although direct draw methods accept that supplied rarity. It correctly returnedfalse while pruning the fixture. Original traces and mismatch JSON are retained. Corrected reference_v2 uses normal-rare Girya at an explicit public floor41 exclusion boundary and asserts supported rarity. This artificial scalar fixture is not claimed to be a fully legal played run. The reference kernel remains independent; we did not patch game behavior to force a pass.

Reference_v2 scalar setup failed its explicit floor41 prerequisite because StartRun already records the initial room; naive appending41 entries produced42. Preserved this failed fixture and fixed setup to target cumulative public counts15/30/41, accounting for the initial history. Final reference is reference_v3/. Observer on/off gameplay runs were already completed and are NOT repeated for this fixture-only correction. Their final validation is rerun separately after the official reference file exists; earlier automatic validation exited early due to missing reference_v2, retained in regression_v2/validation.log.

# 第二阶段最终交付（香港时间2026-11-16 22:03）

**本段已完成可验证子问题；完整隐藏未来条件采样仍未通过，战略搜索保持禁用。无训练、无胜率实验。**

## 实际实现
* `PublicObservationLedger.cs`：只读、部分公开账本。于事件拉取前保存公开初始合法池及经过审计的公开谓词三态表；未知就是unknown，绝不遍历调用任意IsAllowed。只有RoomEntered实际揭晓后才提交观察。记录公开合法选项及自有遗物变化，不把内部跳过ID、eventsVisited、隐藏袋顺序或内部抽取结果冒充观察。
* 游戏内部状态校验只在独立observer_audit.jsonl里生成“不变/改变”布尔结果，不把隐藏哈希/数值输入公开账本、后验或策略。
* `PosteriorReferenceChecks.cs`：隔离的小型人工夹具，调用官方RoomSet/RelicGrabBag方法，枚举所有初始次序作为确定性参考。内部cursor/deque只允许出现在reference_v3/测试真值文件，绝不作实际游戏公开账本的输入。
* `validate_stage2.py`：独立事件游标/遗物状态转移、条件后验与小池采样API。过滤抽取保留“被移除位置”的后验重数；未知操作/未知可用性/零支持明确拒绝，不强行补值。
* StratSearch仅添加上述测试入口；安全锁、stage1的Run/Player种子耦合与RNG别名修复未放开/改变。GamePatches与SimMain本段未改。

## 验证结果（最终有效目录）
| 测试 | 结果 |
|---|---|
| 编译 | 成功，0错误、6条原有警告 |
| 官方小池参考 | reference_v3：事件12条＋遗物108条=120条确定性轨迹，独立实现0处不一致 |
| 完整公开观察前缀条件化 | 97个可出现的前缀后验/重数比较全部一致，不按真实隐藏cursor分组 |
| 条件采样API | 同key重放/候选预行动CRN、异key变化、输入历史不变通过；事件与过滤遗物例子各3个等先验支持状态 |
| 非法“精确”请求拒绝 | 未知eligibility、未知filter、隐藏消费冒充公开操作3类均拒绝；真实15次普通事件请求也全部因可用性表未覆盖完整而拒绝 |
| 真实账本观测器on/off回归 | AX67DW3X0K与WLHSV4VHNZ，共1016次策略回调：全部观察哈希、动作、动作标签、楼层和回调顺序一致 |
| 主游戏状态/RNG不变 | 274个观测边界的生成状态/概率累积校验全部不变；8/8 RNG别名、种子元数据/重放回归通过（耦合实现未改） |
| 实际整局回归 | AX：F39、449步；WL：F43、636步；两侧均无引擎错误。417/599个回调不含32/37个强制单选，不能声称强制动作也逐项记录了哈希 |
| 残留进程 | 收束时无模拟器、实验driver或训练进程 |

真实账本共21次事件揭晓（15次普通队列事件，其余为开局/古人等），以及23个公开自有遗物变化快照（包括初始库存，不等于23次新获得）。公开事件池大小25或28；有16种未完成传递依赖审计的覆写谓词保守标unknown，未知不等于天然隐藏。没有伪造完整遗物抽取操作账本。

## 两个有依据的新发现
1. LuminousChoir的IsAllowed会调用HasAvailableRelics，后者可能永久排除或刷新袋。不能为了“知道哪些事件可用”把所有谓词额外执行一遍，否则观测器本身可能改变游戏。正常稀有度人工夹具中24/24次可用性查询确实改变了自己的袋；本段真实观测器没有这样做。
2. 遗物RefreshRarity按原始输入次序补回，不是重新随机洗牌。参考模型已按此验证。事件例子也证明：只观察第一次事件A后，下一次B/C应为1/3、2/3；丢掉隐藏跳过位置再洗剩余列表错误地给出1/2、1/2。

## “精确”的严格边界
这里的后验精确性只针对**明确指定的均匀初始排列先验＋给定公开可用性/过滤/排除规则的小池子问题**。官方UnstableShuffle是Fisher–Yates（ListExtensions.cs:21-35），理想均匀索引下给出该先验；本段对每个列出的初始次序验证了官方确定性转移。没有验证有限32位真实seed诱导的排列权重或其与Run/Player其他流、boss/古人/地图的联合后验。没有把小池测试推广成全局公平证明。实际大小25/28的池也超出当前<=9枚举器规模限制。

## 未通过/未覆盖
真实事件的完整可用性及其潜在袋联动、真实遗物公开消费操作来源、跨稀有度/多人fallback、跨袋移除、刷新后的已获重复规则、特殊事件缓存、boss/古人/地图联合约束仍未完成。公开合法动作列表也不等于整个商店所有可见库存。`audit_uncovered.json`逐项区分支持/未支持。没有新的A10胜率结论。

## 失败保留与最终结果定位
早期的selector二次注册错误、非标准稀有度夹具假设错误、初始房间计数导致floor42的夹具错误、自动验证早于参考文件生成，均保留在原日志中。修复的是测试/观察设施，不是为胜负换种子。真实on/off整局仅重跑一次同样的预定2种子；后续参考夹具修正没有再次跑游戏回归。
* 权威结果：`summary.json`、`DONE`、`reference_v3_validation.json`、`regression_v2/validation_complete.log`、`small_sampler_tests.json`。
* 真实公开账本：`regression_v2/ledger_on/<seed>/public.jsonl`；独立只读审计：同目录observer_audit.jsonl。
* 精确参考真值（非公开账本）：`reference_v3/official_traces.jsonl`。
* 修改：`stage2.patch`、各`.final.cs`；进入本阶段前二进制：sim/bin/Release/net9.0.before_stage2。原报告与所有旧备份保留。

## 精确运行命令（说明用，勿重复覆盖完成输出）
```bash
source eval/stratsearch/env.sh
"$DN" build sim -c Release
"$DN" "$SIM" stratplay --posterior-reference 1 --reference-out eval/stratsearch/sampling_fix/stage2/reference_v3 --quiet
bash eval/stratsearch/sampling_fix/stage2/run_ledger_regression_v2.sh
python3 eval/stratsearch/sampling_fix/stage2/validate_stage2.py eval/stratsearch/sampling_fix/stage2/regression_v2
"$DN" "$SIM" stratplay --sampling-units 1 --sampling-out eval/stratsearch/sampling_fix/stage2/rng_regression.json --quiet
```
整局观察对照由脚本设每臂180秒硬超时，顺序运行、无fork并发；输入固定2种子、官方ironclad.bin、A10、canonical seed协议，模型SHA及源码版本见metadata.json。两种子沿用stage1已排除reserved的诊断种子，不是holdout验证。连接恢复后已修正stage1 summary的独立err字段。

## 下一小段最有价值的方向
先逐个审计这16种unknown谓词，补齐只依赖公开牌组/遗物/进度的安全谓词与必要公开状态字段；对LuminousChoir类隐藏袋联动不能填成常量，要继续保留联合潜变量。以现有精确小池oracle验证事件/遗物联动后，再设计有硬接受率/支持集检查的大池条件拒绝或其他有明确偏差说明的方法。真实遗物操作账本只接受能从公开规则与已揭晓结果证明的操作，不能在内部PullFromFront返回时偷偷记成公开。继续保持搜索禁用，生产采样通过之前不训练、不做性能比较。
