# Hidden-future sampling repair — staged work, NOT VALIDATED
Started 2026-11-16 21:20 HKT. No training or win-rate experiments started.

## Proven audit findings
* RunManager.GenerateRooms eagerly generates normal/elite/event queues for all acts, boss/ancient allocations and relic bags. Existing RNG reroll leaves queues unchanged (prior diagnosis/latentcheck 8 forks).
* NEW: AbstractOdds stores readonly `_rng`; PlayerOddsSet.CardRarity/PotionReward capture PlayerRngSet.Rewards and RunOddsSet.UnknownMapPoint captures RunRngSet.UnknownMapPoint. Replacing dictionary values DOES NOT update captured RNGs. Therefore even v2/v3 card-rarity, potion and unknown-room outcomes can still use the real future. This is an independent implementation bug, not just score noise.
* RunRngSet and PlayerRngSet constructors eagerly enumerate all current stream types. Future entity/map RNGs are derived from RunRngSet.Seed. Existing mutable EventModel also owns its own RNG; cached event outcomes and reward RNG overrides need separate audit.
* EventsVisited includes unobserved skipped invalid/previously visited events. Treating its entire prefix as observed leaks hidden information.
* Relic bags draw from front/back with optional predicates, permanently prune disallowed relics, and may refresh. Uniformly shuffling remaining lists is not generally the conditional distribution.
* Shared ancient subsets are allocated without replacement across acts; future boss and map constraints must be treated jointly with public information.

## Local-only audit references
`local_audit/full/` is decompiled legal local game assembly for inspection ONLY; never upload or distribute it.
ActModel.cs:230-285,315-325; RoomSet.cs:104-117; AbstractOdds.cs:5-9; PlayerOddsSet.cs:16-20; RunOddsSet.cs:14-17; RelicGrabBag.cs:87 onward; RunManager.GenerateRooms.

## Plan in this stage
Implement identity-preserving RNG reset (preserve odds accumulators and aliases), plus an explicitly PARTIAL normal/elite encounter continuation prototype respecting observed prefix, refill bags and tag exclusions. Test only in forked diagnostic children; leave strategic and long-horizon search disabled. Event/relic posterior reconstruction is unresolved: component tests cannot certify fair full-run sampling.

Backups: StratSearch.before.cs and sim/bin/Release/net9.0.before_sampling (existing versions retained). Current no simulator/training processes. Next: build, bounded invariant/continuation checks, search0 regression; record actual outputs and exact commands here.

### Additional official-generator constraint
Player.InitializeSeed line239 derives PlayerRngSet seed as run Seed + player slot, not an independent key. Prior v2/v3 independent `_p` seed breaks this exact coupling. Updated component source now resets run/players together preserving that relation. Initial running probe binary used independent seeds; those outputs will be kept under checks/ and explicitly labeled preliminary. Final component recheck will use a distinct directory and rebuilt source. Full conditional posterior still unresolved even with coupling fixed.

## Audit artifacts and limitations
`audit_inventory.json` inventories12 state categories, distinguishing implemented components from OPEN blockers. `CONDITIONAL_DESIGN.md` states the local encounter transition law and a verifiable next implementation boundary. `permutation_counterexample.json` proves filtered relic draws do not generally leave uniform remaining permutations (2/3 versus1/2). The audit is not a completeness certificate for every event/relic-specific model field; those remain explicitly OPEN. Full-state approximation bias is unquantified; no fair sampler or improved A10 rate is claimed.

## Implemented files and running checkpoint (21:34 HKT)
* `sim/Engine/FutureSampling.cs`: identity-preserving RNG reset, coupled player seeds, partial encounter continuation and isolated fork probes.
* `sim/Engine/SamplingUnitChecks.cs`:8 isolated tests, including reproduction of BOTH old captured-RNG leaks;8/8 passed in unit_results.json.
* `sim/Engine/StratSearch.cs`: sampling-only diagnostic hooks and use of fixed RNG reset; **normal search and long diagnostic guards remain in place**. SimMain.cs unchanged in this segment (its pre-existing stratplay registration retained).
* `sampling_fix.stage1.patch`: delta against StratSearch.before.cs plus two new source files. Does not embed/decompile game code.
* Initial component run:18/18 live-state invariance, aliases, odds and encounter legality checks passed;9/18 crossed an act;14/18 completed2+ further combats;0 hung/errors;3.49min. It used uncoupled player seed and is PRELIMINARY ONLY, kept at checks/. No performance claims.
* Coupled corrected-source probes started21:31:56 HKT: driverPID499, parentPID503 (ephemeral); exact command in run_coupled.sh. Three predeclared nodes = first strategic noncombat node per act after floor8, max3, greedy prefix; each3 common keys ×2 policy-ordered candidate actions; continue greedily to run end. In AX67DW3X0K these are F8 CardReward, F18 CardSelect and F35 CardReward. No shop sampled; visible-shop preservation is by non-modification, not tested shop coverage.
* Concurrency: one parent + at most ONE child.45s child cap;10min whole component cap; subsequent2×100s search0 comparisons. No training or rate experiments.
* Seeds reused only as diagnostics, recursively checked against reserved_seeds.json (0 matches). metadata.json records model, sources, HEAD, exclusion checksum. WLHSV4VHNZ is fallback/extra regression seed; node cap is reached on AX67DW3X0K.

## Exact small-pool reference for the next stage
`conditional_permutation_oracle.py` takes an initial legal pool and an explicit PUBLIC operation ledger, enumerates all <=9! initial orders, and preserves the correct multiplicities after front/back filtered draws, deterministic removals and pruning. Five exact synthetic tests passed in conditional_oracle_tests.json (including the2/3 counterexample). This provides a verifiable distribution reference for future real-ledger instrumentation. It is NOT used in the simulator, has no refresh/cross-bag/event support, and does not solve the production sampler.

### Prefix visibility safeguard added after initial coupled tests
RunManager.CreateRoom can take an explicit encounter override (line705) and primary-room entry increments the queue counter (line928). Therefore even ordinary encounter `visited` alone is not sufficient proof of observations. The component now requires exact equality with public MapPointHistory primary-room encounter IDs (including cyclic repeats); it refuses unsupported/overridden histories rather than treating an unseen queue prefix as known. A final smaller3-node ×1key ×2candidate probe rechecks this guard. Prior18-probe result describes pre-guard coupled code, not a blanket supported-history certificate.

# 第一阶段最终交付（香港时间 2026-11-16 21:43）

**完整条件采样尚未通过。普通 stratplay / 长视野搜索继续安全禁用；未启动训练或胜率实验。**

## 已证实与修复
1. 除预生成队列外，新复现了 RNG 别名漏洞：旧实现替换字典里的 Rng，而卡牌稀有度、药水掉落、问号房 Odds 仍持有旧对象。现在原位重置 Rng 内部生成器，保留对象身份和历史概率累积值。
2. 修复旧 `_p` 独立重采样种子：官方 PlayerRng seed = Run seed + player slot；现在重置时遵守该关系，同时更新供未来实体/地图使用的 Seed/StringSeed 元数据。
3. 实现**局部**普通/精英遭遇延续器：按实际弱怪/普通怪/精英补袋、去重/标签排斥和无合规项时的官方回退规则；不使用旧的未见后缀。新增公开房间历史核对，拒绝未能证明公开的队列前缀/遭遇覆盖情形。

## 实测结果
| 测试 | 结果 |
|---|---|
| 编译 | 成功，0错误、6警告（含旧警告及本工具1条可空警告） |
| 独立 RNG 单元回归 |8/8；包含旧 run/player 别名漏洞复现、累积值保留、同键复放/异键变化 |
| 精确小池排列后验参考 |5/5合成测试；不是生产游戏采样器 |
| 保持官方种子耦合的组件探针 |18/18观察哈希、RNG别名/累积值和局部遭遇约束通过；9/9同样本候选预行动状态一致；每节点3个key产生3种未来；10/18跨幕、17/18后续至少2战；0卡死/子进程或引擎错误；3.78分钟 |
| 最终公开历史前缀防护复查 |3节点×1key×2候选=6/6通过，全部公开前缀匹配、观察不变、别名/耦合/累积值/约束正确；3/3 CRN一致；4/6跨幕，6/6至少2战；0卡死/错误；1.80分钟 |
| 父进程状态/RNG |两批全部3/3节点不变；带探针父局仍匹配greedy路径结果 |
| search0与本阶段前编译备份 |3/3胜负/楼层/幕/步数/错误完全一致：234ARH80P0 F49/655步；AX67DW3X0K F39/449步；WLHSV4VHNZ F43/636步。不是逐动作完整哈希证明 |
| 普通搜索安全锁 |预期抛出disabled异常（测试退出134）；不计为rollout引擎错误 |

节点按预先规则取AX67DW3X0K每幕F8之后首个战略非战斗决策：F8 CardReward、F18 CardSelect、F35 CardReward。选牌确实比较take/Skip；CardSelect两候选同名DEFEND，未声称是不同构筑分支。未覆盖商店。诊断重用已知种子，不是独立胜率验证；3个用到的种子已递归精确匹配检查reserved JSON，无交集。

## 仍未通过 / 不应误读
* 遭遇局部转移核与官方等权抽样规则一致，不等于对整个历史、公开boss/地图等条件下的联合生成分布已正确。
* 事件跳过历史、遗物带过滤前后抽取/永久排除/刷新/跨袋联动、跨幕古人分配、当前事件/水晶球缓存尚未解决。不能把遗物后缀简单洗牌；精确三物品例子给出2/3而非1/2。
* 本阶段没有重新采样遗物，**未通过**“重新采样后排除重复已获遗物”的完整测试；未声称所有当前商店/事件库存类别覆盖。完整分布偏差无数值界，不能称完全公平。
* 哈希变化、无引擎报错只证明部分工程不变量；不证明生成分布正确。没有新胜率结论，更不表示A10目标已实现。

## 精确复现入口
从项目根目录：
```bash
source eval/stratsearch/env.sh
"$DN" build sim -c Release
"$DN" "$SIM" stratplay --sampling-units 1 --sampling-out eval/stratsearch/sampling_fix/unit_prefixchecked.json --quiet
# 对应脚本均自带硬超时、低并发和自动summary/DONE：
bash eval/stratsearch/sampling_fix/run_coupled.sh
bash eval/stratsearch/sampling_fix/run_prefixchecked.sh
python3 eval/stratsearch/sampling_fix/conditional_permutation_oracle.py
```
不要为复查重复启动已完成任务；以上是复现说明，不是新增实验安排。初版未耦合探针checks/仅保留作排错；有效的分阶段结果见checks_coupled/及最终checks_prefixchecked/，精确命令分别在run_coupled.sh、run_prefixchecked.sh。模型SHA、源码SHA、种子校验见metadata.json和summary.json；旧编译在net9.0.before_sampling，初版组件编译在net9.0.sampling_preliminary。原v1/v2/v3与官方备份均保留，未恢复/覆盖。

## 下一段可恢复计划（无需等待批准）
优先在官方生成/消费点加入从run开始的**公开观察账本**，记录事件实际可用集合与公开结果、遗物抽取方向/过滤集合/排除/刷新/显露状态及跨袋操作；不把实际隐藏跳过ID或剩余顺序当观察。先将真实小型账本送入本阶段精确排列后验oracle对照，再设计大袋的有偏差说明及有效样本量监测的条件粒子/约束排列方法。对特殊事件无支持就拒绝搜索。生产采样分布通过之前不恢复性能试验，更不盲目续训。
