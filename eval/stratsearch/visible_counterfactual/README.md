# 可见状态反事实：可行性诊断，尚未获得完整安全认证

开始：2026-11-16 22:27 香港时间。完成：2026-11-16T22:53:15.452796+08:00。本地机器/checkout不变，游戏文件和模型没有上传或分发；旧报告、编译和源码备份保留。**多房间战略搜索仍禁用；所有父进程行动保持贪心；没有训练、胜率pilot或新的性能结论。**

## 结果

- 预定两条旧诊断轨迹（非独立holdout）：AX67DW3X0K、WLHSV4VHNZ，Ironclad公开bin，A10。与reserved文件递归精确字符串/键比较交集=[]，文件/模型校验和见metadata.json。
- 预定首遇节点配额：CardReward3、Rest2、Shop1、非战斗CardSelect2；仅已结束战斗房、休息点、当前可见商店，不进入事件上下文。实际节点8，类型{'CardReward': 3, 'Rest': 2, 'CardSelect': 2, 'Shop': 1}。根行动先过滤范围再按策略greedy优先、原序枚举至32项；二段选择至32项；没有概率阈值/top-k筛选。范围内Skip/离开控制保留；未证明重复牌动作等价，故不冒险去重。
- 分支结果（含两世界及二段探针）：{'REJECT_HIDDEN_OR_OPAQUE': 146, 'NEED_SECONDARY': 3, 'PROVISIONAL_NORMAL_CALLBACK': 44}。**正式认证可用分支=0**；“PROVISIONAL”仅表示通过当前观测到的guard并到真实正常策略回调，不代表已证明公平。
- 世界0到真实回调的暂存评分分支22，其中牌组hash变化21；终点类型{'Shop': 21, 'Map': 1}。分节点PWin范围、牌组/编码差异见scoreVariation及branches.csv，不能把其他可见金钱/库存/历史差异排除后宣称“只由deck导致”。
- 反事实两世界对照：{'pairs': 95, 'bothScored': 22, 'scoredMismatch': 0, 'statusMismatch': 0}。这是压力测试而非所有隐藏状态的证明。主进程审计8次，失败0。
- 最终driver：{'status': 'FEASIBILITY_ONLY_GUARD_NOT_CERTIFIED', 'nodes': 8, 'forks': 193, 'hung': 0, 'errors': 0, 'changed': 0, 'minutes': 4.502906053333334, 'runs': [{'seed': 'AX67DW3X0K', 'Won': False, 'floor': 39, 'Steps': 449, 'error': None}, {'seed': 'WLHSV4VHNZ', 'Won': False, 'floor': 43, 'Steps': 636, 'error': None}]}。完整观察/动作回归：[{'seed': 'AX67DW3X0K', 'currentActions': 417, 'baselineActions': 417, 'fullTraceEqual': True}, {'seed': 'WLHSV4VHNZ', 'currentActions': 599, 'baselineActions': 599, 'fullTraceEqual': True}]。实际动作改变=0。

### 按真实候选统计（世界0；不把中间选择探针计作完成行动）

{'CardReward': {'nodes': 3, 'concreteCandidates': 12, 'provisionallyScored': 0, 'refused': 12}, 'Rest': {'nodes': 2, 'concreteCandidates': 34, 'provisionallyScored': 0, 'refused': 34}, 'CardSelect': {'nodes': 2, 'concreteCandidates': 27, 'provisionallyScored': 0, 'refused': 27}, 'Shop': {'nodes': 1, 'concreteCandidates': 22, 'provisionallyScored': 22, 'refused': 0}}

删牌敏感性：{'candidates': 15, 'distinctDecks': 8, 'minPWin': 0.007698266, 'maxPWin': 0.02025487}。这些候选都扣100金币、回到同一Shop类型且HP相同；不同删除结果有不同PWin，重复基础牌给出相同编码/分数。仍包含公开历史的同步变化，非纯deck因果消融。

## 价值头究竟支持什么

真实游戏执行后才在RunDriver正常策略回调读取现有enc.B，再调用PolicyNet.Forward；没有手改deck、人工拼Decision或借未来房间作为评分点。中间的CardSelect只返回NEED_SECONDARY、记录公开合法行动，随后从相同根重放真实两段选择，直到下一真实回调。

源码证据：StateEncoder.cs:97–100在非战斗编码主牌组；309–322按牌ID/升级/附魔聚合DeckCard，剩余容量限制仍可能截断超大牌组。model.py:213–218将全体可见token注意力汇聚，234–240用同一summary计算价值头；PolicyNet.cs:273–277输出原始float PWin=sigmoid(v_win)，不做1..99量化。ppo.py:463对t_win训练BCE。**这证明接口/架构允许deck影响价值，不证明公开ironclad.bin在这些具体反事实状态训练过，也不证明排序已校准。**

## 实际发现的安全问题与修复

1. 首次烟测在休息/商店的公共快照失败：旧FutureSampling.Visible对空AbstractRoom.ModelId调用ToString。仅Combat/Event房间通常有该ID。修复为?.ModelId?.ToString，不改游戏规则。首次两条父轨迹错误完整保留attempt1_*，不计作成功回归。
2. **2744个Harmony补丁注册成功并不等于guard有效。** 第二次原始JIT环境下，直接Rng.NextInt负控制未被截获，正式停止、未进入轨迹（exit134，attempt2_*）。这是实测拦截缺口，与JIT/调用点内联一致；没有把它藏成普通拒绝或继续采分。
3. 从进程启动使用COMPlus/DOTNET_JitNoInline=1以及JitMinOpts=1组合后，原始RNG和预生成遭遇队列读取负控制均被拦截；正式诊断先重复这两个控制，不通过则停止。**没有分别证明哪个开关单独足够**；只报告已测试组合。其运行时间不能直接与旧优化环境比较。
4. 初始选牌的一个真实coverage限制：RunDriver.Ask在单选非战斗决策直接return0（RunDriver.cs:341），所以选牌后可能跳过只有一路的Map策略回调，自动进入下一房间。guard在UnknownMapPointOdds.Roll或RoomSet.get_NextNormalEncounter之前拒绝，绝不借真实隐藏未来走到下一个评分点。没有为提高覆盖率硬造“决策”。
5. 保护包括官方RNG/odds/RoomSet/EncounterSet/RelicGrabBag入口，IL扫描发现的隐藏/不透明字段读取，事件状态、未批准具体模型被动override；只明确批准StrikeIronclad/DefendIronclad/Bash的确定性OnUpgrade。其他牌升级或可见计数器也可能被保守拒绝，拒绝数不等同真实随机行动数。

## 为什么没有启动胜率pilot

guard补丁2744，失败0，尚跳过开放泛型18。完整公开/隐藏字段schema、所有缓存未来、全部调用点内联、直接System.Random/本地库路径未得到穷尽认证。两个负控制和有限压力世界不构成完整guard证明。因此**当前无任何反事实行动获准替换贪心**，不以“简单蒙版”冒充公平证书，不开无意义24局胜率跑。

两世界：原始隐藏状态与重新设定Run/Player耦合RNG、打乱事件/遭遇/遗物队列的压力状态，已见当前房间/奖励/商店及boss/map保持不变，并重编码公共状态检查。打乱不保证合法生成约束或历史前缀，故只用于发现依赖，不是后验采样；没被扰动的缓存隐藏状态仍可能漏检。主进程私有hash仅用于不变性核查，不作候选评分输入。

显式search0回归在原优化环境另外执行：两seed分别F39/449步、F43/636步，err=-，searched/changed/forks/hung/child_err全0，与旧基线相同。日志search0.log/search0.DONE。它不是新胜率样本。

## 运行/恢复

项目根目录source eval/stratsearch/env.sh后：

```bash
bash eval/stratsearch/visible_counterfactual/run_diagnostic.sh
# 已完成目录禁止覆盖；若需复现请先为输出指定全新目录，不重复启动现有PID。
# 实际核心命令（环境开关如上）：
"$DN" "$SIM" stratplay --visible-counterfactual 1 --visible-out NEW_DIR --model "$M" --seeds AX67DW3X0K,WLHSV4VHNZ --quiet
```

600秒模拟器硬上限、5秒fork上限，最多1父+1子，脚本自动summary.json/SUMMARY_DONE/DRIVER_DONE；没有GPU/训练负载。准确PID和时间见RUNNING/driver_status.txt；最终残留进程见final_processes.json。预诊断编译备份sim/bin/Release/net9.0.before_visible_counterfactual。源码变更：VisibleCounterfactual.cs新增；StratSearch.cs增加仅诊断flag分派；FutureSampling.cs空ID修复；RunDriver未修改。补丁visible_counterfactual.patch和source_final保留。

## 下一步（不再扩建整个未来oracle）

最值得下一步检验的是：在RunDriver已经真实构建、但因只有一个行动而跳过策略的Map等决策上，加只读诊断观察器，停在自动执行之前。不是手造deck/Decision，也不进入未来房间；但它扩展了原策略回调协议，不能冒称旧策略平时就在这些点推理。先严格区分“合法游戏观察”与“旧模型训练分布”，验证守卫与编码、旧PWin是否可用，仍不直接开胜率跑。源头的单选跳过覆盖问题比继续漫无边界补采样oracle更有针对性。

仅有的Shop暂存结果可以作为窄入口审计清单，不推广为全局可用；开放泛型/缓存隐藏字段缺口未解决前仍禁止线上采用。若价值头需要训练，理由应是为这些真实合法、先前未记录的决策边界采集公开观察与跨新seed终局标签，训练构筑/动作条件评价器；真实未来只作离线训练标签，绝不在线向当前seed决策回传，训练/调参/holdout严格分离。当前段没有训练。
