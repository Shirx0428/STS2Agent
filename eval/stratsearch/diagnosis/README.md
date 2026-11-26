# 战略搜索诊断：发现未随机化的隐藏未来，已安全停止

**结论优先：发现可复现的实现缺陷，不能继续把v1/v2/v3搜索当作“不偷看未来”的算法。**
本轮21:02（香港时间）起，原预算截止22:32；提前停止，没有启动其余五个反事实节点，也没有新训练/胜率长跑。
6个预先固定诊断节点中，采集1个节点、3候选×8共同样本；因隐藏未来采样不完整，**有效的无偷看节点=0**。其余仅为只读/哈希审计和2局不搜索的候选覆盖观察。

## 一、可复现bug及其影响

### 开局已把隐藏未来实体化，不仅仅存在于RNG里
`sim/Engine/RunDriver.cs:164`开局调用`RunManager.Instance.GenerateRooms()`。
`ActModel._rooms`的RoomSet已经包含：
- events + eventsVisited；
- normalEncounters + normalEncountersVisited；
- eliteEncounters + eliteEncountersVisited。

本机程序集IL成员引用审计（`latent_types.txt`）确认：
- NextEvent读取events/eventsVisited/List.get_Count/List.get_Item；
- NextNormalEncounter读取normalEncounters/normalEncountersVisited/List索引；
- NextEliteEncounter同理；
- RelicGrabBag.PullFromFront读取GetAvailableDeque/List.get_Item并RemoveAt。
这些不是每次取下一项时重新从RNG生成的值。

`Determinize`虽然重掷了RunRngSet、PlayerRngSet（v2修复保留）及抽牌堆，却没有改变已经生成的RoomSet顺序和遗物袋顺序。

### 直接复现实测（未推进任何未来动作）
同一个AX67DW3X0K、F12节点，父进程记录before哈希；8个fork分别用不同新run/player seed调用实际Determinize后记录after。
- 8/8个子进程的run/player seed均改变，样本间不同；
- **3幕共9条事件/普通怪/精英队列的全序与未访问后缀哈希，8/8全部和原局完全一致**；
- **共享/玩家遗物袋共10个稀有度队列的顺序哈希，8/8全部不变**。
- 当前幕未访问后缀仍很长：events 28项已访问4、normal 15已访问4、elite 15已访问1；第二/三幕全部未访问。

证据在`latentcheck/latent_before.json`与`latent_after_j0.json`…`latent_after_j7.json`。审计只保存队列哈希/计数，没有把隐藏顺序送入策略。

**含义：** rollout正在使用原种子的隐藏房间/事件和遗物出场顺序。不同候选CRN公平不等于信息合法；这里是“固定真实未来+部分随机骰子”，不是从玩家信息出发的可能未来采样。这是实现bug，不是已经证明的价值头误排。

### 对以前结果的勘误
旧表格和原始日志保留；其greedy基线不受这个问题影响。但v1/v2/v3搜索结果不能作为公平的无隐藏信息搜索提升证据。“重掷所有RNG就没有偷看未来”的旧说法需要撤回。v2只修好了PlayerRngSet，不代表确定化已经完整；v3门槛也不修复这个问题。见上级目录`SAMPLING_AUDIT_ERRATUM.md`。

## 二、原先固定的诊断设计和本轮执行范围

`cases.json`是在看本轮终局结果前固定的，按v3种子清单/日志次序，各取：
1. 第一处REJECTED CardSelect：AX67DW3X0K F12；
2. 第一处REJECTED Rest：AX67DW3X0K F13；
3. 第一处REJECTED CardReward：KE77RQX5MQ F20；
4. 第一处CHANGED Shop：KE77RQX5MQ F22第二次；
5. 第一处CHANGED CardReward：WLHSV4VHNZ F2；
6. 第一处CHANGED CardSelect：WLHSV4VHNZ F30。

不是按新的长期胜负挑案例；这些本来就是诊断集，不能成为独立胜率验证。实际只跑了第一处，发现采样bug后没有继续。

实现：用原v3到达目标；每个候选fork8次（top3/min-p.02/conf.95和v3原样），每个子进程先在再胜2场战斗或换幕时记shortEnd，然后**沿同一条贪心轨迹**继续到换幕actEnd，再到整局terminal。不是重新启动另一次模拟。死亡0分保留；错误/超时/死循环不计正常样本。每节点最多8并发子进程，每子进程300秒超时；首节点24个fork约81秒，整局约84秒。三个候选标签互异，没有可明确去重的重复候选。对同名卡不会仅按标签贸然合并（升级/附魔等可能不同）。

初次烟雾日志`smoke.log`中的父进程S行错误地显示了终局exit code均分（原有父进程只在exit 1..99时读取文件，但长程分支现在会exit0/100）。这只是本轮新仪器的显示/选择bug，已修正“目标诊断统一读short文件”；父进程当场停止，不影响已经fork的轨迹，且shortEnd JSON始终正确。**下表完全来自shortEnd快照，不来自这行S日志。** 这个新仪器bug不存在于历史v3正常的两战斗即退出路径。

## 三、已采集一节点的条件结果（不合法信息条件，不可推广）

实际场景不是删牌/升级，而是ENDLESS_CONVEYOR事件的**变换牌**：调用栈含FromDeckForTransformation/JellyLiver。不要把所有CardSelect都称作删牌或升级。

|候选|共同样本|短期PWin均值(百分点)|相对贪心短期差 ± paired SE|过当前幕|引擎Won标记|终局平均到达楼层|
|---|---:|---:|---:|---:|---:|---:|
|select ANGER|8|8.777|+0.000 ± 0.000|8/8|1/8|40.375|
|select DEFEND_IRONCLAD|8|9.374|+0.597 ± 0.636|8/8|2/8|42.000|
|select STRIKE_IRONCLAD|8|8.355|-0.422 ± 0.451|8/8|1/8|40.250|

- 贪心=选ANGER；替代DEFEND比它短期高.597点、SE=.636，z=.94，原v3拒绝这个改动；复现了原日志短期8.78/9.37/8.35。
- DEFEND的引擎Won=2/8，ANGER=1/8（仅替代赢1个共同样本，反向0）；STRIKE与ANGER各1/8但赢在不同j上（discordant1/1）。小样本稀疏标签不能当可靠排序。
- 短期排序DEFEND>ANGER>STRIKE；条件终局Won为DEFEND>其余并列，平均楼层同短期方向，**这一节点没有显示明确的短/长误排**。只有一个节点而且条件被污染，不能推出价值头可靠或不可靠。
- 三个候选都8/8过当前幕，幕末存活率无区分；换幕时平均HP分别82.125/82.5/81（包含游戏跨幕回血，不等于上一幕战斗末剩血）。
- 所有24个短期终点均是`Rewards`且`inCombat=false`，奖励尚未领取；没有在战斗中误用观测。这是网络正常决策类型，但pending reward的未兑现构筑收益可能影响估值，本轮不能分离其影响。
- 所有样本shortEnd/actEnd/terminal对应同一j和候选；8/8个j在候选间共享run/player seed；不同j种子不同，CRN本身无错。
- terminal血量全部记录0，包括引擎Won=true的样本；本报告保留原值但**不用终局HP衡量胜局质量**，终局胜负明确指RunDriver.Won，并非人工核验游戏画面。未据此断言第二个终局判定bug。
- 首节点0 hung、0 childErr、0 noFile，JSON样本24/24；计算上完整，但不满足无真实未来要求。其余5节点未跑。

## 四、候选覆盖：能不能真正选升级/删牌？

用AX67DW3X0K和WLHSV4VHNZ跑`--search 0 --coverage-out ...`，只观察正常贪心，不进行未来搜索。两局分别floor39/steps449、floor43/steps636，与v3同种子官方greedy日志一致。
日志保留每个非Combat决策的全部动作、p、topK集合、高置信标记；CardSelect有调用栈。注意：战斗中的CardSelect也会记录，因此不把所有CardSelect计数当作战略节点。

- 实际观察到4个升级牌选择：AX F16 PERFECTED_STRIKE p=.9997595；F23 AGGRESSION p=.9996911；F27 FLAME_BARRIER p=.9975526；WLH F24 STONE_ARMOR p=1。调用栈均为FromDeckForUpgrade。它们全是多选项的真实决策而非强制单动作。
- **框架确实能到升级界面，但4/4都被conf>=.95挡住，实际不会搜索升级哪张牌。** Rest节点也14个里11个高置信跳过。此前“搜索覆盖升级”只能指代码类型，不代表实际算力用到了升级核心选择。
- WLH的12次商店决策中9次提供付费删牌，概率约4e-16至4.9e-8，**9/9均不在min-p.02/top3候选中**，本观察没有购买删牌，不能声称实测验证了“删哪张牌”的完整流程。
- RunDriver.Execute RemoveCardService分支调用BuyRemoval；卡牌选择统一走GetSelectedCards，代码可触达。但选择进入服务的第一层已经被筛掉，所以第二层实际上没机会比较。AX F18 FromDeckGeneric来自PaelsTooth，不擅自把它认作删牌。
- 两局共35个CardReward，26个高置信跳过；Skip只有7/35在候选top3/min-p内，其中3个节点仍因高置信整节点跳过，**只有4/35会真正比较Skip**。
- 这两局有系统性“继承策略已有偏好”的候选限制，但它们不是全体分布的代表样本，不能直接推断放宽候选会提高胜率。完整数字在coverage_summary.json和原始coverage_*.jsonl。

## 五、安全收束和当前代码状态

- 编译成功，`diagnosis/build.log`。
- 最终`--search 0`回归234ARH80P0：won=False、floor49、steps655、err=-，与官方play一致（regression_search0.log）。
- 因已知隐藏未来问题，当前StratSearch代码对正常战略搜索和长程诊断**fail closed**，抛出清楚错误；只允许`--search 0`基线、`--audit-types`、`--latent-check 1`不推进未来动作的审计。不是静默带病继续跑。无需恢复旧DLL；v3完整备份仍在。
- 没有后台长任务或剩余进程，不需要等到22:32；未训练、未clone/push/PR，游戏程序集/模型没有离开笔记本。

## 六、下一步只推荐一件事

**先修完整的“基于已见历史的条件未来采样”，并写不变量测试，再回到这6个节点。**
不能仅随机打乱全部列表：要保留已访问前缀、当前商店/奖励、已知地图与已公布Boss、已获得/已排除遗物，以及普通怪弱遭遇阶段/精英重复限制/事件合法性等游戏约束；未知后续幕状态和遗物队列也必须覆盖。应优先复用游戏合法生成器并以已观察历史作条件或拒绝采样，而不是创造非法未来。
测试要求：同j不同候选未来状态一致，不同j未访问隐藏后缀变化；已见信息和已消耗历史完全不变；无非法遭遇序列。只有这些通过，短/长反事实才有意义。目前缺少公平数据，不足以决定拉长视野还是换PWin评分；观察到的候选遮蔽值得后续单独验证，但不应抢在采样正确性前调参。
本轮没有实施该修复或追加新实验。

## 文件与复现
- cases.json：预先固定选择规则，6节点；summary.json：STOPPED_IMPLEMENTATION_BUG、collected_nodes1、valid_nodes0。
- conditional_node_results.csv / conditional_samples.csv：被标记信息条件污染的原始统计，不能当合法胜率数据。
- 01_rejected_select/node.json：全部候选/调用栈/起始状态；sample_c*_j*.json：同轨迹三阶段快照。
- latent_types.txt：本机类型与IL成员引用审计；latentcheck/*.json：前后哈希复现。
- coverage_*.jsonl / coverage_summary.json：全动作概率/升级调用栈/删牌服务覆盖。
- StratSearch.v3.cs：修改前源码；sim/bin/Release/net9.0.v3/：修改前可执行备份，先前v1/v2备份和报告均保留。
- diagnosis.patch：相对上述v3备份的仪器、只读审计和安全禁用补丁。

从eval/stratsearch目录可安全复现哈希审计（不执行未来动作）：
```
. ./env.sh
$DN $SIM stratplay --model $M --character ironclad --ascension 10 --seeds AX67DW3X0K --k 3 --n 8 --horizon 2 --par 8 --gate 1 --longdiag /home/shi/project/sts2ai/eval/stratsearch/diagnosis/latentcheck --target 12:CardSelect:1 --latent-check 1 --quiet
$DN $SIM stratplay --audit-types 1 --quiet
python3 diagnosis/summarize.py
```
旧的长程smoke命令已不允许再跑；现有样本保留便于审计，禁止把它们当独立验证集。

报告写入：2026-11-16 21:17:45 香港时间。
