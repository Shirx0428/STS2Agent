# v3：可信优势门槛，24种子三臂配对（已完成）

**完成：2026-11-16 20:58:01，香港时间。** 计算从19:56:39开始，约61分22秒；从任务19:49起约69分钟，早于原预算21:19。没有追加新种子/实验，没有恢复训练。所有进程已退出（原driver PID416、watchdog PID9653），没有因预算杀进程。预算脚本仅监督这次driver进程树，未触发。

## 结论
门槛显著减少了“换动作”的次数，但**没有统计证据证明提高胜率**。贪心2/24、v2原搜索2/24、v3门槛搜索3/24，三项配对McNemar检验均p=1。目标A10胜率50%尚未实现，不能承诺能达到。即使小样本碰巧到50%，也必须独立大样本验证。

## 核查及预先固定的唯一实验因素
读取了v2实际源码、README与原始逐样本诊断。RunRngSet和PlayerRngSet（Rewards/Shops/Transformations）的v2随机化修复保留；候选使用同一个j的CRN键；并不使用本局真实未来。浮点100*PWin通过/dev/shm文件回传，不靠1..99量化分数。死亡=0、通关=100。

v2诊断首个商店0PS30QSGP2：PANIC_BUTTON领先ANCHOR 0.130点，**paired SE=0.194**（z=.67）。不同候选同一j作差比把两组独立SE相加更合适。早前234ARH80P0诊断F16领先.622、paired SE=.115；F23领先3.137、paired SE=1.144。这些只是诊断选门槛的依据，不作为独立胜率验证；其中234ARH80P0旧诊断发生于PlayerRng修复前，不能用于估计当前胜率。

### v3固定启发式门槛
- 默认`--gate 0`保留v2最高均分行为，`--gate 1 --min-adv 0.5 --z 2`启用v3。
- 对每个候选c和贪心候选0，只用两者共同有效的j，计算 d[j]=score[c,j]-score[0,j]；mean(d)、SE=sqrt(sample_variance(d)/n)。**死亡0分保留为有效样本**。
- 从各候选中挑正领先最大的挑战者；仅当mean(d)>=0.5个PWin百分点，且mean(d)>=2*SE才换动作（是两个条件都满足，即max门槛，不是把它们相加）。
- 平局保持greedy；少于2个有效配对/no pair回退greedy。最终安全保护还规定任何子进程错误、超时、分数文件失败都整节点回退greedy。
- top-K择优会引入乐观偏差，n=8的SE不稳定；**这不是严格的置信保证，也没有正式多重比较校正**。
- 若最大均值候选未过门槛，不另挑一个更小均值候选过关。

### 回归/诊断
`regression_search0.log`：234ARH80P0，floor49、steps655、won=False，与官方play一致。
`smoke_gate_0PS30QSGP2.log`：首节点REJECTED（.130/.194）；后一个节点领先.545、SE=.176被接受。5次搜索：CHANGED1、REJECTED2、same2，0 hung/child_err/no_file。有候选6/8死亡与另一个1/8死亡，均进入配对，未丢弃死亡样本。主试验v3合计559个死亡rollout样本仍保留。

**最终安全保护说明：**pilot原先在有部分子进程失败时仍可能使用其余有效配对；收尾审查后补上“任意错误整节点回退”的fail-closed guard并编译成功，没有新开游戏实验。pilot两臂所有hung/child_err/no_file均为0，因此guard不可能改变这批记录的动作/结果。精确生成pilot的源码备份`StratSearch.pilot.cs`，编译备份`sim/bin/Release/net9.0.v3pilot/`；当前源码含该guard。错误分支未通过故障注入实测，不能声称做过。

## 超参、环境、种子及复现
官方公开`weights/ironclad.bin`，铁甲武士A10；k3、n8、horizon2、par8、conf.95、min-p.02、margin0均不变；唯一策略因素为gate。`cmp_k3n8h2/args.txt`保存模型SHA256。
`env.sh`设置合法本机游戏目录、DOTNET_EnableWriteXorExecute=0、DOTNET_TieredCompilation=0、DOTNET_PROCESSOR_COUNT=2、OMP_NUM_THREADS=1。PolicyNet.Sequential=true。

`triple24.seeds`在看到本轮胜负前固定：Python random.Random(202611163)，在[1,34**10)抽编号，按仓库seed_protocol.from_number转canonical字符串。排除reserved_seeds.json的13632个编号、panels/records中2560个canonical字符串、v1的100个种子、v2的24个种子与所有已用诊断种子。再次核验交集为0，没有按胜负删种子或重抽。
三臂各24局，全部是新跑，没有复用旧baseline结果。以后不能把本轮或诊断种子用于独立确认。

在`/home/shi/project/sts2ai/eval/stratsearch`：
```
./v3/run_triple.sh v3/triple24.seeds v3/cmp_k3n8h2 "--k 3 --n 8 --horizon 2 --par 8" "--gate 1 --min-adv 0.5 --z 2" 3 2
python3 v3/summarize_triple.py v3/cmp_k3n8h2 v3/triple24.seeds
```
脚本顺序greedy→v2→v3，每臂内部并发：greedy最多2，搜索最多3父进程×8子进程，不超过上一轮负载。每子进程300秒超时。`budget_watch.py`绑定原21:19预算，若超时只收束PID416进程树，报告预先固定顺序的完整三臂前缀。本轮全完成，未触发。

## 完整配对结果
```
paired complete: 24 / 24
greedy : wins 2/24 (8.3%)  mean floor 38.38  engine errors 0
v2     : wins 2/24 (8.3%)  mean floor 35.88  engine errors 0
v3     : wins 3/24 (12.5%)  mean floor 39.29  engine errors 0
v2 vs greedy: only-greedy 2, only-v2 2; exact McNemar p = 1.000; floor diff (v2-greedy) mean -2.50  higher 4 lower 6 same 14
v3 vs greedy: only-greedy 2, only-v3 3; exact McNemar p = 1.000; floor diff (v3-greedy) mean +0.92  higher 5 lower 1 same 18
v3 vs v2: only-v2 2, only-v3 3; exact McNemar p = 1.000; floor diff (v3-v2) mean +3.42  higher 7 lower 3 same 14
v2 totals: strategic=817 confident=596 searched=221 changed=92 rejected=0 fallback=0 forks=4192 hung=0 child_err=0 no_file=0 minutes=72.2  (minutes/run 3.0)
v3 totals: strategic=859 confident=612 searched=247 changed=18 rejected=90 fallback=0 forks=4648 hung=0 child_err=0 no_file=0 minutes=85.9  (minutes/run 3.6)
discordant wins v2 vs greedy: only-greedy=['Z4HN2FMYF2', 'KBJVCUEBEZ'] only-v2=['WLHSV4VHNZ', 'L1GVLHPQU3']
discordant wins v3 vs greedy: only-greedy=['Z4HN2FMYF2', 'KBJVCUEBEZ'] only-v3=['W22NHYZ0AC', 'S6E1JK9Z21', '28C3N3JEJ8']
discordant wins v3 vs v2: only-v2=['WLHSV4VHNZ', 'L1GVLHPQU3'] only-v3=['W22NHYZ0AC', 'S6E1JK9Z21', '28C3N3JEJ8']
```

|臂|胜率|mean floor|搜索次数|换动作|拒绝均值更优挑战者|fallback|
|---|---|---|---|---|---|---|
|greedy|2/24=8.3%|38.38|0|0|0|0|
|v2|2/24=8.3%|35.88|221|92|0|0|
|v3|3/24=12.5%|39.29|247|18|90|0|

v3剩余139次搜索本身同greedy，并非门槛拒绝。v2约41.6%搜索换动作，v3约7.3%；路径变化导致两臂遇到的搜索节点数不同，不能把每个节点当成同位置的配对。
每局v2平均搜索9.21次、换3.83次；v3搜索10.29次、换.75次、拒绝3.75次。
v2搜索时间各局合计72.2分钟，v3合计85.9分钟（并发运行，不能当wall-clock）；每局约3.0/3.6分钟。
三臂引擎错误均0；v2共4192、v3共4648个fork，hung/child_err/no_file均0。没有剩余模拟器、driver或watchdog进程。

逐种子（W=胜，L=负，后为最终楼层）：

|seed|greedy|v2|v3|
|---|---|---|---|
|AX67DW3X0K|L 39|L 37|L 39|
|KE77RQX5MQ|L 33|L 33|L 48|
|1BJ59BP2GV|L 9|L 49|L 9|
|WLHSV4VHNZ|L 43|W 49|L 49|
|N0E9DHALNL|L 49|L 27|L 49|
|L1GVLHPQU3|L 49|W 49|L 49|
|NW21BU9KSL|L 49|L 49|L 49|
|1XGWS29WQL|L 33|L 33|L 33|
|3P4QKG3LT5|L 49|L 49|L 49|
|W22NHYZ0AC|L 48|L 48|W 49|
|EGFU6H4BXU|L 48|L 27|L 49|
|S6E1JK9Z21|L 49|L 49|W 49|
|Y2TTX82DVQ|L 33|L 48|L 48|
|H1GKUXATS4|L 51|L 13|L 51|
|Z4HN2FMYF2|W 49|L 48|L 33|
|H19Y61EH2M|L 8|L 8|L 8|
|R8CSXWZ1EB|L 35|L 40|L 35|
|KBJVCUEBEZ|W 49|L 49|L 49|
|9ZCNWNJ8ZD|L 17|L 17|L 17|
|8RS9FGPM02|L 49|L 49|L 49|
|H9343S355S|L 48|L 48|L 48|
|X1U7ETDDZJ|L 24|L 24|L 24|
|28C3N3JEJ8|L 49|L 7|W 49|
|N51CGAUXKP|L 11|L 11|L 11|

## 局限与下一步（未追加实验）
1. n=24，仅1局总胜差，不显著；v3 3/24的Wilson 95%区间约4.3%–31.0%，不支持接近50%的结论。同种子配对仍然有意义；不把对照胜率低当作提升的原因。
2. 多臂比较与top-K择优均增加选择不确定性；本轮是探索而非确认。不能选最好的种子/参数去宣称达标。
3. 可信SE只衡量这8个rollout的抽样波动，不能消除两场战斗视野的偏差、PWin价值头误差、候选被top-k/min-p/conf筛掉、两阶段升级/删牌依赖后续贪心等结构性问题。
4. 门槛减少改动，但不能证明留下的18次改动是好的。建议下一次先在独立诊断集跟踪接受/拒绝节点的更长视野（到幕末或终局）反事实回报，分选牌/删牌/升级/商店分析误排，而不是继续盲调阈值或刷种子。
5. 再决定是否单独试更长视野或专门构筑评分；若出现稳定方向，用独立大样本配对和置信区间验证。任何新实验需另行安排，本轮已停止。

## 文件/备份
- 当前源码：sim/Engine/StratSearch.cs；SimMain.cs本轮未改（已有stratplay注册）。
- v2源码：v3/StratSearch.v2.cs；v2编译：sim/bin/Release/net9.0.v2/。
- 生成本轮结果的源码：v3/StratSearch.pilot.cs；编译：sim/bin/Release/net9.0.v3pilot/。
- 最终v2→v3补丁：v3/stratsearch.v3.patch；编译日志v3/build.log。
- 原始日志：v3/cmp_k3n8h2/{greedy,v2,v3}/；summary.txt、DONE。
- 逐局结构化数据：v3/rows.json；模型SHA在cmp_k3n8h2/args.txt。
- v1/v2报告、官方评估编译net9.0.orig、训练检查点和eval/ironclad-table1未动。无clone/push/PR，无游戏文件或模型上传。
