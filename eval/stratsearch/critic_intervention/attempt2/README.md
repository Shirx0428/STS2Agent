# 单次真实选牌介入：采集合同与实测

更新 2026-11-17T00:18:21.916817+08:00 HKT。阶段开始2026-11-16 23:40 HKT。当前状态：**校验完成**。正式修正产物在 `attempt2/`，根目录保留首轮失败，不覆盖/删除。

## 发现的覆盖错误与处理
首轮12局全部未介入：226个CardReward因`no_true_skip`拒绝。原因是公开真实label为 **alt Skip**，代码错误地大小写敏感匹配alt SKIP。首轮DLL/源码/日志/12局和自动VALIDATION_FAILED完整保留，见COVERAGE_FAILURE.json。没有把拒绝当通过。

只修正Skip公开字符串的大小写识别，并加Skip/Reroll区分canary；不改K、候选分布、seed、key、policy或评分。修正后仍用原先固定12个seed/keys，不按胜负替换，也不把两次同seed当24个独立run。初轮已见greedy结局，所以本批只作采集/探索诊断，绝不是新鲜确认集。扩展64和确认8的seed同样在任何结果前预定，确认集尚未运行。

## 冻结设计、支持与概率
- K在开局前用独立os.urandom256位实验key、node-k域抽取Uniform{1,2,3}；动作使用独立action域。SHA256计数流与uint32拒绝采样无模偏，不读取/消费游戏RNG，seed不是抽签函数参数。这是常规PRG设计下的均匀概率，不把6000个合成频数测试说成数学随机性证明。
- 只在第K个合格的**正常非战斗CardReward回调**介入；合格条件仅当前公开动作/编码：含真正Skip、至少一张卡、全动作已编码、无完全相同公开动作签名的歧义。未到达K就未介入，不事后补抽。
- 候选是所有可见合法执行槽位，含Skip和若出现的Reroll等替代。按source_action_index唯一化；相同卡型号不冒称等价，保留各可见槽位。完全相同公开签名的歧义使节点不合格，不靠隐藏对象身份合并。记录同显示名组及概率总和，不能把卡名去重后仍声称原均匀分布。
- 根部每动作概率精确记录为1/M的分数与float；其余greedy选择概率1，softmax显式不是propensity。设计P(K=j)=1/3，未提前介入且到达该节点条件hazard=1/(4-j)；给定保存的K触发0/1。整体到达/介入率是未知环境事件，不能伪报1/3。
- 仅介入root有Q^greedy后续标签：真实执行选中动作后全部冻结greedy，包括嵌套/后续选牌。非根事件只审计，不标Q。一次真实seed标签是MC样本，不是其期望Q证明，未匹配的不同状态/动作不能直接作因果优势比较。
- error/cap/循环先censor，再正常终局Won优先于IsDead；真实死亡0保留。没有终局/未介入就不造Q标签。

## 严格文件边界与provenance
`features.jsonl`只含pre-action原始公开token/action数组；`candidates.public.json`仅候选公开编码和稳定ID；`action.public.json`只记录所采公开action。key/K抽签、概率、teacher预测单独放RUNNING/root.behavior，终局放terminal.label。学习输入只从三个public文件构建，seed/未来/结局/key/teacher不混入。公开ID=公开观察hash+槽位的SHA；不是种子/对象地址hash。严格字段白名单和注入负控在summarize.py。现有基础编码器仍采用此前审计的正常公开观测合同，不冒称有限测试证明整个封闭游戏所有潜在机制。

修正采集DLL `95853a55825c2ddae6232392faf73a767f16679de57c8fe28b31e89c23888e0b`，原版DLL `493598793ca31f57e6cd19dd026d0e4a51046604860f5133ad1914891e085f32`。二者全目录本机封存及逐文件SHA保留；**修正版本编译前已存全量源码manifest，编译后逐文件SHA相同**。运行每局自记实际assembly SHA/path、model和source manifest SHA；最终全部依赖DLL校验一致。原始初轮全树before源码只可反推，已明确标注；修正版本补足真正的before/after规范。官方model仍 `312a6c04d922ff18d6d289cf5d5cc6831142bc395ce6aa7d3b9d955324fc2e17`，未覆盖bin/checkpoint。game程序集只记录hash，不分发文件。

## 当前12局真实结果

|run|split|K|介入|所采选项|偏离greedy|Q胜负|floor|
|---|---|---:|---:|---|---:|---:|---:|
|ci_000|train|2|1|take PERFECTED_STRIKE|0|1|49|
|ci_001|train|1|1|alt Skip|0|0|15|
|ci_002|train|3|1|take HEADBUTT|1|0|48|
|ci_003|train|3|1|alt Skip|1|1|49|
|ci_004|train|1|1|take SETUP_STRIKE|1|0|48|
|ci_005|train|2|1|alt Skip|1|0|33|
|ci_006|train|1|1|take PERFECTED_STRIKE|0|0|25|
|ci_007|train|1|1|take HEMOKINESIS|1|1|49|
|ci_008|validation|1|1|take THUNDERCLAP|1|0|48|
|ci_009|validation|1|1|take STONE_ARMOR|0|1|49|
|ci_010|validation|3|1|alt Skip|1|0|17|
|ci_011|validation|2|1|take TREMBLE|1|0|49|

有效Q样本12/12；介入12、未介入0、真正偏离greedy 8。Q终局正/负=4/8。训练/验证：`{"train": {"runs": 8, "intervened": 8, "valid_Q": 8, "positive_Q": 3, "negative_Q": 5, "reference_wins": 3}, "validation": {"runs": 4, "intervened": 4, "valid_Q": 4, "positive_Q": 1, "negative_Q": 3, "reference_wins": 1}}`。

支持槽位类型 `{'card': 36, 'true_skip': 12}`；实际选择 `{'card': 8, 'true_skip': 4}`；K计数 `{'2': 3, '1': 6, '3': 3}`。全部root含真正Skip；相同显示名但不同执行槽位的组为 `[]`。

引擎错误0、超时0，终局状态 `{'terminal_win': 4, 'terminal_death': 8}`；合同 `{'ci_000_replay': True, 'ci_001_replay': True, 'greedy_degeneration': True, 'ordinary_search0': True, 'actual_censored_root': True}`，全部通过=True。公开数组/前向回放12次。原始token/动作完整保存，不用106维手工摘要训练。当前没有训练或部署Q。

单局内部实际平均29.8s（进程端到端和整阶段wall另外见processes与DONE）；本次只有12个独立root，不把候选数/事件数当独立标签。


### 保守的greedy配对描述
初轮实际全greedy，可与同一12seed修正随机介入作描述：greedy 2/12，随机介入 4/12；仅greedy胜0、仅随机介入胜2，exact McNemar p=0.5000。这不是训练出的新策略，更不是目标50%的验证，不因该胜负调K/seed/分布。

## 运行、恢复、边界

```bash
cd /home/shi/project/sts2ai
# 初轮失败与修正pilot都已/正在自动结束；勿重复启动已存在phase。
# 修正pilot原启动方式（脚本等初轮终止后才启动，始终<=2父进程）：
bash eval/stratsearch/critic_intervention/start_corrected.sh
# 不执行新游戏的复核：
OPENBLAS_NUM_THREADS=1 python3 eval/stratsearch/critic_intervention/attempt2/summarize.py --phase pilot
python3 eval/stratsearch/critic_intervention/report.py
# 仅在pilot合同通过、覆盖检查后才允许可选扩展（本报告需注明是否启动）：
bash eval/stratsearch/critic_intervention/attempt2/run.sh expansion
```

每run120s，pilot总900s、扩展总1800s，最多2 CPU父进程，无fork/无GPU。独立进程组仅超时清理自己启动的精确组，不用pkill。自动summary/DONE/FAILED与逐进程命令/PID/elapsed保留。多房间搜索仍禁用；没有恢复旧训练或新训练Q。

有效样本单位是完整独立run root，候选M个不代表有M个回报。即使扩展到76个run，预计也只有少量胜局，不能支撑高质量动作Q的承诺；工程上可能需数百到上千独立root、数十到上百胜局和足够公开上下文覆盖，再按完整seed验证，但不是达到50%的样本复杂度保证。只覆盖早期前三个合格CardReward，不覆盖删牌/升级/商店或晚期构筑；不能把该critic部署到那些分布。需先核查候选/实际动作/胜局覆盖与校准，再决定后续数据或模型方案。

资源/剩余进程检查2026-11-17T00:18:21.916817+08:00 HKT见provenance.final.json，当前相关进程0。阶段报告以attempt2/DONE.pilot、summary.pilot.json为准；后续扩展状态应单独写expansion_STATUS.md。全部文件只留本机，无clone/push/PR/分发游戏文件。

## 已启动的有界扩展（当前阶段交接）
额外64个预定新seed，train48/val16，总主数据最终76个独立run；确认8个不动。启动2026-11-17T00:03:45.744159+08:00 HKT，driver PID692；固定2 CPU父进程，预计18–25分钟，硬上限1800秒。状态{'status': 'COMPLETE', 'finished_hkt': '2026-11-17T00:18:21.866094+08:00', 'wall_seconds': 861.860888138, 'validator': {'name': 'summary_expansion', 'command': ['python3', '/home/shi/project/sts2ai/eval/stratsearch/critic_intervention/attempt2/summarize.py', '--phase', 'expansion'], 'started_hkt': '2026-11-17T00:18:21.601059+08:00', 'pid': 2514, 'exit_code': 0, 'finished_hkt': '2026-11-17T00:18:21.865928+08:00', 'seconds': 0.26487347500005853}}。未训练Q。详见attempt2/expansion_STATUS.md、expansion_RUNNING.json、DONE.expansion；完成后自动生成combined_summary.json（若完整）及EXPANSION_AUTO_REPORT_DONE。若超时保留预定完整前缀，不把快结束的局包装成胜率证据。
