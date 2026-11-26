

## 实时阶段检查点（2026-11-17T00:35:10.457030+08:00 HKT）

主driver PID **4034**，wrapper PID **4032**。开始 **2026-11-17T00:33:24.399242+08:00 HKT**；停止加新任务 **2026-11-17T02:30:24.399231+08:00 HKT**；硬截止 **2026-11-17T02:33:24.399231+08:00 HKT**，不重置预算。当前完成 **4/256**，活跃 **2** 个CPU simulator父任务，错误 **0**，未启动训练。进度按PROGRESS.json更新，最终自动DONE与FINAL_REPORT_DONE，不等整批跑完才交接。

已完成root事实（仅QA，不是胜率提升证据）：`[{"run_id": "sc_0000", "split": "train", "K": 10, "intervened": 1, "Q": 1, "status": "terminal_win", "changed": 1, "eligible_total": 27, "root_floor": 21, "candidate_count": 4, "chosen": "take BACKFLIP"}, {"run_id": "sc_0001", "split": "train", "K": 10, "intervened": 1, "Q": 1, "status": "terminal_win", "changed": 1, "eligible_total": 19, "root_floor": 25, "candidate_count": 4, "chosen": "take BLOODLETTING"}, {"run_id": "sc_0002", "split": "train", "K": 4, "intervened": 1, "Q": 0, "status": "terminal_death", "changed": 1, "eligible_total": 17, "root_floor": 11, "candidate_count": 4, "chosen": "alt Skip"}, {"run_id": "sc_0003", "split": "validation", "K": 6, "intervened": 1, "Q": 1, "status": "terminal_win", "changed": 0, "eligible_total": 34, "root_floor": 8, "candidate_count": 4, "chosen": "take SPITE"}]`。开发root实际楼层`[{'run_id': 'dev_00', 'root_floor': 2}, {'run_id': 'dev_01', 'root_floor': 6}, {'run_id': 'dev_02', 'root_floor': 19}, {'run_id': 'dev_03', 'root_floor': 28}]`。排除审计包含1048个既有/保留seed标记、2477个封存输入文件，主/开发seed与排除集无交集，8confirm未使用。

自动summary已经4真实开发记录121项检查通过；负控制故意将某候选概率0.25改0.5被`exact_uniform`断言拒绝。单次介入、全局greedy延续、token/动作原表示、精确概率、死亡0和censor分别验证。源码只扩K窗口；默认K3旧新逐事件一致，**本段未另做enabled=0完整游戏重跑**，不把默认K3兼容测试冒称新增search0实测。K窗口扩大并不保证终局胜局标签增多；若未到K必须保留未介入run且无Q。

SETUP.md保存完整启动命令与约束，PLAN/manifest冻结设计，所有可恢复PID/逐局命令/原始数据在本目录。未来readout仅预注册，未训练/部署，多房间search仍安全禁用。

交接：勿重复启动。先读PROGRESS.json/进程；主批结束以FINAL_REPORT_DONE确认自动summary已结束，再审计summary.json与DONE。估计约55–90分钟，但上限固定02:33:24 HKT；不新增采集、不训练。旧SETUP中开发楼层猜测已更正为实际2/6/19/28。
