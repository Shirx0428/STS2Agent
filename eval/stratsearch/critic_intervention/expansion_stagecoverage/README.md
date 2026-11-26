# K1–12单次真实选牌介入：主批状态

更新2026-11-17T01:31:54.157210+08:00 HKT。计划256新独立seed，固定192train64val，按3:1交错执行；开发数据不混主数据，原8confirm不动。所有结局仅离线标签，无世界重采样/无fork/无训练/无部署，多房间search仍禁用。

主driver PID4034，开始2026-11-17T00:33:24.399242+08:00 HKT，硬截止2026-11-17T02:33:24.399231+08:00 HKT，停新截止2026-11-17T02:30:24.399231+08:00 HKT；最多2CPU父进程，逐局120秒，3秒清理，总预算120分钟。不自动加批，不因胜负替换seed。

当前已记录尝试256/256、有效终局记录256，有效Q=230（正34/负196）；未介入26全部保留、未捏造Q，介入后censor=0。完整尝试/标签/正常结局前缀=256/256/256。missing与失败见summary.json。候选数={4: 226, 5: 4}、真实Skip支持/选择见summary。

新K窗口覆盖和旧1–3不同，不能无条件合并评价；更晚root天然受能否到达限制，按K/rootfloor分别报告。root floor分布={'min': 1, 'max': 35, 'mean': 12.582608695652175, 'bins': {'floor17to33': 73, 'floor1to16': 156, 'floor34plus': 1}}。

状态{'status': 'COMPLETE', 'finished_hkt': '2026-11-17T01:31:53.438822+08:00', 'attempts_finished': 256, 'planned256': 256, 'stop_reason': None, 'failures': 0, 'wall_seconds': 3423.9289809000006, 'hard_deadline_hkt': '2026-11-17T02:33:24.399231+08:00', 'unstarted_ids': [], 'training_started': False}。主要恢复文件：RUNNING.json、PROGRESS.json、processes/逐任务PID命令与elapsed、process_results.json、summary.json、run_records.json、DONE、FINAL_REPORT_DONE。模型/游戏build/编译前后源码及可执行SHA均已封存；原始游戏文件与模型不外传。
