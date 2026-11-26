# 离线同world全合法选牌分支：配对标签小试

状态：{'hkt': '2026-11-17T02:30:10.471370+08:00', 'status': 'COMPLETE', 'summary_exit': 0, 'stop_reason': None, 'wall_seconds': 399.3372792120008, 'training': False, 'expansion': False}。开始2026-11-17T02:23:16.161386+08:00，采集耗时398.17秒；所有时间HKT/香港时间。**无训练、无部署、不是在线search或策略胜率评测。**

## 1. 可学目标与冻结设计

预注册8个全新独立world，K由外部独立key在1..12均匀预抽，正常greedy到第K个合格CardReward，不看未来选节点；未到K保留、不替换。manifest冻结于2026-11-17T02:22:16.096140+08:00，新seed排除6050个既有/保留seed标记，原confirm8未触碰。原始root观察先捕获、写盘并暂停probe，再根据已公开候选枚举全部动作，而不是按branch结果选动作。

每root所有合法候选（含真Skip；保守执行槽去重）分别从同seed+完全greedy prefix重放，执行一次指定动作后greedy真实终局。没有fork、没有Determinize、没有用真实seed未来做在线打分。controller本身不运行一个可被branch修改的游戏世界：兄弟是独立进程，不能冒称做了fork父进程内存测试。游戏路径不被分支结果改变，默认正常policy路径仍旧，多房间stratplay搜索禁用。

标签Y(s,a;world)是指定动作后greedy的真实终局win，D=Y(a)-Y(greedy)是**单一world的相关反事实差**，不是该公开状态的期望动作Q或最优优势。只有跨独立world/root、同root全部分支保持同split，才有学习条件期望的可能。前6world为train_diagnostic、后2为validation_diagnostic，均只是诊断，不当独立性能确认集。

输入严格隔离：只含公开token、合法动作编码，经冻结官方backbone导出完整256维动作latent；seed/root id/随机key/结局/同root其他分支结果不进入网络数学输入。ID只用于数据join。公开三文件schema禁止额外未来列；真实隐藏RNG只在独立`*.private.json`中用于配对耦合审计，绝不混入public输入。

## 2. 实际完整性与标签

- 预注册world=8，实际到达root=6；未到达=['pair_04', 'pair_06']，不造Q。
- 请求分支=24，有效=24（win=6、death0=18），完整共同world/root=6。
- 全赢root=1（0.16666666666666666），全输=3（0.5），结局有分歧=2（0.3333333333333333）；均未筛除。
- 过程错误=0，超时=0，缺失/censor=[]。错误/截断永不当death0。

|root|预抽K|root楼层|greedy槽|各候选win标签|替代动作−greedy标签|
|---|---:|---:|---:|---|---|
|pair_00|1|2|2|{'0': 0, '1': 0, '2': 0, '3': 0}|[0, 0, 0]|
|pair_01|11|23|1|{'0': 0, '1': 0, '2': 0, '3': 0}|[0, 0, 0]|
|pair_02|6|13|2|{'0': 0, '1': 0, '2': 0, '3': 0}|[0, 0, 0]|
|pair_03|11|29|0|{'0': 0, '1': 0, '2': 0, '3': 1}|[0, 0, 1]|
|pair_04|10|—|—|target_not_reached|—|
|pair_05|3|5|0|{'0': 0, '1': 0, '2': 1, '3': 0}|[0, 1, 0]|
|pair_06|6|—|—|target_not_reached|—|
|pair_07|11|27|3|{'0': 1, '1': 1, '2': 1, '3': 1}|[0, 0, 0]|

各候选稳定ID/标签/kind及精确public observation SHA见branch_labels.csv/json；所有root含真Skip，执行槽重复语义没有未经证明就合并。完整候选集合每root只有一个共同world样本；缺候选时不伪装为完整CRN集。

配对动作差分布/方差：
```json
{
  "n_correlated_contrasts": 18,
  "counts": {
    "0": 16,
    "1": 2
  },
  "descriptive_mean": 0.1111111111111111,
  "descriptive_sample_variance": 0.10457516339869281,
  "variance_across_independent_root_mean_contrasts": 0.029629629629629627,
  "n_independent_root_means": 6,
  "note": "Pooled contrasts within root are correlated. One world is not expected Q; variance is descriptive, no policy significance claim."
}
```

同root多个差相关，pooled方差仅描述；另给独立root均值差的方差。没有利用跨候选最大win计算“改进胜率”，不将离线知道未来的oracle当可部署策略。

## 3. 重放/隔离/CRN验证

- 6个原DLL独立greedy参考，与新collector在root强制greedy的分支逐决策公开hash/动作/终局事实完全一致。这是原已验证collector的`ci-enabled=0`正常策略路径，不冒称新增了plain-play逐步trace。
- probe与所有分支的root公开features/candidates文件逐字节一致、greedy prefix一致、root前Run+Player RNG序列化状态一致；旧主DLL与官方模型SHA不变。
- 固定第一到达root的action0另行重放：[{'run_id': 'pair_00', 'match': True}]，逐决策/终局/私有RNG终态一致；不根据胜负选重放对象。
- 每root各分支公开输入导出all-action latent/state PWin/完整动作概率相同；只复制公开三文件仍同，注入other_branch_win列被拒绝。模型数学输入只由公开数组组成，没有online outcome查询。
- 6个root的分支最终RNG计数/状态不同：**相同seed并不保证动作后相同future draw位置**。rng_consumption.private.json逐分支记录Run/Player draw-counter增量与摘要；动作可改变战斗长度/奖励等消费，CRN耦合不完美。本试没有独立未来对照组，不能定量声称CRN降低了多少方差。序列化重复稳定、原greedy完整重放是无扰动证据，而非对全引擎所有隐藏状态的形式证明。

检查177/177通过；失败项[]。

## 4. 速度/限制/下一步

最多2CPU simulator父进程；总执行进程39，包含probe/全部候选/独立greedy参考/一次重放；累计进程秒752.60、采集wall秒398.17，每实际root的pipeline wall成本约66.36185613233344秒。该成本包含从seed重走prefix，未用fork优化。硬截止2026-11-17T02:46:00+08:00、提前2026-11-17T02:43:00+08:00停止加任务，进程逐个120秒；不无限等待、不替换seed。

8个预注册world/实际几个root无法建立高质量高维动作Q。即使存在分歧，也只是证明这条真实合法离线标签路径能产生训练信号，并非学会了动作收益，更不是A10胜率提升。全输/全赢样本不丢弃，少量discordant会使动作差目标稀疏；不同world的state、候选和进度仍差异很大。同world兄弟数量不是独立run数。

本小试不训练；是否另开最多64新world有界采集，必须先依据真实分歧数、速度与全部guard结果独立决定，并另存冻结manifest/PID/硬期限，不能静默追加。没有证据时不部署、不做性能声称。

## 5. 文件/源码/恢复

- offline_paired.patch：新增sim/Engine/OfflinePairedCollector.cs与StratSearch.cs显式label-only路由；CardInterventionCollector原文件不变。
- source_before、source_manifest、binary_before、binary_collection、binary_manifest、build.log保存前后provenance；新DLL独立输出，未覆盖原sim/bin。
- manifest/sha256、exclusion_audit、PLAN、driver.py/run.sh/summarize.py/report.py、processes/日志、PROGRESS、COLLECTION_DONE、summary、root_records、branch_labels.csv/json、public_action_latents、checks/DONE均在此目录。
- 启动入口：`setsid nohup bash eval/stratsearch/critic_paired/run.sh </dev/null > eval/stratsearch/critic_paired/driver.log 2>&1 &`，已有RUNNING则拒绝重复。

溯源说明：PROVENANCE_ERRATUM.json记录小试old-DLL参考命令的ci-source-sha误写为新runner源码manifest摘要；该字段只是日志元数据，不能当old DLL的编译来源。原记录不改，参考实际DLL SHA与原stagecoverage source_collection确定旧源码。root.behavior中的action_draw是未使用的legacy外部随机数，分支实际由forced_action穷举指定，行为概率为null，不作IPS。

新采集DLL SHA `ed012cb90cb765464191f4704fa369288585fa615ec4c995592abdcd6cae6ec0`；原DLL `f440a0aa2eb93568a6bbc5049deaa2f3c272b408e6d7ab55f2a1c7c5d06c5d63`；官方模型 `312a6c04d922ff18d6d289cf5d5cc6831142bc395ce6aa7d3b9d955324fc2e17`；特征导出DLL `7444e3eecf52228b30e54c5b9ad1cb9b11ed4e9d85030c0b1ba7e082e4f977f3`；公开latent文件SHA `7db35c93127603eda68d98f1c00cdc923b68d19a07083ab054dd0652bdf88812`。所有game/未公开模型留在原笔记本，不分发、无push/PR。


## 后续有界采集已启动（2026-11-17T02:34:11.839115+08:00 HKT）

小试全通过且6完整root中2个有动作终局差，因此另行冻结64个全新world（48train16val，排除pilot8及所有旧/保留seed）作为离线标签扩采，不训练/部署。目录expansion64，PID16769、wrapper16767，2026-11-17T02:32:49.051581+08:00 HKT开始；2026-11-17T03:58:43.115587+08:00停止加任务，2026-11-17T04:01:43.115587+08:00硬截止，不重置预算。最多2CPU父进程，估计53分钟、规划45–80分钟；进度/恢复见expansion64/README、PROGRESS、CHECKPOINT，结束自动summary/DONE/README/DRIVER_DONE。勿重复启动，勿擅自加批。

原小试无进程残留；目前仅上述有限扩采在运行。未训练任何新模型，多房间在线search继续禁用。
