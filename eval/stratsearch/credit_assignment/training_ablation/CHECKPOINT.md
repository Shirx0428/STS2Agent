# 在跑：战略λ单因素对照（不要重复启动）

阶段快照：2026-11-17T05:32:21.038597+08:00（HKT）。当前阶段 `training` / `control`。
- WSL driver PID **34494**；当前训练PID **34495**。
- 训练/采样/有限恢复/导出总硬限：**2026-11-17T07:04:28.132798+08:00**。从05:24:28HKT首次计时100分钟，不能因中断重新计时。
- 实际每臂迭代/训练行/optimizer及EMA步：见本目录`STAGE_REPORT.json`快照，以及`runs/credit_lambda_a10_20261117/{control,higher}/progress.json`实时文件。higher串行等待，未开始不等于漏跑。
- 采集仅2个C#worker，PID见每臂`ACTIVE.json`。每8更新保存`iter_000008/16/24/32.pt`及同名`.state.json`；`iter_000000.pt`已保存，可恢复。
- driver自动完成：两臂→最大共同预定8-update检查点前缀（正常32）→官方EMA导出→32全新seed的official/control/higher标准play三臂配对→summary/DONE。
- 评估现在未开始。开始后PID/硬限见`driver_progress.json`、`evaluation_clock.json`，独立60分钟、2个play父进程、单局180秒。错误/超时不是死亡；未完成只报预定完整三臂前缀。

## 数学语义与固定配置
只改变当前PPO战略行采用的整条未来GAE估计λ：.99→.999。该估计包含未来战斗TDδ，不是按每个未来transition是否战略设置λ；当前非战略优势和全部return/win/floor目标在同固定batch逐位不变。战略组均值方差随之重算；后续on-policy轨迹变化正常。CardSelect不在原STRATEGIC中，本轮不改mask。
同官方EMA初始化、相同seed schedule/optimizer/纯A10(asc_max0)/HPfix1/fresh restart0/focus0；32×8192=262144实际训练行/臂；2epochs/minibatch4096，128个optimizer及EMA步/臂；collect drain多余行独立记录。reward保留官方shaping，并非纯win。

## 查看、停止、恢复
- `tail`不是必需：工具可读`progress.json`或`updates.jsonl`；训练日志在各自`train_attemptN.log`。
- 安全停止：在项目根目录 `touch eval/stratsearch/credit_assignment/training_ablation/STOP_REQUEST`；driver每3秒检查。不要改旧hi STOP；不要pkill或杀WSL bash。
- 勿另外启动driver；有`DRIVER.lock`排他锁。若进程确已退出，先读FAILURE/failure_prefix/budget_clock再恢复，不重置deadline。GPU类错误最多1次、只能从已存检查点恢复；worker/in-flight游戏不保存，恢复为下一批已预注册fresh root，不能称完全同轨迹resume。
- 一旦预算/失败导致不等更新，绝不比较不同预算模型；只用最大共同8-update前缀，或无正前缀则不评估。

源码启动SHA：`source_launch.sha256.json`；manifestSHA：`db9f5850940456383e73507b472cea0ae73f77b3362a042026dc7a094f2a6701`。评估尚未执行时另补了保守CI（不改训练），见EVAL_ANALYSIS_PLAN及source_at_launch留档。官方权重、主DLL、旧hi/STOP不动，confirm8未用，多房间search禁用。正式结果未产生，不把rollout胜率当提升。

## 最新阶段实查 2026-11-17T05:34:53.568574+08:00（HKT）
control已完成12/32更新、98304训练行，实际optimizer/EMA各48/48步；全部header ASC10、character0，practice和engine error均0。higher尚未开始，按预注册串行。iter8已独立CPU检查checkpoint SHA、Adam状态step32、hook optimizer/EMA32及全部model/EMA有限值PASS（详iter_000008.verification.json）。无最终胜率结果。

为严格覆盖极端挂起/清理时间，另加独立有限硬限watchdog（PID见WATCHDOG_RUNNING.json），不改运行中的训练源码/配置：若TRAIN_DONE尚未存在，最迟在07:04:26HKT对本driver拥有的、验证starttime后的精确后代PID强制终止，保留driver写失败/共同前缀摘要；不会杀WSL bash/祖先进程。若TRAIN_DONE已写则watchdog自行退出，不影响后续60分钟评估。预算起点仍05:24:28不变。

评估安全补充（尚未开始、训练代码未改）：60分钟壁钟及外部SIGTERM会结束已登记的精确play PID并收束前缀摘要，避免杀Python后遗留C#进程。正常单局180秒限制仍在；STOP_REQUEST不再投新root，已有局最多按单局时限收束。见EVAL_CHILD_CLEANUP_ADDENDUM.json。

最终阶段快照 2026-11-17T05:37:39.963472+08:00（HKT）：control 15/32，训练行122880，optimizer/EMA各60，engine error0；higher串行等待，未有评估结果。固定batch只有战略adv改变，但训练后共享网络及分布改变会间接改变战斗行为/critic，不能声称战斗策略训练后保持不变。训练源码/配置自启动未变；评估前安全/统计补充的当前SHA见source_current.sha256.json，旧版均归档。
