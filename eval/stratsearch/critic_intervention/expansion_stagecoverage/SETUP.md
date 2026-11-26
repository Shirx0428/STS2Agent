# K1–12单次真实随机选牌介入采集

预注册主批256局（192train/64validation，3:1交错FIFO）；8confirm不动，排除reserved、所有旧/诊断seed。每局开始前独立外部随机key抽K~Uniform{1..12}，达到第K个合格正常CardReward回调才均匀抽1/M个公开候选（含真实Skip），此后greedy到终局。不fork、不模拟隐藏未来。未达到K保留run与未介入原因，但无Q；死亡0保留，错误/超时不作0。当前采样与旧1–3不可无条件合并评价。

开发smoke4独立局全部完成，K=1/4/8/12均实际介入，两个真正改动作，后3局覆盖K>3；重放逐事件SHA完全一致；新编译默认K3与旧编译逐事件SHA完全相同。共7次游戏执行耗时120.53秒；0错误/超时。四个开发root均死亡标签0（不证明主批类别平衡），root floor=2/6/19/28，实际分布见SMOKE_SUMMARY。自动summary用4真实开发记录在隔离临时目录完成121项结构检查，绝不混入主数据。

源码唯一功能变更：CardInterventionCollector.cs新增--ci-k-max（默认3），将目标抽样范围和公开设计概率分母参数化；其他行为/标签/候选不变。编译成功0错误5既有警告；前后源码/二进制/11游戏DLL SHA及官方模型SHA封存。新DLL SHA=f440a0aa2eb93568a6bbc5049deaa2f3c272b408e6d7ab55f2a1c7c5d06c5d63。stagecoverage.patch与source_before/source_collection、binary_before/binary_collection留存，游戏文件不分发。

主批固定最多2CPU父进程、每局120秒+3秒清理、总120分钟；提前180秒停止启动新run；3次过程/引擎错误停止加任务，任何schema/prob异常立即停止加任务；磁盘上限2GiB/保留10GiB空闲。有限driver不加批、不重试、不挑胜负，不自动训练。基于此前64局861.86秒，256局估计57.5分钟（计划55–90分钟，非保证）。

启动命令：`setsid nohup bash eval/stratsearch/critic_intervention/expansion_stagecoverage/run.sh </dev/null > eval/stratsearch/critic_intervention/expansion_stagecoverage/driver.log 2>&1 &`

启动后准确PID/开始/不可重置硬截止见RUNNING.json，过程见PROGRESS.json、processes/，自动输出process_results.json、summary.json、run_records.json、DONE、FINAL_REPORT_DONE、DRIVER_DONE。若预算/失败停止，报告固定预注册完整前缀与所有缺失/失败，不只挑快结束局。PLAN.md/manifest.json/manifest.sha256是冻结设计。

不部署、不训练；未来一个强正则化256维readout的固定设计仅封存在FUTURE_READOUT_PREREG.json，需采集后审计有效独立root/胜局/晚期覆盖足够才考虑。官方PWin仅未校准状态proxy，非候选Q真值。目标仍A10提升但本批只是合法数据，不宣称胜率提升。
