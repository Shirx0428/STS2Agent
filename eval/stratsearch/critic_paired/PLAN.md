# 离线同world全合法选牌分支小试

预注册8独立world，外部独立K~Uniform1..12，未到K不替换，前6train_diagnostic/后2validation_diagnostic，全部只是诊断、不是训练/确认集。每world到真实公开root前全greedy，root只捕获公开token与合法动作；随后逐候选从seed+greedy prefix独立重放并实际执行一次动作，再greedy真实终局，不fork、不改RNG、不条件采样。当前未来只作离线结果标签，绝不回传给在线动作选择。

每个world只是一组相关potential outcomes，D=Y(a)-Y(greedy)不是期望Q。所有兄弟同split，跨world才可拟合公开条件均值；保留全赢全输、不挑分歧，死亡0保留，错误/截断censor。模型特征严格public三文件schema，不含id/seed/未来/其他branch label。

原DLL独立greedy run参考：逐决策公开hash/动作/终局与新greedy分支一致。probe与全部branch的pre-action观察SHA/候选/前缀一致；完整公开特征重复导出，候选latent一致。控制器本身没有运行中的游戏世界可被branch改动，所有分支是独立进程重放；不将此冒称fork父内存隔离测试。

私有RNG审计只调用已有Run/PlayerRngSet.ToSerializable，独立private文件，不进公开schema；root前后draw counters/摘要用于说明CRN耦合，行动改变消耗后不保证相同未来。两次连续序列化应相同，旧DLLgreedy匹配检查审计无实际策略影响。

全局最多2CPU模拟器父进程，每进程120秒，02:43停止新增、02:46 HKT硬截止，自动summary/DONE；无模型训练、无性能试验、无自动扩采。小试结束才判断是否值得预注册新<=64 worlds，不能因小试有分歧就宣称策略提升。
