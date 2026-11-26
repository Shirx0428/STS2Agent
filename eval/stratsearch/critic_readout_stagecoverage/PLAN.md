# 冻结action-Q验证设计

只用新K1–12批170独立train（25胜）训练，固定60val（9胜）一次评估；26未介入不造Q，旧K1–3不合并，confirm8不动。

遵循采集前已冻结的PRIOR_PREREG：完整256维官方冻结policy_mlp动作条件p2，减同状态候选均值；训练均值与单个RMS标准化，PWin logit固定offset+b+beta·z。lambda_beta=10、lambda_b=.1，未加权最终胜负BCE，不调参/不CV。257名义参数，报告有效自由度和训练过拟合；不把强正则当足够样本的保证。

表示源路径extractor_source/PolicyNet.frozen.cs：动作type/vocab/数字/对应公开token编码，经ref_proj与state summary拼接，两层policy_mlp得p2；state PWin另从summary经value_trunk生成。实测候选latent差异、网络原PWin/完整动作概率float32一致、只公开三文件重放、非法future列拒绝。

基线：训练真实比例25/170常数、官方state PWin（未校准且非动作Q）、旧PCA2只作跨分布描述。一次val报告logloss/Brier、预定校准bins、10000次同run配对bootstrap差CI，条件于本次训练，不含训练集不确定性。未采动作无标签，只做预测分布/动作差诊断，不用其真实未来。

CPU单线程、无GPU、无新增游戏/采集/部署，绝对截止02:42 HKT；日志/失败保留，重复运行拒绝。
