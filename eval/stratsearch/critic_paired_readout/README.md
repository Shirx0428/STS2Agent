# root配对动作排序：一次预注册低容量验证

完成于2026-11-17T04:29:05.029133+08:00（HKT/香港时间），训练/CV/评价pipeline耗时约0.63秒，CPU单线程，无GPU、无新游戏/采集。**结论：点估计多1胜，但无可靠优势，不部署、不启动线上性能试验。**

## 1. 独立数据量与可学目标

原64个预注册world中56到达root，42train/14validation；8未到者原数据保留，未造Q。224个分支只是56个相关簇，不是224独立样本。train共252个unordered pair，只有12个独立root的40个pair差非零；val84个pair，只有5个root的15个pair差非零。训练29个root全输、1个全赢，验证9个全输、0全赢，**全部保留**。pilot8不混主批，原confirm8不动。

Y(s,a;world)是该候选后greedy的真实终局win，0是正常死亡，目标差Y_i−Y_j∈{−1,0,+1}。每个world只有一次隐藏未来实现，差不是公开状态期望Q；相同行动改变RNG消耗，所以也不是完美共同未来。跨root才可能学习条件平均，终局噪声、候选/构筑差异很大。没有用楼层代替胜负。

## 2. 模型/损失/无信息root

使用保存的完整256维冻结官方policy_mlp动作p2。差特征`(p2_i−p2_j)/train_scalar_RMS`抵消加性共同state部分，但保留非线性state-action交互；无截距、无PCA，无seed/root id/终局/兄弟结果输入。ID只做join。

损失：
`0.5*mean_root(mean_unordered_pairs((beta·delta_features−(Y_i−Y_j))²)) + 0.5*lambda*||beta||²`。

每root权重相同，其6个pair平分该root权重；全赢全输的pair目标为差0，作为**带噪相等约束**保留，而非独立二分类负例，不能因此声称其真实期望Q相等。正则得到唯一解不等于数据识别了真参数：256名义参数、无正则设计秩仅126；真正非零标签只有12个train root。

## 3. 只在train选lambda与敏感性

预先固定lambda={1,10,100}；42折留一完整train root，fold内重新算RMS，以全root平均pair MSE选最小，同分选更强正则。val未参与预处理或选参。

|lambda|train-root LOO平均MSE|root间SD|
|---|---:|---:|
|1|0.167387|0.265548|
|10|0.163280|0.263680|
|100|0.160607|0.260379|

最佳train-root LOO MSE=0.160607，仍略差于恒预测差0的0.158730，**训练内交叉验证也没有建立可泛化差值预测优势**。

选lambda=100（网格最强端，不事后扩网格），局部有效自由度约1.199，beta范数0.0017343。训练pair MSE=0.157888，全预测差0基线=0.158730。选定lambda的LOO MSE用于调参，不能当独立测试；最终val pair MSE=0.177594，其差0基线15/84=0.178571，改善非常小。

预注册LOO敏感性只评价TRAIN，不看多组val结果：删去一个train root，最差系数余弦=0.389，beta相对变化最大=97.8%，train动作选择一致率最低=7.1%（中位数=100.0%）。高影响root=paired64_056。多数无信息root删除几乎不变，但一个有信息root足以大幅转向，**高方差/稀疏信息的实际证据**，不是靠强正则就解决。

## 4. 一次固定held-out评价

先保存模型及所有候选公开输入预测的MODEL_FROZEN/predictions SHA，之后evaluate.py才打开单独的val_targets.sealed.json一次。不用val未来选动作；排序分数同分先greedy，否则按原公开概率再槽位。旧action-Q是之前独立数据训练的冻结模型，未重拟合，只描述，不择优部署。官方prob top-choice与原greedy本来相同。

|方法|所选动作真实分支win|5个有分歧root top-choice命中|有分歧root宏平均非等结局pair concordance|全14root“最佳动作”命中|
|---|---:|---:|---:|---:|
|新配对ridge|2/14|2/5|0.5333|11/14|
|原greedy|1/14|1/5|0.4000|10/14|
|官方动作概率排序|1/14|1/5|0.4000|10/14|
|旧action-Q（冻结描述基线）|2/14|2/5|0.5333|11/14|

注意最后一列有9个全输root，任何动作都等于该world最大标签0，故9次命中是平凡的，不能当排序能力。条件5root子集由真实标签**仅用于评价分层**定义，不作为挑训练root/动作的规则。训练12个混合root上新模型命中5/12、原greedy5/12，也并未建立训练层面强可学性。

新模型−greedy：+7.14个百分点；20000次完整val-root配对bootstrap95% **[-14.29, 28.57]个百分点**。仅新胜=2、仅greedy胜=1，exact McNemar p=1.000。n=14独立world，不是56branch；区间条件于本次训练/选参，不含训练不确定性，14和5都极小。它只是greedy前缀分布中单次选牌的离线结果，不是多次介入线上策略胜率，更不是A10 50%目标已接近实现。

5个信息root完整展示，不选漂亮案例：

|root|root层|各槽终局win|新选槽→win|greedy选槽→win|
|---|---:|---|---|---|
|paired64_003|5|[0, 0, 1, 0]|2→1|0→0|
|paired64_011|25|[0, 1, 1, 1]|0→0|1→1|
|paired64_039|14|[0, 1, 0, 0]|2→0|0→0|
|paired64_043|20|[0, 1, 0, 0]|2→0|0→0|
|paired64_051|23|[1, 1, 1, 0]|2→1|3→0|

## 5. 覆盖、效率及已证实瓶颈

train root：1–16层26（8mixed），17–33层16（4mixed）；val分别7（2mixed）、7（3mixed）；34层及以后为0。只正常CardReward，不覆盖删牌升级/商店、后期构筑，也未改善战斗动作。

64world采集约73.35分钟，仅得到42train中12个有方向信息root、14val中5个；继续同方案512world按实测约9.8小时/2CPU父进程，预计信息量只是按当前比例推算，绝非保证。当前瓶颈不是矩阵求解时间，而是独立有信息world太少、表示/标签噪声及目标范围窄。一次小线性试验不能识别真Q，重复在同val试变体更无意义。

这56个固定world中38个所有候选都输；即使偷看结果挑牌，此**单次选牌+其后greedy**样本内最多18/56有赢的分支。此数字仅回顾性范围诊断，不是可部署oracle，不是任意多节点策略的总体上界。但足以说明不能把这条单点排序路线视作直达50%的证据。

训练集单独定位：29个all-lose root的greedy参考最终全部在Combat结束；其中14个停在48/49层，与A10终幕双boss段相符。仅楼层尚不能逐局证明具体boss1/2、也不能区分战斗操作和此前构筑的因果责任，不再无边界扩仪器。

## 6. 一个最值得投入的下一步（本段未启动）

建议转官方PPO结构做**等预算双臂、仅切换终局胜利HP辅助标签修复的对照续训**，而非继续在14root val调排序器或原样续训。代码依据：scripts/train.py:50–59中a10_release使用--hp-label-fix0；train/sts2ai/curriculum.py:62–75明确胜利脚本header HP0在旧标签下被当作0HP，fix1取最后战斗HP。这影响HP辅助目标，不是本批终局win标签出错。发布说明称Ironclad为该release continuation的EMA；**尚未证明这一辅助标签问题导致低胜率，必须用对照验证**。

两臂同一已冻结官方released EMA初始化、同训练seed协议/课程/优化参数/资源，仅HP-label-fix0 vs1，避免把“多训练了”与修复混淆；不同时启用boss2课程等其他因素。使用现有官方训练/导出，不另造大网络。单4060、最多2CPU worker；先10分钟纯吞吐/非有限值/显存稳定标定，按吞吐一次固定相同更新数（最多64次65536行/臂；硬GPU总预算2小时，若连最低可解释更新量都不够则只报可行性），不能以val胜负决定训练长度或best checkpoint。所有旧报告/权重保留，新目录输出；初始化tensor与bin parity先验证。

训练后再用**预先冻结全新**非reserved seed做有限完整run配对，至少64局/臂仍只是探索，按实测CPU玩法约额外20–60分钟，不能用这14root/旧confirm选checkpoint。训练吞吐尚未实测，2小时是硬预算而非完成承诺；不是把线性试验吞吐当PPO速度。primary仍最终A10win，内部HP目标修复不以floor或HP指标冒充目标改善。若无效果则此假说失败，不无限续训。当前不启动任何新训练/采集/policy实验，留给下一阶段执行。

## 7. 复现、provenance与运行状态

目录eval/stratsearch/critic_paired_readout/：config/sha256、PLAN、public_design、train_targets、val_targets.sealed、data_manifest/sha256、模型paired_ranker.npz、cv、LOO敏感性、predictions.frozen、MODEL_FROZEN、metrics、逐root评价、train失败定位、源码/日志/DONE及最终完整性清单。

命令`bash eval/stratsearch/critic_paired_readout/run.sh`，已有RUNNING/MODEL_FROZEN，**勿重复运行**。prepare.py冻结设计，train.py不打开val标签，evaluate.py只在预测冻结后打开一次，report.py只读取既有指标，不重新拟合。一次预检括号语法错误在训练前被py_compile捕获并修复，旧源码和PREFLIGHT_NOTES保留，不是跑完val后改模型。

模型SHA `372542bc915db312dcea45117f8edde611fe8d79dcdb5bbf7913e24cb77cecbc`；config SHA `1e94c6cc4bfde1b8aa7c13fe5b2065f1ad90f4d04791f283798780586f5ba752`；data manifest SHA `3d730d6b884902477cd1a6e460ac794e8f4ba86706d21fefbc34e91b08dd3619`；官方模型SHA `312a6c04d922ff18d6d289cf5d5cc6831142bc395ce6aa7d3b9d955324fc2e17`；采集DLLSHA `ed012cb90cb765464191f4704fa369288585fa615ec4c995592abdcd6cae6ec0`；特征导出DLLSHA `7444e3eecf52228b30e54c5b9ad1cb9b11ed4e9d85030c0b1ba7e082e4f977f3`。官方policy/主DLL/source数据hash未变，无确认集使用、无新游戏、无部署，多房间search禁用。DONE=COMPLETE，实验进程已退出（见processes.final.json）。所有文件留原笔记本，不分发game/未公开模型，无push/PR。
