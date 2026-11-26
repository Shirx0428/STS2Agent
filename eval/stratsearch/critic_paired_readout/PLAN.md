# 低容量root配对排序：预注册

只使用新64world批的56已到达root；原split42train/14val不变，pilot8不合并，原confirm8不动。224兄弟分支不是224独立样本。

在完整256维冻结动作p2上训练一个无截距ridge差值模型。每root所有无序pair，target=win_i-win_j。全赢/全输保留为差值0并约束分数不任意分化；每root权重相同，pair均分该root权重，不当独立二分类负例。只12个train mixed root真正提供非零方向信号。

L2网格[1,10,100]，42次留一train-root-out、fold内单标量RMS标准化，以全train-root平均pair MSE选最小，数值同分取最大lambda。无PCA/无intercept/无val选参数。强正则有效自由度必须报告，不把256参数说成12样本可识别。

排序tie先greedy，其他tie以原公开概率/槽位决定；绝不以val未来选动作。先训练并冻结模型及所有公开输入预测，再打开val标签一次评价。val14roots和其中5mixed分开，topchoice的全赢全输平凡命中明确标示；root bootstrap20000次配对差CI，条件于已拟合模型，非线上多次介入政策胜率。

LOO敏感性仅在train根上评估，不看val调参。官方greedy与原动作概率排序同top choice；旧actionQ冻结只作描述。CPU单线程，无新游戏/长采/大模型/部署；04:49 HKT绝对截止。
