# K1–12完整冻结动作表示的action-Q训练验证

完成时间2026-11-17T02:16:09.788463+08:00（HKT/香港时间）。结论：**没有同时建立优于常数的可信logloss/Brier证据；不部署，也不启动policy性能实验。**

## 1. 实际数据与模型

新批256独立run全部真实终局，主训练170有效Q（25胜/145负），固定validation60（9胜/51负）。26个未到预抽目标K的run仍在原数据/audit中，**不是Q负例**；0截断/错误/超时。只用新K1–12分布，不混旧K1–3；8confirm未使用。每root最多一个实际随机动作标签，其后冻结greedy。标签是选该动作后实际终局胜负的一次样本，**不是同状态所有候选期望Q的测量**。

只训练1个模型，无CV、无搜索参数：遵守采集前PRIOR_PREREG.json，固定lambda_beta=10、lambda_intercept=.1；目标为未加权平均BCE+.5*10||beta||²+.5*.1b²。

`logitQ(s,a)=logit(clip(official_state_PWin(s)))+b+beta·((p2(s,a)-mean_candidates p2(s,*))-train_mean)/train_scalar_RMS`。

冻结官方backbone，完整256维动作表示，无PCA；标准化只用170train。257名义参数，局部惩罚有效自由度约1.885（Hessian trace近似，不是泛化保证）。Newton迭代4次，最终gradient∞=7.81e-12；bias=-0.022356、beta范数=0.023102。先保存TRAINING_FROZEN及checkpoint SHA，再进行一次固定val评价；没有按val重拟合/调参。

## 2. 动作条件性与无泄漏测试

`extractor_source/PolicyNet.frozen.cs`动作部分由type/vocab/数值与引用的公开token，经ref_proj，与公开state summary拼接，再两层policy_mlp得到p2；值头PWin从summary单独生成，**不是把state PWin复制成候选特征**。230/230个root的候选latent不全相同，最大候选L2距离的min/median/max={'min': 4.796055054528136, 'median': 18.50618747743877, 'max': 47.55296118615879}。完整公开原token/动作保留在原采集目录；训练只用这些输入经官方冻结网络导出的表示。

230个root与采集时state PWin/完整动作概率float32逐项一致；两次完整导出SHA相同；仅复制3个公开文件、没有seed/标签/行为文件也得到相同输出；注入future_win/game_seed/terminal_floor额外列均被严格schema拒绝。拟合checkpoint重载预测一致。所有1970个采集源文件和官方模型hash保持不变。原始seed/随机key/终局信息只用于审计或离线标签，未进模型特征。

## 3. 固定validation：60独立run，9正例

|预测器|val logloss↓|val Brier↓|平均预测|预测范围|train logloss/Brier（仅描述）|
|---|---:|---:|---:|---|---|
|constant_train_prevalence|0.422743|0.127509|0.1471|0.1471–0.1471|0.417573/0.125433|
|official_state_PWin_NOT_Q|0.420739|0.124577|0.1057|0.0100–0.2522|0.350260/0.106415|
|action_Q_full256|0.419377|0.124429|0.1020|0.0118–0.2700|0.343141/0.104072|
|old_PCA2_transported_NOT_selected|0.417596|0.124596|0.1304|0.0098–0.3295|0.363251/0.109504|
|same_fitted_model_uniform_action_mean_ablation|0.421818|0.124779|0.1047|0.0099–0.2486|0.350289/0.106497|

常数是train真实比例25/170，不在val重新估计。官方PWin只是未校准state proxy，**不能认证为V_greedy或Q**。旧PCA2冻结模型只作跨新分布的附加描述，不参与模型选择。uniform_action_mean_ablation是**同一个拟合模型**对所有合法动作的预测均值，不额外训练，用于检查实际采样动作特征是否提供超出state校准的信号。

新模型减各基线（负值有利；括号为同一run配对bootstrap95%）：

|基线|Δlogloss / CI|ΔBrier / CI|
|---|---|---|
|constant_train_prevalence|-0.003366 [-0.06781071939434104, 0.08137970369099841]|-0.003080 [-0.014916531738168433, 0.010118591377976126]|
|official_state_PWin_NOT_Q|-0.001362 [-0.011212280263331615, 0.008736550013163962]|-0.000149 [-0.0021101030686133597, 0.002038487057678636]|
|old_PCA2_transported_NOT_selected|+0.001781 [-0.025396637411488968, 0.03362647268482776]|-0.000167 [-0.006862947359453715, 0.007250250638915817]|
|same_fitted_model_uniform_action_mean_ablation|-0.002441 [-0.012392042939446837, 0.007240286047534094]|-0.000350 [-0.00228945726819061, 0.00175532952910095]|

10000次bootstrap以完整validation run为单位、所有预测器共享抽样索引；有效n=60（仅9正例），条件于本次拟合/训练集，不含训练集不确定性，没有多重比较修正。不能把此探索区间当正式确认。预定[0,.1,.25,1]分箱、每箱n/胜数/预测均值/观测率与Wilson区间均在metrics.json；不另拟合val校准器。validation观测比例Wilson95%=[0.08097440580167739, 0.2611458906977855]。

## 4. 候选变化、阶段覆盖及解释边界

同状态候选Q预测极差：{'min': 0.0009390725730602824, 'median': 0.03501433642012857, 'max': 0.18120849123973776, 'validation_median': 0.030179307402922684}。离线argmax不同于greedy：{'all_roots': 133, 'validation_roots': 36, 'argmax_kinds': {'card': 230}, 'interpretation': 'prediction-only. Unselected outcomes are unobserved; NOT ranking accuracy, value improvement, or causal effect.'}。这不是已执行新策略，未采动作无真实标签，**不能据此报告候选排序正确或胜率提升**。

阶段覆盖（按root而非终态楼层）：
```json
{
  "floor1to16": {
    "train": {
      "n": 117,
      "wins": 11,
      "new_model_metrics": {
        "logloss": 0.26825258101171545,
        "brier": 0.07469839488038543,
        "mean_prediction": 0.13350709881702907,
        "observed_win_fraction": 0.09401709401709402,
        "min_prediction": 0.007515894756455056,
        "max_prediction": 0.5036347287467019
      }
    },
    "validation": {
      "n": 39,
      "wins": 6,
      "new_model_metrics": {
        "logloss": 0.4244146965727097,
        "brier": 0.12970458598107346,
        "mean_prediction": 0.10421085810588882,
        "observed_win_fraction": 0.15384615384615385,
        "min_prediction": 0.013641915782987587,
        "max_prediction": 0.27003549923900844
      }
    }
  },
  "floor17to33": {
    "train": {
      "n": 52,
      "wins": 14,
      "new_model_metrics": {
        "logloss": 0.5177243346827024,
        "brier": 0.17214978215216328,
        "mean_prediction": 0.18717773320125278,
        "observed_win_fraction": 0.2692307692307692,
        "min_prediction": 0.01204990231261658,
        "max_prediction": 0.4497935048164083
      }
    },
    "validation": {
      "n": 21,
      "wins": 3,
      "new_model_metrics": {
        "logloss": 0.41002123931996065,
        "brier": 0.11463081177134277,
        "mean_prediction": 0.09779175458233504,
        "observed_win_fraction": 0.14285714285714285,
        "min_prediction": 0.011798083856595604,
        "max_prediction": 0.21061086165499002
      }
    }
  },
  "floor34plus": {
    "train": {
      "n": 1,
      "wins": 0,
      "new_model_metrics": {
        "logloss": 0.026830171577713995,
        "brier": 0.0007008430272450757,
        "mean_prediction": 0.026473440034213078,
        "observed_win_fraction": 0.0,
        "min_prediction": 0.026473440034213078,
        "max_prediction": 0.026473440034213078
      }
    },
    "validation": {
      "n": 0,
      "wins": 0,
      "new_model_metrics": null
    }
  }
}
```

原采集有效root156在1–16层、73在17–33层、仅1在34层以上；因此仍主要是早/中期CardReward，不是普遍构筑Q，不覆盖删牌升级等。随机介入时机独立于游戏未来，但只对实际到达的K有Q；目标是该可达节点分布，不能把26个未到达者当动作失败。

## 5. 判断与下一步

没有同时建立优于常数的可信logloss/Brier证据；不部署，也不启动policy性能实验。 同拟合模型动作均值ablation的配对差也必须一起看，不能把状态基线校准改善冒称学到了action effect。只170个train/25个胜局，很多不同牌、构筑和阶段只出现一次，终局标签稀疏；保留256维不等于足够的动作因果信号。冻结policy MLP的相对动作表示也并非为绝对胜率设计。

本段未追加采集/训练大模型/策略试验。最有根据的后续数据方向：研究**仅用于离线标签的同一公开root、不同合法动作的真实轨迹配对**，在多个全新独立run world上记录greedy动作与预定替代动作的终局差，用公共输入学习动作增量，降低不同构筑/进度差异掩盖action effect的方差。可以把真实隐藏world仅用于离线生成结果标签，绝不作为特征，也绝不据该seed未来给在线决策打分；不恢复在线多房间search，不需声称已经解决条件未来采样。每个world的一对仍只是一对相关结局，不能冒称该公开状态的期望优势真值，必须按完整world seed分train/val并审计fork/重放/合法真实执行、分支算力成本及稀疏discordant支持。这一方向本段仅建议、未启动；也不能在此val反复换lambda或回报刷结果。不保证任何固定样本量能达到A10 50%。只有冻结模型在独立数据具有可信实用的动作条件预测增益，才值得预注册新seed配对policy试验。

## 6. 文件/命令/运行状态

入口：`bash eval/stratsearch/critic_readout_stagecoverage/run.sh`（已有RUNNING，**勿重复执行**）。prepare.py冻结数据与配置，stage.py负责有硬截止的公开输入测试/导出/一次train.py训练，report.py只从已完成结果生成本报告。未修改模拟器/原bin/官方权重，未开新游戏。

主要文件：config.json/sha256、PRIOR_PREREG、EVALUATION_ADDENDUM、data_manifest/sha256、extractor_source与binary manifest、feature_tests、frozen_features.jsonl、optimizer、TRAINING_FROZEN、action_Q_readout.npz、model_manifest、predictions、metrics.json、integrity.final.json、日志与DONE。

训练模型SHA `48df835492927c922b96c780925c9ebb0404ce22a8e55089e9c655a35322bc25`；官方backboneSHA `312a6c04d922ff18d6d289cf5d5cc6831142bc395ce6aa7d3b9d955324fc2e17`；采集DLLSHA `f440a0aa2eb93568a6bbc5049deaa2f3c272b408e6d7ab55f2a1c7c5d06c5d63`；公开特征导出DLLSHA `7444e3eecf52228b30e54c5b9ad1cb9b11ed4e9d85030c0b1ba7e082e4f977f3`。所有文件只在原笔记本项目内，未分发游戏文件/未公开模型，未push/PR。DONE=COMPLETE；无部署，confirm8未动，多房间search仍禁用。
