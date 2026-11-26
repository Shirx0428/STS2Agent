# 首个冻结主干构筑Q小样本研究

更新时间2026-11-17T00:21:36.415928+08:00 HKT。阶段开始00:06 HKT。**无新游戏run，没有重启/延长原64局，没有部署新策略，没有性能提升结论。** 原64局硬限仍00:33:45 HKT；本段绝对停止目标00:38 HKT。

## 1. 原始数据审计

```json
{
  "hkt": "2026-11-17T00:18:22.197648+08:00",
  "completed_runs": 76,
  "valid_Q": 76,
  "unintervened": [],
  "censored_intervened": [],
  "missing": [],
  "splits": {
    "train": {
      "runs": 56,
      "terminal_wins": 10,
      "valid_Q": 56,
      "positive_Q": 10,
      "negative_Q": 46
    },
    "validation": {
      "runs": 20,
      "terminal_wins": 5,
      "valid_Q": 20,
      "positive_Q": 5,
      "negative_Q": 15
    }
  },
  "terminal_statuses": {
    "terminal_win": 15,
    "terminal_death": 61
  },
  "supported_option_slots": {
    "card": 228,
    "true_skip": 76
  },
  "chosen_options": {
    "card": 55,
    "true_skip": 21
  },
  "source_errors": 0,
  "source_timeouts": 0,
  "confirm_used": 0,
  "checks_passed": 1077,
  "checks_total": 1077,
  "data_manifest_sha256": "a4cae8cc12818ecf4b31fc64cf9b88454efb534ecd369e43ee5286fd07121959",
  "source_dll_sha256": "95853a55825c2ddae6232392faf73a767f16679de57c8fe28b31e89c23888e0b",
  "model_sha256": "312a6c04d922ff18d6d289cf5d5cc6831142bc395ce6aa7d3b9d955324fc2e17",
  "scope": "first1-3 eligible public CardReward callbacks; not general deckbuilding Q; unseen/censored runs retained in audit, not silently labeled0"
}
```

全部原始run/未介入/错误/censor均保留，未介入没有Q标签、真实死亡0不丢、截断不是正常负例。完整seed与split预先固定，来源失败初版不混入本次样本，不把同seed重放当新增独立run。概率/键/root单次/后续greedy/文件hash/源码DLL模型SHA由采集validator及本段再次审计。范围仅早期第1–3个合格普通CardReward，不能泛称全部选牌/删牌/升级/商店Q。

## 2. 一个预先固定的极低自由度模型

配置在2026-11-17T00:11:18.172382+08:00 HKT冻结。官方整个网络和权重冻结；以完整公开token/候选动作重新前向，导出policy_mlp第二个GELU后的候选向量。只读latent扩展在**独立console复制源码**里，既有采集DLL和官方模型不改，项目完全不引用游戏程序集。导出器只接受三个public数据文件及冻结权重：根状态、候选、所采动作；没有seed/key/终局输入。原始token/动作数据完整保留，不退回106维手工摘要。

从所采向量减同状态全部候选均值，train-only PCA取2轴。公式：logit Q = logit(原公开state PWin) + θ0 + θ1·PC1 + θ2·PC2。监督参数仅3个，固定L2=.1、全系数含截距向0收缩；Newton凸优化最多100次，未做参数搜索。该rank2压缩有强表示偏差，不能把失败解释为所有构筑Q不可学。

标签是“真实选该动作后，冻结greedy至终局的Won条件概率”的一个MC样本；不是该动作的期望Q真值，更不把不同seed不同状态动作的未经匹配回报当因果优势。普通条件概率拟合不做off-policy策略价值估计/IS；覆盖仅随机介入的数据分布。原PWin仅是官方已训练的状态值头；未证明校准于当前A10 greedy，更非所采动作Q。这里只作冻结公开预测基线与启发式offset。

训练支持门槛预先固定：train至少30root且正/负各5，val至少10root且正/负各2。不满足仅smoke；训练单类不拟合。常数基线是训练胜率Jeffreys平滑，不能读取val校准。

## 3. 实际验证

训练状态：**RESEARCH_SMALL_SAMPLE**。有效独立root=76；类别/split：`{'train_roots': 56, 'train_positive': 10, 'train_negative': 46, 'val_roots': 20, 'val_positive': 5, 'val_negative': 15}`。仅一个预先固定模型，3个监督参数；未使用val挑模型、调λ、换seed，confirm8未触碰。

|模型|固定validation logloss [bootstrap95%]|Brier [bootstrap95%]|平均预测|实际胜局比例|
|---|---:|---:|---:|---:|
|constant_train_Jeffreys|0.5756 [0.3524,0.8732]|0.1918 [0.0971,0.3181]|0.184|0.250|
|official_state_PWin_NOT_Q|0.5961 [0.2726,0.9780]|0.1990 [0.0785,0.3466]|0.120|0.250|
|frozen_action_PCA2_Q_readout|0.5834 [0.2908,0.9254]|0.1955 [0.0799,0.3313]|0.153|0.250|

新读出减去基线（负数有利于新模型，均为同一val run配对）：
```json
{
  "constant_train_Jeffreys": {
    "logloss": {
      "point": 0.007817253588008444,
      "paired_bootstrap95": [
        -0.06470985701138643,
        0.09885972194430445
      ],
      "interpretation": "negative favors readout; exploratory interval conditional on this training sample/projection; not online policy effect"
    },
    "brier": {
      "point": 0.003641558551365609,
      "paired_bootstrap95": [
        -0.01743674774591156,
        0.028822209331799967
      ],
      "interpretation": "negative favors readout; exploratory interval conditional on this training sample/projection; not online policy effect"
    }
  },
  "official_state_PWin_NOT_Q": {
    "logloss": {
      "point": -0.012708781030588923,
      "paired_bootstrap95": [
        -0.07032792178898435,
        0.03658550579138151
      ],
      "interpretation": "negative favors readout; exploratory interval conditional on this training sample/projection; not online policy effect"
    },
    "brier": {
      "point": -0.0034953767580416517,
      "paired_bootstrap95": [
        -0.019892414406679007,
        0.011082919584622245
      ],
      "interpretation": "negative favors readout; exploratory interval conditional on this training sample/projection; not online policy effect"
    }
  }
}
```

校准只报告预定[0,.1,.25,1]区间的样本数/均值/实际胜率与Wilson区间，详见summary.json；不在val上再拟合校准器。实际val胜局比例Wilson95%=[0.11186170140766816, 0.4687008776187378]。bootstrap5000次按独立val run、所有预测器共享抽样索引；**条件于这次训练集/PCA/模型，不含训练集和投影估计不确定性**，样本很少，不能把名义区间当正式多重比较结论。没有以accuracy或训练MSE代替预测验证。

公开输入导出与原始模拟器PWin/完整动作概率的float32一致性检查76个root。冻结网络倒数层维度=256，但监督读出只有截距+两个PCA轴，强约束也可能丢失有效信息。所采动作表示减去同一状态全部候选均值；PCA/标准化全部只看train原始表示，val不参与。只对实际采样动作有标签，未采动作的预测差异不是排序准确率证据。


## 4. 可复现与限制

`config.json/.sha256`、`source_manifest.prebuild.json`、`extractor_binary_manifest.json`、`data_manifest.json/.sha256`、`frozen_features.jsonl`、`model_manifest.json`、模型npz、`optimizer.json`、`predictions.json`、`summary.json`、`input_closure_tests.json`、逐步日志均保留本目录。原始采集文件训练后是否完全未改：True。官方checkpoint不覆盖，所有新文件仅本机，未分发游戏文件或作者权重。

固定val很小，既不作为新seed性能实验，也不自动触碰8个confirm。这8个只是防污染的保留集，远不足确认A10 50%。即使logloss/Brier改善也不等于选择argmax Q提高游戏胜率；未采动作没有counterfactual真值，不能验证候选排序。

下一步判断原则：若相对常数的配对区间仍宽，应优先取得更多独立、有正例且覆盖更广公开上下文的合法随机介入数据，而不是把Win改为楼层来隐藏失败；本段不追加采集。若确有稳定预测问题，应针对冻结表示/校准做新预注册实验，而不在这份val上刷模型。现有数据不能区分小样本与rank2表示不足，不能承诺扩大到某个n必达50%。

## 5. 运行与恢复

后台入口`run.sh`/`stage.py`用inotify等原扩采的AUTO_REPORT_DONE，不轮询重开run；原扩采失败/超时则直接不训练。无额外GPU/并行环境，等采集两父进程终止后才编译、导出和CPU小矩阵拟合。模型/数据/原始日志不会因重跑覆盖；重复stage RUNNING检查会拒绝。

当前相关进程见processes.final.json（0项，运行时可能包括本段stage自身）。最终以DONE和FAILED.json为准，不能把等待或失败写成已完成训练。
