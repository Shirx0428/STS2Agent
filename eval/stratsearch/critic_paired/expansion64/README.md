# 离线同world全合法选牌配对标签：固定64新world采集

更新2026-11-17T03:49:07.532423+08:00 HKT。**不是在线search，不训练/部署，不是胜率确认试验。**

## 冻结配置与真实启动

64个全新独立world，固定48train16validation（3:1交错）；完整seed/key/K/split在manifest于2026-11-17T02:31:43.115587+08:00冻结，排除reserved、所有旧/开发/确认seed及小试8个world。8confirm不动。K独立外部均匀1..12；每world仅一个正常CardReward root，未到目标保留、不换seed、不造Q。到root后全部原合法执行槽含Skip穷举，所有兄弟同split，从seed+greedy prefix真实重放，指定动作后greedy到真实终局。公开token/动作先固定，再跑分支；当前真实未来只作离线终局标签，绝不用于在线选择。

主PID=16769，wrapper=16767，开始=2026-11-17T02:32:49.051581+08:00 HKT；停新=2026-11-17T03:58:43.115587+08:00 HKT，硬截止=2026-11-17T04:01:43.115587+08:00 HKT，不重置90分钟预算。最多2CPU simulator父进程，每进程120秒+3秒清理，过程/引擎错误或非预期censor停止加任务，原始失败保留；不无限加批/重试。小试估算53.1分钟，规划45–80分钟，不保证。

当前PROGRESS={'hkt': '2026-11-17T03:48:50.913503+08:00', 'finished_processes': 344, 'phase_jobs_submitted': 1, 'phase_jobs_total': 1, 'active_jobs': ['paired64_000/action_0_replay'], 'stop_reason': None, 'hard_deadline_hkt': '2026-11-17T04:01:43.115587+08:00'}。完成DONE={'hkt': '2026-11-17T03:49:07.513933+08:00', 'status': 'COMPLETE', 'summary_exit': 0, 'stop_reason': None, 'wall_seconds': 4407.664768909999, 'training': False, 'expansion': False}。最终自动summary.json、branch_labels.csv/json、root_records.json、RNG私有审计、README、DONE与DRIVER_DONE。部分完成时按预注册完整world前缀报告，同时列所有缺失/失败，不只统计快结束者。

## 可信性与目标边界

此批基于小试6实际root/24有效分支、2有终局差、177/177检查通过才启动。相同world下动作差是带噪的反事实样本，不是单状态期望Q；所有同root兄弟相关，独立n按world算。相同seed动作后会改变RNG消费，不声称完美同一future；Run/Player起点状态与draw counter差在private文件，只作审计，不进模型。

无fork，controller不运行可被分支修改的游戏状态；独立旧DLL贪心参考与greedy分支逐决策/hash/终局匹配，第一到达root action0固定复验，所有候选pre-action public features和全部latent一致；只公开三文件可导出、额外outcome字段拒绝。Death0保留，error/cap/timeout为censor。输入只公开数组，不含seed/id/其他分支胜负。

保留全赢全输/无分歧root。此批不自动训练170样本级高维模型，也不把离线oracle当政策收益。完成后先按独立root/discordant数量和阶段支持评估，未充分不得部署或启动policy性能实验。

## 命令与provenance

`setsid nohup bash eval/stratsearch/critic_paired/expansion64/run.sh </dev/null > eval/stratsearch/critic_paired/expansion64/driver.log 2>&1 &`

已有RUNNING/manifest，勿重启。所有数据/代码留原笔记本checkout，Game/未公开模型不分发，无push/PR。原sim/bin主DLL和官方权重不改，在线多房间search继续禁用。使用小试同一label-only采集DLL。source_manifest/binary_manifest、scripts_manifest、原pilot备份与patch保留。此批旧参考ci-source-sha已使用原f440 DLL的确切旧编译源码摘要，pilot原错填字段与erratum不覆盖。

## 实际最终统计
```json
{
  "hkt": "2026-11-17T03:49:07.469330+08:00",
  "planned_worlds": 64,
  "reached_roots": 56,
  "unreached_worlds": [
    "paired64_007",
    "paired64_017",
    "paired64_031",
    "paired64_045",
    "paired64_046",
    "paired64_048",
    "paired64_057",
    "paired64_058"
  ],
  "requested_branches": 224,
  "valid_branch_labels": 224,
  "death0_labels": 189,
  "win_labels": 35,
  "complete_common_roots": 56,
  "all_win_roots": 1,
  "all_lose_roots": 38,
  "discordant_roots": 17,
  "all_win_fraction": 0.017857142857142856,
  "all_lose_fraction": 0.6785714285714286,
  "discordant_fraction": 0.30357142857142855,
  "paired_alt_minus_greedy": {
    "n_correlated_contrasts": 168,
    "counts": {
      "0": 143,
      "-1": 9,
      "1": 16
    },
    "descriptive_mean": 0.041666666666666664,
    "descriptive_sample_variance": 0.14795409181636726,
    "variance_across_independent_root_mean_contrasts": 0.08914141414141413,
    "n_independent_root_means": 56,
    "note": "Pooled contrasts within root are correlated. One world is not expected Q; variance is descriptive, no policy significance claim."
  },
  "censored_or_missing": [],
  "process_failures": 0,
  "timeouts": 0,
  "process_executions": 345,
  "process_seconds": 8749.487182255978,
  "collection_wall_seconds": 4400.721974512,
  "wall_seconds_per_reached_root": 78.58432097342858,
  "max_cpu_simulator_parents": 2,
  "old_greedy_references_matched": 56,
  "exact_replays": [
    {
      "run_id": "paired64_000",
      "match": true
    }
  ],
  "roots_with_divergent_end_rng_counters": 56,
  "checks_passed": 1545,
  "checks_total": 1545,
  "failures": [],
  "model_sha256": "312a6c04d922ff18d6d289cf5d5cc6831142bc395ce6aa7d3b9d955324fc2e17",
  "collection_dll_sha256": "ed012cb90cb765464191f4704fa369288585fa615ec4c995592abdcd6cae6ec0",
  "original_dll_sha256": "f440a0aa2eb93568a6bbc5049deaa2f3c272b408e6d7ab55f2a1c7c5d06c5d63",
  "feature_export_dll_sha256": "7444e3eecf52228b30e54c5b9ad1cb9b11ed4e9d85030c0b1ba7e082e4f977f3",
  "manifest_sha256": "79092c96e06d211e9c5a8832b218395a338813917232e87e7b415e1de210b3c8",
  "frozen_public_latents_sha256": "bc53d4bde56a723afd67c70842e5bc96266dcea0467c2173ba0adbb0880e4c4f",
  "training": false,
  "expansion": false,
  "online_search": false,
  "confirm_used": 0,
  "predetermined_accounted_world_prefix": [
    "paired64_000",
    "paired64_001",
    "paired64_002",
    "paired64_003",
    "paired64_004",
    "paired64_005",
    "paired64_006",
    "paired64_007",
    "paired64_008",
    "paired64_009",
    "paired64_010",
    "paired64_011",
    "paired64_012",
    "paired64_013",
    "paired64_014",
    "paired64_015",
    "paired64_016",
    "paired64_017",
    "paired64_018",
    "paired64_019",
    "paired64_020",
    "paired64_021",
    "paired64_022",
    "paired64_023",
    "paired64_024",
    "paired64_025",
    "paired64_026",
    "paired64_027",
    "paired64_028",
    "paired64_029",
    "paired64_030",
    "paired64_031",
    "paired64_032",
    "paired64_033",
    "paired64_034",
    "paired64_035",
    "paired64_036",
    "paired64_037",
    "paired64_038",
    "paired64_039",
    "paired64_040",
    "paired64_041",
    "paired64_042",
    "paired64_043",
    "paired64_044",
    "paired64_045",
    "paired64_046",
    "paired64_047",
    "paired64_048",
    "paired64_049",
    "paired64_050",
    "paired64_051",
    "paired64_052",
    "paired64_053",
    "paired64_054",
    "paired64_055",
    "paired64_056",
    "paired64_057",
    "paired64_058",
    "paired64_059",
    "paired64_060",
    "paired64_061",
    "paired64_062",
    "paired64_063"
  ],
  "prefix_world_count": 64,
  "incomplete_or_failed_world_ids": []
}
```
