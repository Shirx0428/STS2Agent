# 离线多决策 privileged teacher 有界诊断

更新：2026-11-17T17:04:48.430838+08:00（香港时间）

## 既有单节点上界（独立重算）

到达56：greedy 7/56=12.50%，真值单节点oracle 18/56=32.14%；完整预定64world：greedy7/64=10.94%，oracle18/64=28.125%。未到8world均真实终局死亡，保留在总体。

1全赢+17分歧+38全输；17分歧中6个greedy本来赢，11个greedy输可被固定节点另一动作救回。不是17个新增胜。

这是固定单节点、后续冻结贪心、看真实未来的离线上界，不是公共合法策略胜率，也不是全游戏上界。

| K stage | worlds/reached | greedy wins | offline best wins |

|---|---:|---:|---:|

| early1-4 | 19/18 | 3 | 8 |

| late9-12 | 26/23 | 4 | 8 |

| middle5-8 | 19/15 | 0 | 2 |

K逐值、floor band、greedy胜负分组见existing_oracle.json；floor band不是精确幕分界。小样本组别不用于确定根因。

## PPO续训描述性漂移

official7/32，control4/32，higher5/32；没有可靠增益，也不足以认定统计显著下降。现有日志仅每局类别累计计数，没有对齐同公开状态的动作序列/首次分歧，不能完成类别因果归因；没有为此重跑。

Skip/选牌机会：official20.21%，control18.64%，higher17.52%；Smith/(Smith+Heal)：39.11%/46.08%/37.38%。路线、寿命与机会不同，不能据此断言少Skip/多Smith致输。详细类别计数见ppo_drift.json。

## 冻结pilot与严格隔离

4个全新预定dev world；K1为1..3，K2=K1+6；宽4，包括greedy与true Skip。每world最多24调用/完整rollout；2个CPU游戏父进程；45分钟整体预算从07:17到08:02香港时间，游戏最晚08:01:55停止。固定配置SHA `b96f3078b1e2b0867a34ca07ea3f075bd0ebbe22d1bd4462603ab300a8ddf271`。

新teachermulti显式offline-teacher-only=1，孤立DLL；普通play/worker未接teacher，也未重新开启有漏洞search。PUBLIC仅原公开obs数组和公开候选；seed/强制动作/未来/结果在PRIVATE_LABELS。学生只允许STUDENT_FEATURE_CONTRACT白名单数组，row_id/path/hash/world_id不能入模。

先实测teacher纯贪心与原DLL普通play同seed结果/步数，再检查序列化前向相等、未来参数不改当前公开观测。每个真实分支公共root及前缀hash复现。反事实不重置RNG，允许真实路径依赖消费差别。

| world | K | complete | greedy | 单改最好 | 双节点最好 | 必需两改新增 | cells |

|---|---:|---|---:|---:|---:|---:|---:|

| world_0 | 1/7 | True | 1 | 1 | 1 | 0 | 16 |

| world_1 | 1/7 | True | 0 | 0 | 0 | 0 | 16 |

| world_2 | 2/8 | True | 0 | 1 | 1 | 0 | 16 |

| world_3 | 3/9 | True | 0 | 0 | 1 | 1 | 7 |

当前完成4/4world，完整终局重放57，调用70，累计进程秒4011.3，超时1，非零退出1。未完成/错误不标失败；不得把完成子集当预定4world公平胜率。

## 可教性与成本判断

双节点oracle若只匹配单改最好，不能证明协同增益；必须两改才新增的胜局才是本pilot直接的多步互补信号。即使新增，只有4独立world，多条偏好高度相关，可能是seed特定幸运动作；不能据此训练/部署或推断学生能泛化。全输/全赢或同值动作不生成硬偏好；保留所有真实分支，不挑胜world。

成本随节点数指数增加（当前宽4，两节点约16终局/world；三节点64，四节点256），不能无限真值穷举。可行后续应是固定teacher算力的小规模多world公共偏好检验/交叉验证，而非在线读未来或立即大量训练。更多节点会改变学生访问状态分布，单节点旧数据未必覆盖。

既有单节点oracle18/64低于50%，但不是全局不可能性。达到A10 50%若可行，很可能需更广状态/多决策与战斗/价值机制层面的可泛化提升，并需数百独立新seed验证；本证据不足以指定确切训练量级，更不承诺。

## 产物与状态

config.json/config.sha256，existing_oracle.json，ppo_drift.json，CANARY.json，summary.json，ACTIVE.json，process_results.json，source_sha256.json，binary_sha256.json，STUDENT_FEATURE_CONTRACT.json。标签仅PRIVATE_LABELS；官方文件保护SHA全部检查。没有训练、没有push/分发、没有购买资源、confirm8未用。

运行：`python3 -u eval/stratsearch/multidecision_teacher/run_experiment.py`；只可首次启动，已存在输出拒绝覆盖。断点请只读检查ACTIVE/DONE，不能重复启动。
