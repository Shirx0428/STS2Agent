# 已启动的有界战略λ训练对照

本任务按用户自主研究授权真实启动，不是仅计划。进度/准确PID/停止方式详CHECKPOINT.md、实时JSON；不要重复启动。

## 预注册与语义
- 冻结时间05:19:24HKT，训练开始05:24:28HKT。32个全新评估canonical seed先于训练冻结，保留manifest及SHA。全4096个预留训练root数字ID与eval32完全分离；排除官方reserved13632、所有本地已记录诊断/确认root，并对旧hi已记录约3.4万episode的PRNG做10万raw候选前缀保守排除。无法验证作者未公开预训练root全集，此限制明示，不声称知道未知历史。
- 数学是**按当前行选择整段GAE估计**：先分别沿所有future TDδ算λ.99与.999，再只把当前STRATEGIC行actor优势换成高λ。不是战略transition时钟/半MDP，也不是让前面的战斗行高λ传播。当前非战略优势归一化后逐位不变；critic return目标仍.99、win/floor辅助.95、HPfix1不变。战略组重算均值/SD可能改变该组所有行。
- test_semantics.py对真实保存batch验证default(-1)与control(.99)全部输出逐位相等，高λ只有战略adv输出变、其余四项相同；episode reset/终局/非终局bootstrap/error截断/Won+HP0优先均PASS。lambda只在advantages被读，未修改观测/动作/游戏路径。runtime仅共同显式seed schedule和只读header计数；没有隐藏未来决策输入。
- 两臂都是在线on-policy PPO；同seed schedule不代表更新后trajectory或异步采样动作随机数完全相同。真实未来仅用于正常训练标签，不是在线分支搜索。

## 精确配置与预算
manifest.common为唯一冻结超参来源。两臂仅lam_strategic .99/.999不同（输出目录标签是操作差异）。共同：公开EMA初始化、seed2026111705、纯Ironclad A10/asc_max0、HPfix1、restart0/focus0、gamma.9998、lam.99/aux.95、lr1e-4、AdamW(weight_decay.01,beta.9/.99,eps1e-6)、EMA.998、2env、token8192、minibatch4096、epochs2、每更新正好8192实际使用行、每臂32更新=262144行/128optimizer步/128EMA步。采集drain超额不计入训练行，另记总量。
训练/采样/恢复/两模型EMA导出从第一次启动起100分钟硬限（07:04:28HKT），绝不重置。初估约62分钟；首实际更新collect59.8s+update4.6s=64.4s，若恒定全程约69分钟，仅估计，绝不因此增预算。GPU显存保守，首更learner peak约0.64GB；不是长期稳定保证。每8更新保留checkpoint，最终固定末EMA，不挑best；只有GPU类错误最多一次checkpoint恢复，无限守护不存在。240秒无update进展亦停止报告。
reward保持官方floor/boss/elite+终局win/death+HP potential shaping，**不是纯win训练目标**。主评始终最终A10win，不以floor/HP/训练loss或rollout胜率冒充改善。仅128EMA步，旧初始权重的递推系数仍.998^128≈.774，预算很小，不预期凭一次小试证明50%。

## 初始化与导出实测
从control的iter0 EMA经官方`sts2ai.export --ema` CPU导出，得到的二进制与官方weights/ironclad.bin **逐字节完全相同**，SHA312a6c04d922ff18d6d289cf5d5cc6831142bc395ce6aa7d3b9d955324fc2e17；配置/张量表/26273812字节float32 payload一致。未运行额外游戏或覆盖baseline。验证文件在verification/。
最终两臂正常用固定iter32.pt（与final.pt同次权重）的EMA导出；若硬限不足，只使用预定最大共同8-update前缀，不能做32vs24不等预算比较。输出记录完整checkpoint/导出bin SHA、实际trained rows、optimizer/EMA步。恢复不承诺worker轨迹位级继续；核心optimizer/EMA/RNG状态恢复，未完成游戏放弃，新fresh root继续已冻seed序列。

## 自动有限评估
两臂结束/导出后才启动，不做中间win率挑checkpoint。eval32.seeds.json为训练前固定的新seed；32个root各official/control/higher标准`play --game-seed ... --ascension10`，不用stratplay。每root三臂顺序按index固定轮转，2个CPU父进程，单局180秒，独立60分钟硬限。只统计预定从index0开始的已完整尝试三臂前缀；错误/超时单列，绝不当输局，主配对集为该前缀共同有效root；前缀外结果保留不选快局。
主比较control vs higher；对official两组为secondary，McNemar raw exploratory p明确，不声称多重比较已校正。win/n、mean floor、discordant、exact McNemar、Wilson及paired bootstrap区间自动生成。因小样本bootstrap可能在零discordant时退化，评估前补充了保守≥95%覆盖的边际Clopper-Pearson投影差值区间，原evaluator及SHA留source_at_launch，训练代码/参数未改。n32很难区分5–10pp变化，结果无论是否50%都只是探索。

## 文件、进程、重现
- 主driver：run_experiment.py，原生Shell后台持有前台WSL；准确Linux PID在DRIVER_RUNNING.json（当前34494），训练PID/worker PID在ACTIVE.json及CHECKPOINT。
- 新runs：runs/credit_lambda_a10_20261117/control 与higher；iter_*.pt/state.json、progress.json、updates.jsonl、train_attemptN.log。旧hi/STOP与全部旧报告不改。
- 结果：training_summary.json、exports.json、evaluation/summary.json、summary.json、DONE；异常FAILURE.json/failure_prefix.json/attempt日志全部保留，禁止静默重跑。
- 冻结：manifest.json/manifest.sha256/train_seed_schedule.json/eval32.seeds.json/LAUNCH_CHECKS.json/source_launch.sha256.json；预算一次性budget_clock.json及evaluation_clock.json。
- 停止仅创建本目录STOP_REQUEST，不碰旧STOP；不要重复启动。实际命令：PowerShell here-string去CR传WSL Ubuntu bash -s（末尾echo end），项目根目录 `python3 -u eval/stratsearch/credit_assignment/training_ablation/run_experiment.py > .../driver.log 2>&1`，由Shell原生后台保留进程。wrapper用专用conda Python与官方Trainer未改代码，环境OMP/BLAS/DOTNET线程1。
- verify_saved_checkpoint.py可在读取某个已原子完成的named checkpoint时独立审计Adam实际step/EMA计数、有限值及A10/HPfix配置；不要读取正在写的tmp。

当前状态是运行中，无最终三臂结果；本地游戏/未公开文件不上传、不分发，无push/PR，官方与旧hi检查点保留，多房间搜索禁用，confirm8不碰。

## 最新阶段实查 2026-11-17T05:34:53.568574+08:00（HKT）
control已完成12/32更新、98304训练行，实际optimizer/EMA各48/48步；全部header ASC10、character0，practice和engine error均0。higher尚未开始，按预注册串行。iter8已独立CPU检查checkpoint SHA、Adam状态step32、hook optimizer/EMA32及全部model/EMA有限值PASS（详iter_000008.verification.json）。无最终胜率结果。

为严格覆盖极端挂起/清理时间，另加独立有限硬限watchdog（PID见WATCHDOG_RUNNING.json），不改运行中的训练源码/配置：若TRAIN_DONE尚未存在，最迟在07:04:26HKT对本driver拥有的、验证starttime后的精确后代PID强制终止，保留driver写失败/共同前缀摘要；不会杀WSL bash/祖先进程。若TRAIN_DONE已写则watchdog自行退出，不影响后续60分钟评估。预算起点仍05:24:28不变。

最终阶段快照 2026-11-17T05:37:39.963472+08:00（HKT）：control 15/32，训练行122880，optimizer/EMA各60，engine error0；higher串行等待，未有评估结果。固定batch只有战略adv改变，但训练后共享网络及分布改变会间接改变战斗行为/critic，不能声称战斗策略训练后保持不变。训练源码/配置自启动未变；评估前安全/统计补充的当前SHA见source_current.sha256.json，旧版均归档。
