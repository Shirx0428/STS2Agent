# HP辅助标签审计（2026-11-17，香港时间）

## 结论 / 当前状态
**HP开关确实不是no-op，但没有证据证明它是低A10胜率的原因；本段没有启动两小时HP对照续训。** 已完成真实采集和梯度smoke，不是仅写设计。正式策略、官方bin、旧hi检查点与STOP、当前主DLL均未改；所有受保护文件SHA/大小/mtime逐项一致。多房间在线搜索仍禁用，confirm8未运行或作模型选择。采集PID30851已退出，无遗留模拟器任务（见process_status.json）。本段未导出/部署新模型，优化器更新=0。

## 历史纠正与可归因范围
- 先前NEXT_TRAINING_PLAN把HP修复列作优先新训练方向不充分：runs/ironclad_hi/latest.pt实际已是hp_label_fix=1、iter1544、12,648,448已训练transition，初始化同官方released EMA。
- 历史配置ascension10/asc_max10，名义25%A0+45%A10+30%均匀A0–9（A0合计28%），6env/8192rows/lr1e-4/aux0.2/gamma.9998/lam.99/restart.5/token16384。官方a10_release使用asc_max0（固定A10）与hp_label_fix0；boss2另一路同时改变课程且用fix1，不能混作HP单因素证据。
- 历史ext512文件实核74/512（14.45%），官方75/512来自用户明确历史报告，本段未打开受保护eval/ironclad-table1。历史末日志混难度总体胜率不能冒称A10达到50%；A10窗口约8.1%（273局）也不是独立最终评估。
- 纯A10 HP0/1对照与旧mixed续训并不等同；旧失败不能排除HP因果效应。但在本次2env实测吞吐下，2小时分两臂、即使忽略更新/评估也仅约53.4万行/臂（约8.15个官方65536行等价update），远少于已有1265万行；稀疏、间接辅助修正配小评估很难判别。故不为“训练了”而硬开2小时，而非宣称HP无影响。

## 实际同批HP0/1审计
固定seed202611170436，官方冻结EMA，2env、CUDA推理、固定A10/asc_max0、8块×4096行、无PPO.update。04:43:05–04:46:46 HKT完成，220.98秒。

|指标|实际|
|---|---:|
|真实transition|32776（目标32768，8次drain各多1行）|
|有完成战斗HP标签的行|26201|
|结束战斗 / 改标签战斗|1242 / 12（0.966%）|
|改标签行|516：全行1.574%，有效HP行1.969%|
|标签变化|旧0→0.1101–0.6842；按受影响行加权平均+0.4399|
|终局 / Won|70 / 12（仅采样描述，不是评估胜率）|
|错误 / CUDA错误 / optimizer更新|0 / 0 / 0|

12个变化战斗均为正常终局Won=1、terminal HP=0；修复取最后战斗决策前HP/该时最大HP。它不是死亡标签修复，更不等于精确恢复最后动作结算后的实际HP。Won优先的终局win reward本来正确；Done+Won+HP0不能仅凭HP当失败。此样本死亡等其余战斗HP目标未变。

**采集配置限制必须说明**：PPOConfig请求restart=.5/focus1，但本段直接构造WorkerConfig遗漏--restart-prob，Worker实际默认0，没有记录practice池；70终局均fresh。故本段是合法真实训练路径的fresh-only标签审计，不是完整复刻旧失败重启训练分布；不能以“冷池”含糊解释。配置、真实worker参数、原始header全部保留。本段不据此做性能比较。

## 损失 / 梯度结果
源码定位详source_audit.json：curriculum.py:62–76只改变结束且Won的combat HP目标；ppo.py:_close_pending把目标映射到该战斗行，_label_combat_hp给已完成战斗行赋值。总损失的HP项系数aux_coef=0.2；另有policy、vf_coef=.5的return value、win/floor辅助、entropy。HP开关不进入step_reward、HP potential或GAE。
- 全32776行两开关reward逐位相同；8块的adv/return/t_win/t_floor/strategic标记逐位相同。
- 真实64行FP32梯度batch含16改标签+48未改标签，**刻意富集，绝不是全体梯度量级估计**。HP项loss从0.000105632→0.00992804；shared blocks梯度差L2=.038924、value_trunk=.035928、v_hp=.142739；policy_mlp及v_return/v_win/v_floor直接HP梯度均为0/未使用。共享编码梯度改变，因此以后更新可间接改变actor，不能说“只影响aux所以不会影响策略”。
- CPU独立重放同真实公共token/action batch PASS，两loss对CUDA差1.79e-9/1.58e-8；全模型tensor SHA前后一致dfd85ff0…，无optimizer step。两次前置仪器失败（hash序列化和observer可选参数签名）都为零完整rollout、无GPU错误，原日志源码完整保留attempt0/attempt1，没有静默删失败。

## 一个更有根据、尚未验证的后续方向
先审**构筑决策的训练credit horizon**，不再把HPfix1包装成新招。对已有K1–12数据仅TRAIN中25个最终赢且介入的完整轨迹：介入后到终局294–620个真实policy回调，中位477。若仅看未归一化GAE中终局delta的直接系数，当前(gamma*lambda)^lag中位0.007526；固定候选lam_strategic=.999对应中位0.56403。

这不是根因证明：还有bootstrap、局部奖励、归一化，greedy轨迹时延也不等于新PPO采样；更长lambda可能显著增加方差。本段只是利用已有TRAIN标签量化可验证的时间尺度，没有用val/confirm挑参数。下一步最小验证：记录完整真实stochastic-PPO轨迹，在同一batch保持HPfix1、reward/课程/模型/探索全部不变，只比较战略GAE的.99/.999，先检查方差/方向/有限梯度与终局覆盖，再决定是否预注册等量纯A10训练。不是现在自动开跑，不承诺提升，更不承诺50%。

## seed与provenance
新采集72个数值root seed显式拒绝官方13632个数值reserved，以及历史canonical token经官方**低位在前base34**转换的保守排除并集，实际交集0。
旧说明仅按canonical文本检查reserved数字列表本身不充分。本段追加actual_manifest_reserved_check.json：9份实际seed manifest/.seeds/seeds.txt按官方转换回数字检查，交集0。宽泛seed_audit.json扫描eval/records会读到官方评估引用，故其大量token交集不是“新实验使用reserved”的证据，不能混用。保留此纠错而不追改旧报告。

关键文件：audit_config.json（冻结）/runtime_provenance.json/summary.json/decision.json、changed_combats.csv、real_combat_events.json、gradient.json/gradient_real_batch.npz/gradient_replay.json、historical_audit.json、strategic_credit_scale.json、protected_manifest.before/after.json、actual_manifest_reserved_check.json、process_status.json、hp_audit.patch、artifact_manifest.json。只有本地文件，无上传、无push，无游戏程序集或未公开权重分发。

## 精确执行命令（已执行；不要重复采集）
WSL Ubuntu项目根目录；外层PowerShell here-string去除CR后传wsl bash -s，末尾echo end。
```bash
python3 eval/stratsearch/ppo_hp_ablation/prepare.py  # 已冻结，重复执行会拒绝
setsid nohup bash eval/stratsearch/ppo_hp_ablation/run_audit.sh </dev/null > eval/stratsearch/ppo_hp_ablation/audit.log 2>&1 &
# PID记录audit.pid；SIGALRM限制≤900秒且不晚于04:59 HKT，无自动重试
PY=/home/shi/Software/miniconda/miniconda3/envs/sts2ai/bin/python3
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY eval/stratsearch/ppo_hp_ablation/audit_history_and_credit.py
python3 eval/stratsearch/ppo_hp_ablation/finish_audit.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY eval/stratsearch/ppo_hp_ablation/replay_gradient.py
```
run_audit.sh固定DOTNET_PROCESSOR_COUNT=1、BLAS/OMP线程1、core dump关闭；官方bin SHA312a6c04…，主DLL SHAf440a0aa…见完整manifest。DONE=COMPLETE；FINAL_REPORT_DONE为阶段收束。
