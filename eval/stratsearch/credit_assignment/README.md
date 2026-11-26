# 构筑信用分配：固定轨迹诊断

## 结论（不是胜率提升报告）
**不能把“GAE直接终局系数小”当作构筑没有信用的根因。** γ折扣与λ估计器必须分开看；bootstrap可能把远期回报转成当前TD信号。本轮实际轨迹中，战略优势并不比战斗缩小几个数量级，训练前还已分组归一化，战略actor梯度也不是微不足道。

唯一预定备选是**仅PPO战略子集λ=.999，其他仍.99**。它确实改变约19.3%的战略优势符号，但没有证据证明新方向更好；更接近同轨迹MC有数学上的必然成分。根级梯度噪声仍大。**有了清晰可执行的单因素方向试验，不足以据此长训或宣布找到根因。** 已写等样本约62分钟双臂方案，当前未启动、未部署。主要成功指标仍是独立A10最终win，不以floor/HP/训练loss代替。

## 必须先披露的数据缺口
上一段32776行没有持久化每步reward/value/logp与完整公开obs，只保留1242个combat-end header及64行HP梯度batch，**不能重算那批精确GAE，也不能从摘要伪造恢复**。原文件未改。本轮明确另采一批冻结新seed的完整诊断数据；不是原批重放，不能混称“原32776重算”。此前介入TRAIN的25赢局时延材料仅作历史背景，不是本轮只挑赢局的样本。

本轮新批：2026-11-17 04:58:43–05:02:16 HKT，213.45秒，2env、线程1、固定官方公开EMA、A10/asc_max0、显式fresh/restart0/focus0、HPfix1，8×4096行目标。实际32776行（drain共超8行）、68个独立root：66完整终局=10赢56输，2个右删失，0引擎错误/错误截断。**这不是独立胜率验证，固定transition停止会有时长相关删失。** 所有root从first_step1开始。

已分别保存：
- `block_XX_public_OBS.npz`：仅tc/tn/ac/ar/an/ntok/nact，采用官方Learner实际存储的int16/fp16公开token/action表示；无seed/root/终局字段。
- `block_XX_trace_LABELS.npz`：每步原/后header、env/episode、reward、value、logp/action、done/trunc/next_value等标签与元数据。
- `block_XX_original_TARGETS.npz`及`derived_LABELS.npz`：原训练目标及各离线估计，绝不送入network input。
- metadata实际数字seed显式排除reserved与所有先前诊断/确认集；confirms未运行/使用。真实未来仅作合法离线结果标签，没有在线分支未来评分，多房间search仍禁用。

## 原训练审计
定位见`source_audit.json`。
- actor使用**VReturn**作bootstrap，不是PWin头。VReturn预测带折扣的shaped return；无PopArt/return标准化。PWin是独立辅助BCE头；floor辅助目标以50缩放，HP为比例，不能混作actor baseline。
- reward=0.01×新增floor+0.1×boss+0.02×elite+正常终局(win1/death−.1)+γΦ(next)−Φ(prev)，Φ=.1HP/maxHP，γ=.9998。Won优先，error按trunc处理；λ=.99、aux λ=.95。
- 原训练目标因此**不是数学上严格纯最终胜负**，含非potential的进度奖励；本轮不更改它，也不能因此直接断言它导致失败。最终win始终是研究目标和将来主评指标。
- 完整赢局中，从初始节点折扣后的显式win项均值仍0.883，不是几乎为0；floor/boss/elite均值分别0.455/0.366/0.143。输局则−.0912/0.350/0.154/0.0888。HP potential两组都精确望远镜相消至−.08，非获胜HP0的actor惩罚。
- PPO按STRATEGIC及其补集**分别**做优势z-score。strat_pg_coef=1，每行actor权重相同；token微批以行数占比累积，不给长/短obs另加actor权。return损失=.5×.5×clipped-MSE，win/floor/HP辅助总系数.2；熵战略.01、其余.003。
- STRATEGIC还含Rewards/Map/Event/Treasure等，**不含CardSelect**。277个非战斗CardSelect（删牌/升级等合法屏幕）也归补集；并非没有训练，而是不受本次战略λ开关影响。它们占本轮构筑节点10.9%，不能说λ试验覆盖全部构筑。

## 实际频率、优势与actor质量
构筑定义=CardReward/Rest/Shop及非战斗CardSelect；是公开类型分组，不按未来结局挑选。

|组|行数/全体占比|原raw优势SD|λ备选raw SD|归一化后绝对优势质量占比|
|---|---:|---:|---:|---:|
|PPO战略|6329 /19.31%|0.1548|0.3522|20.08%|
|战斗|25720 /78.47%|0.1709|不变|77.66%|
|真实构筑组|2551 /7.78%|0.1565|0.3360|8.07%|
|非战斗CardSelect|277 /0.845%|0.1657|不变|0.822%|

补集另有战斗CardSelect等；详细decision frequency和可选动作数见CSV/metrics。战略raw方差在高λ下约5.18倍，但随后仍归一化到单位方差，**不能说λ越大actor就等比例更强**。初始ratio1时平均标量pg可因零均值归一化接近0，也不代表梯度为0。

完整root中，战略符号翻转19.26%，66root重采样95%区间16.61–22.04%；构筑组17.65%，区间15.16–20.63%。战斗及非战斗CardSelect为0（由预定mask决定）。全行点估计19.23%/17.72%另列，避免把删失样本与complete-case CI混称。

## MC、bootstrap与终局信号消融
MC仅用于完整66root，跨8个rollout块连接每个真实episode；2个右删失不冒充MC、负例或已赢/已输。原GAE仍按实际rollout边界bootstrap；native error-trunc采用当前V自bootstrap，MC将错误排除；本批无实际error，合成fixture验证了该语义。
- 原优势与Trainer保存目标重算误差0；逐步reward分解误差小于1e−7。
- 实际GAE−(MC−V)可由加权未来**已实现MC参照**value残差重建，最大误差3.76e−6；这验证实现与截断边界，不证明单条MC是真期望V。
- 战略VReturn与已实现return相关0.566，均值残差−0.00549、RMSE0.451；这些含单轨迹随机噪声/状态混杂，不能称真实价值误差已识别。
- 战略raw优势与MC−V相关原0.672→备选0.962；**更接近同轨迹MC本身不证明更好的低方差policy gradient**。
- 只去显式win/death reward、保留bootstrap及其他reward，原战略优势与消融后相关0.932，仅6.86%符号变；战略直接终局差SD0.0568，GAE−MC参照残差SD0.3647。不是把所有终局信息“擦掉”：learned V、进度、状态仍含预后信息。
- 辅助PWin在战略节点Brier0.1149，对照同组节点常数0.1530；actor实际不用该头作GAE baseline，不能把此数字替代VReturn检验。各act/outcome的描述都保留，跨节点相关不能冒称动作因果优势。
- 合成1000步反例：直接终局系数仅3.57e−5，但有准确公开状态bootstrap时早期动作优势可为±0.4094。它反驳简单衰减推论，不是实际游戏价值校准证明。

## 梯度与可训练预算实测
1. 预定160行公开梯度panel（64战略/64战斗/32补集），按组独立均匀抽、逆采样权重，原BF16 PPO公式。population-weighted估计shared-encoder梯度范数战略0.647、战斗0.690；两者同量级，不支持“战略actor几乎没贡献”。return/aux共享范数0.0423/0.0331；其policy_mlp直接梯度都0。actor/value共享余弦0.0336，不支持本panel有明显系统性value冲突。**小panel梯度方差大**；其中HP辅助用总体有效率近似，非production每token微批的HP分母，已标注；以下真实update不作此近似。
2. 全部完整root的6214战略节点，冻结网络末层256维policy score-feature代理，66root paired bootstrap1000：原/高λ梯度余弦0.877，bootstrap95%0.565–0.935；信号/向量噪声1.09/1.18，区别不足以证明高λ更稳。该检验只覆盖末层、不等于全encoder或策略改进。
3. frozen权重重放训练编码的importance ratio范围0.841–1.177，不是逐位ratio1；obs存储fp16/actor及learner BF16计算和padding数值差异未完全隔离。使用实际ratio做梯度估计，不能把相同权重误称数值完全同policy输入重放；本段不把它判为新引擎bug。
4. **一次丢弃式真实PPO计时smoke**：4096行、1epoch、1个AdamW step、token8192，1.256秒；GPU allocated峰638,289,920字节、reserved801,112,064。模型只在内存中改变，未保存/导出，不是候选训练或性能结果。完整采集本身optimizer step=0。冷step不是长期吞吐/稳定性保证。

## 是否值得训练、下一步方案
目前**没有证据认定构筑信用分配是低胜率根因，也没有证据证明增λ会提升胜率**；频率/归一化/梯度表明不能以“尾系数小”直接加权。可检验的干预已经明确：仅战略λ=.99对.999，保留其他全部相同；其真实符号变化不是no-op，根梯度未见显著爆炸，因此可作一次有界方向试验，但不值得无期限长训或刷seed。

`SINGLE_FACTOR_TRAINING_PLAN.json`是**设计，未启动**：同官方初始化，纯A10，HPfix1两臂共同固定，fresh/restart0，gamma/aux/网络/reward/采样mask/探索均不改。每臂32×8192=262144**实际训练行**（collected drain超额单列），2epoch/4096 minibatch，128optimizer steps/臂，checkpoint每8update，最终EMA固定，不挑best。按本段采集和冷step估计两臂约62.3分钟，非保证；硬GPU90分钟，故障仅一次恢复，超过预算用预定最大共同8-update前缀并如实报未完。官方baseline保留作第三臂。

之后预先冻结32个全新非reserved配对seed，只评最终固定模型，不碰confirm8；win为主、floor仅辅助。该小panel对5–10pp差异判别力很弱：假设discordance=.2，n32的差值SE约7.9pp、95%跨度约±15.5pp；粗略检出10pp需约157配对root（80%power，假设性计算），不能把一次小pilot当A10达50%的证明。以上只是一个可恢复可导出的单因素方向实验方案，本段未额外开训或性能跑。

## 故障、保全与重现
- 首次setsid/nohup PID31901首个持久化标记前无日志消失，原因未明、零记录样本；保留attempt0_silent_launch。改用外部600秒timeout+Shell原生后台追踪，真实采集PID32279，正常退出。
- 初次自动分析：GAE分析通过；梯度panel将全block padding宽度拷入较短选中panel，shape mismatch，**GPU初始化和update前失败**。保留attempt1_panel_padding_failure/及根目录analysis_failure；只修剪无效padding，重试成功；不重采、不改lambda、不删失败。最终DONE明确COMPLETE_WITH_RECOVERED_INSTRUMENTATION_FAILURES。
- 单位/反例测试PASS；无引擎/CUDA/OOM错误；所有采集/分析/GPU进程已退出，见process_status.json。RUNNING类文件仅历史标记，以DONE/FINAL_REPORT_DONE为准。
- 官方bin、转换pt、主DLL、训练源码及旧hi STOP的SHA/mtime均与before一致；不编译、不push、不上传/分发游戏或未公开文件。

精确命令（已执行，**不要重复采集覆盖**）：
```bash
cd /home/shi/project/sts2ai
# PowerShell here-string去CR传wsl Ubuntu bash -s，末尾echo end
# 实际成功采集：Shell原生后台保留前台WSL进程；脚本内硬截止05:10HKT
 timeout --signal=TERM --kill-after=20s 600s bash eval/stratsearch/credit_assignment/run_collect.sh > eval/stratsearch/credit_assignment/collection.log 2>&1
python3 eval/stratsearch/credit_assignment/run_remaining.py
# 上述自动分析首轮padding失败，已保留；下述只重跑修正后的固定梯度panel
PY=/home/shi/Software/miniconda/miniconda3/envs/sts2ai/bin/python3
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout --signal=TERM --kill-after=15s 240s $PY -u eval/stratsearch/credit_assignment/gradient_and_timing.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout --signal=TERM --kill-after=15s 180s $PY -u eval/stratsearch/credit_assignment/root_actor_stability.py
python3 eval/stratsearch/credit_assignment/unit_tests.py
python3 eval/stratsearch/credit_assignment/finalize.py
```
数据与代码SHA见artifact_manifest.json；完整config及前置/后置provenance、源位置、模型SHA、metrics/CSV、训练设计和失败记录同目录。没有新的A10提升声称。
