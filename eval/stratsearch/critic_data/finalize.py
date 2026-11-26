from pathlib import Path
import json,hashlib,datetime,statistics,collections,os,re
D=Path(__file__).resolve().parent;R=D.parents[2];S=json.loads((D/'summary.json').read_text());M=json.loads((D/'manifest.json').read_text());V=json.loads((D/'final_verification.json').read_text());P=json.loads((D/'process_results.json').read_text());labels=[json.loads(p.read_text()) for p in sorted((D/'labels_v1_1').glob('*.json'))]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
active=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  comm=(p/'comm').read_text().strip();cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
  if comm in ['dotnet','python3','bash'] and any(x in cmd for x in ['Sts2Sim.dll','critic_data/collect.py','critic_data/run.sh','critic_data/verify_final.sh','train.py','run_compare.sh']):active.append(dict(pid=int(p.name),comm=comm,command=cmd))
 except (FileNotFoundError,PermissionError,ProcessLookupError):pass
now=datetime.datetime.now().astimezone().isoformat();env=dict(hkt=now,model_sha256=sha(R/'weights/ironclad.bin'),current_simulator_dll_sha256=sha(R/'sim/bin/Release/net9.0/Sts2Sim.dll'),original_collection_dll_sha256=None,original_collection_binary_note='Initial collector DLL hash was not captured before the label-only rebuild. Original collector source is preserved as CriticDataCollector.v1.cs; source boundary exporter unchanged, source versions and build logs retained. Do not claim complete binary provenance.',source_sha256={p:sha(R/p) for p in ['sim/Engine/PublicCriticRecord.cs','sim/Engine/CriticDataCollector.cs','shared/Encoding/StateEncoder.cs','shared/Encoding/RunHistorySummary.cs','shared/Encoding/ObsSpec.cs','sim/Engine/RunDriver.cs']},cpu='2 collection parents maximum, DOTNET_PROCESSOR_COUNT=2, OMP/BLAS threads1, no CUDA',active_research_processes=active,simulator_backup='sim/bin/Release/net9.0.before_critic_data',multiroom_search_disabled=True)
source=(R/'sim/Engine/StratSearch.cs').read_text();disabled_lines=[dict(line=i,line_text=l.strip()) for i,l in enumerate(source.splitlines(),1) if any(w in l.lower() for w in ['disabled','unsafe','sampling audit'])];env['search_disable_source_locations']=disabled_lines;assert disabled_lines
(D/'environment.final.json').write_text(json.dumps(env,indent=2));(D/'remaining_processes.json').write_text(json.dumps(dict(hkt=now,processes=active),indent=2))
S.update(finalized_hkt=now,actual_full_run_count=8,additional_same_seed_regression_replays=1,intentional_capped_contract_episodes=1,engine_errors=sum(e['error'] is not None for e in labels),external_timeouts=sum(x.get('timed_out',False) for x in P),process_nonzero_exits=sum(x['exit_code']!=0 for x in P),physical_dead_flag_on_reference_wins=sum(e['won_fact'] and e['dead_fact'] for e in labels),reference_win_count=sum(e['y_win']==1 for e in labels),mean_terminal_floor=statistics.mean(e['y_final_floor'] for e in labels),sampling_future_queries=0,online_policy_changes=0,all_final_replay_checks_pass=V['all_pass'],remaining_processes=active)
S['note']='2/8 is dataset class balance under unchanged frozen greedy, NOT evidence of improvement.315 rows represent8 independent runs. Floor auxiliary smoke is not a deployed value/policy.'
(D/'summary.json').write_text(json.dumps(S,indent=2));S['total_data_bytes']=sum(p.stat().st_size for p in D.rglob('*') if p.is_file());(D/'summary.json').write_text(json.dumps(S,indent=2))
rows='\n'.join(f"|{e['run_id']}|{e['split']}|{e['seed']}|{e['y_win']}|{e['y_final_floor']}|{e['rows']}|{e['status']}|" for e in labels)
train=S['class_balance']['train'];val=S['class_balance']['validation'];floor=S['training_smoke']['floor_aux'];elapsed=json.loads((D/'DONE.v1_initial').read_text())['total_seconds'];first=min(x['started_hkt'] for x in P);last=max(x['finished_hkt'] for x in P)
text=f'''# 公开观察 critic 数据合同与真实轨迹试采

更新：{now}（香港时间/HKT）。本段自23:19 HKT起；**已采集、验证、完成CPU训练冒烟，不是仅设计。没有策略性能提升结论。**

## 1. 可辨识性审查与本次缩小目标

旧 `../visible_counterfactual/stage2/TRAINING_DESIGN.md` 的多候选轨迹计划不作为本次方案。先选最小可核验路径：**冻结官方 Ironclad 权重，真实原策略逐局greedy，普通legacy policy回调前捕获公开编码，整局结束后再联结真实终局标签**。不fork、不Determinize、不查分支未来，不使用未校准Map分值当标签。

- 本次标签目标是原行为策略下 `E[最终Won | 公开编码]` 的数据（on-policy V）；只观察greedy实际选择，**不能识别未选动作Q/反事实优势**。
- 每个seed一条真实轨迹是正常监督/RL标签，不等于该候选期望Q，更不是跨不同seed不同动作的因果比较。
- 行为确定性argmax，平手保留较小index。选中动作行为概率=1、其他=0；网络softmax另名记录，**不是采样propensity**。不做off-policy估计/IS，无未选动作支持。
- 只采 CardReward、Rest、Shop和非战斗CardSelect的正常多选策略回调；自动单选/新增forced-Map边界不混进本数据。因而尚不覆盖所有公开决策分布。
- 当前轨迹未来仅在真实执行结束后成为标签。seed、未来、终局、分支结果和原PWin均不进入特征输入。

## 2. 预先冻结的seed/schema与分区

`manifest.json` 在 **{M['frozen_hkt']} HKT**、任何本批结果前冻结：train6、validation2、另封存confirmation4（**0局被执行**）、contract_only2（只用其中1局做刻意截断）。按完整原run seed分区，兄弟节点不跨集合。

选择：Python `Random(202611162319)` 从34^10空间抽取，alphabet=`0123456789ABCDEFGHJKLMNPQRSTUVWXYZ`，按余数依次产生10字符canonical串；不是按胜负挑seed。显式排除official reserved递归字符串、此前stratsearch所有文本/路径中的10字符seed token。扫描1528文件、444个排除token，超20MiB跳过0文件；不扫描私有反编译游戏树。`exclusion_audit.json` 保存逐文件SHA和完整排除集合；本批14个seed与排除集合交集为0。正则可能多排除普通大写词，不会根据本批结局筛选。reserved SHA `{M['reserved_sha256']}`。

权重始终 `{M['model_sha256']}`；未修改任何官方bin/checkpoint、未恢复训练。编译前保留 `sim/bin/Release/net9.0.before_critic_data`。当前源码与增量补丁均在本目录；**最初采集DLL未在label修订重编译前单独记SHA**，这是provenance缺口，不能称为完全二进制可复现；原版collector源码、两次build日志和回放一致性均已保存。

## 3. 特征/标签合同与实际发现的bug

### 特征
`schema.json` / `schema.sha256`在试采前冻结。每行仅有不入模的 `row_id` 加公开 `ObsBuilder` 数组：token/action类别、数值、ref和有效长度。float32以IEEE754小端bytes/base64保存，避免JSON十进制负零/精度损失。`PublicCriticRecord.cs` 只接受数组builder，不可访问RunDriver、seed、RNG、游戏对象、未来或标签；静态依赖审计见 `feature_dependency_audit.json`。

元数据另存 `rows.meta.jsonl`：选择动作、类型、步数、真实行为概率、冻结策略版本、原网络概率/PWin（显式NOT_PROPENSITY/NOT_LABEL）。终局另存 `label.json`，最后通过opaque ID联结。严格loader只允许schema字段；teacher分数、seed/结局的注入负控制会被拒绝。这里证明的是**本次导出与loader的数据边界**；不把有限测试或字段白名单冒称所有未见游戏机制下原编码器的全局公开性证明。当前仅用既有合法观测路径，原编码器代码SHA也已记录。

### 发现并修正：终局Won与IsDead可以同时为true
最初合同保守地把 `Won=true && IsDead=true` 当不一致，导致run002、run004被错误censor。审查发现 RunDriver `CheckOver` 265–272与胜利房处理411–420明确允许最终胜利房脚本结束时仍记Won。**这是本次标签合同bug，不是把两个坏局改成好局，也不是引擎报错。**

修正后的 `label_schema.v1_1.json`：error/主动截断/循环cap优先censor；正常 `Won && Over` 记1（即使IsDead）；否则正常 `Dead && Over` 记0；未知终止保留null。死亡0不丢弃；floor仅在正常终局赋标签，错误/截断不是死亡0。标签的胜负定义是**与现有评测一致的RunDriver.Won参考**，未独立认证所有官方结局动画语义。

所有旧 `runs/*/label.json` 和初次报告保留不动；按同一纯规则对全部8局写 `labels_v1_1/`，不替换seed。两个修正win旧版raw的final_hp当时没保存，仍为null，不补造HP；本次不训练HP。`terminal_issue_observed.json`、`*.v1_initial`保留初次发现和结果。run002重放到真实终局，新增证据是victory EventRoom、Won与dead同真，**全部60条公开编码hash、动作序列、651步/49楼终局一致**；新版C#正确输出win1，canonical seed也一致。该回放不算新增独立样本。

## 4. 真实数据结果（不是性能对比）

|run|split|seed|参考Won|终局floor|公开节点|状态|
|---|---|---|---:|---:|---:|---|
{rows}

- 8个独立完整run，**2胜/6负，仅表示本批数据类别**，mean终局floor={S['mean_terminal_floor']:.2f}。没有新策略，不能说胜率提升到25%或目标50%已达成。
- train：6个独立run/2胜、{train['rows']}行/{train['positive_rows']}正行；validation：2个run/0胜、{val['rows']}行/0正行。**100正行只来自2次胜局，不是100次独立胜局**。validation没有正例，不能评估胜局召回或可靠校准/AUC。
- 共315行：CardReward158、Shop77、Rest55、非战斗CardSelect25。没有新增forced Map数据，也没开线上候选搜索。
- collection实际 {first} 到 {last} HKT；含两次search0回归和自动初次校验总wall={elapsed:.1f}s。最多2个CPU父进程，无fork，无CUDA。实际进程命令/PID/秒数逐局保存在 `runs/*/process.json`。
- 8/8进程exit0；引擎error0、超时0、row cap0。另1个刻意step-cap合同局正确为nullable/censored，不混入训练。总数据目录当前约{S['total_data_bytes']/1024/1024:.2f}MiB（不含保留的sim编译备份）。

## 5. 测试与CPU训练冒烟

- 315/315公开编码位级hash与独立Python反序列化一致；24次C#序列化回放前向的PWin和全部动作概率精确相等；导出前后原builder hash不变。
- 4类非法字段注入负控全部拒绝；row ID、外部seed/标签扰动不改变入模张量；动作索引/维度/有限数/ref/文件SHA/完整run分组/模型SHA检查通过。
- Python8类终局合同测试、C#7类合同测试通过，包括脚本胜利+dead、真实死亡0、error、step cap、stalemate/noop/unknown。**初版结构测试通过不代表标签语义已被证明**；本轮真实数据暴露的反例已保留并修复。
- 保留的pre-collector编译版与当前普通 `--search 0` 输出完全一致；collector同seed的Won/floor/460steps也一致。最后新版collector同seed的60条编码/动作/终局回放一致。没有在收集过程中改变正常动作。
- 实际运行NumPy CPU的106维线性 **terminal-floor/50辅助回归**，100步、lr=.005、ridge=.01；只是梯度/保存加载冒烟，不是可用胜率critic，不接在线策略。
- 独立性/目标修订：最初“每run逆节点数”权重依赖完整未来轨迹长度，可能改变条件价值目标。已保留旧冒烟产物，并改用**每run最早已观察战略节点**（仅依赖过去的选择规则），所以实际优化只有6个train点、2个validation点；全315行仍保留给后续合法方案。没有根据分数选择节点或调学习率/步数。
- 最终辅助训练MSE={floor['train_mse_after']:.4f}，validation={floor['validation_mse_after']:.4f}；训练均值常数基线分别={floor['train_mean_constant_train_mse']:.4f}/{floor['train_mean_constant_validation_mse']:.4f}。**比常数更差**；只支持流水线可运行，不支持有预测收益。没有训练/部署win/Q头。

## 6. 命令、文件与恢复

```bash
cd /home/shi/project/sts2ai
source eval/stratsearch/env.sh
cd sim && "$DN" build -c Release
cd ..
# 本批已结束，run.sh/collect.py拒绝重复覆盖；不要直接再开一批。
# 最初的有界采集启动命令（driver自动summary/DONE）：
setsid nohup bash eval/stratsearch/critic_data/run.sh </dev/null > eval/stratsearch/critic_data/driver.log 2>&1 &
# 单个真实collector命令格式（必须全新输出目录）：
"$DN" "$SIM" stratplay --critic-data 1 --critic-out NEW_EMPTY_DIR --critic-run-id RUN_ID --critic-seed CANONICAL_SEED --critic-split train --model "$M" --ascension 10
# 无新增模拟的确定性复核：
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 eval/stratsearch/critic_data/validate_and_smoke.py
python3 eval/stratsearch/critic_data/finalize.py
```

`collect.py`：2workers、每run100s、总体collection deadline480s，后续回归/validator也受剩余deadline约束，超时只杀本脚本创建的确切process group，不使用pkill。`run.sh`自动写DRIVER_DONE/DONE/FAILED；本批已经终止，不需要常驻轮询。`verify_final.sh`为单独的合同回放，90s硬超时，已完成。

主要产物：`manifest.json`、`schema.json`、`label_schema.v1_1.json`、`exclusion_audit.json`、`runs/`原始特征/元数据/终局、`labels_v1_1/`修正标签、`checks.json`、`summary.json`、`training_smoke.json`、`floor_aux_smoke.npz`（仅辅助smoke）、`final_verification.json`、`source_final/`、`critic_data.patch`、`build*.log`、`environment.final.json`。原多房间stratplay性能搜索仍显式安全禁用。

## 7. 下一步（本段未启动）

最有价值的是**一次真实、随机化的CardReward介入/局，然后完全greedy至终局**，而不是把现有deterministic数据硬训成动作Q：预先固定root规则/新seed分区，在当前公开合法选项中独立随机抽一个动作（含Skip），记录真实μ与支持；仅该root可标Q^greedy、介入后节点可标V^greedy，介入前状态不能被误标为全程greedy回报。真实seed未来只作离线label，绝不在线查询/枚举未来。

这无需重建隐藏后验；但一个root的一次结局仍不是该候选期望Q实证，需大量独立run并用公开状态/动作模型泛化，动作覆盖与分布偏移要单独验证。正式目标仍是win，不能用本次不佳楼层头代替。先做随机化支持/标签policy归属合同的小试，再决定是否扩大。按本次8局2CPU试采吞吐粗外推1000局约5小时级别（新策略会改变耗时，只是估计）；只有约百次胜局仍不能承诺可靠Q或A10 50%。最终政策比较应另开独立大样本确认seed，当前封存4局只是未触碰的起点，不是足够的最终验证集。

最终进程检查 {now} HKT：{len(active)}个相关残留进程。未开训练长跑、性能长跑或下一轮实验；没有分发游戏文件/权重，没有clone/push/PR。
'''
(D/'README.md').write_text(text)
(D/'DONE').write_text(json.dumps(dict(status='COMPLETE_AFTER_LABEL_CONTRACT_FIX',finalized_hkt=now,label_schema='terminal-label-v1.1',feature_rows=315,independent_runs=8,final_verification=V['all_pass'],no_active_research_processes=not active),indent=2));(D/'FINAL_DONE').write_text(now)
print(json.dumps(dict(final_hkt=now,summary={k:S[k] for k in ['actual_full_run_count','reference_win_count','mean_terminal_floor','feature_rows','engine_errors','external_timeouts','remaining_processes']},readme=str(D/'README.md')),indent=2))
