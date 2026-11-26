from pathlib import Path
import json,hashlib,datetime,collections,statistics,math,re,subprocess
D=Path(__file__).resolve().parent;A=D/'attempt2';R=next(p for p in D.parents if (p/'sim/Sts2Sim.csproj').exists());M=json.loads((A/'manifest.json').read_text());now=datetime.datetime.now().astimezone().isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
labels=[json.loads(p.read_text()) for p in sorted((A/'runs').glob('*/terminal.label.json')) if json.loads(p.read_text())['run_id'] in {x['run_id'] for x in M['seed_rows'] if x['phase']=='pilot'}]
initial=[json.loads(p.read_text()) for p in sorted((D/'runs').glob('*/terminal.label.json'))];S=json.loads((A/'summary.pilot.json').read_text()) if (A/'summary.pilot.json').exists() else None
active=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  c=(p/'comm').read_text().strip();args=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
  if c in ['dotnet','python3','bash'] and any(x in args for x in ['critic_intervention/collect.py','critic_intervention/attempt2/collect.py','critic_intervention/attempt2/run.sh','Sts2Sim.dll']):active.append(dict(pid=int(p.name),command=args))
 except (FileNotFoundError,ProcessLookupError,PermissionError):pass
binary=json.loads((A/'binary_collection.sha256.json').read_text());provenance=dict(hkt=now,collection_binary_files_unchanged=all(sha(A/'binary_collection'/p)==h for p,h in binary.items()),source_before_after_compile_equal=json.loads((A/'source_before_compile.manifest.json').read_text())['sources']==json.loads((A/'source_manifest.json').read_text())['sources'],model_unchanged=sha(R/'weights/ironclad.bin')==M['model_sha256'],game_assembly_sha256=sha(R/'gamebin/v0.107.1/sts2.dll') if (R/'gamebin/v0.107.1/sts2.dll').exists() else None,before_dll_sha256=json.loads((A/'binary_before.sha256.json').read_text())['Sts2Sim.dll'],collection_dll_sha256=binary['Sts2Sim.dll'],source_manifest_sha256=(A/'source_manifest.sha256').read_text(),active_processes=active)
(A/'provenance.final.json').write_text(json.dumps(provenance,indent=2));assert provenance['model_unchanged'] and provenance['collection_binary_files_unchanged'] and provenance['source_before_after_compile_equal']
byold={x['seed']:x for x in initial};b=c=both=neither=0
for t in labels:
 if t['seed'] not in byold:continue
 o=byold[t['seed']];x=bool(o['y_win']);y=bool(t['y_win']);b+=x and not y;c+=y and not x;both+=x and y;neither+=not x and not y
n=b+c;p=min(1.,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n) if n else 1.
paired=dict(n=len(labels),greedy_reference_wins=sum(bool(byold[t['seed']]['y_win']) for t in labels),exploration_reference_wins=sum(bool(t['y_win']) for t in labels),only_greedy=b,only_exploration=c,both=both,neither=neither,exact_mcnemar_p=p,warning='Initial buggy attempt was fully greedy and all12 seeds/keys were precommitted. Diagnostic exploration comparison only; no learned policy and not an untouched confirmatory benchmark.')
(A/'paired_greedy.diagnostic.json').write_text(json.dumps(paired,indent=2))
patch=[]
for old,new,path in [(D/'StratSearch.before.cs',R/'sim/Engine/StratSearch.cs','sim/Engine/StratSearch.cs'),(Path('/dev/null'),R/'sim/Engine/InterventionDraw.cs','sim/Engine/InterventionDraw.cs'),(Path('/dev/null'),R/'sim/Engine/CardInterventionCollector.cs','sim/Engine/CardInterventionCollector.cs')]:
 q=subprocess.run(['diff','-u','--label','a/'+path,'--label','b/'+path,str(old),str(new)],capture_output=True,text=True);assert q.returncode in [0,1];patch.append(q.stdout)
(A/'critic_intervention.patch').write_text(''.join(patch))
rows=[]
for t in labels:
 root=A/'runs'/t['run_id']/'root.behavior.json';choice='未介入'
 if root.exists():
  q=json.loads(root.read_text());choice=q['candidates'][q['chosen_action']]['label']
 rows.append(f"|{t['run_id']}|{t['split']}|{t['k']}|{t['interventions']}|{choice}|{t['changed']}|{t['q_y_win']}|{t['observed_floor']}|")
status='校验完成' if S else '仍运行/等待校验（以DONE.pilot和日志为准）';data='\n'.join(rows)
if S:
 detail=f"""有效Q样本{S['eligible_q_samples']}/{S['completed_runs']}；介入{S['intervened_runs']}、未介入{S['unintervened_runs']}、真正偏离greedy {S['changed_actions']}。Q终局正/负={S['q_wins']}/{S['q_deaths']}。训练/验证：`{json.dumps(S['class_balance'],ensure_ascii=False)}`。\n\n支持槽位类型 `{S['supported_kind_slots']}`；实际选择 `{S['chosen_kind_counts']}`；K计数 `{S['root_K_counts']}`。全部root含真正Skip；相同显示名但不同执行槽位的组为 `{S['duplicate_display_label_groups']}`。\n\n引擎错误{S['engine_errors']}、超时{S['timeouts']}，终局状态 `{S['terminal_status_counts']}`；合同 `{S['contracts']}`，全部通过={S['all_contracts_pass']}。公开数组/前向回放{S['public_roundtrip_forward_checks']}次。原始token/动作完整保存，不用106维手工摘要训练。当前没有训练或部署Q。\n\n单局内部实际平均{S['mean_episode_seconds']:.1f}s（进程端到端和整阶段wall另外见processes与DONE）；本次只有{S['eligible_q_samples']}个独立root，不把候选数/事件数当独立标签。\n"""
else:detail=f"目前完成{len(labels)}/12局；后台进程见provenance.final.json与pilot_RUNNING.json。"
text=f'''# 单次真实选牌介入：采集合同与实测

更新 {now} HKT。阶段开始2026-11-16 23:40 HKT。当前状态：**{status}**。正式修正产物在 `attempt2/`，根目录保留首轮失败，不覆盖/删除。

## 发现的覆盖错误与处理
首轮12局全部未介入：226个CardReward因`no_true_skip`拒绝。原因是公开真实label为 **alt Skip**，代码错误地大小写敏感匹配alt SKIP。首轮DLL/源码/日志/12局和自动VALIDATION_FAILED完整保留，见COVERAGE_FAILURE.json。没有把拒绝当通过。

只修正Skip公开字符串的大小写识别，并加Skip/Reroll区分canary；不改K、候选分布、seed、key、policy或评分。修正后仍用原先固定12个seed/keys，不按胜负替换，也不把两次同seed当24个独立run。初轮已见greedy结局，所以本批只作采集/探索诊断，绝不是新鲜确认集。扩展64和确认8的seed同样在任何结果前预定，确认集尚未运行。

## 冻结设计、支持与概率
- K在开局前用独立os.urandom256位实验key、node-k域抽取Uniform{{1,2,3}}；动作使用独立action域。SHA256计数流与uint32拒绝采样无模偏，不读取/消费游戏RNG，seed不是抽签函数参数。这是常规PRG设计下的均匀概率，不把6000个合成频数测试说成数学随机性证明。
- 只在第K个合格的**正常非战斗CardReward回调**介入；合格条件仅当前公开动作/编码：含真正Skip、至少一张卡、全动作已编码、无完全相同公开动作签名的歧义。未到达K就未介入，不事后补抽。
- 候选是所有可见合法执行槽位，含Skip和若出现的Reroll等替代。按source_action_index唯一化；相同卡型号不冒称等价，保留各可见槽位。完全相同公开签名的歧义使节点不合格，不靠隐藏对象身份合并。记录同显示名组及概率总和，不能把卡名去重后仍声称原均匀分布。
- 根部每动作概率精确记录为1/M的分数与float；其余greedy选择概率1，softmax显式不是propensity。设计P(K=j)=1/3，未提前介入且到达该节点条件hazard=1/(4-j)；给定保存的K触发0/1。整体到达/介入率是未知环境事件，不能伪报1/3。
- 仅介入root有Q^greedy后续标签：真实执行选中动作后全部冻结greedy，包括嵌套/后续选牌。非根事件只审计，不标Q。一次真实seed标签是MC样本，不是其期望Q证明，未匹配的不同状态/动作不能直接作因果优势比较。
- error/cap/循环先censor，再正常终局Won优先于IsDead；真实死亡0保留。没有终局/未介入就不造Q标签。

## 严格文件边界与provenance
`features.jsonl`只含pre-action原始公开token/action数组；`candidates.public.json`仅候选公开编码和稳定ID；`action.public.json`只记录所采公开action。key/K抽签、概率、teacher预测单独放RUNNING/root.behavior，终局放terminal.label。学习输入只从三个public文件构建，seed/未来/结局/key/teacher不混入。公开ID=公开观察hash+槽位的SHA；不是种子/对象地址hash。严格字段白名单和注入负控在summarize.py。现有基础编码器仍采用此前审计的正常公开观测合同，不冒称有限测试证明整个封闭游戏所有潜在机制。

修正采集DLL `{provenance['collection_dll_sha256']}`，原版DLL `{provenance['before_dll_sha256']}`。二者全目录本机封存及逐文件SHA保留；**修正版本编译前已存全量源码manifest，编译后逐文件SHA相同**。运行每局自记实际assembly SHA/path、model和source manifest SHA；最终全部依赖DLL校验一致。原始初轮全树before源码只可反推，已明确标注；修正版本补足真正的before/after规范。官方model仍 `{M['model_sha256']}`，未覆盖bin/checkpoint。game程序集只记录hash，不分发文件。

## 当前12局真实结果

|run|split|K|介入|所采选项|偏离greedy|Q胜负|floor|
|---|---|---:|---:|---|---:|---:|---:|
{data}

{detail}

### 保守的greedy配对描述
初轮实际全greedy，可与同一12seed修正随机介入作描述：greedy {paired['greedy_reference_wins']}/{paired['n']}，随机介入 {paired['exploration_reference_wins']}/{paired['n']}；仅greedy胜{b}、仅随机介入胜{c}，exact McNemar p={p:.4f}。这不是训练出的新策略，更不是目标50%的验证，不因该胜负调K/seed/分布。

## 运行、恢复、边界

```bash
cd /home/shi/project/sts2ai
# 初轮失败与修正pilot都已/正在自动结束；勿重复启动已存在phase。
# 修正pilot原启动方式（脚本等初轮终止后才启动，始终<=2父进程）：
bash eval/stratsearch/critic_intervention/start_corrected.sh
# 不执行新游戏的复核：
OPENBLAS_NUM_THREADS=1 python3 eval/stratsearch/critic_intervention/attempt2/summarize.py --phase pilot
python3 eval/stratsearch/critic_intervention/report.py
# 仅在pilot合同通过、覆盖检查后才允许可选扩展（本报告需注明是否启动）：
bash eval/stratsearch/critic_intervention/attempt2/run.sh expansion
```

每run120s，pilot总900s、扩展总1800s，最多2 CPU父进程，无fork/无GPU。独立进程组仅超时清理自己启动的精确组，不用pkill。自动summary/DONE/FAILED与逐进程命令/PID/elapsed保留。多房间搜索仍禁用；没有恢复旧训练或新训练Q。

有效样本单位是完整独立run root，候选M个不代表有M个回报。即使扩展到76个run，预计也只有少量胜局，不能支撑高质量动作Q的承诺；工程上可能需数百到上千独立root、数十到上百胜局和足够公开上下文覆盖，再按完整seed验证，但不是达到50%的样本复杂度保证。只覆盖早期前三个合格CardReward，不覆盖删牌/升级/商店或晚期构筑；不能把该critic部署到那些分布。需先核查候选/实际动作/胜局覆盖与校准，再决定后续数据或模型方案。

资源/剩余进程检查{now} HKT见provenance.final.json，当前相关进程{len(active)}。阶段报告以attempt2/DONE.pilot、summary.pilot.json为准；后续扩展状态应单独写expansion_STATUS.md。全部文件只留本机，无clone/push/PR/分发游戏文件。
'''
if (A/'expansion_RUNNING.json').exists():
 e=json.loads((A/'expansion_RUNNING.json').read_text());done=json.loads((A/'DONE.expansion').read_text()) if (A/'DONE.expansion').exists() else None
 text+=f"\n## 已启动的有界扩展（当前阶段交接）\n额外64个预定新seed，train48/val16，总主数据最终76个独立run；确认8个不动。启动{e['started_hkt']} HKT，driver PID{e['pid']}；固定2 CPU父进程，预计18–25分钟，硬上限1800秒。状态{done or 'RUNNING；不应重复启动'}。未训练Q。详见attempt2/expansion_STATUS.md、expansion_RUNNING.json、DONE.expansion；完成后自动生成combined_summary.json（若完整）及EXPANSION_AUTO_REPORT_DONE。若超时保留预定完整前缀，不把快结束的局包装成胜率证据。\n"
(D/'README.md').write_text(text);(A/'README.md').write_text(text)
print(json.dumps(dict(hkt=now,complete=len(labels),has_summary=S is not None,paired=paired,active_processes=len(active)),indent=2))
