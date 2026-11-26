#!/usr/bin/env python3
from pathlib import Path
import json,hashlib,datetime,difflib,shutil,statistics
R=Path(__file__).resolve().parent;P=R.parents[3]
load=lambda f:json.loads(f.read_text());s=load(R/'summary.json');values=load(R/'node_value_ranges.json')
reservedPath=P/'eval/records/reserved_seeds.json'
def strings(x):
 if isinstance(x,str):yield x.upper()
 elif isinstance(x,list):
  for y in x:yield from strings(y)
 elif isinstance(x,dict):
  for k,v in x.items():yield str(k).upper();yield from strings(v)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
seeds=['AX67DW3X0K','WLHSV4VHNZ'];overlap=sorted(set(seeds)&set(strings(load(reservedPath))))
metadata=dict(startedHkt='2026-11-16T22:54:00+08:00',finishedHkt=datetime.datetime.now().astimezone().isoformat(),seeds=seeds,purpose='fixed reused diagnostic seeds, not holdout or win-rate evaluation',reservedIntersection=overlap,reservedCheck='recursive exact case-normalized strings and keys',reservedSha256=sha(reservedPath),modelSha256=sha(P/'weights/ironclad.bin'),runtime='normal optimized runtime; only standard fork-safe W^X/tiering switches, no noinline/minopts',newHarmonySafetyPatches=0,trainingStarted=False,policyChanges=0,performancePilotStarted=False)
(R/'metadata.json').write_text(json.dumps(metadata,indent=2))
s['metadata']=metadata;s['nodeValueRanges']=values;s['explicitSearch0']=(R/'search0.log').read_text();s['wholeGameSafetyCertified']=False
s['sourceFenceNegativeControls']=s['statuses'].get('SOURCE_MAP_EXECUTION_FENCE',0);s['publicChangeControls']=s['statuses'].get('CONTROL_PUBLIC_CHANGE_DETECTED',0)
rows=[json.loads(l) for l in (R/'diagnostic/nodes.jsonl').read_text().splitlines()]
caps=[x for x in rows if x['kind']=='branch' and x['result']['status']=='SOURCE_BOUNDARY_CAPTURE'];s['endpointCountsWorld0']={}
for x in caps:
 if x['world']==0:
  q=x['result']['snapshot'];key=q['type']+('_forced' if q['forced'] else '_legacy');s['endpointCountsWorld0'][key]=s['endpointCountsWorld0'].get(key,0)+1
s['gameReportedErrorsInCaptures']=sum(x['result']['gameError'] is not None or x['result']['gameLoggedException'] is not None for x in caps)
s['minimumMapArrayValidation']='All95 compared with exact visible action records plus public map graph SHA256 and encoded public-array SHA256 across three worlds; controls separately perturb Gold/map and poison actual hidden objects.'
(R/'final_summary.json').write_text(json.dumps(s,indent=2))
patch=[]
for name in ['RunDriver','StratSearch','VisibleBoundaryDiagnostics']:
 f=P/f'sim/Engine/{name}.cs';b=R/(name+'.before.cs');before=b.read_text().splitlines(True) if b.exists() else []
 patch.extend(difflib.unified_diff(before,f.read_text().splitlines(True),fromfile=f'a/sim/Engine/{name}.cs' if b.exists() else '/dev/null',tofile=f'b/sim/Engine/{name}.cs'))
for name in ['run.sh','summarize.py','finalize.py']:
 f=R/name;patch.extend(difflib.unified_diff([],f.read_text().splitlines(True),fromfile='/dev/null',tofile='b/eval/stratsearch/visible_counterfactual/stage2/'+name))
(R/'visible_boundary.stage2.patch').write_text(''.join(patch));(R/'source_final').mkdir(exist_ok=True)
for name in ['RunDriver','StratSearch','VisibleBoundaryDiagnostics']:shutil.copy2(P/f'sim/Engine/{name}.cs',R/'source_final'/(name+'.cs'))
if not (R/'README.checkpoint.md').exists():shutil.copy2(R/'README.md',R/'README.checkpoint.md')
locations={}
for file,terms in [('sim/Engine/RunDriver.cs',['DiagnosticDecisionBoundary','DiagnosticBeforeExecute','if (forced) return 0']),('sim/Engine/VisibleBoundaryDiagnostics.cs',['Snapshot(','PoisonRng','MutateHidden','Controls()','SOURCE_MAP_EXECUTION_FENCE','FirstChanceException']),('shared/Encoding/StateEncoder.cs',['EncodePileMultiset','EncodeBosses']),('shared/Inference/PolicyNet.cs',['public Output Forward','// ---- values'])]:
 lines=(P/file).read_text().splitlines();locations[file]=[dict(line=i+1,text=l.strip()) for i,l in enumerate(lines) if any(t in l for t in terms)]
(R/'code_locations.json').write_text(json.dumps(locations,indent=2))
forced=next(x for x in s['distribution'] if x['type']=='Map' and x['forced']);normal=next(x for x in s['distribution'] if x['type']=='Map' and not x['forced']);neighbor=s['neighborSummary']
text=f'''# 显式公开决策边界：Stage2实测与收束

开始2026-11-16 22:54香港时间，完成{metadata['finishedHkt']}。本地机器3690836d-d95c-4f14-8b1f-340662a322ea、原checkout，不clone/push/上传游戏或模型。所有旧报告与备份保留。**没有训练、线上反事实行动采用或胜率pilot；原多房间stratplay继续禁用。**

## 结论

源码挂点解决了“只有一个Map行动便自动越过”的具体问题：固定95个候选从上一阶段22个可到普通策略回调，提高到95个均能在真实已构建决策处停下，73个正是新增的单选Map边界。**这是新增诊断分布，不冒称旧policy回调。** 相比继续扩展Harmony拦截，此接口清楚、可测，值得保留作数据/诊断基础。

但这不是任意新牌/遗物/被动上的线上搜索安全证书。源代码截断只保证截断以后不推进；截断以前是否读了未覆盖的缓存隐藏量仍需有限入口证明。当前证据严格支持这批实测路径，不可把私有hash不变/有限扰动直接变成线上选动作的资格规则。因此不启动胜率pilot，也不继续扩大成全游戏guard工程；下一步建议公开观测动作critic的离线标签合同验证，详见TRAINING_DESIGN.md。

## 实现（默认路径不变）

- RunDriver新增DiagnosticDecisionBoundary（默认null）：在真实DecisionBuilder已经构建Decision与Enc.B后、单选return0/旧Policy之前，同步调用只读诊断观察器。子分支写出后退出，绝不继续执行该Map行动。不是可恢复任意async栈的存档。
- DiagnosticBeforeExecute（默认null）在可控顶层Execute入口，加子分支Map执行源代码栅栏；故意绕过一次观察器的负控制确实被栅栏拦下，没进入房间。
- VisibleBoundaryDiagnostics新增诊断模式；真实执行已知奖励选择、休息/升级、商店购牌/删牌，二段提示从同一根重放全部合法选项（上限32，保持Skip/控制动作，不按概率过滤）。始终返回父策略原greedy。
- 值头只接收深拷贝的真实公开token/action数组和冻结权重。285个捕获点中，数组副本推理与原enc.B的PWin/VReturn逐项相等，失败0；模型推理不持有游戏对象。源码位置见code_locations.json。
- 本模式不安装任何新的Harmony安全补丁，不需要JitNoInline/JitMinOpts；原模拟器已有UI-null-safe桥接照旧。构建成功（5个既有warning、0error）。

## 固定实验及覆盖

两条既有诊断seed AX67DW3X0K、WLHSV4VHNZ，Ironclad公开bin、A10，非独立holdout。reserved递归精确字符串/键校验交集={overlap}；SHA256见metadata.json。第一轮源边界结果保留initial_*；第二轮仅加强地图/数组校验和负控制、邻近值追踪，没有改seed、候选、评分或父策略。

| 类型 | 节点 | 具体候选 | 原始隐藏状态捕获 | 改隐藏seed/队列匹配 | 毒化隐藏对象仍匹配 |
|---|---:|---:|---:|---:|---:|
'''
for kind,c in s['coverage'].items():text+=f"| {kind} | {c['nodes']} | {c['candidates']} | {c['baselineCaptures']} | {c['invariant01']} | {c['poisonMatch']} |\n"
text+=f'''
共8节点、95候选、每候选3个隐藏世界，285次捕获；另有3个二段选择探针、3个源栅栏/公开变化控制，共291fork。最终跑程1.526分钟；0hung、0child/engine error，8次父进程检查不变。源码边界模式与旧基线1016条完整观察/动作记录相等；显式search0另测两seed仍F39/449步、F43/636步，err=-，searched/changed/forks/hung/child_err全0。两父轨迹均死亡不构成反事实策略胜率比较。

### 隐藏/公开控制不是只打乱后看hash

1. 世界0保留实际状态；世界1重设Run/Player耦合RNG（保留捕获别名语义）并打乱未来事件/遭遇/遗物队列；世界2更换种子后将真实RNG生成器与队列/遗物袋容器毒化为null。世界2故意不是合法未来分布，仅用于使实际隐藏访问失败，不能称为后验采样。
2. 人工小对象负控制：毒化前Rng.NextInt与非空RoomSet.NextNormalEncounter正常；毒化后都实际抛异常。不是方法补丁注册计数，无泛型/内联截获依赖。
3. 子分支设置FirstChanceException拒绝，防止毒化异常被游戏catch后伪装成功；本批捕获前没有触发该拒绝。已知Run/Player/队列/遗物袋和Chaotic计数在世界0/1捕获前后均不变，变化0。
4. 精确比较当前合法动作列表、公开编码SHA256、当前地图公开节点类型/边SHA256、牌组编码和PWin/VReturn；95组三世界全部匹配。另两控制故意改公开金币/地图节点，均被公共状态核查发现。既有当前奖励、商店和公开boss保留。
5. 父进程私有hash只作不变性诊断，绝不作为模型输入或候选收益；原始seed不进入值头。不能据此声称所有未扰动的私有缓存都被覆盖。

## 价值头可读deck，但质量/分布尚未验证

95个候选的具体PWin范围/牌组与公开编码差异见node_value_ranges.csv/json、branches.csv。例：首个选牌后预测6.32%–9.04%；第一个升级选择后4.28%–5.09%。这些是**模型预测，不是实测通关率**。4/8节点的最高预测选择与原greedy根选择不同，但没有采用，也没有反事实终局标签来判定哪边正确。

Deck签名包含序列，不能把不同序列hash当作不同语义构筑。编码按牌组多重集合并重复基础牌，因此某些不同牌实例升级会得到相同公开编码/分数；本阶段没有以此声称引擎层完全等价或贸然去重。

新增单选Map在两条完整父轨迹有{forced['count']}个，原普通Map策略点{normal['count']}个；平均预测PWin分别{forced['meanPWin']*100:.3f}% / {normal['meanPWin']*100:.3f}%，平均token数{forced['meanTokens']:.2f} / {normal['meanTokens']:.2f}，行动数1 / 2–3。63个新增Map与真正邻近旧Policy（含战斗）的比较：平均比前一点{neighbor['meanDeltaPrevious']*100:+.3f}个百分点、比后一点{neighbor['meanDeltaNext']*100:+.3f}个百分点；逐点差异范围见summary.json。状态、房间信息、行动效果和决策上下文本来不同，**不能把均值相近当作已校准、差值当错误，或把63个相关状态当63个独立样本**。

旧RunDriver通常不在单选非战斗点推理，故新增边界是明确的输入分布扩展。公开bin是否训练过这些具体状态无法证明；没有用人为修改deck或伪造Decision掩盖这个问题。仅证明值函数现在能从真实公开数组稳定给分，不证明排序提高胜率。

## 有限源码审计与尚未闭合的资格范围

实际涉及7种遗物：BurningBlood、GoldenPearl、WhiteStar、BagOfMarbles、PaelsTooth、MoltenEgg、LeadPaperweight，源码override清单保存在observed_relic_audit.json。CardReward源码路径为已展示的卡→CardPileCmd.Add；Add的默认Bottom与Random分支不同，后者会消费Shuffle RNG。删除路径有BeforeCardRemoved；入牌有ShouldAddToDeck/ModifyCardBeingAddedToDeck/AfterCardChangedPiles；升级既执行OnUpgrade、重算可见数值，也会Invoke Upgraded订阅者。不能只读一个OnUpgrade函数便为全部被动发证。

本批事件房未作根节点，也没沿分支进入下一房间。仍未证明任意未来卡牌/附魔/affliction、事件订阅者、未列入毒化的缓存、直接私有惰性RNG或闭包状态都受控。源执行栅栏也不是封闭程序集全部自动推进路径的全局监视器。**有限检验通过不等于全游戏证明，线上采用需要公开资格条件，不能靠读取原始隐藏状态来决定是否使用某动作。**

## 复现与文件

在/home/shi/project/sts2ai，source eval/stratsearch/env.sh后：

```bash
# 原始及增强的精确参数相同；输出目录已完成，复现必须使用新目录。
"$DN" "$SIM" stratplay --visible-boundary 1 --boundary-out NEW_DIR --model "$M" --seeds AX67DW3X0K,WLHSV4VHNZ --quiet
# 显式默认路径回归：
"$DN" "$SIM" stratplay --search 0 --model "$M" --ascension 10 --character Ironclad --seeds AX67DW3X0K,WLHSV4VHNZ --seed-protocol canonical --quiet
```

run.sh保留实际有限驱动：360秒外部硬限、每fork5秒、1父+1子并发，自动summary.json/SUMMARY_DONE/DRIVER_DONE。原PID442与增强PID518均已完成；最终进程快照见final_processes.json。曾并行做search0时仅多1个父进程，远低于以前负载。无训练/GPU/新胜率长跑。

源码：RunDriver.cs两处null默认挂点；StratSearch.cs仅新诊断flag分派；VisibleBoundaryDiagnostics.cs新增。补丁visible_boundary.stage2.patch，最终源码source_final，编译备份sim/bin/Release/net9.0.before_visible_boundary；旧阶段文件未删除。模型与游戏文件始终留在本机。

## 下一步决策

保留这个清楚的源边界接口用于合法观察与数据采集；不扩展为另一个全游戏私有状态oracle，不凭95个局部通过就恢复有漏洞搜索。建议按TRAINING_DESIGN.md先做两seed**离线标签合同/吞吐**验证：公开当前观察+候选动作作为输入、真实分支终局仅作为离线标签，训练/验证按原始seed整组隔离，在线只运行公开输入Q头、不查询当前seed未来。这是具体的数据/模型研究路线，而非原样续训。本阶段未启动训练、批量数据或性能pilot，未保证A10达到50%。
'''
(R/'README.md').write_text(text)
(R/'FINAL_DONE').write_text(json.dumps(dict(finishedHkt=metadata['finishedHkt'],sourceBoundaryCasesPassed=95,wholeGameCertificate=False,changed=0,training=False),indent=2))
print(json.dumps(dict(finishedHkt=metadata['finishedHkt'],coverage=s['coverage'],endpointCounts=s['endpointCountsWorld0'],gameErrors=s['gameReportedErrorsInCaptures'],patchBytes=(R/'visible_boundary.stage2.patch').stat().st_size,reservedIntersection=overlap),indent=2))
