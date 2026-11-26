#!/usr/bin/env python3
from pathlib import Path
import json,csv,hashlib,difflib,datetime,collections,shutil
R=Path(__file__).resolve().parent;P=R.parents[2]
load=lambda f:json.loads(f.read_text());s=load(R/'summary.json');rows=[json.loads(l) for l in (R/'diagnostic/nodes.jsonl').read_text().splitlines()]
nodes={x['node']:x for x in rows if x['kind']=='node'};branches=[x for x in rows if x['kind']=='branch'];secondary={}
for x in branches:
 if x['result']['status']=='NEED_SECONDARY':secondary[(x['node'],x['action'])]=x['result']['labels']
flat=[]
for x in branches:
 n=nodes[x['node']];r=x['result'];sec=secondary.get((x['node'],x['action']),[]);b=x['secondary']
 flat.append(dict(seed=n['seed'],node=x['node'],floor=n['floor'],rootType=n['type'],rootAction=x['action'],rootLabel=n['actions'][x['action']]['Label'],secondary=b,secondaryLabel=sec[b] if 0<=b<len(sec) else '',world=x['world'],status=r['status'],nextType=r.get('type'),pwin=r.get('PWin'),vreturn=r.get('VReturn'),deckChanged=r.get('deckChanged'),deckHash=r.get('deck'),observation=r.get('observation'),reason=r.get('reason'),method=r.get('method'),seconds=x['seconds']))
if flat:
 with (R/'branches.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
canaries={p.stem:load(p) for p in (R/'diagnostic').glob('canary_*.json')}
reservedPath=P/'eval/records/reserved_seeds.json'
def strings(x):
 if isinstance(x,str):yield x.upper()
 elif isinstance(x,list):
  for y in x:yield from strings(y)
 elif isinstance(x,dict):
  for k,v in x.items():yield str(k).upper();yield from strings(v)
seeds=['AX67DW3X0K','WLHSV4VHNZ'];overlap=sorted(set(seeds)&set(strings(load(reservedPath))))
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
metadata=dict(finishedHkt=datetime.datetime.now().astimezone().isoformat(),startedHkt='2026-11-16T22:27:00+08:00',seeds=seeds,seedPurpose='pre-existing diagnostic trajectories, NOT independent validation',reservedIntersection=overlap,reservedCheck='recursive exact normalized key/string equality',reservedSha256=sha(reservedPath),modelSha256=sha(P/'weights/ironclad.bin'),searchEnabled=False,policyAdoption=False,trainingStarted=False,runtimeEnvironment=dict(COMPlus_JitNoInline='1',DOTNET_JitNoInline='1',COMPlus_JitMinOpts='1',DOTNET_JitMinOpts='1'),canaries=canaries)
(R/'metadata.json').write_text(json.dumps(metadata,indent=2))
s['metadata']=metadata;s['certification']='NOT_PASSED';s['canaries']=canaries;s['metamorphicSummary']=dict(pairs=len(s['metamorphicPairs']),bothScored=sum(x['bothProvisionalScored'] for x in s['metamorphicPairs']),scoredMismatch=sum(x['scoreAndEncodingEqual'] is False for x in s['metamorphicPairs']),statusMismatch=sum(not x['sameStatus'] for x in s['metamorphicPairs']))
s['scoredWorld0']=sum(x['status']=='PROVISIONAL_NORMAL_CALLBACK' and x['world']==0 for x in flat)
s['provisionalScoreWorld0WithDeckChange']=sum(x['status']=='PROVISIONAL_NORMAL_CALLBACK' and x['world']==0 and x['deckChanged'] for x in flat)
s['refusalMethods']=dict(collections.Counter(x['method'] for x in flat if x['status']=='REJECT_HIDDEN_OR_OPAQUE'))
s['scoredEndpointTypes']=dict(collections.Counter(x['nextType'] for x in flat if x['status']=='PROVISIONAL_NORMAL_CALLBACK' and x['world']==0))
perType={}
for kind in ['CardReward','Rest','CardSelect','Shop']:
 concrete=[x for x in flat if x['world']==0 and x['rootType']==kind and x['status']!='NEED_SECONDARY']
 perType[kind]=dict(nodes=sum(n['type']==kind for n in nodes.values()),concreteCandidates=len(concrete),provisionallyScored=sum(x['status']=='PROVISIONAL_NORMAL_CALLBACK' for x in concrete),refused=sum(x['status']!='PROVISIONAL_NORMAL_CALLBACK' for x in concrete))
s['coverageByType']=perType
removals=[x for x in flat if x['world']==0 and x['rootLabel'].startswith('card removal') and x['status']=='PROVISIONAL_NORMAL_CALLBACK']
s['removalSensitivity']=dict(candidates=len(removals),distinctDecks=len({x['deckHash'] for x in removals}),minPWin=min((x['pwin'] for x in removals),default=None),maxPWin=max((x['pwin'] for x in removals),default=None))
s['explicitSearch0Regression']=(R/'search0.log').read_text()
(R/'final_summary.json').write_text(json.dumps(s,indent=2))
patch=[]
for name in ['VisibleCounterfactual','StratSearch','FutureSampling','RunDriver']:
 f=P/f'sim/Engine/{name}.cs';before=R/(name+'.before.cs');a=before.read_text().splitlines(True) if before.exists() else []
 patch.extend(difflib.unified_diff(a,f.read_text().splitlines(True),fromfile=f'a/sim/Engine/{name}.cs' if before.exists() else '/dev/null',tofile=f'b/sim/Engine/{name}.cs'))
for name in ['summarize.py','finalize.py','run_diagnostic.sh']:
 f=R/name;patch.extend(difflib.unified_diff([],f.read_text().splitlines(True),fromfile='/dev/null',tofile='b/eval/stratsearch/visible_counterfactual/'+name))
(R/'visible_counterfactual.patch').write_text(''.join(patch));(R/'source_final').mkdir(exist_ok=True)
for name in ['VisibleCounterfactual','StratSearch','FutureSampling']:shutil.copy2(P/f'sim/Engine/{name}.cs',R/'source_final'/(name+'.cs'))
if not (R/'README.checkpoint.md').exists():shutil.copy2(R/'README.md',R/'README.checkpoint.md')
text=f'''# 可见状态反事实：可行性诊断，尚未获得完整安全认证

开始：2026-11-16 22:27 香港时间。完成：{metadata['finishedHkt']}。本地机器/checkout不变，游戏文件和模型没有上传或分发；旧报告、编译和源码备份保留。**多房间战略搜索仍禁用；所有父进程行动保持贪心；没有训练、胜率pilot或新的性能结论。**

## 结果

- 预定两条旧诊断轨迹（非独立holdout）：AX67DW3X0K、WLHSV4VHNZ，Ironclad公开bin，A10。与reserved文件递归精确字符串/键比较交集={overlap}，文件/模型校验和见metadata.json。
- 预定首遇节点配额：CardReward3、Rest2、Shop1、非战斗CardSelect2；仅已结束战斗房、休息点、当前可见商店，不进入事件上下文。实际节点{s['nodes']}，类型{s['nodeTypes']}。根行动先过滤范围再按策略greedy优先、原序枚举至32项；二段选择至32项；没有概率阈值/top-k筛选。范围内Skip/离开控制保留；未证明重复牌动作等价，故不冒险去重。
- 分支结果（含两世界及二段探针）：{s['statuses']}。**正式认证可用分支=0**；“PROVISIONAL”仅表示通过当前观测到的guard并到真实正常策略回调，不代表已证明公平。
- 世界0到真实回调的暂存评分分支{s['scoredWorld0']}，其中牌组hash变化{s['provisionalScoreWorld0WithDeckChange']}；终点类型{s['scoredEndpointTypes']}。分节点PWin范围、牌组/编码差异见scoreVariation及branches.csv，不能把其他可见金钱/库存/历史差异排除后宣称“只由deck导致”。
- 反事实两世界对照：{s['metamorphicSummary']}。这是压力测试而非所有隐藏状态的证明。主进程审计{s['parentAudits']}次，失败{s['parentAuditFailures']}。
- 最终driver：{s['driver']}。完整观察/动作回归：{s['regression']}。实际动作改变=0。

### 按真实候选统计（世界0；不把中间选择探针计作完成行动）

{s['coverageByType']}

删牌敏感性：{s['removalSensitivity']}。这些候选都扣100金币、回到同一Shop类型且HP相同；不同删除结果有不同PWin，重复基础牌给出相同编码/分数。仍包含公开历史的同步变化，非纯deck因果消融。

## 价值头究竟支持什么

真实游戏执行后才在RunDriver正常策略回调读取现有enc.B，再调用PolicyNet.Forward；没有手改deck、人工拼Decision或借未来房间作为评分点。中间的CardSelect只返回NEED_SECONDARY、记录公开合法行动，随后从相同根重放真实两段选择，直到下一真实回调。

源码证据：StateEncoder.cs:97–100在非战斗编码主牌组；309–322按牌ID/升级/附魔聚合DeckCard，剩余容量限制仍可能截断超大牌组。model.py:213–218将全体可见token注意力汇聚，234–240用同一summary计算价值头；PolicyNet.cs:273–277输出原始float PWin=sigmoid(v_win)，不做1..99量化。ppo.py:463对t_win训练BCE。**这证明接口/架构允许deck影响价值，不证明公开ironclad.bin在这些具体反事实状态训练过，也不证明排序已校准。**

## 实际发现的安全问题与修复

1. 首次烟测在休息/商店的公共快照失败：旧FutureSampling.Visible对空AbstractRoom.ModelId调用ToString。仅Combat/Event房间通常有该ID。修复为?.ModelId?.ToString，不改游戏规则。首次两条父轨迹错误完整保留attempt1_*，不计作成功回归。
2. **2744个Harmony补丁注册成功并不等于guard有效。** 第二次原始JIT环境下，直接Rng.NextInt负控制未被截获，正式停止、未进入轨迹（exit134，attempt2_*）。这是实测拦截缺口，与JIT/调用点内联一致；没有把它藏成普通拒绝或继续采分。
3. 从进程启动使用COMPlus/DOTNET_JitNoInline=1以及JitMinOpts=1组合后，原始RNG和预生成遭遇队列读取负控制均被拦截；正式诊断先重复这两个控制，不通过则停止。**没有分别证明哪个开关单独足够**；只报告已测试组合。其运行时间不能直接与旧优化环境比较。
4. 初始选牌的一个真实coverage限制：RunDriver.Ask在单选非战斗决策直接return0（RunDriver.cs:341），所以选牌后可能跳过只有一路的Map策略回调，自动进入下一房间。guard在UnknownMapPointOdds.Roll或RoomSet.get_NextNormalEncounter之前拒绝，绝不借真实隐藏未来走到下一个评分点。没有为提高覆盖率硬造“决策”。
5. 保护包括官方RNG/odds/RoomSet/EncounterSet/RelicGrabBag入口，IL扫描发现的隐藏/不透明字段读取，事件状态、未批准具体模型被动override；只明确批准StrikeIronclad/DefendIronclad/Bash的确定性OnUpgrade。其他牌升级或可见计数器也可能被保守拒绝，拒绝数不等同真实随机行动数。

## 为什么没有启动胜率pilot

guard补丁{s['guardPatched']}，失败{s['guardPatchFailures']}，尚跳过开放泛型{s['guardSkippedGeneric']}。完整公开/隐藏字段schema、所有缓存未来、全部调用点内联、直接System.Random/本地库路径未得到穷尽认证。两个负控制和有限压力世界不构成完整guard证明。因此**当前无任何反事实行动获准替换贪心**，不以“简单蒙版”冒充公平证书，不开无意义24局胜率跑。

两世界：原始隐藏状态与重新设定Run/Player耦合RNG、打乱事件/遭遇/遗物队列的压力状态，已见当前房间/奖励/商店及boss/map保持不变，并重编码公共状态检查。打乱不保证合法生成约束或历史前缀，故只用于发现依赖，不是后验采样；没被扰动的缓存隐藏状态仍可能漏检。主进程私有hash仅用于不变性核查，不作候选评分输入。

显式search0回归在原优化环境另外执行：两seed分别F39/449步、F43/636步，err=-，searched/changed/forks/hung/child_err全0，与旧基线相同。日志search0.log/search0.DONE。它不是新胜率样本。

## 运行/恢复

项目根目录source eval/stratsearch/env.sh后：

```bash
bash eval/stratsearch/visible_counterfactual/run_diagnostic.sh
# 已完成目录禁止覆盖；若需复现请先为输出指定全新目录，不重复启动现有PID。
# 实际核心命令（环境开关如上）：
"$DN" "$SIM" stratplay --visible-counterfactual 1 --visible-out NEW_DIR --model "$M" --seeds AX67DW3X0K,WLHSV4VHNZ --quiet
```

600秒模拟器硬上限、5秒fork上限，最多1父+1子，脚本自动summary.json/SUMMARY_DONE/DRIVER_DONE；没有GPU/训练负载。准确PID和时间见RUNNING/driver_status.txt；最终残留进程见final_processes.json。预诊断编译备份sim/bin/Release/net9.0.before_visible_counterfactual。源码变更：VisibleCounterfactual.cs新增；StratSearch.cs增加仅诊断flag分派；FutureSampling.cs空ID修复；RunDriver未修改。补丁visible_counterfactual.patch和source_final保留。

## 下一步（不再扩建整个未来oracle）

最值得下一步检验的是：在RunDriver已经真实构建、但因只有一个行动而跳过策略的Map等决策上，加只读诊断观察器，停在自动执行之前。不是手造deck/Decision，也不进入未来房间；但它扩展了原策略回调协议，不能冒称旧策略平时就在这些点推理。先严格区分“合法游戏观察”与“旧模型训练分布”，验证守卫与编码、旧PWin是否可用，仍不直接开胜率跑。源头的单选跳过覆盖问题比继续漫无边界补采样oracle更有针对性。

仅有的Shop暂存结果可以作为窄入口审计清单，不推广为全局可用；开放泛型/缓存隐藏字段缺口未解决前仍禁止线上采用。若价值头需要训练，理由应是为这些真实合法、先前未记录的决策边界采集公开观察与跨新seed终局标签，训练构筑/动作条件评价器；真实未来只作离线训练标签，绝不在线向当前seed决策回传，训练/调参/holdout严格分离。当前段没有训练。
'''
(R/'README.md').write_text(text);(R/'FINAL_DONE').write_text(json.dumps(dict(finishedHkt=metadata['finishedHkt'],certified=False,policyChanges=0),indent=2));print(json.dumps({k:s[k] for k in ['nodes','nodeTypes','statuses','scoredWorld0','provisionalScoreWorld0WithDeckChange','metamorphicSummary','refusalMethods','regression']},indent=2))
