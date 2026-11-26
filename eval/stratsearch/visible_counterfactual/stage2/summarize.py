#!/usr/bin/env python3
from pathlib import Path
import json,collections,statistics,csv
R=Path(__file__).resolve().parent;D=R/'diagnostic';rows=[json.loads(l) for l in (D/'nodes.jsonl').read_text().splitlines()] if (D/'nodes.jsonl').exists() else []
nodes={x['node']:x for x in rows if x['kind']=='node'};bs=[x for x in rows if x['kind']=='branch'];groups=collections.defaultdict(dict)
for x in bs:groups[(x['node'],x['action'],x['secondary'])][x['world']]=x['result']
byType={};invariance=[];flat=[]
for (n,a,b),g in groups.items():
 captures={w:x for w,x in g.items() if x['status']=='SOURCE_BOUNDARY_CAPTURE'}
 def same(x,y):
  keys=['observation','publicEncodingSha256','mapSha256','type','forced','PWin','VReturn','deck','gold','hp','actions']
  return all(x['snapshot'][k]==y['snapshot'][k] for k in keys)
 invariant01=0 in captures and 1 in captures and same(captures[0],captures[1]);poisonMatch=invariant01 and 2 in captures and same(captures[0],captures[2])
 unchanged01=all(captures[w]['hiddenUnchanged'] is True for w in [0,1] if w in captures)
 if 0 in g and g[0]['status']!='NEED_SECONDARY':invariance.append(dict(node=n,action=a,secondary=b,captureWorlds=sorted(captures),invariant01=invariant01,poisonMatch=poisonMatch,knownHiddenUnchanged01=unchanged01))
 for w,result in g.items():
  snap=result.get('snapshot',{});flat.append(dict(node=n,rootType=nodes[n]['type'],rootAction=a,rootLabel=nodes[n]['actions'][a]['Label'],secondary=b,world=w,status=result['status'],endpoint=snap.get('type'),forced=snap.get('forced'),PWin=snap.get('PWin'),VReturn=snap.get('VReturn'),observation=snap.get('observation'),deck=snap.get('deck'),deckChanged=snap.get('deckChanged'),roundTrip=snap.get('publicArrayRoundTripEqual'),knownHiddenUnchanged=result.get('hiddenUnchanged'),exception=result.get('exception'),message=result.get('message')))
for kind in ['CardReward','Rest','CardSelect','Shop']:
 iv=[x for x in invariance if nodes[x['node']]['type']==kind]
 byType[kind]=dict(nodes=sum(n['type']==kind for n in nodes.values()),candidates=len(iv),baselineCaptures=sum(0 in x['captureWorlds'] for x in iv),invariant01=sum(x['invariant01'] for x in iv),poisonMatch=sum(x['poisonMatch'] for x in iv),unchangedAndPoisonMatch=sum(x['poisonMatch'] and x['knownHiddenUnchanged01'] for x in iv))
if flat:
 with (R/'branches.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
parent=[json.loads(l) for l in (D/'parent_boundaries.jsonl').read_text().splitlines()] if (D/'parent_boundaries.jsonl').exists() else []
distributions=[]
for (typ,forced),rr in __import__('itertools').groupby(sorted(parent,key=lambda x:(x['snapshot']['type'],x['snapshot']['forced'])),key=lambda x:(x['snapshot']['type'],x['snapshot']['forced'])):
 ss=[x['snapshot'] for x in rr];ps=[x['PWin'] for x in ss];distributions.append(dict(type=typ,forced=forced,count=len(ss),meanPWin=statistics.mean(ps),minPWin=min(ps),maxPWin=max(ps),meanTokens=statistics.mean(x['numTokens'] for x in ss),actionCounts=sorted({x['numActions'] for x in ss})))
regression=[]
for seed in ['AX67DW3X0K','WLHSV4VHNZ']:
 p=D/(seed+'.actions.jsonl');base=R.parents[1]/'sampling_fix/stage3/ledger_off'/seed/'actions.jsonl'
 if p.exists():
  aa=[json.loads(l) for l in p.read_text().splitlines()];bb=[json.loads(l) for l in base.read_text().splitlines()];regression.append(dict(seed=seed,actions=len(aa),expected=len(bb),equal=aa==bb))
audits=[x for x in rows if x['kind']=='parent_audit'];caps=[x for x in bs if x['result']['status']=='SOURCE_BOUNDARY_CAPTURE']
out=dict(status='EXPLICIT_PUBLIC_BOUNDARIES_TESTED_NOT_WHOLE_GAME_PROOF',driver=json.loads((D/'DONE').read_text()) if (D/'DONE').exists() else None,controls=json.loads((D/'controls.json').read_text()) if (D/'controls.json').exists() else None,coverage=byType,statuses=dict(collections.Counter(x['result']['status'] for x in bs)),parentAudits=len(audits),parentFailures=sum(not x['unchanged'] for x in audits),snapshotRoundTripFailures=sum(not x['result']['snapshot']['publicArrayRoundTripEqual'] for x in caps),capturedKnownHiddenChanged=sum(x['result']['hiddenUnchanged'] is False for x in caps),invariance=invariance,distribution=distributions,regression=regression,exceptions=dict(collections.Counter((x['result'].get('exception','')+':'+x['result'].get('message','')) for x in bs if x['result']['status']=='REJECT_FIRST_CHANCE_EXCEPTION')))
standard=[json.loads(l) for l in (D/'standard_values.jsonl').read_text().splitlines()] if (D/'standard_values.jsonl').exists() else []
neighbors=[]
# Match nearest actual legacy policy callbacks, including combat; source step counters reset per run.
seedIndex=0;lastStep=-1
for x in parent:
 if x['step']<lastStep:seedIndex+=1
 lastStep=x['step'];ss=x['snapshot']
 if ss['type']!='Map' or not ss['forced']:continue
 seed=['AX67DW3X0K','WLHSV4VHNZ'][min(seedIndex,1)];sameSeed=[q for q in standard if q['seed']==seed]
 prev=max((q for q in sameSeed if q['step']<x['step']),key=lambda q:q['step'],default=None)
 nxt=min((q for q in sameSeed if q['step']>x['step']),key=lambda q:q['step'],default=None)
 neighbors.append(dict(seed=seed,step=x['step'],forcedPWin=ss['PWin'],previous=prev,next=nxt,deltaPrevious=None if prev is None else ss['PWin']-prev['PWin'],deltaNext=None if nxt is None else ss['PWin']-nxt['PWin']))
out['neighborComparisons']=neighbors
out['neighborSummary']=dict(forcedMaps=len(neighbors),meanDeltaPrevious=statistics.mean(x['deltaPrevious'] for x in neighbors if x['deltaPrevious'] is not None),meanDeltaNext=statistics.mean(x['deltaNext'] for x in neighbors if x['deltaNext'] is not None),caveat='Different public states and decision contexts; NOT calibration or causal distribution-shift measurement')
(R/'summary.json').write_text(json.dumps(out,indent=2));(R/'SUMMARY_DONE').write_text(json.dumps({k:v for k,v in out.items() if k!='invariance'},indent=2));print(json.dumps({k:v for k,v in out.items() if k!='invariance'},indent=2))
