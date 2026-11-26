#!/usr/bin/env python3
from pathlib import Path
import json,collections,itertools
R=Path(__file__).resolve().parent;D=R/'diagnostic'
rows=[json.loads(l) for l in (D/'nodes.jsonl').read_text().splitlines()] if (D/'nodes.jsonl').exists() else []
branches=[x for x in rows if x['kind']=='branch'];nodes=[x for x in rows if x['kind']=='node'];audits=[x for x in rows if x['kind']=='parent_audit'];counts=collections.Counter(x['result']['status'] for x in branches)
pairs=collections.defaultdict(dict)
for x in branches:pairs[(x['node'],x['action'],x['secondary'])][x['world']]=x['result']
invariance=[]
for key,pair in pairs.items():
 if len(pair)!=2:continue
 a,b=pair[0],pair[1];sameStatus=a['status']==b['status'];scored=a['status']==b['status']=='PROVISIONAL_NORMAL_CALLBACK'
 invariance.append(dict(node=key[0],action=key[1],secondary=key[2],sameStatus=sameStatus,bothProvisionalScored=scored,scoreAndEncodingEqual=(all(a[k]==b[k] for k in ['observation','deck','PWin','VReturn','type','gold','hp']) if scored else None)))
scored=[x for x in branches if x['world']==0 and x['result']['status']=='PROVISIONAL_NORMAL_CALLBACK'];byNode=collections.defaultdict(list)
for x in scored:byNode[x['node']].append(x)
scoreVariation=[]
for n,bs in byNode.items():
 scoreVariation.append(dict(node=n,scoredActions=len(bs),distinctDecks=len({x['result']['deck'] for x in bs}),distinctObservations=len({x['result']['observation'] for x in bs}),minPWin=min(x['result']['PWin'] for x in bs),maxPWin=max(x['result']['PWin'] for x in bs),nextTypes=sorted({x['result']['type'] for x in bs})))
manifest=json.loads((D/'guard_manifest.json').read_text()) if (D/'guard_manifest.json').exists() else {}
regress=[]
for seed in ['AX67DW3X0K','WLHSV4VHNZ']:
 p=D/(seed+'.actions.jsonl');base=R.parent/'sampling_fix/stage3/ledger_off'/seed/'actions.jsonl'
 if not p.exists():continue
 a=[json.loads(l) for l in p.read_text().splitlines()];b=[json.loads(l) for l in base.read_text().splitlines()];regress.append(dict(seed=seed,currentActions=len(a),baselineActions=len(b),fullTraceEqual=a==b))
summary=dict(status='FEASIBILITY_ONLY_NOT_CERTIFIED_NO_POLICY_CHANGES',driver=json.loads((D/'DONE').read_text()) if (D/'DONE').exists() else None,nodes=len(nodes),nodeTypes=dict(collections.Counter(x['type'] for x in nodes)),branches=len(branches),statuses=dict(counts),certifiedBranches=0,parentAudits=len(audits),parentAuditFailures=sum(not x['unchanged'] for x in audits),guardPatched=sum(x['status']=='PATCHED' for x in manifest.get('methods',[])),guardPatchFailures=sum(x['status']!='PATCHED' for x in manifest.get('methods',[])),guardSkippedGeneric=manifest.get('skippedGeneric'),metamorphicPairs=invariance,scoreVariation=scoreVariation,regression=regress,refusals=dict(collections.Counter(x['result'].get('reason',x['result']['status']) for x in branches if x['result']['status']!='PROVISIONAL_NORMAL_CALLBACK')))
(R/'summary.json').write_text(json.dumps(summary,indent=2));(R/'SUMMARY_DONE').write_text(json.dumps({k:v for k,v in summary.items() if k not in ['metamorphicPairs','scoreVariation']},indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='metamorphicPairs'},indent=2))
