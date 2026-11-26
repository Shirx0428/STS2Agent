#!/usr/bin/env python3
import json,sys,collections,csv
from pathlib import Path
root=Path(sys.argv[1]);rows=[]
for f in sorted(root.glob('node*_j*_c*.json')):
 o=json.loads(f.read_text());p=o.get('probe',{});a=p.get('afterAliases',{});b=p.get('beforeAliases',{})
 es=p.get('encounters',[])
 rows.append(dict(file=f.name,node=p.get('node'),j=p.get('j'),c=p.get('c'),
  visible=p.get('visibleUnchanged'),aliases=all(a.get(k) for k in ['card','potion','unknown']),
  coupling=a.get('officialPlayerSeedCoupling'),oddsSame=all(a.get(k)==b.get(k) for k in ['odds','runOdds']),
  hidden=p.get('hiddenHash'),legal=bool(es) and all(x.get('legal') and x.get('historyPreserved') for x in es),
  suffixChanges=sum(x['oldSuffix']!=x['newSuffix'] for x in es),
  combats=o.get('combatsAfterProbe',0),crossedAct=o.get('crossedAct',False),floor=o.get('floor'),
  error=o.get('error'),action=p.get('label')))
groups=collections.defaultdict(list)
for r in rows:groups[(r['node'],r['j'])].append(r)
crn=[dict(node=n,j=j,n=len(v),same=len({r['hidden'] for r in v})==1) for (n,j),v in groups.items()]
parent=[json.loads(f.read_text()) for f in sorted(root.glob('node*_parent.json'))]
summary=dict(status='COMPONENT_TESTS_ONLY_FULL_SAMPLER_NOT_PASSED',completed=len(rows),nodes=len(parent),
 visibleUnchanged=sum(r['visible'] is True for r in rows),aliasPass=sum(r['aliases'] for r in rows),
 officialSeedCoupling=sum(r['coupling'] is True for r in rows),oddsPreserved=sum(r['oddsSame'] for r in rows),
 legalHistoryPass=sum(r['legal'] for r in rows),crossedAct=sum(r['crossedAct'] for r in rows),
 multiCombat=sum(r['combats']>=2 for r in rows),engineErrors=sum(r['error'] is not None for r in rows),
 parentUnchanged=all(p['parentUnchanged'] for p in parent),crn=crn,
 perNodeDistinctKeys={str(n):len({r['hidden'] for r in rows if r['node']==n and r['c']==0}) for n in {r['node'] for r in rows}},rows=rows)
(root/'summary.json').write_text(json.dumps(summary,indent=2))
if rows:
 with (root/'probes.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))
