from pathlib import Path
import json,re,csv,math,collections
root=Path(__file__).resolve().parent; rows=[]; sample_rows=[]
for case in json.loads((root/'cases.json').read_text()):
 p=root/case['id']
 if not (p/'node.json').exists():continue
 node=json.loads((p/'node.json').read_text()); groups=collections.defaultdict(dict)
 for f in p.glob('sample_c*_j*.json'):
  c,j=map(int,re.search(r'c(\d+)_j(\d+)',f.name).groups()); d=json.loads(f.read_text())
  if d['terminal']['error'] or d['terminal']['stalemate'] or d['terminal']['noop']:continue
  groups[c][j]=d
  sample_rows.append(dict(case=case['id'],c=c,j=j,short=d['shortEnd']['score'],short_type=d['shortEnd']['dtype'],
    short_incombat=d['shortEnd']['inCombat'],act_survive=int(d['actEnd']['why']=='act_survived' or d['terminal']['won']),
    won=int(d['terminal']['won']),floor=d['terminal']['floor'],hp=d['terminal']['hp'],maxhp=d['terminal']['maxhp']))
 for c,g in sorted(groups.items()):
  js=sorted(set(g)&set(groups[0])); n=len(js)
  dif=[g[j]['shortEnd']['score']-groups[0][j]['shortEnd']['score'] for j in js]
  m=sum(dif)/n; se=math.sqrt(sum((v-m)**2 for v in dif)/(n-1)/n) if n>1 else None
  idx=node['selected'][c]; label=node['actions'][idx]['Label']
  ds=[g[j] for j in js]
  r=dict(case=case['id'],candidate=c,label=label,n_common=n,short_mean=sum(d['shortEnd']['score'] for d in ds)/n,
    paired_diff=m,paired_se=se,act_survived=sum(d['actEnd']['why']=='act_survived' or d['terminal']['won'] for d in ds),
    terminal_wins=sum(d['terminal']['won'] for d in ds),mean_floor=sum(d['terminal']['floor'] for d in ds)/n,
    mean_terminal_hp=sum(d['terminal']['hp'] for d in ds)/n,
    short_endpoints=dict(collections.Counter(str(d['shortEnd']['dtype'])+':'+str(d['shortEnd']['inCombat']) for d in ds)),
    valid_for_no_hidden_future=False)
  rows.append(r)
(root/'summary.json').write_text(json.dumps(dict(status='STOPPED_IMPLEMENTATION_BUG',planned_nodes=6,collected_nodes=1,valid_nodes=0,results=rows),indent=2))
for name,data in [('conditional_node_results.csv',rows),('conditional_samples.csv',sample_rows)]:
 with (root/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
print(json.dumps(rows,indent=2))
coverage=[]
for p in root.glob('coverage_*.jsonl'):
 for l in p.read_text().splitlines():
  r=json.loads(l); stack=r.get('stack') or ''
  if r['type']=='CardSelect' and 'FromDeckForUpgrade' in stack:
   print('UPGRADE',p.name,r['floor'],r['greedy'],r['topP'],r['top'])
  coverage.append(r)
(root/'coverage_summary.json').write_text(json.dumps(dict(
 reward_nodes=sum(r['type']=='CardReward' for r in coverage),
 reward_confidence_skips=sum(r['type']=='CardReward' and r['confidenceSkip'] for r in coverage),
 rest_nodes=sum(r['type']=='Rest' for r in coverage),
 rest_confidence_skips=sum(r['type']=='Rest' and r['confidenceSkip'] for r in coverage),
 shop_nodes=sum(r['type']=='Shop' for r in coverage),
 shop_confidence_skips=sum(r['type']=='Shop' and r['confidenceSkip'] for r in coverage),
 upgrades=[dict(seed=r['seed'],floor=r['floor'],greedy=r['greedy'],p=r['topP'],confidenceSkip=r['confidenceSkip']) for r in coverage if 'FromDeckForUpgrade' in (r.get('stack') or '')],
 removal_offers=[dict(seed=r['seed'],floor=r['floor'],p=a['p'],in_top=a['i'] in r['top']) for r in coverage if r['type']=='Shop' for a in r['actions'] if 'removal' in a['Label'].lower()]
),indent=2))
