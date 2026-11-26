from pathlib import Path
import json,hashlib,datetime,statistics,collections,re
D=Path(__file__).resolve().parent;R=D.parents[2];P=R/'eval/stratsearch/critic_paired/expansion64';rr=json.loads((P/'root_records.json').read_text());bb=json.loads((P/'branch_labels.json').read_text());out=[]
for r in rr:
 reached='M' in r
 if reached:
  labels={b['action']:b for b in bb if b['run_id']==r['run_id']};assert len(labels)==r['M'] and all(x['valid'] for x in labels.values());ys=[b['win'] for b in labels.values()];g=labels[r['greedy_action']]['win'];best=max(ys);allw=all(ys);mixed=0<sum(ys)<len(ys);floor=r['root_floor'];ref=json.loads((P/'runs'/r['run_id']/'reference_greedy_old/terminal.label.json').read_text());assert ref['label_mask'] and ref['y_win']==g
 else:
  ref=json.loads((P/'runs'/r['run_id']/'probe/terminal.label.json').read_text());assert ref['label_mask'];g=best=ref['y_win'];ys=[];allw=mixed=False;floor=None
 out.append(dict(run_id=r['run_id'],K=r['K'],K_stage='early1-4' if r['K']<=4 else 'middle5-8' if r['K']<=8 else 'late9-12',split=r['split'],reached=reached,root_floor=floor,floor_band='unreached' if floor is None else '1-17' if floor<=17 else '18-34' if floor<=34 else '35+',greedy_win=g,privileged_best_win=best,all_candidates_win=bool(allw),mixed_candidates=bool(mixed),branch_win_labels=ys))
def group(rows):return dict(worlds=len(rows),reached=sum(r['reached'] for r in rows),greedy_wins=sum(r['greedy_win'] for r in rows),privileged_best_wins=sum(r['privileged_best_win'] for r in rows),rescuable_greedy_losses=sum(not r['greedy_win'] and r['privileged_best_win'] for r in rows),all_win_reached=sum(r['all_candidates_win'] for r in rows),mixed_reached=sum(r['mixed_candidates'] for r in rows),all_lose_reached=sum(r['reached'] and not r['privileged_best_win'] for r in rows))
S=dict(hkt=datetime.datetime.now().astimezone().isoformat(),all64=group(out),conditional_reached=group([r for r in out if r['reached']]),unreached=group([r for r in out if not r['reached']]),by_K_stage={k:group([r for r in out if r['K_stage']==k]) for k in sorted({r['K_stage'] for r in out})},by_K={str(k):group([r for r in out if r['K']==k]) for k in range(1,13)},by_floor_band={k:group([r for r in out if r['floor_band']==k]) for k in sorted({r['floor_band'] for r in out})},by_greedy={str(k):group([r for r in out if r['greedy_win']==k]) for k in [0,1]},rows=out,interpretation='privileged hindsight maximum over legal actions at ONE prefixed reached CardReward node, then frozen greedy; fixed-world label not expected Q, not legal policy winrate or global game upper bound. Unreached worlds have no intervention and retain actual greedy outcome.',source_hashes={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in ['root_records.json','branch_labels.json','manifest.json']})
(D/'existing_oracle.json').write_text(json.dumps(S,indent=2));print('ORACLE',json.dumps({k:v for k,v in S.items() if k not in ['rows','source_hashes','interpretation','by_K','by_floor_band']},indent=2))
# Saved PPO evaluation has aggregate category stats but no aligned per-decision trajectory/actions.
E=R/'eval/stratsearch/credit_assignment/training_ablation/evaluation';stats=[];summ=json.loads((E/'summary.json').read_text())
for i in range(32):
 for arm in ['official','control','higher']:
  text=(E/f'{i:02d}'/(arm+'.stdout.log')).read_text();s={}
  for line in text.splitlines():
   if line.startswith('stats '):
    for token in line[6:].split():
     if '=' in token:
      k,v=token.rsplit('=',1)
      try:s[k]=float(v)
      except ValueError:pass
  row=json.loads((E/f'{i:02d}'/(arm+'.json')).read_text());stats.append(dict(index=i,arm=arm,won=row['won'],floor=row['floor'],stats=s))
keys=['cardreward.take','cardreward.skip','rest.HEAL','rest.SMITH','shop.Buy','shop.RemoveCardService','shop.Proceed','potion.combat','map.Elite','map.RestSite','end.deck','end.gold']
A={}
for arm in ['official','control','higher']:
 ss=[r['stats'] for r in stats if r['arm']==arm];avg={k:sum(s.get(k,0) for s in ss)/32 for k in keys};take=sum(s.get('cardreward.take',0) for s in ss);skip=sum(s.get('cardreward.skip',0) for s in ss);heal=sum(s.get('rest.HEAL',0) for s in ss);smith=sum(s.get('rest.SMITH',0) for s in ss);avg.update(cardreward_skip_per_opportunity=skip/(take+skip) if take+skip else None,rest_smith_per_recorded_choice=smith/(heal+smith) if heal+smith else None);A[arm]=avg
pairdiff={}
for arm in ['control','higher']:
 dd={}
 for k in keys:
  vals=[next(r for r in stats if r['index']==i and r['arm']==arm)['stats'].get(k,0)-next(r for r in stats if r['index']==i and r['arm']=='official')['stats'].get(k,0) for i in range(32)];dd[k]=dict(mean_difference=sum(vals)/32,positive=sum(v>0 for v in vals),negative=sum(v<0 for v in vals),zero=sum(v==0 for v in vals))
 pairdiff[arm]=dd
Dg=dict(hkt=datetime.datetime.now().astimezone().isoformat(),win_table=summ['table'],pair_tests=summ['pairs'],aggregate_stats_by_arm=A,paired_count_drift_vs_official=pairdiff,per_decision_aligned_trace_available=False,limitations=['only saved per-run aggregate action counters, not matched observations/first divergence','different survival/floors/routes alter opportunities; counts/ratios are descriptive, not causal degradation mechanism','32 paired seeds small; no reliable improvement or established statistical decline','no extra game runs performed for this audit'])
(D/'ppo_drift.json').write_text(json.dumps(Dg,indent=2));print('PPO DESCRIPTIVE',json.dumps(A,indent=2))
