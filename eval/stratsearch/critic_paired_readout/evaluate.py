from pathlib import Path
import json,hashlib,base64,itertools,datetime,math
import numpy as np
D=Path(__file__).resolve().parent;C=json.loads((D/'config.json').read_text());DM=json.loads((D/'data_manifest.json').read_text());F=json.loads((D/'MODEL_FROZEN.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,x):(D/n).write_text(json.dumps(x,indent=2))
assert not(D/'metrics.json').exists(),'No repeat validation/tuning';assert sha(D/'predictions.frozen.json')==F['predictions_sha256'];assert sha(D/'paired_ranker.npz')==F['model_sha256'];assert sha(D/'val_targets.sealed.json')==DM['val_targets_sha256']
# First and only held-out label read, after choices and model are already frozen.
YV=json.loads((D/'val_targets.sealed.json').read_text());YT=json.loads((D/'train_targets.json').read_text());pred=json.loads((D/'predictions.frozen.json').read_text());V=json.loads((D/'public_design.json').read_text());meta={r['run_id']:r for r in V};models=['new_ranker','greedy','official_probs','old_action_Q_descriptive'];metrics={};perroot=[]
for split,ys in [('train',YT),('validation',YV)]:
 rows=[r for r in pred if r['split']==split];M={};mix=np.asarray([len(set(ys[r['run_id']]))>1 for r in rows]);assert len(rows)==(42 if split=='train' else 14)
 for model in models:
  wins=[];hits=[];concord=[];mse=[]
  for r in rows:
   y=np.asarray(ys[r['run_id']],float);a=r['choices'][model];wins.append(y[a]);hits.append(y[a]==max(y));scores=r['scores'].get(model,r['scores']['official_probs']);tol=0 if model in ['greedy','official_probs'] else C['tie_tolerance'];cs=[];pairs=list(itertools.combinations(range(len(y)),2));res=[]
   for i,j in pairs:
    if y[i]!=y[j]:
     d=scores[i]-scores[j];cs.append(.5 if abs(d)<=tol else float((d>0)==(y[i]>y[j])))
    if model=='new_ranker':res.append(((scores[i]-scores[j])-(y[i]-y[j]))**2)
   if cs:concord.append(float(np.mean(cs)))
   if res:mse.append(float(np.mean(res)))
  ww=np.asarray(wins);hh=np.asarray(hits);M[model]=dict(roots=len(rows),selected_wins=int(ww.sum()),selected_fraction=float(ww.mean()),all_root_top_choice_matches_max=int(hh.sum()),all_root_top_choice_match_fraction=float(hh.mean()),warning='Equal-outcome roots trivially hit the maximum; all-root top-choice match is inflated, not informative ranking accuracy.',informative_roots=int(mix.sum()),informative_selected_wins=int(ww[mix].sum()),informative_top_choice_hits=int(hh[mix].sum()),informative_top_choice_fraction=float(hh[mix].mean()),root_macro_unequal_pair_concordance=float(np.mean(concord)),root_mean_pair_difference_MSE=float(np.mean(mse)) if mse else None)
  if split=='validation':M[model]['selected_outcomes_fixed_order']=ww.astype(int).tolist()
 metrics[split]=M
 if split=='validation':
  for r in rows:perroot.append(dict(run_id=r['run_id'],root_floor=r['root_floor'],candidate_wins=ys[r['run_id']],informative=len(set(ys[r['run_id']]))>1,choices=r['choices'],scores=r['scores'],selected_wins={k:ys[r['run_id']][r['choices'][k]] for k in models}))
rng=np.random.default_rng(C['bootstrap_seed']);ix=rng.integers(0,14,size=(C['bootstrap_replicates'],14));baseline=np.asarray(metrics['validation']['greedy']['selected_outcomes_fixed_order']);paired={}
for model in models:
 yy=np.asarray(metrics['validation'][model]['selected_outcomes_fixed_order']);delta=yy-baseline;dd=delta[ix].mean(1);ng=int(np.sum((yy==1)&(baseline==0)));gb=int(np.sum((yy==0)&(baseline==1)));n=ng+gb;p=min(1.,2*sum(math.comb(n,k) for k in range(min(ng,gb)+1))/2**n) if n else 1.
 paired[model]=dict(n_independent_roots=14,point=float(delta.mean()),paired_root_bootstrap95=np.quantile(dd,[.025,.975]).tolist(),only_model_won=ng,only_greedy_won=gb,exact_McNemar_p=p)
coverage={}
for split,ys in [('train',YT),('validation',YV)]:
 coverage[split]={}
 for lo,hi,name in [(1,16,'floor1to16'),(17,33,'floor17to33'),(34,999,'floor34plus')]:
  rs=[r for r in pred if r['split']==split and lo<=r['root_floor']<=hi];coverage[split][name]=dict(roots=len(rs),mixed_roots=sum(len(set(ys[r['run_id']]))>1 for r in rs),new_selected_wins=sum(ys[r['run_id']][r['choices']['new_ranker']] for r in rs),greedy_wins=sum(ys[r['run_id']][r['choices']['greedy']] for r in rs),any_candidate_wins=sum(max(ys[r['run_id']]) for r in rs))
sensitivity=json.loads((D/'loo_train_sensitivity.json').read_text());cv=json.loads((D/'cv.json').read_text());vv=np.asarray([len(set(y))>1 for y in YV.values()]);summary=dict(hkt=datetime.datetime.now().astimezone().isoformat(),one_main_model=True,selected_lambda=F['selected_lambda'],nominal_parameters=256,unregularized_design_rank=F['normalized_design_rank'],effective_df=F['effective_df'],support=DM['support'],metrics=metrics,paired_vs_greedy=paired,coverage=coverage,loo_train_sensitivity=dict(coefficient_cosine_min=min(x['coefficient_cosine'] for x in sensitivity),coefficient_cosine_median=float(np.median([x['coefficient_cosine'] for x in sensitivity])),relative_beta_change_max=max(x['relative_beta_change'] for x in sensitivity),train_action_agreement_min=min(x['agreement_on_train_roots'] for x in sensitivity),train_action_agreement_median=float(np.median([x['agreement_on_train_roots'] for x in sensitivity]))),root_cv=cv,validation_evaluations=1,bootstrap=dict(replicates=C['bootstrap_replicates'],unit='14 independent validation worlds/roots',paired=True,conditional='fixed training data and selected model; excludes train and hyperparameter-selection uncertainty; exploratory tiny sample'),sample_oracle_diagnostic=dict(validation_any_candidate_win=sum(max(y) for y in YV.values()),validation_roots=14,all56_any_candidate_win=sum(max(y) for y in list(YT.values())+list(YV.values())),all56_roots=56,all56_all_candidates_lose=sum(not any(y) for y in list(YT.values())+list(YV.values())),warning='Retrospective one-intervention upper bound ONLY on these sampled greedy-prefix worlds, uses hidden outcomes, not deployable or a universal ceiling on multi-decision policies.'),independent_roots_not_branches=True,new_game_runs=0,new_collection=False,confirm_used=0,deployed=False)
write('validation_root_details.json',perroot);write('metrics.json',summary);print(json.dumps(summary,indent=2))
