from pathlib import Path
import json,hashlib,base64,datetime,math
import numpy as np
D=Path(__file__).resolve().parent;C=json.loads((D/'config.json').read_text());DM=json.loads((D/'data_manifest.json').read_text());E=[json.loads(l) for l in (D/'frozen_features.jsonl').read_text().splitlines()];rows=DM['records'];by={r['run_id']:r for r in rows};assert len(E)==len(by)==230
now=lambda:datetime.datetime.now().astimezone().isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,x):(D/n).write_text(json.dumps(x,indent=2))
assert sha(D/'config.json')==(D/'config.sha256').read_text();assert sha(D/'data_manifest.json')==(D/'data_manifest.sha256').read_text();assert not(D/'TRAINING_FROZEN.json').exists(),'refuse repeated training/evaluation'
checks={};F=[];allf=[];ids=[];splits=[];statep=[];meta=[];latent_spreads=[]
for e in E:
 r=by[e['run_id']];p=Path(r['root_path']);b=json.loads((p/'root.behavior.json').read_text());a=json.loads((p/'action.public.json').read_text());q=json.loads((p/'candidates.public.json').read_text());assert np.float32(e['state_pwin'])==np.float32(b['original_pwin_NOT_LABEL']);assert np.array_equal(np.asarray(e['probs'],np.float32),np.asarray(b['original_softmax_NOT_PROPENSITY'],np.float32));assert e['chosen_action_index']==a['chosen_action_index']==r['chosen_action'];assert e['model_sha256']==DM['model_sha256'] and e['public_observation_sha256']==q['public_observation_sha256']
 lat=np.frombuffer(base64.b64decode(e['all_action_latents_f32_le_b64']),dtype='<f4').reshape(e['num_actions'],e['latent_dim']).astype(np.float64);assert e['latent_dim']==256 and len(lat)==r['M'];center=lat-lat.mean(axis=0);assert np.isfinite(lat).all();spread=float(np.max(np.linalg.norm(lat-lat[0],axis=1)));assert spread>1e-8,'state-only duplicate representation';latent_spreads.append(spread);F.append(center[r['chosen_action']]);allf.append(center);ids.append(r['run_id']);splits.append(r['split']);statep.append(e['state_pwin']);meta.append(r)
F=np.asarray(F);splits=np.asarray(splits);tr=splits=='train';va=splits=='validation';assert tr.sum()==170 and va.sum()==60;assert len({r['seed'] for r in rows})==230
# Only train outcomes enter normalization, optimization and fitting; no future fields enter F.
ytr=np.asarray([meta[i]['label'] for i in np.flatnonzero(tr)],float);assert ytr.sum()==25
mu=F[tr].mean(axis=0);scale=float(np.sqrt(np.mean((F[tr]-mu)**2)));assert scale>1e-9;z=(F-mu)/scale;X=np.c_[np.ones(len(F)),z];eps=C['probability_clip'];clip=lambda p:np.clip(p,eps,1-eps);statep=np.asarray(statep);offset=np.log(clip(statep)/(1-clip(statep)));penalty=np.r_[C['intercept_ridge'],np.repeat(C['weight_ridge'],256)];theta=np.zeros(257);logs=[];XT=X[tr];OT=offset[tr]
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-50,50)))
def objective(v):
 eta=OT+XT@v;return float(np.mean(np.logaddexp(0,eta)-ytr*eta)+.5*np.sum(penalty*v*v))
for iteration in range(C['iterations']):
 eta=OT+XT@theta;p=sigmoid(eta);g=XT.T@(p-ytr)/len(ytr)+penalty*theta;H=(XT.T*(p*(1-p)))@XT/len(ytr)+np.diag(penalty);gi=float(np.max(np.abs(g)));logs.append(dict(iteration=iteration,objective=objective(theta),gradient_inf=gi))
 if gi<C['tolerance']:break
 step=np.linalg.solve(H,g);alpha=1.;old=objective(theta)
 for bt in range(50):
  candidate=theta-alpha*step
  if objective(candidate)<=old-1e-4*alpha*float(g@step):theta=candidate;break
  alpha*=.5
 else:raise RuntimeError('Newton line search failed; no tuning or fallback')
else:raise RuntimeError('Convergence limit; no tuning')
assert gi<C['tolerance'];p=sigmoid(OT+XT@theta);HD=(XT.T*(p*(1-p)))@XT/len(ytr);edf=float(np.trace(np.linalg.solve(HD+np.diag(penalty),HD)))
np.savez(D/'action_Q_readout.npz',theta=theta,train_mean=mu,train_scalar_RMS=np.asarray(scale),probability_clip=np.asarray(eps),weight_ridge=np.asarray(C['weight_ridge']),intercept_ridge=np.asarray(C['intercept_ridge']))
loaded=np.load(D/'action_Q_readout.npz');assert np.array_equal(theta,loaded['theta']) and np.array_equal(mu,loaded['train_mean']);prednew=sigmoid(offset+X@theta);assert np.array_equal(prednew,sigmoid(offset+np.c_[np.ones(len(F)),(F-loaded['train_mean'])/float(loaded['train_scalar_RMS'])]@loaded['theta']))
write('optimizer.json',logs);write('TRAINING_FROZEN.json',dict(hkt=now(),model_sha256=sha(D/'action_Q_readout.npz'),config_sha256=sha(D/'config.json'),data_manifest_sha256=sha(D/'data_manifest.json'),frozen_features_sha256=sha(D/'frozen_features.jsonl'),training_only_labels=170,train_wins=25,converged=True,gradient_inf=gi,effective_df_local=edf,nominal_parameters=257,weight_norm=float(np.linalg.norm(theta[1:])),bias=float(theta[0]),validation_evaluated_before_freeze=False))
# One fixed validation pass begins only after the fitted checkpoint is frozen.
y=np.asarray([r['label'] for r in meta],float);assert y[va].sum()==9;pred=dict(constant_train_prevalence=np.full(len(F),ytr.mean()),official_state_PWin_NOT_Q=statep,action_Q_full256=prednew)
old=np.load(D/'old_PCA2_reference.npz');oldX=np.c_[np.ones(len(F)),(F-old['pca_mean'])@old['pca_axes'].T/old['pca_scale']];pred['old_PCA2_transported_NOT_selected']=sigmoid(offset+oldX@old['theta'])
allpred=[];spreads=[];changed=[];kinds={};ablation=[]
for i,lat in enumerate(allf):
 pp=sigmoid(offset[i]+np.c_[np.ones(len(lat)),(lat-mu)/scale]@theta);assert pp[meta[i]['chosen_action']]==prednew[i] or abs(pp[meta[i]['chosen_action']]-prednew[i])<1e-14;allpred.append(pp);spreads.append(float(np.ptp(pp)));ablation.append(float(pp.mean()));b=json.loads((Path(meta[i]['root_path'])/'root.behavior.json').read_text());which=int(np.argmax(pp));c=next(c for c in b['candidates'] if c['source_action_index']==which);changed.append(which!=b['greedy_action']);kinds[c['kind']]=kinds.get(c['kind'],0)+1
pred['same_fitted_model_uniform_action_mean_ablation']=np.asarray(ablation)
def metric(p,t):
 p=clip(p);return dict(logloss=float(np.mean(np.logaddexp(0,np.log(p/(1-p)))-t*np.log(p/(1-p)))),brier=float(np.mean((p-t)**2)),mean_prediction=float(np.mean(p)),observed_win_fraction=float(np.mean(t)),min_prediction=float(np.min(p)),max_prediction=float(np.max(p)))
def wilson(k,n):
 if not n:return None
 zz=1.959963984540054**2;mid=(k/n+zz/(2*n))/(1+zz/n);half=math.sqrt(zz)*math.sqrt((k/n)*(1-k/n)/n+zz/(4*n*n))/(1+zz/n);return [max(0,mid-half),min(1,mid+half)]
def calibration(p,t):
 rows=[]
 for lo,hi in zip(C['calibration_bins'][:-1],C['calibration_bins'][1:]):
  m=(p>=lo)&(p<hi);n=int(m.sum());k=int(t[m].sum());rows.append(dict(bin=[lo,hi],n=n,wins=k,mean_prediction=float(p[m].mean()) if n else None,observed_fraction=k/n if n else None,wilson95=wilson(k,n)))
 return rows
rng=np.random.default_rng(C['bootstrap_seed']);idx=rng.integers(0,int(va.sum()),size=(C['bootstrap_replicates'],int(va.sum())));yv=y[va];boot={};metrics={}
for name,pr in pred.items():
 pv=clip(pr[va]);yb=yv[idx];pb=pv[idx];bl=(-(yb*np.log(pb)+(1-yb)*np.log(1-pb))).mean(1);bb=((pb-yb)**2).mean(1);boot[name]=dict(logloss=bl,brier=bb);val=metric(pr[va],yv);val.update(logloss_ci95=np.quantile(bl,[.025,.975]).tolist(),brier_ci95=np.quantile(bb,[.025,.975]).tolist(),calibration_bins=calibration(pr[va],yv));metrics[name]=dict(validation=val,train_descriptive=metric(pr[tr],ytr))
diffs={}
for name in pred:
 if name=='action_Q_full256':continue
 diffs[name]={m:dict(point=metrics['action_Q_full256']['validation'][m]-metrics[name]['validation'][m],paired_bootstrap95=np.quantile(boot['action_Q_full256'][m]-boot[name][m],[.025,.975]).tolist()) for m in ['logloss','brier']}
stage={}
for low,high,label in [(1,16,'floor1to16'),(17,33,'floor17to33'),(34,999,'floor34plus')]:
 stage[label]={}
 for split in ['train','validation']:
  ix=np.asarray([i for i,r in enumerate(meta) if r['split']==split and low<=r['root_floor']<=high],int);stage[label][split]=dict(n=len(ix),wins=int(y[ix].sum()),new_model_metrics=metric(prednew[ix],y[ix]) if len(ix) else None)
write('predictions.json',dict(rows=[dict(run_id=r['run_id'],split=r['split'],label=int(y[i]),K=r['K'],root_floor=r['root_floor'],predictions={n:float(p[i]) for n,p in pred.items()},candidate_Q_predictions=allpred[i].tolist(),action_spread=spreads[i],argmax_differs_greedy=bool(changed[i])) for i,r in enumerate(meta)]))
summary=dict(hkt=now(),status='RESEARCH_VALIDATION_ONLY',train_roots=170,train_wins=25,val_roots=60,val_wins=9,unintervened_excluded_Q=26,nominal_parameters=257,effective_df_local=edf,full_action_latent_dim=256,latent_nonidentical_roots=len(latent_spreads),max_action_latent_distance=dict(min=min(latent_spreads),median=float(np.median(latent_spreads)),max=max(latent_spreads)),action_Q_spread=dict(min=min(spreads),median=float(np.median(spreads)),max=max(spreads),validation_median=float(np.median(np.asarray(spreads)[va]))),offline_argmax_differs_greedy=dict(all_roots=sum(changed),validation_roots=int(np.asarray(changed)[va].sum()),argmax_kinds=kinds,interpretation='prediction-only. Unselected outcomes are unobserved; NOT ranking accuracy, value improvement, or causal effect.'),metrics=metrics,readout_minus_baselines=diffs,stage_coverage=stage,bootstrap=dict(n=10000,unit='validation run',paired=True,conditional='fitted training/model fixed; does not include training uncertainty; small sample9 positives, exploratory intervals, no multiplicity correction'),validation_outcome_wilson95=wilson(9,60),public_only_inference_parity_roots=230,one_fit=True,hyperparameter_search=False,validation_evaluations=1,new_game_runs=0,confirm_used=0,deployed=False)
write('metrics.json',summary);write('model_manifest.json',dict(model_sha256=sha(D/'action_Q_readout.npz'),frozen_backbone_sha256=DM['model_sha256'],feature_export_dll_sha256=json.loads((D/'feature_tests.json').read_text())['extractor_sha256'],collection_dll_sha256=DM['collection_dll_sha256'],data_manifest_sha256=sha(D/'data_manifest.json'),features_sha256=sha(D/'frozen_features.jsonl'),config_sha256=sha(D/'config.json'),training_script_sha256=sha(Path(__file__)),deployed=False));print(json.dumps(summary,indent=2))
