from pathlib import Path
import os,json,hashlib,base64,math,datetime
import numpy as np
D=Path(__file__).resolve().parent;C=json.loads((D/'config.json').read_text());DM=json.loads((D/'data_manifest.json').read_text());AUD=json.loads((D/'data_audit.json').read_text());rows=DM['records'];E=[json.loads(l) for l in (D/'frozen_features.jsonl').read_text().splitlines()];by={r['run_id']:r for r in rows};assert len(E)==len(by)==len(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,x):(D/n).write_text(json.dumps(x,indent=2))
checks={}
def check(k,v):
 checks[k]=bool(v)
 if not v:raise AssertionError(k)
check('frozen_config_hash',sha(D/'config.json')==(D/'config.sha256').read_text());check('data_manifest_hash',sha(D/'data_manifest.json')==(D/'data_manifest.sha256').read_text())
F=[];y=[];split=[];statep=[];ids=[];all_latents=[]
for e in E:
 r=by[e['run_id']];p=Path(r['root_path']);b=json.loads((p/'root.behavior.json').read_text());a=json.loads((p/'action.public.json').read_text());q=json.loads((p/'candidates.public.json').read_text())
 check(r['run_id']+'_public_only_inference_parity',np.float32(e['state_pwin'])==np.float32(b['original_pwin_NOT_LABEL']) and np.array_equal(np.asarray(e['probs'],np.float32),np.asarray(b['original_softmax_NOT_PROPENSITY'],np.float32)))
 check(r['run_id']+'_feature_version',e['model_sha256']==AUD['model_sha256'] and e['public_observation_sha256']==q['public_observation_sha256'] and e['chosen_action_index']==a['chosen_action_index'])
 lat=np.frombuffer(base64.b64decode(e['all_action_latents_f32_le_b64']),dtype='<f4').reshape(e['num_actions'],e['latent_dim']).astype(np.float64);chosen=e['chosen_action_index'];center=lat-lat.mean(axis=0,keepdims=True);F.append(center[chosen]);all_latents.append(center);y.append(r['label']);split.append(r['split']);statep.append(e['state_pwin']);ids.append(r['run_id'])
F=np.asarray(F);y=np.asarray(y,dtype=float);statep=np.asarray(statep,dtype=float);split=np.asarray(split);tr=split=='train';va=split=='validation';eps=C['probability_clip'];clip=lambda p:np.clip(p,eps,1-eps);offset=np.log(clip(statep)/(1-clip(statep)))
check('one_independent_root_per_seed',len(set(r['seed'] for r in rows))==len(rows));check('labels_binary_including_zero',(np.isin(y,[0,1])).all() and (y==0).any());check('train_and_val_disjoint',not set(np.asarray(ids)[tr])&set(np.asarray(ids)[va]));check('finite_full_token_frozen_features',np.isfinite(F).all());check('no_confirm_examples',set(split)=={'train','validation'})
support=dict(train_roots=int(tr.sum()),train_positive=int(y[tr].sum()),train_negative=int(tr.sum()-y[tr].sum()),val_roots=int(va.sum()),val_positive=int(y[va].sum()),val_negative=int(va.sum()-y[va].sum()));enough=all(support[k]>=v for k,v in C['minimum_research_support'].items());both_classes=len(set(y[tr]))==2
# No inverse-final-length weighting: exactly one sampled root per original run, ordinary Bernoulli loss.
prevalence=float((y[tr].sum()+0.5)/(tr.sum()+1));pred={'constant_train_Jeffreys':np.full(len(y),prevalence),'official_state_PWin_NOT_Q':statep.copy()};theta=None;fitstatus='NO_CLASS_BALANCE_NO_FIT';logs=[]
if both_classes:
 mean=F[tr].mean(axis=0);_,singular,vh=np.linalg.svd(F[tr]-mean,full_matrices=False);rank=C['pca_rank'];axes=vh[:rank];scale=np.maximum(singular[:rank]/math.sqrt(max(int(tr.sum())-1,1)),1e-6);z=(F-mean)@axes.T/scale;X=np.c_[np.ones(len(y)),z];theta=np.zeros(3);lam=C['ridge_lambda']
 def sigmoid(v):return 1/(1+np.exp(-np.clip(v,-50,50)))
 def obj(t):
  eta=offset[tr]+X[tr]@t;return float(np.mean(np.logaddexp(0,eta)-y[tr]*eta)+.5*lam*np.dot(t,t))
 for i in range(C['max_iterations']):
  eta=offset[tr]+X[tr]@theta;p=sigmoid(eta);g=X[tr].T@(p-y[tr])/tr.sum()+lam*theta;h=(X[tr].T*(p*(1-p)))@X[tr]/tr.sum()+lam*np.eye(3);logs.append(dict(iteration=i,objective=obj(theta),gradient_inf=float(np.max(np.abs(g)))))
  if np.max(np.abs(g))<C['tolerance']:break
  step=np.linalg.solve(h,g);alpha=1.;old=obj(theta)
  for _ in range(50):
   t=theta-alpha*step
   if obj(t)<=old-1e-4*alpha*np.dot(g,step):theta=t;break
   alpha*=.5
  else:raise RuntimeError('Newton line search failed; no hyperparameter fallback')
 pred['frozen_action_PCA2_Q_readout']=sigmoid(offset+X@theta);fitstatus='RESEARCH_SMALL_SAMPLE' if enough else 'SMOKE_ONLY_SUPPORT_BELOW_FROZEN_THRESHOLD'
 modelpath=D/('readout_model.npz' if enough else 'smoke_only_model.npz');np.savez(modelpath,theta=theta,pca_mean=mean,pca_axes=axes,pca_scale=scale,probability_clip=np.asarray(eps));load=np.load(modelpath);check('model_checkpoint_roundtrip',np.array_equal(load['theta'],theta) and np.array_equal(load['pca_axes'],axes))
 # Action sensitivity is prediction spread, NOT ranking accuracy: only one action has observed outcome per state.
 spread=[]
 for i,lat in enumerate(all_latents):
  xx=np.c_[np.ones(len(lat)),(lat-mean)@axes.T/scale];pp=sigmoid(offset[i]+xx@theta);spread.append(float(pp.max()-pp.min()))
 write('model_manifest.json',dict(model_sha256=sha(modelpath),file=modelpath.name,features_sha256=sha(D/'frozen_features.jsonl'),data_manifest_sha256=sha(D/'data_manifest.json'),config_sha256=sha(D/'config.json'),official_model_sha256=AUD['model_sha256'],theta=theta.tolist(),supervised_parameters=3,pca_rank=2,latent_dimension=int(F.shape[1]),training_status=fitstatus,action_prediction_spread=dict(min=min(spread),median=float(np.median(spread)),max=max(spread)),deployment=False))
write('optimizer.json',logs)
def metric(p,t):
 p=clip(p);return dict(logloss=float(np.mean(-(t*np.log(p)+(1-t)*np.log(1-p)))),brier=float(np.mean((p-t)**2)),mean_prediction=float(np.mean(p)),observed_win_fraction=float(np.mean(t)),calibration_mean_gap=float(np.mean(p-t)))
def wilson(k,n):
 if not n:return None
 z=1.95996398454;ph=k/n;den=1+z*z/n;ctr=(ph+z*z/(2*n))/den;w=z*math.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den;return [max(0,ctr-w),min(1,ctr+w)]
def calibration(p,t):
 out=[];bins=C['calibration_bins']
 for lo,hi in zip(bins[:-1],bins[1:]):
  mask=(p>=lo)&(p<hi);n=int(mask.sum());k=int(t[mask].sum());out.append(dict(bin=[lo,hi],n=n,wins=k,mean_prediction=float(np.mean(p[mask])) if n else None,observed_fraction=k/n if n else None,wilson95=wilson(k,n)))
 return out
rng=np.random.default_rng(C['bootstrap_rng_seed']);idx=rng.integers(0,int(va.sum()),size=(C['bootstrap_replicates'],int(va.sum())));ty=y[va];boot={};metrics={}
for name,p in pred.items():
 pv=clip(p[va]);pb=pv[idx];yb=ty[idx];bl=(-(yb*np.log(pb)+(1-yb)*np.log(1-pb))).mean(axis=1);bb=((pb-yb)**2).mean(axis=1);boot[name]=dict(logloss=bl,brier=bb);m=metric(p[va],ty);m['logloss_ci95']=np.quantile(bl,[.025,.975]).tolist();m['brier_ci95']=np.quantile(bb,[.025,.975]).tolist();m['calibration_bins']=calibration(p[va],ty);metrics[name]=dict(validation=m,train_DESCRIPTIVE_ONLY=metric(p[tr],y[tr]))
diff={}
if theta is not None:
 name='frozen_action_PCA2_Q_readout'
 for base in ['constant_train_Jeffreys','official_state_PWin_NOT_Q']:
  diff[base]={}
  for m in ['logloss','brier']:
   dd=boot[name][m]-boot[base][m];diff[base][m]=dict(point=metrics[name]['validation'][m]-metrics[base]['validation'][m],paired_bootstrap95=np.quantile(dd,[.025,.975]).tolist(),interpretation='negative favors readout; exploratory interval conditional on this training sample/projection; not online policy effect')
write('predictions.json',dict(rows=[dict(run_id=i,split=s,label=int(t),predictions={n:float(p[j]) for n,p in pred.items()}) for j,(i,s,t) in enumerate(zip(ids,split,y))]))
summary=dict(hkt=datetime.datetime.now().astimezone().isoformat(),status=fitstatus,independent_roots=len(y),support=support,support_threshold_passed=enough,model_count_trained=int(theta is not None),supervised_parameters=3,latent_dimension=int(F.shape[1]),pca_rank=2,metrics=metrics,readout_minus_baselines=diff,validation_observed_win_fraction_wilson95=wilson(int(ty.sum()),len(ty)),bootstrap=dict(replicates=C['bootstrap_replicates'],unit='validation run',paired=True,limits='Conditional on fitted training data/model; does not include training/PCA uncertainty. Small fixed validation set, no confirm used.'),public_only_inference_parity_checks=len(E),checks_passed=sum(checks.values()),checks_total=len(checks),new_game_runs=0,confirm_used=0,deployed=False,data_audit=AUD,config_sha256=sha(D/'config.json'),data_manifest_sha256=sha(D/'data_manifest.json'),frozen_features_sha256=sha(D/'frozen_features.jsonl'),note='Only predictive Q_chosen_then_greedy validation on early CardReward roots. No accuracy-only claim, no policy win-rate experiment, no val tuning/model selection. Full raw public token/action inputs retained.')
write('training_checks.json',checks);write('summary.json',summary);print(json.dumps(summary,indent=2))
