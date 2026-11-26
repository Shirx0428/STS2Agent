from pathlib import Path
import json,base64,hashlib,datetime,itertools
import numpy as np
D=Path(__file__).resolve().parent;C=json.loads((D/'config.json').read_text());DM=json.loads((D/'data_manifest.json').read_text());V=json.loads((D/'public_design.json').read_text());Y=json.loads((D/'train_targets.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,x):(D/n).write_text(json.dumps(x,indent=2))
now=lambda:datetime.datetime.now().astimezone().isoformat()
assert sha(D/'config.json')==(D/'config.sha256').read_text();assert sha(D/'data_manifest.json')==(D/'data_manifest.sha256').read_text();assert sha(D/'public_design.json')==DM['public_design_sha256'];assert sha(D/'train_targets.json')==DM['train_targets_sha256'];assert not(D/'MODEL_FROZEN.json').exists()
H=[np.frombuffer(base64.b64decode(r['all_action_latents_f32_le_b64']),dtype='<f4').reshape(r['num_actions'],256).astype(float) for r in V];tr=[i for i,r in enumerate(V) if r['split']=='train'];assert len(tr)==42
P=[];T=[];Ar=[];br=[]
for i in tr:
 h=H[i];y=np.asarray(Y[V[i]['run_id']],float);pairs=list(itertools.combinations(range(len(h)),2));x=np.asarray([h[a]-h[b] for a,b in pairs]);t=np.asarray([y[a]-y[b] for a,b in pairs]);P.append(x);T.append(t);Ar.append(x.T@x/len(x));br.append(x.T@t/len(x))
Ar=np.asarray(Ar);br=np.asarray(br);AS=Ar.sum(0);BS=br.sum(0);n=len(tr);I=np.eye(256)
def fit(a,b,lam):
 scale=float(np.sqrt(np.trace(a)/256));assert scale>1e-9;an=a/scale**2;return np.linalg.solve(an+lam*I,b/scale),scale,an
cv=[];foldmodels={}
for lam in C['lambda_grid']:
 losses=[];fits=[]
 for k in range(n):
  beta,scale,_=fit((AS-Ar[k])/(n-1),(BS-br[k])/(n-1),lam);pred=P[k]@beta/scale;losses.append(float(np.mean((pred-T[k])**2)));fits.append((beta,scale))
 cv.append(dict(lambda_=lam,root_mean_MSE=float(np.mean(losses)),root_sd_MSE=float(np.std(losses,ddof=1)),per_root_MSE=losses));foldmodels[lam]=fits
best=min(r['root_mean_MSE'] for r in cv);lam=max(r['lambda_'] for r in cv if r['root_mean_MSE']<=best+1e-12);beta,scale,A=fit(AS/n,BS/n,lam);effective=float(np.trace(np.linalg.solve(A+lam*I,A)));np.savez(D/'paired_ranker.npz',beta=beta,scalar_RMS=np.asarray(scale),ridge_lambda=np.asarray(lam),tie_tolerance=np.asarray(C['tie_tolerance']))
load=np.load(D/'paired_ranker.npz');assert np.array_equal(load['beta'],beta) and float(load['scalar_RMS'])==scale
# Public predictor uses only frozen latent arrays, public old policy probabilities and greedy index.
def choose(scores,r,tol=None):
 tol=C['tie_tolerance'] if tol is None else tol;top=float(np.max(scores));g=r['greedy_action'];ties=[i for i,x in enumerate(scores) if top-x<=tol]
 if g in ties:return g
 return min(ties,key=lambda a:(-r['probs'][a],a))
old=np.load(D/'old_action_Q_reference.npz');out=[]
for i,r in enumerate(V):
 new=H[i]@beta/scale;assert np.array_equal(new,H[i]@load['beta']/float(load['scalar_RMS']));center=H[i]-H[i].mean(0);oldscore=(((center-old['train_mean'])/float(old['train_scalar_RMS']))@old['theta'][1:])+old['theta'][0];pp=np.asarray(r['probs']);choices=dict(new_ranker=choose(new,r),greedy=r['greedy_action'],official_probs=choose(pp,r,tol=0.),old_action_Q_descriptive=choose(oldscore,r));assert choices['official_probs']==choices['greedy']
 # Common additive state cancellation and score equivariance: no outcomes or identifiers enter these computations.
 c=np.linspace(-.1,.1,256);assert np.allclose(((H[i]+c)[0]-(H[i]+c)[1]),H[i][0]-H[i][1],atol=1e-14);assert np.allclose(((H[i]+c)@beta/scale-new),np.repeat(c@beta/scale,len(new)),atol=1e-12)
 out.append(dict(run_id=r['run_id'],split=r['split'],root_floor=r['root_floor'],choices=choices,scores=dict(new_ranker=new.tolist(),official_probs=pp.tolist(),old_action_Q_descriptive=oldscore.tolist())))
sens=[];bNorm=float(np.linalg.norm(beta))
for k,(bk,sk) in enumerate(foldmodels[lam]):
 agree=sum(choose(H[i]@bk/sk,V[i])==out[i]['choices']['new_ranker'] for i in tr);cos=float(beta@bk/(np.linalg.norm(bk)*bNorm)) if np.linalg.norm(bk)*bNorm>1e-20 else None;sens.append(dict(omitted_train_root=V[tr[k]]['run_id'],informative_train_root=bool(np.any(T[k]!=0)),coefficient_cosine=cos,relative_beta_change=float(np.linalg.norm(bk-beta)/max(bNorm,1e-15)),agreement_on_train_roots=agree/n,omitted_root_pair_MSE=cv[C['lambda_grid'].index(lam)]['per_root_MSE'][k]))
train_mse=float(np.mean([np.mean((x@beta/scale-t)**2) for x,t in zip(P,T)]));zero_mse=float(np.mean([np.mean(t*t) for t in T]));eig=np.linalg.eigvalsh(A);rank=int(np.sum(eig>eig.max()*1e-10));write('cv.json',dict(grid=cv,selected_lambda=lam,rule=C['selection'],train_zero_difference_MSE=zero_mse,main_train_MSE_descriptive=train_mse,warning='Selected-grid CV value is used for lambda selection, not an unbiased final test. Entire14root val remains sealed.'));write('loo_train_sensitivity.json',sens);write('predictions.frozen.json',out)
write('MODEL_FROZEN.json',dict(hkt=now(),model_sha256=sha(D/'paired_ranker.npz'),predictions_sha256=sha(D/'predictions.frozen.json'),config_sha256=sha(D/'config.json'),data_manifest_sha256=sha(D/'data_manifest.json'),beta_norm=bNorm,selected_lambda=lam,normalized_design_rank=rank,nominal_parameters=256,effective_df=effective,independent_train_roots=n,informative_train_roots=12,train_pairs=252,nonzero_train_pairs=40,train_root_MSE=train_mse,zero_difference_train_MSE=zero_mse,validation_labels_opened=False,checkpoint_roundtrip_exact=True,common_additive_state_cancelled=True,new_game_runs=0,deployed=False))
print(json.dumps(dict(status='MODEL_AND_PREDICTIONS_FROZEN',hkt=now(),selected_lambda=lam,effective_df=effective,rank=rank,train_MSE=train_mse,CV=[{k:r[k] for k in ['lambda_','root_mean_MSE']} for r in cv]),indent=2))
