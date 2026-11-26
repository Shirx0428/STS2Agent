from pathlib import Path
import json,sys,time,datetime
import numpy as np
import torch
D=Path(__file__).resolve().parent;R=D.parents[2];sys.path.insert(0,str(R/'train'))
from sts2ai.model import Sts2Net,ModelConfig
torch.set_num_threads(1);start=time.time();der=dict(np.load(D/'derived_LABELS.npz'));C=json.loads((D/'config.json').read_text());ck=torch.load(R/'weights/ironclad_released_ema.pt',map_location='cpu',weights_only=False);dev=torch.device('cuda:0');model=Sts2Net(ModelConfig(**ck['mcfg'])).to(dev);model.load_state_dict(ck['model']);model.eval();hidden=[]
def hook(module,args):hidden[:]=[args[0].detach()]
handle=model.policy_mlp[-1].register_forward_pre_hook(hook);rootkeys=sorted(set(zip(der['env'][der['complete']].tolist(),der['episode'][der['complete']].tolist())));rid={k:i for i,k in enumerate(rootkeys)};K=len(rootkeys);width=model.policy_mlp[-1].in_features;sums=np.zeros((2,K,width),np.float64);length=np.zeros(K);selected=0;support=0;ratio_stats=[]
for root,k in rid.items():length[k]=np.sum(der['complete']&(der['env']==root[0])&(der['episode']==root[1]))
with torch.no_grad():
 for b in range(C['blocks']):
  lab=dict(np.load(D/f'block_{b:02d}_trace_LABELS.npz'));ob=dict(np.load(D/f'block_{b:02d}_public_OBS.npz'));glob=np.flatnonzero(der['block']==b);sel=glob[der['complete'][glob]&der['strategic'][glob]]
  for j in range(0,len(sel),32):
   ids=sel[j:j+32];q=der['local_row'][ids];T=int(ob['ntok'][q].max());A=int(ob['nact'][q].max());tok=torch.arange(T,device=dev)[None,:]<torch.tensor(ob['ntok'][q],device=dev)[:,None];act=torch.arange(A,device=dev)[None,:]<torch.tensor(ob['nact'][q],device=dev)[:,None]
   obs=dict(token_cat=torch.tensor(ob['tc'][q,:T],device=dev).long()*tok[...,None],token_num=torch.tensor(ob['tn'][q,:T],device=dev).float()*tok[...,None],action_cat=torch.tensor(ob['ac'][q,:A],device=dev).long()*act[...,None],action_ref=torch.where(act[...,None],torch.tensor(ob['ar'][q,:A],device=dev).long(),-1),action_num=torch.tensor(ob['an'][q,:A],device=dev).float()*act[...,None])
   with torch.autocast('cuda',dtype=torch.bfloat16):out=model(**obs)
   h=hidden[0].float();lp=torch.log_softmax(out['logits'].float(),-1);p=lp.exp();a=torch.tensor(lab['action'][q],device=dev).long();ix=torch.arange(len(q),device=dev);features=(h[ix,a]-(p[...,None]*h).sum(1)).cpu().numpy();ratio=(lp[ix,a]-torch.tensor(lab['logp'][q],device=dev)).exp().cpu().numpy();ratio_stats.extend(ratio.tolist());support+=int(np.sum(ob['nact'][q]>1));selected+=len(q)
   for z in range(2):
    adv=der['an0' if z==0 else 'an1'][ids];gate=np.where(adv>=0,ratio<=1.2,ratio>=.8);g=(-ratio*adv*gate)[:,None]*features
    for k,gi in zip(ids,g):sums[z,rid[(int(der['env'][k]),int(der['episode'][k]))]]+=gi
handle.remove();point=sums.sum(1)/length.sum();rng=np.random.default_rng(202611170459);boot=[]
for _ in range(1000):
 ix=rng.integers(0,K,K);boot.append(sums[:,ix].sum(1)/length[ix].sum())
boot=np.stack(boot)
def cos(a,b):
 den=np.linalg.norm(a)*np.linalg.norm(b);return float(np.dot(a,b)/den) if den>1e-20 else None
out=dict(hkt=datetime.datetime.now().astimezone().isoformat(),seconds=time.time()-start,independent_complete_roots=K,strategic_rows=selected,multi_action_rows=support,method='all completed-root PPO strategic public states, frozen network final policy-linear score-feature gradient proxy; paired root bootstrap1000, actual per-block normalized advantages fixed; denominator all root decisions; no fitting/update',last_layer_features=width,mean_gradient_cosine_lam099_vs0999=cos(point[0],point[1]),paired_bootstrap_cosine95=list(np.quantile([cos(g[0],g[1]) for g in boot],[.025,.975])),per_lambda={},ratio_min=float(min(ratio_stats)),ratio_max=float(max(ratio_stats)),limitations=['final policy linear layer only, not full encoder gradient','BF16 activations with analytic FP32 score-feature derivative proxy, not exact autocast matrix backward','root bootstrap conditional on observed fixed normalization and trajectories; finite root mixture, no independent performance validation','MC is not used to choose these gradient directions; variance/SNR cannot establish which direction improves win probability'])
for z,name in enumerate(['099','0999']):
 sd=float(np.sqrt(np.mean(np.sum((boot[:,z]-point[z])**2,axis=1))));norm=float(np.linalg.norm(point[z]));loo=[(sums[z].sum(0)-sums[z,k])/(length.sum()-length[k]) for k in range(K)];out['per_lambda'][name]=dict(mean_gradient_norm=norm,bootstrap_rms_vector_deviation=sd,signal_to_bootstrap_noise=norm/sd,cosine_to_point_bootstrap95=list(np.quantile([cos(g,point[z]) for g in boot[:,z]],[.025,.975])),leave_one_root_out_min_cosine=min(cos(g,point[z]) for g in loo))
np.savez_compressed(D/'root_final_policy_gradient_LABEL_DERIVED.npz',gradient_sums=sums,root_total_lengths=length,root_env_episode=np.asarray(rootkeys));(D/'root_actor_stability.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
