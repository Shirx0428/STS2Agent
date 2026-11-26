from pathlib import Path
import sys,json,time,hashlib,collections,datetime
import numpy as np
import torch
import torch.nn.functional as F
D=Path(__file__).resolve().parent;R=D.parents[2];sys.path.insert(0,str(R/'train'))
from sts2ai import ppo
from sts2ai.model import ModelConfig
C=json.loads((D/'config.json').read_text());torch.set_num_threads(1);torch.manual_seed(202611170457);dev=torch.device('cuda:0');der=dict(np.load(D/'derived_LABELS.npz'));traces=[dict(np.load(D/f'block_{i:02d}_trace_LABELS.npz')) for i in range(C['blocks'])];tars=[dict(np.load(D/f'block_{i:02d}_original_TARGETS.npz')) for i in range(C['blocks'])]
A={k:np.concatenate([b[k] for b in traces]) for k in ['dtype','action','logp','value','t_hp','ntok','nact']};A.update({k:np.concatenate([b[k] for b in tars]) for k in ['ret','t_win','t_floor']});A.update({k:der[k] for k in ['an0','an1','strategic','block','local_row']});n=len(A['dtype']);groups=np.where(A['strategic'],0,np.where(A['dtype']==1,1,2));rng=np.random.default_rng(C['gradient_panel']['seed']);idx=[];weights=[]
for group,cap in enumerate([64,64,32]):
 ids=np.flatnonzero(groups==group);sel=np.sort(rng.choice(ids,size=min(cap,len(ids)),replace=False));idx.extend(sel.tolist());weights.extend([len(ids)/n/max(1,len(sel))]*len(sel))
idx=np.asarray(idx);weights=np.asarray(weights,np.float32);nt=A['ntok'][idx];na=A['nact'][idx];T=int(max(nt));AC=int(max(na));m=len(idx);arrays=dict(tc=np.zeros((m,T,5),np.int16),tn=np.zeros((m,T,32),np.float16),ac=np.zeros((m,AC,3),np.int16),ar=np.full((m,AC,2),-1,np.int16),an=np.zeros((m,AC,8),np.float16),ntok=nt,nact=na)
for b in range(C['blocks']):
 z=dict(np.load(D/f'block_{b:02d}_public_OBS.npz'));where=np.flatnonzero(A['block'][idx]==b);rr=A['local_row'][idx[where]]
 for k in ['tc','tn','ac','ar','an']:
  width=min(arrays[k].shape[1],z[k].shape[1]);arrays[k][where,:width]=z[k][rr,:width]
np.savez_compressed(D/'gradient_panel_public_OBS.npz',**arrays);np.savez_compressed(D/'gradient_panel_LABELS.npz',global_row=idx,weights=weights,group=groups[idx],an0=A['an0'][idx],an1=A['an1'][idx])
ck=torch.load(R/'weights/ironclad_released_ema.pt',map_location='cpu',weights_only=False);cfg=ppo.PPOConfig(device='cuda:0',epochs=1,minibatch=4096,token_budget=8192,lr=1e-4,gamma=.9998,lam=.99,aux_coef=.2,vf_coef=.5,ema_decay=.998,fail_nonfinite=1);learner=ppo.Learner(cfg,ModelConfig(**ck['mcfg']),dev);learner.model.load_state_dict(ck['model']);learner.model.eval();learner.ema=[p.detach().clone() for p in learner.params]
keys=['actor_strategic','actor_combat','actor_other','actor_strategic_high_lambda','value_return','aux_win_floor_hp','entropy'];params=list(learner.model.named_parameters());grads={k:torch.zeros(sum(p.numel() for _,p in params)) for k in keys};hpvalid=float(np.isfinite(A['t_hp']).mean());starts=np.cumsum([0]+[p.numel() for _,p in params]);shared=np.zeros(starts[-1],bool);policy=np.zeros_like(shared)
for j,(name,p) in enumerate(params):
 if not name.startswith(('act_type.','act_aux.','act_num.','ref_proj.','policy_mlp.','value_trunk.','v_return.','v_win.','v_floor.','v_hp.')):shared[starts[j]:starts[j+1]]=True
 if name.startswith('policy_mlp.'):policy[starts[j]:starts[j+1]]=True
start=time.time()
for lo in range(0,m,16):
 q=np.arange(lo,min(m,lo+16));ii=idx[q];tm=int(nt[q].max());am=int(na[q].max());tokok=torch.arange(tm,device=dev)[None,:]<torch.tensor(nt[q],device=dev)[:,None];actok=torch.arange(am,device=dev)[None,:]<torch.tensor(na[q],device=dev)[:,None]
 obs=dict(token_cat=torch.tensor(arrays['tc'][q,:tm],device=dev).long()*tokok[...,None],token_num=torch.tensor(arrays['tn'][q,:tm],device=dev).float()*tokok[...,None],action_cat=torch.tensor(arrays['ac'][q,:am],device=dev).long()*actok[...,None],action_ref=torch.where(actok[...,None],torch.tensor(arrays['ar'][q,:am],device=dev).long(),-1),action_num=torch.tensor(arrays['an'][q,:am],device=dev).float()*actok[...,None])
 with torch.autocast('cuda',dtype=torch.bfloat16):out=learner.model(**obs)
 get=lambda k:torch.tensor(A[k][ii],device=dev);w=torch.tensor(weights[q],device=dev);lp=F.log_softmax(out['logits'].float(),-1);chosen=lp.gather(1,get('action').long()[:,None]).squeeze(1);ratio=(chosen-get('logp')).exp();adv=get('an0');advhi=get('an1');pg=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv);pgh=-torch.minimum(ratio*advhi,ratio.clamp(.8,1.2)*advhi);gg=torch.tensor(groups[ii],device=dev)
 val=out['v_return'].float();old=get('value');ret=get('ret');vl=.25*torch.maximum((val-ret)**2,(old+(val-old).clamp(-.2,.2)-ret)**2);hp=get('t_hp');mask=torch.isfinite(hp);aux=.2*(F.binary_cross_entropy_with_logits(out['v_win'].float(),get('t_win'),reduction='none')+(out['v_floor'].float()-get('t_floor'))**2+torch.where(mask,(out['v_hp'].float()-torch.nan_to_num(hp))**2,0)/max(hpvalid,1e-8));prob=lp.exp();entropy=-(prob*torch.where(torch.isfinite(lp),lp,0)).sum(-1);ent=-torch.where(gg==0,.01,.003)*entropy
 losses=dict(actor_strategic=(w*pg*(gg==0)).sum(),actor_combat=(w*pg*(gg==1)).sum(),actor_other=(w*pg*(gg==2)).sum(),actor_strategic_high_lambda=(w*pgh*(gg==0)).sum(),value_return=(w*vl).sum(),aux_win_floor_hp=(w*aux).sum(),entropy=(w*ent).sum())
 for ci,k in enumerate(keys):
  g=torch.autograd.grad(losses[k],[p for _,p in params],retain_graph=ci<len(keys)-1,allow_unused=True);flat=torch.cat([(torch.zeros(p.numel(),device=dev) if v is None else v.reshape(-1)) for (_,p),v in zip(params,g)]).detach().cpu();assert torch.isfinite(flat).all();grads[k]+=flat
print('gradient panel done',time.time()-start,flush=True)
def norm(v,mask=None):return float(torch.linalg.vector_norm(v if mask is None else v[mask]))
def cos(a,b,mask=shared):
 x=a[mask];y=b[mask];den=float(torch.linalg.vector_norm(x)*torch.linalg.vector_norm(y));return float(torch.dot(x,y)/den) if den>1e-20 else None
actor=grads['actor_strategic']+grads['actor_combat']+grads['actor_other'];value=grads['value_return']+grads['aux_win_floor_hp'];result=dict(hkt=datetime.datetime.now().astimezone().isoformat(),rows=m,panel_group_counts={str(g):int(np.sum(groups[idx]==g)) for g in range(3)},population_group_fraction={str(g):float(np.mean(groups==g)) for g in range(3)},method='fixed independent uniform group samples; inverse sampling weights estimate node-weighted actor/return/win/floor/entropy formulas in BF16; HP auxiliary uses population valid-label denominator approximation, whereas production normalizes HP per token microbatch; gradients before any optimizer update',gradient_seconds=time.time()-start,components={k:dict(full_norm=norm(v),shared_encoder_norm=norm(v,shared),policy_mlp_norm=norm(v,policy)) for k,v in grads.items()},shared_cosines=dict(strategic_vs_combat_actor=cos(grads['actor_strategic'],grads['actor_combat']),strategic_vs_high_lambda=cos(grads['actor_strategic'],grads['actor_strategic_high_lambda']),all_actor_vs_value=cos(actor,value),strategic_actor_vs_value=cos(grads['actor_strategic'],value),combat_actor_vs_value=cos(grads['actor_combat'],value)),limitations=['single160-row inverse-weighted gradient panel; high sampling variance, not independent-root effect or proof of harmful value interference','HP term in panel auxiliary uses global finite-HP rate; not exact production per-token-microbatch HP denominator; disposable update smoke does use untouched real Learner implementation','cosine is local gradient geometry, not future policy improvement','all candidate GAE labels share fixed real trajectories; no online future queried'])
assert result['components']['value_return']['policy_mlp_norm']==0;assert result['components']['aux_win_floor_hp']['policy_mlp_norm']==0
# One throwaway exact real4096-row PPO minibatch, one epoch, for update timing ONLY. No policy export/checkpoint.
z=dict(np.load(D/'block_00_public_OBS.npz'));t=traces[0];o=tars[0];nb=ppo.Rollout(len(t['reward']));nb.size=len(t['reward'])
for k in ['tc','tn','ac','ar','an']:getattr(nb,k)[:nb.size,:z[k].shape[1]]=z[k]
for k in ['ntok','nact','env','action','ckey','dtype','logp','value','t_hp','boss']:getattr(nb,k)[:nb.size]=t[k]
for k in ['adv','ret','t_win','t_floor','strategic']:getattr(nb,k)[:nb.size]=o[k]
steps=[0];oldstep=learner.opt.step
def countstep(*a,**kw):steps[0]+=1;return oldstep(*a,**kw)
learner.opt.step=countstep;torch.cuda.synchronize();st=time.time();logs=learner.update(nb,4096,202611170458);torch.cuda.synchronize();result['throwaway_update_smoke']=dict(status='PASS',rows=4096,epochs=1,optimizer_steps=steps[0],seconds=time.time()-st,token_budget=8192,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),model_exported=False,official_weights_modified=False,note='one cold AdamW step on throwaway learner, real PPO targets and microbatching; not steady-state throughput, not a trained candidate policy');assert steps[0]==1
(D/'gradient_metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False));(D/'GRADIENT_DONE').write_text('COMPLETE\n');print(json.dumps(result,indent=2))
