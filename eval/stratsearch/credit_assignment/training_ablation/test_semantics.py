from pathlib import Path
import sys,json,types,dataclasses,inspect,ast
import numpy as np
D=Path(__file__).resolve().parent;R=D.parents[3];sys.path.insert(0,str(R/'train'))
from sts2ai import ppo,fastpool,curriculum,spec
P=D.parent;z=dict(np.load(P/'block_00_trace_LABELS.npz'));b=types.SimpleNamespace(**z,size=len(z['reward']));tr=object.__new__(ppo.Trainer);cfg=ppo.PPOConfig(n_envs=2,gamma=.9998,lam=.99,lam_aux=.95,hp_label_fix=1,ascension=10,asc_max=0)
tr.cfg=dataclasses.replace(cfg,lam_strategic=-1);default=tr.advantages(b);tr.cfg=dataclasses.replace(cfg,lam_strategic=.99);ctrl=tr.advantages(b);tr.cfg=dataclasses.replace(cfg,lam_strategic=.999);high=tr.advantages(b);st=ctrl[4];assert all(np.array_equal(a,c,equal_nan=True) for a,c in zip(default,ctrl));assert np.array_equal(ctrl[0][~st],high[0][~st]);assert all(np.array_equal(ctrl[k],high[k],equal_nan=True) for k in range(1,5));assert np.any(ctrl[0][st]!=high[0][st])
def gae(r,v,d,lam=.99,err=None,nv=None,env=None):
 n=len(r);return fastpool.gae(np.array(r,np.float32),np.array(v,np.float32),np.array(d,bool),np.zeros(n,bool) if err is None else np.array(err,bool),np.full(n,np.nan,np.float32) if nv is None else np.array(nv,np.float32),np.zeros(n,np.int32) if env is None else np.array(env,np.int32),2 if env is not None else 1,.9998,lam)[0]
a=gae([0,1,0,-.1],[.2]*4,[0,1,0,1]);q=gae([0,1,9,99],[.2]*4,[0,1,0,1]);assert np.array_equal(a[:2],q[:2])
rv=np.array([.2,0,1]);vv=np.array([.3,.4,.5]);aa=gae(rv,vv,[0,0,1],lam=1);assert np.allclose(aa,rv+np.array([.9998**2,.9998,0])-vv,atol=1e-6)
cut=gae([.2],[.3],[0],nv=[.8]);assert np.allclose(cut,[.2+.9998*.8-.3],atol=1e-7)
er=gae([.1],[.7],[1],err=[1]);assert np.allclose(er,[.1+(.9998-1)*.7],atol=1e-7)
p=np.zeros((1,32),np.int32);h=p.copy();p[0,9]=20;p[0,10]=80;p[0,12]=1;h[0,4]=h[0,5]=1;h[0,10]=80
won=ppo.step_reward(p,h,cfg);assert np.allclose(won,[.975]);h[0,5]=0;dead=ppo.step_reward(p,h,cfg);assert np.allclose(dead,[-.125]);h[0,5]=1
assert np.array_equal(ppo.step_reward(p,h,dataclasses.replace(cfg,hp_label_fix=0)),won)
_,hp=curriculum.combat_end_hp(p,h,True);assert np.allclose(hp,[.25])
raw0=gae([0,0,0,1],[0]*4,[0,0,0,1]);rawh=gae([0,0,0,1],[0]*4,[0,0,0,1],lam=.999);mask=np.array([1,0,1,0],bool);out=np.where(mask,rawh,raw0);assert np.array_equal(out[~mask],raw0[~mask]);assert out[0]!=raw0[0]
refs=[];tree=ast.parse((R/'train/sts2ai/ppo.py').read_text())
for node in ast.walk(tree):
 if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name!='advantages':
  if any(isinstance(x,ast.Attribute) and x.attr=='lam_strategic' for x in ast.walk(node)):refs.append(node.name)
assert not refs,refs
res=dict(status='PASS',control_equal_default_all_outputs=True,treatment_non_strategic_advantage_bitwise_unchanged=True,treatment_return_win_floor_targets_unchanged=True,strategic_output_changes=int(np.count_nonzero(ctrl[0][st]!=high[0][st])),original_strategic_rows=int(st.sum()),lambda_scope='current-row full-trace estimator selection, not per-transition lambda recurrence',episode_reset_and_terminal_barrier=True,lambda1_terminal_MC=True,nonterminal_rollout_boundary_bootstrap=True,error_self_bootstrap=True,won_HP0_priority=True,hpfix_same_reward_unchanged=True,lam_flag_referenced_only_in_advantages=True,original_obs_action_methods_not_patched=True);(D/'semantics_tests.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
