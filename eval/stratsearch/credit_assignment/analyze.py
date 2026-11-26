from pathlib import Path
import sys,json,hashlib,datetime,collections,csv
import numpy as np
D=Path(__file__).resolve().parent;R=D.parents[2];sys.path.insert(0,str(R/'train'))
from sts2ai import fastpool,spec,ppo
C=json.loads((D/'config.json').read_text());assert (D/'COLLECTION_DONE').read_text().startswith('COMPLETE')
G=.9998;L=.99;LH=.999
NAMES={v:k for k,v in vars(spec.DecisionType).items() if isinstance(v,int)}
def save(n,x):(D/n).write_text(json.dumps(x,indent=2,allow_nan=False))
def stat(x):
 x=np.asarray(x);x=x[np.isfinite(x)]
 return dict(n=int(len(x)),mean=float(x.mean()),std=float(x.std()),min=float(x.min()),p10=float(np.quantile(x,.1)),median=float(np.median(x)),p90=float(np.quantile(x,.9)),max=float(x.max())) if len(x) else None
def corr(x,y):
 ok=np.isfinite(x)&np.isfinite(y);x=x[ok];y=y[ok]
 return float(np.corrcoef(x,y)[0,1]) if len(x)>2 and x.std()>1e-12 and y.std()>1e-12 else None
def gae(t,reward,lam):return fastpool.gae(reward,t['value'],t['done'],t['trunc'],t['next_value'],t['env'],2,G,lam)[0]
def norm(a,m):
 a=a.copy()
 for mm in [m,~m]:
  if mm.sum()>1:a[mm]=(a[mm]-a[mm].mean())/(a[mm].std()+1e-8)
 return a
blocks=[];maxerr=0.;rewarderr=0.;decomp=[];offset=0
for b in range(C['blocks']):
 t=dict(np.load(D/f'block_{b:02d}_trace_LABELS.npz'));o=dict(np.load(D/f'block_{b:02d}_original_TARGETS.npz'));n=len(t['reward']);h=t['cur_headers'];p=t['prev_headers'];st=np.isin(t['dtype'],list(spec.DecisionType.STRATEGIC));a0=gae(t,t['reward'],L);ah=gae(t,t['reward'],LH);a1=np.where(st,ah,a0);an0=norm(a0,st);an1=norm(a1,st);maxerr=max(maxerr,float(np.max(np.abs(an0-o['adv']))));assert np.allclose(an0,o['adv'],atol=2e-6)
 ended=(h[:,4]!=0)&(h[:,15]==0);terminal=np.where(ended,np.where(h[:,5]!=0,1.,-.1),0.).astype(np.float32)
 floor=.01*np.maximum(0,h[:,8]-p[:,8]);boss=.1*np.maximum(0,h[:,18]-p[:,18]);elite=.02*np.maximum(0,h[:,19]-p[:,19]);phi0=.1*p[:,9]/np.maximum(1,p[:,10]);phi1=np.where(ended,0.,.1*h[:,9]/np.maximum(1,h[:,10]));hp=G*phi1-phi0;rs=floor+boss+elite+terminal+hp;rewarderr=max(rewarderr,float(np.max(np.abs(rs-t['reward']))));assert np.allclose(rs,t['reward'],atol=1e-7)
 noend=t['reward']-terminal;a_no=gae(t,noend,L);hi_no=gae(t,noend,LH);alt_no=np.where(st,hi_no,a_no)
 t.update(block=np.full(n,b),local_row=np.arange(n),global_row=np.arange(offset,offset+n),strategic=st,deckbuilding=np.isin(t['dtype'],[3,7,8])|((t['dtype']==2)&(p[:,12]==0)),a0=a0,a1=a1,an0=an0,an1=an1,a_noend=a_no,a1_noend=alt_no,terminal_component=terminal,floor_component=floor,boss_component=boss,elite_component=elite,hp_component=hp,mc=np.full(n,np.nan),mc_noend=np.full(n,np.nan),y_win=np.full(n,np.nan),complete=np.zeros(n,bool),remaining=np.full(n,-1),boot_bias_identity=np.full(n,np.nan),identity_error=np.full(n,np.nan),original_t_win=o['t_win'],original_t_floor=o['t_floor']);blocks.append(t);offset+=n
 assert np.array_equal(o['strategic'],st)
A={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]};n=len(A['reward']);roots=collections.defaultdict(list)
for i,(e,ep) in enumerate(zip(A['env'],A['episode'])):roots[(int(e),int(ep))].append(i)
rootrows=[]
for root,inds in roots.items():
 ii=np.asarray(inds);doneinds=ii[A['done'][ii]];trunc=bool(A['trunc'][ii].any());complete=len(doneinds)==1 and doneinds[-1]==ii[-1] and not trunc
 r=dict(root_env=root[0],episode=root[1],rows=len(ii),complete=complete,truncated=trunc,won=None,first_step=int(A['prev_headers'][ii[0],23]),last_step=int(A['cur_headers'][ii[-1],23]))
 if complete:
  y=float(A['r_wonind'][ii[-1]]);r['won']=int(y);v=0.;vn=0.
  for lag,j in enumerate(ii[::-1]):
   v=float(A['reward'][j])+G*v;vn=float(A['reward'][j]-A['terminal_component'][j])+G*vn;A['mc'][j]=v;A['mc_noend'][j]=vn;A['complete'][j]=True;A['y_win'][j]=y;A['remaining'][j]=lag
  # Identity: GAE-MC residual is a lambda-weighted sum of future realized-MC baseline errors.
  for bno in sorted(set(A['block'][ii])):
   jj=ii[A['block'][ii]==bno];acc=0.;has=False
   for j in jj[::-1]:
    if A['done'][j]:bias=0.
    else:
     loc=int(np.searchsorted(ii,j));nx=int(ii[loc+1]);enext=float(A['value'][nx]-A['mc'][nx])
     if has:bias=G*(1-L)*enext+G*L*acc
     else:
      nv=float(A['next_value'][j]);assert np.isfinite(nv);bias=G*(nv-float(A['mc'][nx]))
    A['boot_bias_identity'][j]=bias;A['identity_error'][j]=A['a0'][j]-(A['mc'][j]-A['value'][j]+bias);acc=bias;has=True
  disc=G**np.arange(len(ii));r['discounted_components']={k:float(np.sum(A[k][ii]*disc)) for k in ['terminal_component','floor_component','boss_component','elite_component','hp_component']};r['start_phi']=float(.1*A['prev_headers'][ii[0],9]/max(1,A['prev_headers'][ii[0],10]));r['potential_telescoping_error']=r['discounted_components']['hp_component']+r['start_phi']
 rootrows.append(r)
complete=A['complete'];mcadv=A['mc']-A['value'];boot=A['a0']-mcadv;idemax=float(np.nanmax(np.abs(A['identity_error'])));assert idemax<2e-4,idemax
masks=dict(all=np.ones(n,bool),ppo_strategic=A['strategic'],combat=A['dtype']==1,other_non_strategic=(~A['strategic'])&(A['dtype']!=1),deckbuilding=A['deckbuilding'],noncombat_cardselect=(A['dtype']==2)&(A['prev_headers'][:,12]==0))
metrics={}
for name,m in masks.items():
 cm=m&complete;nc=int(cm.sum());delta=A['a0']-A['a_noend'];metrics[name]=dict(rows=int(m.sum()),fraction=float(m.mean()),complete_rows=nc,rows_with_multiple_actions=int(np.sum(m&(A['nact']>1))),chosen_action_surprisal=stat(-A['logp'][m]),raw_advantage=stat(A['a0'][m]),higher_lambda_raw_advantage=stat(A['a1'][m]),normalized_advantage=stat(A['an0'][m]),normalized_sign_flip_fraction=float(np.mean((A['an0'][m]>0)!=(A['an1'][m]>0))) if m.any() else None,raw_sign_flip_fraction=float(np.mean((A['a0'][m]>0)!=(A['a1'][m]>0))) if m.any() else None,normalized_abs_adv_mass=float(np.sum(abs(A['an0'][m]))/max(1e-20,np.sum(abs(A['an0'])))),normalized_squared_adv_mass=float(np.sum(A['an0'][m]**2)/max(1e-20,np.sum(A['an0']**2))),initial_ratio1_scalar_actor_loss=float(-A['an0'][m].sum()/n),raw_adv_correlation_without_explicit_terminal=corr(A['a0'][cm],A['a_noend'][cm]),remaining_callbacks_complete=stat(A['remaining'][cm]),raw_adv_correlation_with_realized_mc_residual=corr(A['a0'][cm],mcadv[cm]),higher_lambda_correlation_with_realized_mc_residual=corr(A['a1'][cm],mcadv[cm]),bootstrap_mc_reference_error=stat(boot[cm]),direct_explicit_terminal_effect=stat(delta[cm]),baseline_error_vs_terminal_effect_correlation=corr(boot[cm],delta[cm]),terminal_effect_exceeds_bootstrap_reference_error_fraction=float(np.mean(abs(delta[cm])>abs(boot[cm]))) if nc else None,adv_sign_changed_removing_explicit_terminal_fraction=float(np.mean((A['a0'][cm]>0)!=(A['a_noend'][cm]>0))) if nc else None,realized_mc_residual=stat(mcadv[cm]),raw_adv_correlation_with_outcome_CONF0UNDED=corr(A['a0'][cm],A['y_win'][cm]),value_vs_realized_return_bias=stat((A['value']-A['mc'])[cm]))
 if nc:
  pw=np.clip(A['vwin'][cm],1e-7,1-1e-7);yy=A['y_win'][cm];metrics[name]['state_pwin_Brier_nodeweighted']=float(np.mean((pw-yy)**2));metrics[name]['state_pwin_logloss_nodeweighted']=float(-np.mean(yy*np.log(pw)+(1-yy)*np.log(1-pw)))
# Node-distribution outcome association, not action causal effects. Report within floor and per-root summaries too.
by_type={NAMES.get(int(t),str(t)):dict(rows=int(np.sum(A['dtype']==t)),ppo_strategic=bool(int(t) in spec.DecisionType.STRATEGIC),raw_adv=stat(A['a0'][A['dtype']==t]),normalized_adv=stat(A['an0'][A['dtype']==t])) for t in sorted(set(A['dtype']))}
by_act=[]
for act in sorted(set(A['prev_headers'][:,6])):
 for name in ['ppo_strategic','combat','deckbuilding']:
  mm=masks[name]&complete&(A['prev_headers'][:,6]==act);by_act.append(dict(act_index=int(act),group=name,rows=int(mm.sum()),adv_outcome_correlation=corr(A['a0'][mm],A['y_win'][mm]),mean_adv=float(A['a0'][mm].mean()) if mm.any() else None))
# Fixed root bootstrap, correlations and sign-flip fraction, using all completed outcomes not winners only.
rng=np.random.default_rng(202611170456);rr=[np.asarray(v) for v in roots.values() if A['complete'][v[0]]];cis={}
for name in ['ppo_strategic','combat','deckbuilding']:
 vals=[]
 for _ in range(500):
  jj=np.concatenate([rr[k] for k in rng.integers(0,len(rr),len(rr))]);jj=jj[masks[name][jj]]
  if len(jj):vals.append(float(np.mean((A['an0'][jj]>0)!=(A['an1'][jj]>0))))
 cis[name]=dict(normalized_sign_flip_root_bootstrap95=list(np.quantile(vals,[.025,.975])),independent_complete_roots=len(rr))
# Save all recomputed labels separately; public features are never expanded with outcomes.
np.savez_compressed(D/'derived_LABELS.npz',**{k:A[k] for k in ['block','local_row','global_row','env','episode','strategic','deckbuilding','a0','a1','an0','an1','a_noend','a1_noend','mc','mc_noend','complete','y_win','remaining','boot_bias_identity','identity_error']})
save('roots.json',rootrows)
S=dict(status='COMPLETE',hkt=datetime.datetime.now().astimezone().isoformat(),rows=n,roots=len(rootrows),complete_roots=sum(r['complete'] for r in rootrows),complete_wins=sum(r['won']==1 for r in rootrows),truncated_roots=sum(r['truncated'] for r in rootrows),right_censored_roots=sum(not r['complete'] and not r['truncated'] for r in rootrows),prior_exact_32776_reconstructed=False,maximum_original_advantage_reproduction_error=maxerr,maximum_reward_decomposition_error=rewarderr,maximum_realized_MC_bootstrap_identity_error=idemax,maximum_HP_potential_telescoping_error=max(abs(r['potential_telescoping_error']) for r in rootrows if r['complete']),groups=metrics,decision_types=by_type,stratified_by_act=by_act,root_bootstrap=cis,reward_components_complete_roots={k:stat([r['discounted_components'][k] for r in rootrows if r['complete']]) for k in ['terminal_component','floor_component','boss_component','elite_component','hp_component']},caveats=['realized MC reference is noisy single on-policy trajectory, not true expected V or action advantage','MC closeness of high lambda partly tautological, not win-rate evidence','terminal-signal ablation removes only explicit r_win/r_death, not outcome information embedded in floor/boss/potential/learned bootstrap','cross-node and outcome correlations confounded by state/act/survival and shared-root dependence; no causal action ranking','original PPO normalizes advantages separately by STRATEGIC versus complement, not solely combat; no PopArt/value normalization found','noncombat CardSelect is excluded from official STRATEGIC set','fresh-only A10 frozen stochastic policy; not historical mixed/restart PPO distribution; no parameter updates'])
S['reward_components_by_outcome']={str(y):{k:stat([r['discounted_components'][k] for r in rootrows if r['complete'] and r['won']==y]) for k in ['terminal_component','floor_component','boss_component','elite_component','hp_component']} for y in [0,1]}
save('metrics.json',S);print(json.dumps({k:v for k,v in S.items() if k not in ['groups','decision_types','stratified_by_act','root_bootstrap','reward_components_complete_roots','caveats']},indent=2))
