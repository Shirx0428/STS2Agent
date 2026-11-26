import os,sys,time,json,hashlib,datetime,traceback,signal,dataclasses,collections,types
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parents[2];sys.path.insert(0,str(R/'train'))
import numpy as np
import torch
from sts2ai import ppo,curriculum,shm
from sts2ai.envpool import WorkerConfig,EnvPool
C=json.loads((D/'audit_config.json').read_text());torch.set_num_threads(1);torch.manual_seed(C['seed']);np.random.seed(C['seed']%2**32)
start=time.time();tr=None;events=[];blocks=[];actual_seeds=[];counts=collections.Counter();asc=collections.Counter();gradient=None
now=lambda:datetime.datetime.now().astimezone().isoformat()
def save(name,obj):(D/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
def modelsha(model):
 h=hashlib.sha256()
 for name,t in sorted(model.state_dict().items()):h.update(name.encode());h.update(str(tuple(t.shape)).encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def alarm(*_):raise TimeoutError('predeclared audit deadline')
signal.signal(signal.SIGTERM,alarm);signal.signal(signal.SIGALRM,alarm);signal.alarm(max(1,min(900,int(datetime.datetime.fromisoformat(C['absolute_audit_deadline_hkt']).timestamp()-time.time()))))
orig_send=EnvPool._send
def observe_send(self,ids,cmd,a=None,b=None):
 if cmd==1:
  for seed in np.broadcast_to(b,(len(ids),)):actual_seeds.append(int(seed))
 return orig_send(self,ids,cmd,a,b)
EnvPool._send=observe_send
cfg=ppo.PPOConfig(n_envs=2,steps_per_iter=4096,fixed_update_rows=4096,device='cuda:0',ascension=10,asc_max=0,characters='Ironclad',seed=C['seed'],out=str(D/'audit_runtime'),init=str(R/C['initial_weights']),init_mode='weights',init_weights='model',expected_initial_sha256=C['expected_initial_tensor_sha256'],hp_label_fix=1,restart_prob=.5,focus=1,focus_sampler='failure',practice_sampler='uncertainty',mask_unavailable_restarts=1,boss2_situation=0,fight_outcome=0,practice_repeats=1,token_budget=8192,gamma=.9998,lam=.99,aux_coef=.2,lr=1e-4,seed_protocol='canonical',train_seed_bits=48,reserved_seeds_file=str(D/'reserved_and_prior.numeric.json'),fail_nonfinite=1)
cfg0=dataclasses.replace(cfg,hp_label_fix=0)
wcfg=WorkerConfig(sim_dll=str(R/'sim/bin/Release/net9.0/Sts2Sim.dll'),gamebin=str(R/'gamebin/v0.107.1'),ascension=10,extra_args=['--seed-protocol','canonical','--practice-sampler','uncertainty'])
orig_close=ppo.Trainer._close_pending
all_events=[];reward_differences=0

def close_pending(self,ids,heads):
 global reward_differences
 has=self.pend_row[ids]>=0
 if has.any():
  e,h=ids[has],heads[has];p=self.prev_head[e].copy();f0,h0=curriculum.combat_end_hp(p,h,False);f1,h1=curriculum.combat_end_hp(p,h,True)
  assert np.array_equal(f0,f1)
  reward_differences+=int(np.count_nonzero(ppo.step_reward(p,h,cfg0)!=ppo.step_reward(p,h,cfg)))
  for av in h[:,shm.H_ASCENSION]:asc[int(av)]+=1
  keys=self._ckey(e,p)
  for j in np.flatnonzero(f1):
   item=dict(block=len(blocks),key=int(keys[j]),env=int(e[j]),hp0=float(h0[j]),hp1=float(h1[j]),prev=p[j].tolist(),cur=h[j].tolist())
   events.append(item);all_events.append(item)
  for j in range(len(h)):
   if h[j,shm.H_DONE] or h[j,shm.H_ERROR]:
    counts['terminal_headers']+=1;counts['engine_errors']+=int(h[j,shm.H_ERROR]!=0);counts['won_headers']+=int(h[j,shm.H_WON]!=0);counts['won_zero_terminal_hp']+=int(h[j,shm.H_WON]!=0 and h[j,shm.H_HP]==0);counts['terminal_practice']+=int(h[j,shm.H_RESTART]!=0)
 return orig_close(self,ids,heads)
ppo.Trainer._close_pending=close_pending

def grad_audit(b,t0,t1,idx):
 # Explicitly enriched diagnostic, not an unbiased estimate of full-batch gradient.
 keep=np.asarray(idx,dtype=np.int64);nb=ppo.Rollout(len(keep))
 for field in ['tc','tn','ac','ar','an','ntok','nact']:getattr(nb,field)[:len(keep)]=getattr(b,field)[keep]
 nb.size=len(keep);db=ppo.DeviceRollout(nb,len(keep),tr.dev,{})
 obs,_=db.batch(np.arange(len(keep),dtype=np.int64));saved={k:v.detach().cpu().numpy() for k,v in obs.items()};saved.update(hp0=t0[keep],hp1=t1[keep],source_rows=keep);np.savez_compressed(D/'gradient_real_batch.npz',**saved)
 grads=[];losses=[];before=modelsha(tr.model)
 for target in [t0[keep],t1[keep]]:
  tr.model.zero_grad(set_to_none=True);o=tr.model(**obs);hp=torch.tensor(target,device=tr.dev,dtype=torch.float32);loss=.2*((o['v_hp'].float()-hp)**2).mean();loss.backward();losses.append(float(loss.detach()));grads.append({n:(None if p.grad is None else p.grad.detach().cpu().clone()) for n,p in tr.model.named_parameters()})
 out={};groups=collections.defaultdict(lambda:[0.,0.,0.,0])
 for n,_ in tr.model.named_parameters():
  g0,g1=grads[0][n],grads[1][n];group=n.split('.')[0]
  if g0 is None and g1 is None:groups[group][3]+=1;continue
  a=torch.zeros_like(g1) if g0 is None else g0;b_=torch.zeros_like(g0) if g1 is None else g1
  groups[group][0]+=float((a*a).sum());groups[group][1]+=float((b_*b_).sum());groups[group][2]+=float(((b_-a)**2).sum())
 for g,v in groups.items():out[g]=dict(norm_hp0=v[0]**.5,norm_hp1=v[1]**.5,norm_delta=v[2]**.5,parameters_unused_by_hp=int(v[3]))
 assert before==modelsha(tr.model);tr.model.zero_grad(set_to_none=True)
 return dict(block=len(blocks),rows=len(keep),changed_rows=int(np.count_nonzero(t0[keep]!=t1[keep])),selection='first up to16 changed + first48 unchanged finite-HP rows; deliberately enriched, not whole-rollout gradient estimate',precision='FP32 HP-only auxiliary loss, coefficient0.2; all other component values/targets invariant on same fixed batch',loss0=losses[0],loss1=losses[1],gradient_groups=out,model_tensor_sha_before=before,model_tensor_sha_after=modelsha(tr.model),optimizer_updates=tr.learner.updates)
try:
 save('RUNNING.json',dict(pid=os.getpid(),start_hkt=now(),deadline=C['absolute_audit_deadline_hkt'],mode='no-update same-batch audit'))
 tr=ppo.Trainer(cfg,wcfg);initial=modelsha(tr.model);assert initial==C['expected_initial_tensor_sha256'],initial
 save('runtime_provenance.json',dict(cfg=dataclasses.asdict(cfg),worker=dataclasses.asdict(wcfg),initial_model_sha=initial,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),worker_pids=[w.proc.pid for w in tr.pool.workers] if hasattr(tr.pool,'workers') else [],start_hkt=now()))
 for block in range(C['audit_blocks']):
  events.clear();s=time.time();b=tr.bufs[0];tr.collect(b);n=b.size;t1=b.t_hp[:n].copy();t0=t1.copy();event1={v['key']:v['hp1'] for v in events};event0={v['key']:v['hp0'] for v in events}
  for key,v in event1.items():
   mask=b.ckey[:n]==key
   assert np.allclose(t1[mask],v,equal_nan=True)
   t0[mask]=event0[key]
  finite=np.isfinite(t1);changed=finite&(t0!=t1);tr.cfg=cfg0;adv0=tr.advantages(b);tr.cfg=cfg;adv1=tr.advantages(b);assert all(np.array_equal(x,y,equal_nan=True) for x,y in zip(adv0,adv1))
  if gradient is None and changed.any():
   idx=np.concatenate([np.flatnonzero(changed)[:16],np.flatnonzero(finite&~changed)[:48]]);gradient=grad_audit(b,t0,t1,idx);save('gradient.json',gradient)
  row=dict(block=block,rows=n,labeled_rows=int(finite.sum()),changed_rows=int(changed.sum()),finished_combats=len(events),changed_combats=sum(v['hp0']!=v['hp1'] for v in events),label_delta_sum=float(np.abs(t1[changed]-t0[changed]).sum()),max_label_delta=float(np.max(np.abs(t1[changed]-t0[changed]))) if changed.any() else 0.,advantages_returns_win_floor_identical=True,seconds=time.time()-s)
  blocks.append(row);print(json.dumps(row),flush=True);save('progress.json',dict(blocks=blocks,counts=counts,elapsed_seconds=time.time()-start,ascensions=asc,actual_numeric_seeds=actual_seeds))
 final=modelsha(tr.model);assert final==initial;assert tr.learner.updates==0;assert set(asc)=={10};assert reward_differences==0
 excluded=set(json.loads((D/'reserved_and_prior.numeric.json').read_text()));assert not(set(actual_seeds)&excluded)
 totals={k:sum(v[k] for v in blocks) for k in ['rows','labeled_rows','changed_rows','finished_combats','changed_combats','label_delta_sum']};totals.update(changed_all_rows_fraction=totals['changed_rows']/totals['rows'],changed_labeled_rows_fraction=totals['changed_rows']/totals['labeled_rows'],changed_combat_fraction=totals['changed_combats']/totals['finished_combats'])
 save('summary.json',dict(status='COMPLETE',start_unix=start,end_hkt=now(),elapsed_seconds=time.time()-start,blocks=blocks,totals=totals,terminal_counts=counts,ascensions=asc,actual_numeric_seeds=actual_seeds,seed_exclusion_intersection=[],reward_differences=reward_differences,gradient=gradient,initial_model_sha=initial,final_model_sha=final,optimizer_updates=tr.learner.updates,engine_errors=tr.engine_errors_total,limitations=['fixed official stochastic training-policy collection, not greedy evaluation','restart/failure focus enabled; finite cold pool may not use requested practice','one small sample; shared-gradient difference is not proof HPfix improves win rate','terminal fixed target is last decision HP, not exact post-final-attack actual HP']))
 (D/'DONE').write_text('COMPLETE '+now()+'\n')
except BaseException as ex:
 save('failure.json',dict(error=repr(ex),traceback=traceback.format_exc(),blocks=blocks,counts=counts,elapsed_seconds=time.time()-start,end_hkt=now()));(D/'DONE').write_text('FAILED '+now()+'\n');traceback.print_exc();raise
finally:
 save('real_combat_events.json',all_events)
 if tr is not None:tr.close();tr.tb.close()
