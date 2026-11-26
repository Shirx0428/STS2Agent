import os,sys,json,time,signal,traceback,hashlib,dataclasses,datetime
from pathlib import Path
print('START pre_numpy',flush=True)
import numpy as np
print('START numpy_ok',flush=True)
import torch
print('START torch_ok',flush=True)
D=Path(__file__).resolve().parent;R=D.parents[2];sys.path.insert(0,str(R/'train'))

if (D/'COLLECTION_DONE').exists():raise SystemExit('Refusing to overwrite completed frozen diagnostic data; use a new preregistered directory')
from sts2ai import ppo,shm
from sts2ai.envpool import EnvPool,WorkerConfig
C=json.loads((D/'config.json').read_text());torch.set_num_threads(1);torch.manual_seed(C['seed']);np.random.seed(C['seed']%2**32)
start=time.time();tr=None;blocks=[];actual_seeds=[];prev_heads=cur_heads=episode_ids=None
now=lambda:datetime.datetime.now().astimezone().isoformat()
def save(name,obj):(D/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
def stop(*_):raise TimeoutError('fixed credit diagnostic deadline')
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(min(900,max(1,int(datetime.datetime.fromisoformat(C['deadline_hkt']).timestamp()-time.time()))))
orig_send=EnvPool._send
def send(self,ids,cmd,a=None,b=None):
 if cmd==1:
  for e,s in zip(ids,np.broadcast_to(b,(len(ids),))):actual_seeds.append(dict(env=int(e),numeric_seed=int(s)))
 return orig_send(self,ids,cmd,a,b)
EnvPool._send=send
orig_close=ppo.Trainer._close_pending
def close(self,ids,heads):
 has=self.pend_row[ids]>=0
 if has.any():
  e=ids[has];rr=self.pend_row[e];prev_heads[rr]=self.prev_head[e];cur_heads[rr]=heads[has];episode_ids[rr]=self.episode[e]
 return orig_close(self,ids,heads)
ppo.Trainer._close_pending=close
cfg=ppo.PPOConfig(n_envs=2,steps_per_iter=4096,fixed_update_rows=4096,device='cuda:0',seed=C['seed'],ascension=10,asc_max=0,characters='Ironclad',restart_prob=0,focus=0,hp_label_fix=1,gamma=.9998,lam=.99,lam_aux=.95,token_budget=8192,lr=1e-4,init=str(R/'weights/ironclad_released_ema.pt'),init_mode='weights',init_weights='model',expected_initial_sha256='dfd85ff0f15e4cbdbc58f4c74b0724b771e0131aac78cb75572af644b7004803',out=str(D/'runtime'),seed_protocol='canonical',train_seed_bits=48,reserved_seeds_file=str(D/'excluded.numeric.json'),fail_nonfinite=1)
wcfg=WorkerConfig(sim_dll=str(R/'sim/bin/Release/net9.0/Sts2Sim.dll'),gamebin=str(R/'gamebin/v0.107.1'),ascension=10,extra_args=['--seed-protocol','canonical','--restart-prob','0','--practice-sampler','uncertainty'])
try:
 save('RUNNING.json',dict(pid=os.getpid(),start_hkt=now(),deadline=C['deadline_hkt'],purpose='new fixed replacement diagnostic, not reconstruction of previous lost trajectories'))
 tr=ppo.Trainer(cfg,wcfg);save('runtime_provenance.json',dict(cfg=dataclasses.asdict(cfg),worker=dataclasses.asdict(wcfg),torch=torch.__version__,gpu=torch.cuda.get_device_name(0),initial_tensor_sha256=tr.initial_model_sha256))
 for block in range(C['blocks']):
  t=time.time();b=tr.bufs[0];prev_heads=np.zeros((4096+4,32),np.int32);cur_heads=prev_heads.copy();episode_ids=np.full(4096+4,-1,np.int64);tr.collect(b);n=b.size;assert np.all(episode_ids[:n]>=0);assert np.all(prev_heads[:n,17]==10);assert np.all(cur_heads[:n,27]==0)
  fields=['ntok','nact','env','action','ckey','dtype','logp','value','vwin','vfloor_rem','floor_now','reward','r_wonind','r_floorinc','done','trunc','next_value','next_vwin','next_vfloor_rem','t_hp','boss'];trace={k:getattr(b,k)[:n].copy() for k in fields};trace.update(prev_headers=prev_heads[:n],cur_headers=cur_heads[:n],episode=episode_ids[:n]);np.savez_compressed(D/f'block_{block:02d}_trace_LABELS.npz',**trace)
  T=int(b.ntok[:n].max());A=int(b.nact[:n].max());obs={k:getattr(b,k)[:n,:T if k in ['tc','tn'] else A].copy() for k in ['tc','tn','ac','ar','an']};obs.update(ntok=b.ntok[:n].copy(),nact=b.nact[:n].copy());np.savez_compressed(D/f'block_{block:02d}_public_OBS.npz',**obs)
  a=tr.advantages(b);np.savez_compressed(D/f'block_{block:02d}_original_TARGETS.npz',adv=a[0],ret=a[1],t_win=a[2],t_floor=a[3],strategic=a[4])
  row=dict(block=block,rows=n,terminal=int(np.count_nonzero(b.done[:n]&~b.trunc[:n])),truncated=int(np.count_nonzero(b.trunc[:n])),wins=int(b.r_wonind[:n].sum()),seconds=time.time()-t);blocks.append(row);save('progress.json',dict(blocks=blocks,actual_seeds=actual_seeds,elapsed_seconds=time.time()-start));print(json.dumps(row),flush=True)
  assert sum(p.stat().st_size for p in D.glob('*.npz'))<C['max_artifact_bytes'],'artifact budget'
 assert tr.learner.updates==0;assert tr.engine_errors_total==0
 excluded=set(json.loads((D/'excluded.numeric.json').read_text()));assert all(x['numeric_seed'] not in excluded for x in actual_seeds)
 save('collection_summary.json',dict(status='COMPLETE',blocks=blocks,actual_seeds=actual_seeds,elapsed_seconds=time.time()-start,end_hkt=now(),engine_errors=tr.engine_errors_total,optimizer_updates=tr.learner.updates,prior_32776_reconstructed=False,initial_tensor_sha256=tr.initial_model_sha256));(D/'COLLECTION_DONE').write_text('COMPLETE '+now()+'\n')
except BaseException as e:
 save('collection_failure.json',dict(error=repr(e),traceback=traceback.format_exc(),blocks=blocks,end_hkt=now()));(D/'COLLECTION_DONE').write_text('FAILED '+now()+'\n');traceback.print_exc();raise
finally:
 if tr is not None:tr.close();tr.tb.close()
