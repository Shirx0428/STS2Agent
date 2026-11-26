import os,sys,json,time,datetime,signal,traceback,hashlib,dataclasses,collections
from pathlib import Path
import numpy as np
import torch
D=Path(__file__).resolve().parent;R=D.parents[3];sys.path.insert(0,str(R/'train'))
from sts2ai import ppo,shm
from sts2ai.envpool import EnvPool,WorkerConfig
M=json.loads((D/'manifest.json').read_text());arm=sys.argv[1];attempt=int(sys.argv[2]);deadline=float(sys.argv[3]);resume=None if len(sys.argv)<5 else Path(sys.argv[4]);A=next(a for a in M['arms'] if a['name']==arm);out=R/A['out'];out.mkdir(parents=True,exist_ok=True);schedule=json.loads((D/'train_seed_schedule.json').read_text());cursor=0;counts=dict(optimizer_steps=0,ema_steps=0);tr=None;asc=collections.Counter();char=collections.Counter();practice=0;actualresets=0;start=time.time()
def now():return datetime.datetime.now().astimezone().isoformat()
def atomic(p,obj):
 p=Path(p);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(obj,indent=2,allow_nan=False));q.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if resume:
 ss=json.loads(resume.with_suffix('.state.json').read_text());assert sha(resume)==ss['checkpoint_sha256'];cursor=ss['seed_cursor'];counts.update(ss['counts'])
C=M['common'].copy();C.update(out=str(out),lam_strategic=A['lam_strategic'],reserved_seeds_file=str(D/'excluded.numeric.json'),init=str(resume or R/'weights/ironclad_released_ema.pt'),init_mode='resume' if resume else 'weights');cfg=ppo.PPOConfig(**C)
wcfg=WorkerConfig(sim_dll=str(R/'sim/bin/Release/net9.0/Sts2Sim.dll'),gamebin=str(R/'gamebin/v0.107.1'),ascension=10,extra_args=['--seed-protocol','canonical','--restart-prob','0','--practice-sampler','uncertainty'])
orig_reset=EnvPool.reset

def reset(self,ids,character=-1,ascension=None,situation=None,game_seeds=None):
 global cursor,actualresets
 assert game_seeds is None,'unexpected externally supplied seeds';ids=np.atleast_1d(np.asarray(ids,np.int32));n=len(ids);assert cursor+n<=len(schedule),'frozen train seed schedule exhausted';seeds=np.asarray(schedule[cursor:cursor+n],np.int64)
 with (out/f'resets_attempt{attempt}.jsonl').open('a') as log:
  for e,s in zip(ids,seeds):log.write(json.dumps(dict(schedule_index=cursor,env=int(e),numeric_seed=int(s)))+'\n');cursor+=1;actualresets+=1
 return orig_reset(self,ids,character,ascension,situation,game_seeds=seeds)
EnvPool.reset=reset
orig_close=ppo.Trainer._close_pending
def observe(self,ids,heads):
 global practice
 has=self.pend_row[ids]>=0
 if has.any():
  h=heads[has]
  for a in h[:,shm.H_ASCENSION]:asc[int(a)]+=1
  for a in h[:,shm.H_CHARACTER]:char[int(a)]+=1
  practice+=int(np.count_nonzero(h[:,shm.H_RESTART]));assert np.all(h[:,shm.H_ASCENSION]==10);assert np.all(h[:,shm.H_CHARACTER]==0);assert not np.any(h[:,shm.H_RESTART])
 return orig_close(self,ids,heads)
ppo.Trainer._close_pending=observe

def stop(*_):raise InterruptedError('bounded driver termination')
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
torch.set_num_threads(1);torch.manual_seed(cfg.seed);np.random.seed(cfg.seed);torch.backends.cuda.matmul.allow_tf32=True

def checkpoint(label):
 p=out/(label+'.pt');tr.save(str(p));state=dict(arm=arm,attempt=attempt,iter=tr.iter,trained_rows=tr.trained_steps,collected_rows=tr.total_steps,counts=counts.copy(),seed_cursor=cursor,checkpoint_sha256=sha(p),cfg=dataclasses.asdict(cfg),initial_tensor_sha256=tr.initial_model_sha256,ascension_counts=dict(asc),character_counts=dict(char),practice_rows=practice,engine_errors=tr.engine_errors_total,hkt=now(),resume_contract='model/optimizer/EMA/update_rng/Torch_rng restored; game workers/in-flight runs reset, fresh next scheduled roots, not bitwise trajectory resume');atomic(p.with_suffix('.state.json'),state);return state
try:
 atomic(out/f'attempt{attempt}.START.json',dict(pid=os.getpid(),hkt=now(),deadline=deadline,resume=str(resume) if resume else None,cfg=dataclasses.asdict(cfg),worker=dataclasses.asdict(wcfg)))
 tr=ppo.Trainer(cfg,wcfg);assert tr.initial_model_sha256==M['initial_model_sha256'];assert tr.trained_steps==tr.iter*8192
 original_step=tr.opt.step;original_ema=tr.learner._update_ema
 def optstep(*a,**kw):
  v=original_step(*a,**kw);counts['optimizer_steps']+=1;return v
 def emastep(*a,**kw):
  v=original_ema(*a,**kw);counts['ema_steps']+=1;return v
 tr.opt.step=optstep;tr.learner._update_ema=emastep
 atomic(out/'ACTIVE.json',dict(pid=os.getpid(),worker_pids=[w.proc.pid for w in tr.pool.workers],arm=arm,attempt=attempt,deadline_hkt=datetime.datetime.fromtimestamp(deadline).astimezone().isoformat(),start_hkt=now(),cfg=dataclasses.asdict(cfg)))
 if not resume:checkpoint('iter_000000')
 while tr.iter<32:
  if (D/'STOP_REQUEST').exists() or time.time()>deadline-30:break
  t=time.time();sps,batch=tr.collect(tr.bufs[0]);collect_s=time.time()-t;assert tr.engine_errors_total==0
  if time.time()>deadline-20 or (D/'STOP_REQUEST').exists():break
  t=time.time();logs=tr.update(tr.bufs[0]);update_s=time.time()-t;tr._log(tr.bufs[0],sps,batch,collect_s,update_s,dict(tr.timing),logs)
  assert tr.trained_steps==tr.iter*8192;assert counts['optimizer_steps']==tr.iter*4;assert counts['ema_steps']==tr.iter*4
  prog=dict(arm=arm,attempt=attempt,iter=tr.iter,target_updates=32,trained_rows=tr.trained_steps,target_trained_rows=262144,collected_rows=tr.total_steps,optimizer_steps=counts['optimizer_steps'],ema_steps=counts['ema_steps'],seed_cursor=cursor,ascension_counts=dict(asc),character_counts=dict(char),practice_rows=practice,engine_errors=tr.engine_errors_total,collect_seconds=collect_s,update_seconds=update_s,hkt=now(),elapsed_attempt_seconds=time.time()-start)
  atomic(out/'progress.json',prog)
  with (out/'updates.jsonl').open('a') as f:f.write(json.dumps(prog)+'\n')
  if tr.iter%8==0:checkpoint(f'iter_{tr.iter:06d}')
 if tr.iter==32:
  state=checkpoint('final');tr.save(str(out/'latest.pt'));atomic(out/'DONE.json',dict(status='COMPLETE',state=state,hkt=now()))
 else:atomic(out/f'attempt{attempt}.STOPPED.json',dict(iter=tr.iter,reason='deadline_or_STOP_REQUEST',counts=counts,hkt=now()))
except BaseException as e:
 atomic(out/f'attempt{attempt}.FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),iter=getattr(tr,'iter',None),counts=counts,seed_cursor=cursor,hkt=now()));traceback.print_exc();raise
finally:
 if tr is not None:tr.close();tr.tb.close()
