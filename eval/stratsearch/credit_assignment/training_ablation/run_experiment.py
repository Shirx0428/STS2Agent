from pathlib import Path
import os,sys,json,time,datetime,subprocess,signal,hashlib,fcntl,traceback
D=Path(__file__).resolve().parent;R=D.parents[3];M=json.loads((D/'manifest.json').read_text());PY='/home/shi/Software/miniconda/miniconda3/envs/sts2ai/bin/python3';env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',DOTNET_PROCESSOR_COUNT='1',DOTNET_ROOT='/home/shi/.dotnet',STS2_GAMEBIN=str(R/'gamebin/v0.107.1'),PYTHONPATH=str(R/'train'),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True');lock=(D/'DRIVER.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);child=None;events=[];active_arm=None

def now():return datetime.datetime.now().astimezone().isoformat()
def atomic(p,obj):
 p=Path(p);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(obj,indent=2));q.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def terminate_owned(p):
 if p is None or p.poll() is not None:return
 p.terminate()
 try:p.wait(timeout=20)
 except subprocess.TimeoutExpired:
  # Only exact PIDs recorded by this owned training child; never kill WSL bash or broad name patterns.
  if active_arm:
   ap=R/active_arm['out']/'ACTIVE.json'
   if ap.exists():
    for pid in json.loads(ap.read_text()).get('worker_pids',[]):
     try:os.kill(pid,signal.SIGTERM)
     except ProcessLookupError:pass
  p.kill();p.wait(timeout=5)
def signal_stop(*_):raise InterruptedError('driver terminated')
signal.signal(signal.SIGTERM,signal_stop);signal.signal(signal.SIGINT,signal_stop)

def checkpoint_states(arm):
 out=R/arm['out'];res={}
 if out.exists():
  for p in out.glob('iter_*.state.json'):
   s=json.loads(p.read_text());q=p.with_suffix('.pt') if False else Path(str(p).replace('.state.json','.pt'))
   if q.exists() and s['checkpoint_sha256']==sha(q):res[s['iter']]=(q,s)
 return res
try:
 assert json.loads((D/'semantics_tests.json').read_text())['status']=='PASS'
 assert sha(D/'manifest.json')==(D/'manifest.sha256').read_text()
 if(D/'budget_clock.json').exists():clock=json.loads((D/'budget_clock.json').read_text())
 else:
  clock=dict(start_unix=time.time(),start_hkt=now(),training_deadline_unix=time.time()+6000,gpu_retries_used=0);atomic(D/'budget_clock.json',clock)
 deadline=clock['training_deadline_unix'];atomic(D/'DRIVER_RUNNING.json',dict(pid=os.getpid(),hkt=now(),training_deadline_hkt=datetime.datetime.fromtimestamp(deadline).astimezone().isoformat(),manifest_sha256=sha(D/'manifest.json')))
 for arm in M['arms']:
  active_arm=arm;out=R/arm['out'];out.mkdir(parents=True,exist_ok=True)
  states=checkpoint_states(arm)
  if 32 in states:continue
  attempt=len(list(out.glob('attempt*.START.json')))+1;resume=states[max(states)][0] if states else None
  while time.time()<deadline-35 and not(D/'STOP_REQUEST').exists():
   log=out/f'train_attempt{attempt}.log';cmd=[PY,'-u',str(D/'train_arm.py'),arm['name'],str(attempt),str(deadline)]+([str(resume)] if resume else []);t=time.time()
   with log.open('w') as output:
    child=subprocess.Popen(cmd,cwd=R,env=env,stdout=output,stderr=subprocess.STDOUT,start_new_session=True);atomic(D/'driver_progress.json',dict(phase='training',arm=arm['name'],attempt=attempt,pid=child.pid,log=str(log),deadline_hkt=datetime.datetime.fromtimestamp(deadline).astimezone().isoformat(),hkt=now()))
    while child.poll() is None:
     if time.time()>deadline-20 or(D/'STOP_REQUEST').exists():terminate_owned(child);break
     progress=out/'progress.json';last=max(t,progress.stat().st_mtime if progress.exists() else t)
     if time.time()-last>240:
      atomic(out/f'attempt{attempt}.STALL.json',dict(no_progress_seconds=time.time()-last,hkt=now()));terminate_owned(child);break
     time.sleep(3)
   rc=child.returncode;events.append(dict(arm=arm['name'],attempt=attempt,returncode=rc,seconds=time.time()-t,log=str(log)));atomic(D/'training_attempts.json',events);child=None
   states=checkpoint_states(arm)
   if 32 in states:break
   text=log.read_text(errors='ignore');gpuerror=rc in [-4,-11] or any(x in text.lower() for x in ['cuda error','illegal instruction','illegal memory access','device-side assert','cublas_status','cusolver'])
   if not rc or time.time()>=deadline-35 or(D/'STOP_REQUEST').exists():break
   if gpuerror and clock['gpu_retries_used']<1 and states:
    clock['gpu_retries_used']+=1;atomic(D/'budget_clock.json',clock);resume=states[max(states)][0];attempt+=1;atomic(D/'RECOVERY.json',dict(arm=arm['name'],resume=str(resume),gpu_retries_used=clock['gpu_retries_used'],deadline_unchanged=deadline,hkt=now(),caveat='worker state reset; new scheduled fresh roots, in-flight old runs discarded'));continue
   atomic(D/'TRAINING_FAILURE.json',dict(arm=arm['name'],returncode=rc,gpu_classified=gpuerror,log=str(log),hkt=now()));raise RuntimeError(f'training failed without allowed saved-checkpoint recovery: {arm["name"]}')
  if time.time()>deadline-35 or(D/'STOP_REQUEST').exists():break
 allstates={a['name']:checkpoint_states(a) for a in M['arms']};common=set(allstates['control'])&set(allstates['higher']);common={k for k in common if k>0 and k%8==0};prefix=max(common) if common else 0
 summary=dict(status='COMPLETE' if all(32 in ss for ss in allstates.values()) else 'INCOMPLETE_COMMON_PREFIX',common_update_prefix=prefix,planned_updates=32,training_wall_seconds=time.time()-clock['start_unix'],actual_available_prefixes={a:sorted(s) for a,s in allstates.items()},selected_checkpoints={a:dict(path=str(s[prefix][0]),state=s[prefix][1]) for a,s in allstates.items()} if prefix else {},gpu_retries_used=clock['gpu_retries_used'],hkt=now(),note='same trained-row/optimizer-step common checkpoint only; do not compare unequal32-vs24 budgets')
 atomic(D/'training_summary.json',summary)
 if not prefix or(D/'STOP_REQUEST').exists():raise RuntimeError('no positive common checkpoint prefix or explicit STOP; skip evaluation')
 exports=dict(official=dict(path=str(R/'weights/ironclad.bin'),sha256=sha(R/'weights/ironclad.bin')));X=D/'exports';X.mkdir(exist_ok=True)
 for name in ['control','higher']:
  remaining=deadline-time.time();assert remaining>2,'training/export100min wall exhausted';ckpt=allstates[name][prefix][0];target=X/(name+'.ema.bin');cmd=[PY,'-m','sts2ai.export','--ckpt',str(ckpt),'--ema','--out',str(target)];t=time.time()
  with (X/(name+'.export.log')).open('w') as log:
   child=subprocess.Popen(cmd,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   try:rc=child.wait(timeout=max(1,min(90,remaining)))
   except subprocess.TimeoutExpired:terminate_owned(child);raise
   assert rc==0,f'EMA export failed{name}';child=None
  exports[name]=dict(path=str(target),sha256=sha(target),checkpoint=str(ckpt),checkpoint_sha256=sha(ckpt),updates=prefix,trained_rows=prefix*8192,optimizer_steps=allstates[name][prefix][1]['counts']['optimizer_steps'],ema_steps=allstates[name][prefix][1]['counts']['ema_steps'],export_seconds=time.time()-t)
 atomic(D/'exports.json',exports);assert time.time()<=deadline,'export exceeded training wall cap';(D/'TRAIN_DONE').write_text(summary['status']+' '+now()+'\n')
 eclock=json.loads((D/'evaluation_clock.json').read_text()) if(D/'evaluation_clock.json').exists() else dict(start_unix=time.time(),deadline_unix=time.time()+3600,start_hkt=now());atomic(D/'evaluation_clock.json',eclock);active_arm=None;cmd=[sys.executable,'-u',str(D/'evaluate_three.py'),str(eclock['deadline_unix'])]
 with (D/'evaluation_driver.log').open('w') as log:
  child=subprocess.Popen(cmd,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);atomic(D/'driver_progress.json',dict(phase='evaluation',pid=child.pid,deadline_hkt=datetime.datetime.fromtimestamp(eclock['deadline_unix']).astimezone().isoformat(),hkt=now()))
  try:rc=child.wait(timeout=3620)
  except subprocess.TimeoutExpired:terminate_owned(child);raise
  assert rc==0,'evaluation driver failed';child=None
 ev=json.loads((D/'evaluation/summary.json').read_text());protected=json.loads((D/'protected.before.json').read_text());after={f:dict(sha256=sha(R/f),mtime_ns=(R/f).stat().st_mtime_ns) for f in protected};assert protected==after;atomic(D/'protected.after.json',after)
 atomic(D/'summary.json',dict(status='COMPLETE' if prefix==32 and ev['attempted_three_arm_prefix']==32 else 'PARTIAL',training=summary,exports=exports,evaluation=ev,protected_unchanged=True,hkt=now()));(D/'DONE').write_text('COMPLETE '+now()+'\n')
except BaseException as ex:
 terminate_owned(child);ss={a['name']:checkpoint_states(a) for a in M['arms']};cc=set(ss['control'])&set(ss['higher']);atomic(D/'failure_prefix.json',dict(available_prefixes={a:sorted(v) for a,v in ss.items()},common_update_prefix=max(cc) if cc else 0,comparison_performed=False));atomic(D/'FAILURE.json',dict(error=repr(ex),traceback=traceback.format_exc(),events=events,hkt=now()));(D/'DONE').write_text('FAILED '+now()+'\n');traceback.print_exc();raise
finally:fcntl.flock(lock,fcntl.LOCK_UN)
