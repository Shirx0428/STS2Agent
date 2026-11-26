from pathlib import Path
import os,sys,json,time,datetime,hashlib,subprocess,signal,concurrent.futures,collections,traceback,shutil
D=Path(__file__).resolve().parent;R=next(p for p in D.parents if (p/'sim/Sts2Sim.csproj').exists());M=json.loads((D/'manifest.json').read_text());END=datetime.datetime.fromisoformat(M['hard_deadline_hkt']).timestamp();STOP=datetime.datetime.fromisoformat(M['stop_new_hkt']).timestamp();T=time.monotonic();ENV=os.environ.copy();ENV.update(DOTNET_ROOT='/home/shi/.dotnet',STS2_GAMEBIN=str(R/'gamebin/v0.107.1'),DOTNET_EnableWriteXorExecute='0',DOTNET_TieredCompilation='0',DOTNET_PROCESSOR_COUNT='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
for k in ['COMPlus_JitNoInline','DOTNET_JitNoInline','COMPlus_JitMinOpts','DOTNET_JitMinOpts']:ENV.pop(k,None)
now=lambda:datetime.datetime.now().astimezone().isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 p=D/p;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def events(p):return [json.loads(l) for l in (p/'events.jsonl').read_text().splitlines()]
def normalized(es):return [{k:e[k] for k in ['event_index','decision_type','step','floor','observation_fnv','greedy_action','chosen_action']} for e in es]
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
assert sha(D/'manifest.json')==(D/'manifest.sha256').read_text();assert not(D/'RUNNING.json').exists();write('RUNNING.json',dict(pid=os.getpid(),started_hkt=now(),hard_deadline_hkt=M['hard_deadline_hkt'],max_workers=2,mode='offline labels only; no fork/online choice',model_sha256=M['model_sha256']))
assert sha(R/'weights/ironclad.bin')==M['model_sha256'];assert sha(R/'sim/bin/Release/net9.0/Sts2Sim.dll')==M['original_dll_sha256']
DLL=D/'binary_collection/Sts2Sim.dll';OLD=D/'binary_before/Sts2Sim.dll';assert DLL.exists();(D/'logs').mkdir(exist_ok=True);(D/'processes').mkdir(exist_ok=True)
write('binary_manifest.json',{str(p.relative_to(D)):sha(p) for base in ['binary_collection','binary_before'] for p in (D/base).rglob('*') if p.is_file()});write('source_manifest.json',{str(p.relative_to(R)):sha(p) for base in ['sim','shared'] for p in (R/base).rglob('*.cs') if 'obj' not in p.parts and 'bin' not in p.parts});results=[];rootchecks=[];stop_reason=None

def launch(job):
 r=job['row'];name=job['name'];out=D/'runs'/r['run_id']/name;old=job['kind']=='reference';cmd=['/home/shi/.dotnet/dotnet',str(OLD if old else DLL),'stratplay','--critic-intervention' if old else '--critic-offline-paired','1','--ci-out',str(out),'--ci-id',r['run_id'],'--ci-seed',r['seed'],'--ci-key',r['randomization_key'],'--ci-expected-k',str(r['K']),'--ci-split',r['split'],'--ci-k-max','12','--ci-source-sha',M['reference_compilation_source_manifest_sha256'] if old else sha(D/'source_manifest.json'),'--model',str(R/'weights/ironclad.bin'),'--ascension','10','--quiet']
 if old:cmd+=['--ci-enabled','0']
 else:
  cmd+=['--offline-labels-only','1','--paired-action',str(job.get('action',-1))]
  if job['kind']=='probe':cmd+=['--ci-stop-after-root','1']
  if job.get('rootsha'):cmd+=['--paired-expected-root',job['rootsha']]
 state=dict(name=r['run_id']+'/'+name,kind=job['kind'],run_id=r['run_id'],action=job.get('action'),command=cmd,started_hkt=now(),output=str(out));timeout=min(120,END-time.time());assert timeout>0
 with (D/'logs'/(r['run_id']+'_'+name+'.log')).open('w') as log:
  begin=time.monotonic();p=subprocess.Popen(cmd,cwd=R,env=ENV,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);state['pid']=p.pid;write('processes/'+r['run_id']+'_'+name+'.json',state)
  try:p.wait(timeout=timeout);state['timed_out']=False
  except subprocess.TimeoutExpired:
   state['timed_out']=True;os.killpg(p.pid,signal.SIGTERM)
   try:p.wait(timeout=3)
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=3)
 state.update(exit_code=p.returncode,finished_hkt=now(),elapsed_seconds=time.monotonic()-begin,has_terminal=(out/'terminal.label.json').exists());write('processes/'+r['run_id']+'_'+name+'.json',state);return state

def batch(jobs):
 global stop_reason
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  pending={};i=0
  while pending or i<len(jobs):
   while len(pending)<2 and i<len(jobs) and not stop_reason:
    if time.time()>=STOP:stop_reason='stop_new_deadline';break
    j=jobs[i];i+=1;pending[pool.submit(launch,j)]=j
   write('PROGRESS.json',dict(hkt=now(),finished_processes=len(results),phase_jobs_submitted=i,phase_jobs_total=len(jobs),active_jobs=[j['row']['run_id']+'/'+j['name'] for j in pending.values()],stop_reason=stop_reason,hard_deadline_hkt=M['hard_deadline_hkt']))
   if not pending:break
   ready,_=concurrent.futures.wait(pending,timeout=10,return_when=concurrent.futures.FIRST_COMPLETED)
   for f in ready:
    j=pending.pop(f)
    try:s=f.result()
    except Exception as e:s=dict(name=j['row']['run_id']+'/'+j['name'],run_id=j['row']['run_id'],kind=j['kind'],exit_code=None,error=repr(e),timed_out=False,has_terminal=False)
    results.append(s);write('process_results.json',results)
    if s['exit_code']!=0 or s['timed_out'] or not s['has_terminal']:stop_reason='process_failure'
    else:
     term=json.loads((Path(s['output'])/'terminal.label.json').read_text())
     if term['error'] is not None or term['stalemate'] or term['noop'] or (j['kind']!='probe' and not term['label_mask']):stop_reason='engine_error_or_censored_branch'
 return
try:
 batch([dict(row=r,name='probe',kind='probe',action=-1) for r in M['rows']]);jobs=[]
 for r in M['rows']:
  p=D/'runs'/r['run_id']/'probe'
  if not(p/'terminal.label.json').exists():continue
  t=json.loads((p/'terminal.label.json').read_text());assert t['seed']==t['actual_canonical_seed']==r['seed'] and t['k']==r['K']
  if t['interventions']==0:assert t['q_y_win'] is None;continue
  assert t['capped'] and not t['label_mask'] and not t['q_label_mask'];b=json.loads((p/'root.behavior.json').read_text());assert any(c['kind']=='true_skip' for c in b['candidates']);assert b['candidate_count'] in [4,5]
  for a in range(b['candidate_count']):jobs.append(dict(row=r,name=f'action_{a}',kind='branch',action=a,rootsha=b['public_observation_sha256']))
  jobs.append(dict(row=r,name='reference_greedy_old',kind='reference'))
 batch(jobs)
 # One preregistered repeat: first reached root, lowest candidate index, irrespective of outcome.
 reached=[r for r in M['rows'] if (D/'runs'/r['run_id']/'probe/root.behavior.json').exists()]
 if reached and not stop_reason:
  r=reached[0];b=json.loads((D/'runs'/r['run_id']/'probe/root.behavior.json').read_text());batch([dict(row=r,name='action_0_replay',kind='replay',action=0,rootsha=b['public_observation_sha256'])])
except Exception as e:stop_reason='audit_or_driver_failure';write('FAILED.json',dict(hkt=now(),error=repr(e),traceback=traceback.format_exc()))
finally:
 write('COLLECTION_DONE.json',dict(hkt=now(),stop_reason=stop_reason,finished_processes=len(results),wall_seconds=time.monotonic()-T))
 try:
  with (D/'summary.log').open('w') as log:p=subprocess.run([sys.executable,str(D/'summarize.py')],cwd=R,env=ENV,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,min(75,END-time.time())))
  status='COMPLETE' if p.returncode==0 and not stop_reason else 'PARTIAL_OR_FAILED';write('DONE',dict(hkt=now(),status=status,summary_exit=p.returncode,stop_reason=stop_reason,wall_seconds=time.monotonic()-T,training=False,expansion=False))
 except Exception as e:write('DONE',dict(hkt=now(),status='SUMMARY_FAILED',error=repr(e),stop_reason=stop_reason))
