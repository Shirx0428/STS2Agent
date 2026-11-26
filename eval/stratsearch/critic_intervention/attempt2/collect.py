import concurrent.futures,datetime,hashlib,json,os,signal,subprocess,time,traceback,argparse
from pathlib import Path
D=Path(__file__).resolve().parent;R=next(p for p in D.parents if (p/"sim/Sts2Sim.csproj").exists());M=json.loads((D/'manifest.json').read_text());ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['pilot','expansion'],default='pilot');A=ap.parse_args();PH=A.phase
T=time.monotonic();DEADLINE=T+(900 if PH=='pilot' else 1800);ENV=os.environ.copy();ENV.update(DOTNET_ROOT='/home/shi/.dotnet',STS2_GAMEBIN=str(R/'gamebin/v0.107.1'),DOTNET_EnableWriteXorExecute='0',DOTNET_TieredCompilation='0',DOTNET_PROCESSOR_COUNT='2',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
for k in ['COMPlus_JitNoInline','DOTNET_JitNoInline','COMPlus_JitMinOpts','DOTNET_JitMinOpts']:ENV.pop(k,None)
DN='/home/shi/.dotnet/dotnet';DLL=D/'binary_collection/Sts2Sim.dll';MODEL=R/'weights/ironclad.bin';SRC=(D/'source_manifest.sha256').read_text();(D/'logs').mkdir(exist_ok=True);(D/'processes').mkdir(exist_ok=True)
def now():return datetime.datetime.now().astimezone().isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,x):(D/n).write_text(json.dumps(x,indent=2))
def process(name,cmd,timeout=120):
 if time.monotonic()>=DEADLINE:return dict(name=name,status='NOT_STARTED_BUDGET',exit_code=None)
 state=dict(name=name,command=cmd,started_hkt=now());t=time.monotonic()
 with (D/'logs'/(name+'.log')).open('w') as log:
  p=subprocess.Popen(cmd,cwd=R,env=ENV,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);state['pid']=p.pid;write('processes/'+name+'.json',state)
  try:p.wait(timeout=max(1,min(timeout,DEADLINE-time.monotonic())))
  except subprocess.TimeoutExpired:
   state['timed_out']=True;os.killpg(p.pid,signal.SIGTERM)
   try:p.wait(timeout=3)
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
 state.update(exit_code=p.returncode,finished_hkt=now(),seconds=time.monotonic()-t);write('processes/'+name+'.json',state);return state
def run(r,name=None,sub='runs',enabled=True,stop=False):
 name=name or r['run_id'];out=D/sub/name
 if out.exists():raise RuntimeError('Refuse existing output '+str(out))
 out.parent.mkdir(parents=True,exist_ok=True)
 assert sha(MODEL)==M['model_sha256'];assert sha(DLL)==json.loads((D/'binary_collection.sha256.json').read_text())['Sts2Sim.dll']
 cmd=[DN,str(DLL),'stratplay','--critic-intervention','1','--ci-out',str(out),'--ci-id',name,'--ci-seed',r['seed'],'--ci-key',r['randomization_key'],'--ci-expected-k',str(r['target_eligible_k']),'--ci-split',r['split'],'--ci-source-sha',SRC,'--ci-enabled',str(int(enabled)),'--model',str(MODEL),'--ascension','10','--quiet']
 if stop:cmd+=['--ci-stop-after-root','1']
 result=process(name,cmd);result['has_terminal']=(out/'terminal.label.json').exists();return result
if (D/(PH+'_RUNNING.json')).exists():raise RuntimeError('Duplicate phase blocked')
if PH=='expansion':
 s=json.loads((D/'summary.pilot.json').read_text());assert s['all_contracts_pass'] and s['eligible_q_samples']>=8,'pilot support/contract gate not met'
write(PH+'_RUNNING.json',dict(pid=os.getpid(),started_hkt=now(),phase=PH,max_workers=2,deadline_seconds=DEADLINE-T,source_manifest_sha256=SRC,dll_sha256=sha(DLL),model_sha256=sha(MODEL),script_sha256=sha(Path(__file__)),validator_sha256=sha(D/'summarize.py'),manifest_sha256=sha(D/'manifest.json')))
try:
 rows=[r for r in M['seed_rows'] if r['phase']==PH]
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(run,rows))
 write('process_results.'+PH+'.json',results)
 if PH=='pilot':
  replay=M['replays']
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
   rr=list(pool.map(lambda rid:run(next(r for r in M['seed_rows'] if r['run_id']==rid),name=rid+'_replay',sub='replays'),replay))
  write('replay_process_results.json',rr)
  controls=[r for r in M['seed_rows'] if r['phase']=='contract'];c=controls[0]
  def legacy():
   out=D/'contracts/legacy_greedy';cmd=[DN,str(D/'binary_before/Sts2Sim.dll'),'stratplay','--critic-data','1','--critic-out',str(out),'--critic-run-id','legacy_greedy','--critic-seed',c['seed'],'--critic-split','contract_only','--model',str(MODEL),'--ascension','10','--quiet'];return process('legacy_greedy',cmd)
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
   a=pool.submit(run,c,'disabled_greedy','contracts',False,False);b=pool.submit(legacy);cr=[a.result(),b.result()]
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
   a=pool.submit(run,controls[1],'censored_root','contracts',True,True)
   cmd=[DN,str(DLL),'stratplay','--search','0','--seeds',c['seed'],'--model',str(MODEL),'--ascension','10','--quiet'];b=pool.submit(process,'ordinary_search0',cmd);cr.extend([a.result(),b.result()])
  write('contract_process_results.json',cr)
 validator=process('summary_'+PH,['python3',str(D/'summarize.py'),'--phase',PH],90)
 write('DONE.'+PH,dict(status='COMPLETE' if validator['exit_code']==0 else 'VALIDATION_FAILED',finished_hkt=now(),wall_seconds=time.monotonic()-T,validator=validator))
except Exception as e:
 write('FAILED.'+PH+'.json',dict(error=repr(e),traceback=traceback.format_exc(),hkt=now()));write('DONE.'+PH,dict(status='FAILED',error=repr(e),wall_seconds=time.monotonic()-T))
