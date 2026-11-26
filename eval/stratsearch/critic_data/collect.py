import concurrent.futures,datetime,hashlib,json,os,signal,subprocess,time,traceback
from pathlib import Path
ROOT=Path('/home/shi/project/sts2ai');D=ROOT/'eval/stratsearch/critic_data';M=json.loads((D/'manifest.json').read_text());START=time.monotonic();DEADLINE=START+480
ENV=os.environ.copy();ENV.update(DOTNET_ROOT='/home/shi/.dotnet',STS2_GAMEBIN=str(ROOT/'gamebin/v0.107.1'),DOTNET_EnableWriteXorExecute='0',DOTNET_TieredCompilation='0',DOTNET_PROCESSOR_COUNT='2',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
for k in ['COMPlus_JitNoInline','DOTNET_JitNoInline','COMPlus_JitMinOpts','DOTNET_JitMinOpts']:ENV.pop(k,None)
DN='/home/shi/.dotnet/dotnet';SIM=ROOT/'sim/bin/Release/net9.0/Sts2Sim.dll';MODEL=ROOT/'weights/ironclad.bin'
def now():return datetime.datetime.now().astimezone().isoformat()
def write(name,obj):
 p=D/name;p.write_text(json.dumps(obj,indent=2))
def collect(r):
 if time.monotonic()>=DEADLINE:return dict(**r,status='NOT_STARTED_BUDGET')
 out=D/'runs'/r['run_id'];out.mkdir(parents=True,exist_ok=False)
 cmd=[DN,str(SIM),'stratplay','--critic-data','1','--critic-out',str(out),'--critic-run-id',r['run_id'],'--critic-seed',r['seed'],'--critic-split',r['split'],'--model',str(MODEL),'--ascension','10']
 state=dict(**r,command=cmd,started_hkt=now());t=time.monotonic()
 with (out/'process.log').open('w') as log:
  p=subprocess.Popen(cmd,cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);state['pid']=p.pid;(out/'process.json').write_text(json.dumps(state,indent=2))
  try:p.wait(timeout=max(1,min(100,DEADLINE-time.monotonic())))
  except subprocess.TimeoutExpired:
   os.killpg(p.pid,signal.SIGTERM)
   try:p.wait(timeout=3)
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
   state['timed_out']=True
 state.update(exit_code=p.returncode,seconds=time.monotonic()-t,finished_hkt=now(),has_label=(out/'label.json').exists());(out/'process.json').write_text(json.dumps(state,indent=2));return state
if (D/'DONE').exists() or (D/'RUNNING.json').exists():raise RuntimeError('Refusing duplicate collection; preserve existing run set.')
write('RUNNING.json',dict(pid=os.getpid(),started_hkt=now(),hard_driver_budget_seconds=480,per_run_timeout_seconds=100,max_workers=2,planned_full_runs=8,confirmation_collected=False))
try:
 rows=[r for r in M['seed_rows'] if r['planned_collect']]
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  results=list(pool.map(collect,rows))
 write('process_results.json',results)
 # Exact same fresh seed, same greedy search0 under preserved pre-collector binary.
 regression=rows[0];cmd=[DN,str(ROOT/'sim/bin/Release/net9.0.before_critic_data/Sts2Sim.dll'),'stratplay','--search','0','--seeds',regression['seed'],'--model',str(MODEL),'--ascension','10','--quiet']
 with (D/'baseline_regression.log').open('w') as log:
  base=subprocess.run(cmd,cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,min(100,DEADLINE-time.monotonic())))
 write('baseline_regression_command.json',dict(command=cmd,exit_code=base.returncode,seed=regression['seed'],matched_run=regression['run_id']))
 # Current ordinary search0 path must also be unchanged by null collector dispatch.
 cmd[1]=str(SIM)
 with (D/'current_search0_regression.log').open('w') as log:cur=subprocess.run(cmd,cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,min(100,DEADLINE-time.monotonic())))
 write('current_search0_regression_command.json',dict(command=cmd,exit_code=cur.returncode))
 validate=subprocess.run(['python3',str(D/'validate_and_smoke.py')],cwd=ROOT,env=ENV,stdout=(D/'validation.log').open('w'),stderr=subprocess.STDOUT,timeout=max(1,min(90,DEADLINE-time.monotonic())))
 write('DONE',dict(status='COMPLETE' if validate.returncode==0 else 'VALIDATION_FAILED',validation_exit=validate.returncode,finished_hkt=now(),total_seconds=time.monotonic()-START))
except Exception as e:
 write('FAILED.json',dict(error=repr(e),traceback=traceback.format_exc(),finished_hkt=now(),seconds=time.monotonic()-START));write('DONE',dict(status='FAILED',error=repr(e)))
