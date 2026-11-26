from pathlib import Path
import os,json,datetime,time,subprocess,hashlib,traceback
D=Path(__file__).resolve().parent;R=D.parents[2];C=json.loads((D/'config.json').read_text());END=datetime.datetime.fromisoformat(C['absolute_deadline_hkt']).timestamp();ENV=os.environ.copy();ENV.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();now=lambda:datetime.datetime.now().astimezone().isoformat()
def write(n,x):(D/n).write_text(json.dumps(x,indent=2))
assert not(D/'RUNNING.json').exists();write('RUNNING.json',dict(pid=os.getpid(),started_hkt=now(),hard_deadline_hkt=C['absolute_deadline_hkt'],max_cpu_threads=1,new_game_runs=0))
try:
 DM=json.loads((D/'data_manifest.json').read_text());before={k:sha(Path(k)) for k in DM['source_files']};assert before==DM['source_files'];assert sha(R/'weights/ironclad.bin')==DM['official_model_sha256'];assert sha(R/'sim/bin/Release/net9.0/Sts2Sim.dll')==DM['original_dll_sha256']
 for name in ['train','evaluate']:
  with (D/(name+'.log')).open('w') as log:p=subprocess.run(['python3',str(D/(name+'.py'))],cwd=R,env=ENV,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,min(180,END-time.time())))
  assert p.returncode==0,(name,p.returncode)
 assert all(sha(Path(k))==v for k,v in before.items());assert sha(R/'weights/ironclad.bin')==DM['official_model_sha256'];assert sha(R/'sim/bin/Release/net9.0/Sts2Sim.dll')==DM['original_dll_sha256'];write('integrity.final.json',dict(hkt=now(),source_files_unchanged=len(before),official_policy_unchanged=True,main_dll_unchanged=True,new_game_runs=0,confirm_used=0));write('DONE',dict(hkt=now(),status='COMPLETE',deployed=False,new_game_runs=0))
except Exception as e:write('FAILED.json',dict(hkt=now(),error=repr(e),traceback=traceback.format_exc()));write('DONE',dict(hkt=now(),status='FAILED',error=repr(e)));raise
