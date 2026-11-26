from pathlib import Path
import json,subprocess,time,datetime,os,traceback
D=Path(__file__).resolve().parent;R=D.parents[2];start=time.time();deadline=datetime.datetime.fromisoformat('2026-11-17T05:18:00+08:00').timestamp();env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1');records=[]
def save(n,x):(D/n).write_text(json.dumps(x,indent=2))
save('ANALYSIS_RUNNING.json',dict(pid=os.getpid(),start_hkt=datetime.datetime.now().astimezone().isoformat(),deadline_hkt='2026-11-17T05:18:00+08:00'))
try:
 while not(D/'COLLECTION_DONE').exists():
  if time.time()>min(deadline,datetime.datetime.fromisoformat('2026-11-17T05:10:00+08:00').timestamp()):raise TimeoutError('collection deadline')
  time.sleep(10)
 assert (D/'COLLECTION_DONE').read_text().startswith('COMPLETE')
 pid=json.loads((D/'RUNNING.json').read_text())['pid']
 while Path(f'/proc/{pid}').exists():
  if time.time()>deadline:raise TimeoutError('collector cleanup deadline')
  time.sleep(1)
 py='/home/shi/Software/miniconda/miniconda3/envs/sts2ai/bin/python3'
 for script,seconds in [('analyze.py',180),('gradient_and_timing.py',240)]:
  t=time.time()
  with (D/(script+'.log')).open('w') as log:p=subprocess.run([py,'-u',str(D/script)],cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=min(seconds,max(1,deadline-time.time())))
  records.append(dict(script=script,exitcode=p.returncode,seconds=time.time()-t));save('analysis_progress.json',records)
  if p.returncode:raise RuntimeError(f'{script} exit{p.returncode}, see preserved log')
 save('analysis_status.json',dict(status='COMPLETE',records=records,seconds=time.time()-start,end_hkt=datetime.datetime.now().astimezone().isoformat()));(D/'DONE').write_text('COMPLETE\n')
except BaseException as e:
 save('analysis_failure.json',dict(error=repr(e),traceback=traceback.format_exc(),records=records,end_hkt=datetime.datetime.now().astimezone().isoformat()));(D/'DONE').write_text('FAILED\n');raise
