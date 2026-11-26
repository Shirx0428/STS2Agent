from common import *
import concurrent.futures,traceback,threading
if (D/'RUNNING.json').exists():raise RuntimeError('duplicate main collection refused')
smoke=json.loads((D/'SMOKE_DONE').read_text());assert smoke['status']=='PASS' and smoke['actual_later_roots']>=1 and smoke['replay_exact'] and smoke['default3_full_event_stream_old_new_equal']
assert sha(D/'manifest.json')==(D/'manifest.sha256').read_text();rows=[r for r in M['seed_rows'] if r['phase']=='main'];assert len(rows)==256 and sum(r['split']=='train' for r in rows)==192
lockfd=os.open(D/'MAIN.lock',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.write(lockfd,str(os.getpid()).encode());os.close(lockfd)
assert sha(MODEL)==M['model_sha256']
source_map=json.loads((D/'source_manifest.json').read_text())['sources']
assert all(sha(R/p)==h and sha(D/'source_collection'/p)==h for p,h in source_map.items()), 'source snapshot/current mismatch'
binary_map=json.loads((D/'binary_collection.sha256.json').read_text())
assert all(sha(D/'binary_collection'/p)==h for p,h in binary_map.items()), 'pinned binary mismatch'
assert all(sha(R/'gamebin/v0.107.1'/p)==v['sha256'] for p,v in M['gamebuild_dlls'].items()), 'game build mismatch'
seeds=[r['seed'] for r in rows];excluded=set(json.loads((D/'exclusion_audit.json').read_text())['excluded']);assert len(set(seeds))==256 and not set(seeds)&excluded
assert json.loads((D/'SUMMARY_SELFTEST.json').read_text())['status']=='PASS'
T=time.monotonic();U=time.time();B=M['resources']['hard_seconds'];END_M=T+B;END_U=U+B;STOP_U=END_U-M['resources']['stop_new_jobs_seconds_before_hard_end'];STOP_M=END_M-M['resources']['stop_new_jobs_seconds_before_hard_end'];failures=0;stop_reason=None;records=[];next_index=0;validation_errors=[]
iso=lambda t:datetime.datetime.fromtimestamp(t).astimezone().isoformat()
runinfo=dict(pid=os.getpid(),started_hkt=now(),started_unix=U,hard_deadline_hkt=iso(END_U),hard_deadline_unix=END_U,stop_new_deadline_hkt=iso(STOP_U),planned_runs=256,planned_train=192,planned_validation=64,max_workers=2,per_run_timeout_seconds=120,hard_seconds=B,model_sha256=M['model_sha256'],dll_sha256=json.loads((D/'binary_collection.sha256.json').read_text())['Sts2Sim.dll'],source_manifest_sha256=SRC,manifest_sha256=sha(D/'manifest.json'),driver_sha256=sha(Path(__file__)),validator_sha256=sha(D/'common.py'),summary_sha256=sha(D/'summarize.py'),automatic_training=False)
atomic(D/'RUNNING.json',runinfo)
def progress(pending):
 ordered=sorted(records,key=lambda x:x['run_id']);atomic(D/'process_results.json',ordered);atomic(D/'PROGRESS.json',dict(hkt=now(),attempts_finished=len(records),next_planned_index=next_index,active_count=len(pending),active_ids=[r['run_id'] for r in pending.values()],failures=failures,stop_reason=stop_reason,hard_deadline_hkt=runinfo['hard_deadline_hkt'],wall_seconds=time.monotonic()-T,training=False))
def gate():
 global stop_reason
 if stop_reason:return False
 if time.time()>=STOP_U or time.monotonic()>=STOP_M:stop_reason='budget_stop_new_cutoff';return False
 if failures>=M['resources']['stop_new_after_failures']:stop_reason='failure_threshold';return False
 fs=os.statvfs(D)
 if fs.f_bavail*fs.f_frsize<M['resources']['min_free_bytes']:stop_reason='low_disk_space';return False
 used=sum(p.stat().st_size for p in D.rglob('*') if p.is_file())
 if used>=M['resources']['stage_disk_cap_bytes']:stop_reason='stage_disk_cap';return False
 return True
try:
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  pending={}
  while pending or next_index<len(rows):
   while len(pending)<2 and next_index<len(rows) and gate():
    r=rows[next_index];next_index+=1;f=pool.submit(launch,r,r['run_id'],D/'runs'/r['run_id'],END_U,END_M);pending[f]=r
   progress(pending)
   if not pending:break
   complete,_=concurrent.futures.wait(pending,timeout=10,return_when=concurrent.futures.FIRST_COMPLETED)
   for f in complete:
    r=pending.pop(f)
    try:
     state=f.result()
     if state['exit_code']!=0 or state['timed_out'] or not state['has_terminal']:failures+=1
     else:
      try:
       t,c=validate(r,D/'runs'/r['run_id']);state['validation_checks']=len(c);state['validation_pass']=all(c.values());state['engine_error']=t['error'];state['root_intervened']=t['interventions'];state['Q_mask']=t['q_label_mask']
       if t['error'] is not None:failures+=1
      except Exception as e:
       state['validation_pass']=False;state['validation_error']=repr(e);failures+=1;stop_reason='schema_probability_validation_failure';validation_errors.append(dict(run_id=r['run_id'],error=repr(e)))
     records.append(state)
    except Exception as e:
     failures+=1;stop_reason='worker_exception';records.append(dict(run_id=r['run_id'],seed=r['seed'],split=r['split'],exit_code=None,error=repr(e),finished_hkt=now(),has_terminal=False))
  progress({})
except Exception as e:
 stop_reason='driver_exception';atomic(D/'FAILED.json',dict(hkt=now(),error=repr(e),traceback=traceback.format_exc()))
finally:
 atomic(D/'process_results.json',sorted(records,key=lambda x:x['run_id']));atomic(D/'validation_errors.json',validation_errors)
 if not stop_reason and len(records)<256:stop_reason='not_all_started'
 mainstatus='COMPLETE' if len(records)==256 and failures==0 else 'VALIDATION_STOP' if validation_errors else 'PARTIAL_OR_FAILED'
 atomic(D/'DONE',dict(status=mainstatus,finished_hkt=now(),attempts_finished=len(records),planned256=256,stop_reason=stop_reason,failures=failures,wall_seconds=time.monotonic()-T,hard_deadline_hkt=runinfo['hard_deadline_hkt'],unstarted_ids=[r['run_id'] for r in rows[next_index:]],training_started=False))
 remaining=min(END_U-time.time(),END_M-time.monotonic())
 if remaining>1:
  with (D/'summary.log').open('w') as log:
   try:s=subprocess.run(['python3',str(D/'summarize.py')],cwd=R,env=ENV,stdout=log,stderr=subprocess.STDOUT,timeout=min(50,remaining));summary_exit=s.returncode
   except Exception as e:summary_exit=repr(e)
 else:summary_exit='hard_deadline_no_summary_budget'
 atomic(D/'FINAL_REPORT_DONE',dict(hkt=now(),summary_exit=summary_exit,hard_deadline_hkt=runinfo['hard_deadline_hkt'],no_more_batches=True))
