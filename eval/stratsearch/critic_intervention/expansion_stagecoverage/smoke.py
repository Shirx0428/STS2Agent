from common import *
import concurrent.futures,traceback
if (D/'SMOKE_RUNNING.json').exists():raise RuntimeError('duplicate smoke')
T=time.monotonic();end_m=T+600;end_u=time.time()+600;atomic(D/'SMOKE_RUNNING.json',dict(pid=os.getpid(),started_hkt=now(),max_workers=2,hard_seconds=600))
try:
 dev=[r for r in M['seed_rows'] if r['phase']=='development'];results=[];data=[];checks={}
 def go(r):return launch(r,r['run_id'],D/'smoke/runs'/r['run_id'],end_u,end_m)
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:results+=list(pool.map(go,dev[:4]))
 for r in dev[:4]:
  t,c=validate(r,D/'smoke/runs'/r['run_id']);data.append((r,t));checks[r['run_id']]=c
 if not any(t['interventions']==1 and t['k']>3 for r,t in data):
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:results+=list(pool.map(go,dev[4:]))
  for r in dev[4:]:
   t,c=validate(r,D/'smoke/runs'/r['run_id']);data.append((r,t));checks[r['run_id']]=c
 late=[(r,t) for r,t in data if t['interventions']==1 and t['k']>3];assert late,'no actual later-root coverage in preplanned development cases'
 # Diagnostic replay rule fixed before smoke: dev01 if intervened, else first actual late-root by dev order.
 replay=next((r for r,t in data if r['run_id']=='dev_01' and t['interventions']==1),late[0][0]);base=D/'smoke/runs'/replay['run_id'];name=replay['run_id']+'_replay';results.append(launch(replay,name,D/'smoke/runs'/name,end_u,end_m));rt,rc=validate(replay,D/'smoke/runs'/name);original=json.loads((base/'terminal.label.json').read_text());assert original['events_sha256']==rt['events_sha256'] and original['chosen_candidate_id']==rt['chosen_candidate_id']
 # Default omission must preserve original K1..3 semantics exactly, not only final win/floor.
 r=dev[0]
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  f1=pool.submit(launch,r,'default3_old',D/'smoke/runs/default3_old',end_u,end_m,3,True,True);f2=pool.submit(launch,r,'default3_new',D/'smoke/runs/default3_new',end_u,end_m,3,False,True);results.extend([f1.result(),f2.result()])
 old=json.loads((D/'smoke/runs/default3_old/terminal.label.json').read_text());new=json.loads((D/'smoke/runs/default3_new/terminal.label.json').read_text());assert old['events_sha256']==new['events_sha256'];assert all(old[k]==new[k] for k in ['steps','won_fact','dead_fact','observed_floor','chosen_action'])
 assert all(r['exit_code']==0 and not r['timed_out'] for r in results);atomic(D/'smoke_process_results.json',results);atomic(D/'smoke_checks.json',checks)
 summary=dict(status='PASS',finished_hkt=now(),wall_seconds=time.monotonic()-T,independent_dev_runs=len(data),dev_cases=[dict(run_id=r['run_id'],K=t['k'],intervened=t['interventions'],changed=t['changed'],status=t['status'],Q=t['q_y_win'],floor=t['observed_floor']) for r,t in data],actual_later_roots=len(late),replay_id=replay['run_id'],replay_exact=True,default3_full_event_stream_old_new_equal=True,all_public_schema_probability_checks=True,main_runs_started=0)
 atomic(D/'SMOKE_SUMMARY.json',summary);atomic(D/'SMOKE_DONE',summary)
except Exception as e:
 atomic(D/'SMOKE_FAILED.json',dict(hkt=now(),error=repr(e),traceback=traceback.format_exc()));atomic(D/'SMOKE_DONE',dict(status='FAILED',error=repr(e)))
