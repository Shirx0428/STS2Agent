from pathlib import Path
import os,sys,json,hashlib,datetime,time,threading,subprocess,signal,fcntl,re,concurrent.futures,traceback
from canary_checks import compare_terminal_summary, compare_complete_parity, guarded_execution, MissingParityEvidence
D=Path(__file__).resolve().parent;R=D.parents[2];C=json.loads((D/'config.json').read_text());END=datetime.datetime.fromisoformat(C['hard_game_deadline_hkt']).timestamp();DOT='/home/shi/.dotnet/dotnet';DLL=D/'binary_teacher/Sts2Sim.dll';OLD=R/'sim/bin/Release/net9.0/Sts2Sim.dll';MODEL=R/'weights/ironclad.bin';LOCK=threading.RLock();ACTIVE={};CALLS={};RESULTS=[];WORLDS={};STOP=False;START=time.time()
def now():return datetime.datetime.now().astimezone().isoformat()
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def progress():
 with LOCK:
  write(D/'ACTIVE.json',dict(hkt=now(),driver_pid=os.getpid(),active=ACTIVE,calls=CALLS,worlds=WORLDS,seconds_since_driver=time.time()-START,hard_deadline=C['hard_game_deadline_hkt']));write(D/'process_results.json',RESULTS)
def kill_owned():
 global STOP
 STOP=True
 with LOCK:
  for p in list(PROCS.values()):
   if p.poll() is None:
    try:os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:pass
PROCS={}
def run_cli(row,name,cmd,out,is_teacher=True):
 global STOP
 with LOCK:
  if STOP or time.time()>=END:raise TimeoutError('global preregistered deadline; no new process')
  limit=C['total_canary_game_calls_cap'] if row['role']=='canary' else C['max_process_calls_per_world'];key='canary_ALL' if row['role']=='canary' else row['id'];CALLS[key]=CALLS.get(key,0)+1
  if CALLS[key]>limit:raise RuntimeError('hard per-world/canary call cap')
 out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);log=out.parent/(out.name+'.stdout.log');err=out.parent/(out.name+'.stderr.log');rec=dict(world=row['id'],name=name,command=list(map(str,cmd)),output=str(out),started_hkt=now());env=os.environ.copy();env.update(DOTNET_ROOT='/home/shi/.dotnet',DOTNET_PROCESSOR_COUNT='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 with log.open('w') as f,err.open('w') as e:
  p=subprocess.Popen(list(map(str,cmd)),cwd=R,env=env,stdout=f,stderr=e,start_new_session=True)
  with LOCK:PROCS[p.pid]=p;ACTIVE[str(p.pid)]=dict(world=row['id'],name=name,command=list(map(str,cmd)),started_hkt=rec['started_hkt']);rec['pid']=p.pid;progress()
  t=time.monotonic();timed=False
  try:p.wait(timeout=max(.1,min(C['per_process_timeout_seconds'],END-time.time())))
  except subprocess.TimeoutExpired:
   timed=True
   try:os.killpg(p.pid,signal.SIGKILL)
   except ProcessLookupError:pass
   p.wait(timeout=5)
  finally:
   with LOCK:ACTIVE.pop(str(p.pid),None);PROCS.pop(p.pid,None)
 rec.update(exit_code=p.returncode,timed_out=timed,seconds=time.monotonic()-t,finished_hkt=now())
 if is_teacher:
  q=out/'PRIVATE_LABELS/terminal.json';rec['has_terminal_file']=q.exists()
  if q.exists():
   try:rec['terminal']=json.loads(q.read_text())
   except Exception:rec['terminal_parse_error']=True
 with LOCK:RESULTS.append(rec);progress()
 if timed or p.returncode!=0 or (is_teacher and 'terminal' not in rec):raise RuntimeError('unlabeled failed/timeout process '+name+'; NOT a death0')
 return rec

def teacher(row,name,a1=-1,a2=-1,stop=0,e1='',e2=''):
 out=D/'runs'/row['id']/name;cmd=[DOT,DLL,'teachermulti','--offline-teacher-only','1','--teacher-seed',row['seed'],'--teacher-out',out,'--teacher-k1',row['k1'],'--teacher-k2',row['k2'],'--teacher-a1',a1,'--teacher-a2',a2,'--teacher-stop',stop,'--model',MODEL,'--seed-protocol','canonical','--quiet']
 if e1:cmd+=['--expected-node1',e1]
 if e2:cmd+=['--expected-node2',e2]
 q=run_cli(row,name,cmd,out);validate_public(out);return q

def readnode(out,n):
 p=Path(out)/f'PUBLIC/node{n}.candidates.json'
 return json.loads(p.read_text()) if p.exists() else None

def assignment(out,n):return json.loads((Path(out)/f'PRIVATE_LABELS/node{n}.assignment.json').read_text())
def validate_public(out):
 allowed=set(json.loads((D/'STUDENT_FEATURE_CONTRACT.json').read_text())['allowed_model_input_keys'])|{'row_id'}
 for p in (Path(out)/'PUBLIC').glob('*.observation.json'):
  z=json.loads(p.read_text());assert set(z)==allowed,(p,set(z));assert z['num_actions']>0 and z['num_tokens']>0
 p=Path(out)/'PUBLIC/strategic_observations.jsonl'
 if p.exists():
  with p.open() as f:
   for line in f:assert set(json.loads(line))==allowed

def canary():
 attempts=[]
 for row in C['canaries']:
  q=teacher(row,'greedy_reference');t=q['terminal'];assert t['valid_terminal'] and t['changed']==0;node1=readnode(q['output'],1)
  if not node1:attempts.append(dict(id=row['id'],node1_reached=False));continue
  cmd=[DOT,OLD,'play','--model',MODEL,'--character','Ironclad','--ascension','10','--runs','1','--game-seed',row['seed'],'--seed-protocol','canonical','--quiet'];v=run_cli(row,'standard_play_reference',cmd,D/'runs'/row['id']/'standard_play',False);txt=(Path(v['output']).parent/(Path(v['output']).name+'.stdout.log')).read_text();m=re.search(r'run 0: won=(True|False) floor=(\d+) act=(\d+) steps=(\d+) err=([^ ]+)',txt);assert m,txt
  standard=dict(won=m[1]=='True',floor=int(m[2]),act=int(m[3]),steps=int(m[4]),error=m[5])
  normalized=compare_terminal_summary(standard,t)
  # Source-verified format fix: SimMain.cs at ab06220cd7409e35e242113533a9b51448cc6303
  # line201 prints CurrentActIndex+1; teacher v1 records CurrentActIndex directly.
  # Default canary checks the existing terminal fields, NOT complete trajectory parity.
  parity=dict(full_parity_verified=False,explicit_standard_death_verified=False,scope='terminal_summary_only')
  if '--require-full-canary-parity' in sys.argv:
   # Optional stricter audit, not a prerequisite for the proven format repair.
   # Requires a separately implemented/reviewed read-only original-play recorder.
   evidence_path=Path(str(v['output'])+'.parity.json')
   if not evidence_path.exists():
    raise MissingParityEvidence('optional full audit requested but original-play parity recorder evidence is absent')
   proof=json.loads(evidence_path.read_text())
   teacher_events=[json.loads(line) for line in (Path(q['output'])/'PRIVATE_LABELS/events.jsonl').read_text().splitlines()]
   parity=compare_complete_parity(standard,t,proof,teacher_events,seed=row['seed'],model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),process_pid=v['pid'],stdout_sha256=hashlib.sha256(txt.encode()).hexdigest())
  # Change an explicitly future assignment; current public features/prefix must be identical.
  p=teacher(row,'future_assignment_invariance',a1=node1['greedy_action'],a2=0,stop=1,e1=node1['public_observation_sha256']);assert not p['terminal']['valid_terminal'] and p['terminal']['capped'];assert (Path(q['output'])/'PUBLIC/node1.observation.json').read_bytes()==(Path(p['output'])/'PUBLIC/node1.observation.json').read_bytes();assert assignment(q['output'],1)['prefix_before_sha256']==assignment(p['output'],1)['prefix_before_sha256']
  result=dict(hkt=now(),passed=True,validation_scope=parity.get('scope','full_decision_trace'),full_trajectory_verified=parity['full_parity_verified'],act_mapping_source='ab06220cd7409e35e242113533a9b51448cc6303 SimMain.cs:201; teacher v1 CurrentActIndex',canary=row['id'],normal_play_vs_offline_greedy=standard,normalized_terminal=normalized,complete_parity=parity,teacher_reference_seconds=q['seconds'],normal_reference_seconds=v['seconds'],current_public_observation_invariant_to_future_forcing=True,public_serialization_roundtrip='C# forward/hash equality enforced for both nodes',model_feature_keys_exact_allowlist=True,attempts=attempts)
  write(D/'CANARY.json',result);print('CANARY',json.dumps(result),flush=True);return result
 raise RuntimeError('both preregistered canaries failed to reach first node; do not start main worlds')

def cell(q,a1,a2,g1,g2):
 t=q['terminal'];return dict(a1=a1,a2=a2,g1=g1,g2=g2,valid=t['valid_terminal'],win=t['y_win'] if t['valid_terminal'] else None,first_only=(a2 is None or a2==g2),second_only=(a1==g1),actual_changes=int(a1!=g1)+int(a2 is not None and a2!=g2),output=q['output'],floor=t['floor'],seconds=q['seconds'])

def study(row):
 cells=[];stage='baseline';plans=[];allrows=False;replay=None;baseline=None
 with LOCK:WORLDS[row['id']]=dict(status='running',stage=stage,k1=row['k1'],k2=row['k2']);progress()
 try:
  ref=teacher(row,'baseline_greedy');baseline=ref['terminal'];assert baseline['valid_terminal'],'baseline invalid terminal';n1=readnode(ref['output'],1)
  if n1 is None:
   assert baseline['visited']==0;cells=[dict(a1=None,a2=None,g1=None,g2=None,valid=True,win=baseline['y_win'],first_only=True,second_only=True,actual_changes=0,output=ref['output'],floor=baseline['floor'],seconds=ref['seconds'])];allrows=True
  else:
   g1=n1['greedy_action'];expected1=n1['public_observation_sha256']
   for a1 in n1['selected_indices']:
    stage=f'row_a1_{a1}'
    with LOCK:WORLDS[row['id']].update(stage=stage,grid_cells_done=len(cells));progress()
    # The pure greedy reference is also the (g1,g2) grid cell and the greedy-first prefix probe.
    p=ref if a1==g1 else teacher(row,f'probe2_a1_{a1}',a1=a1,stop=2,e1=expected1);n2=readnode(p['output'],2)
    plans.append(dict(a1=a1,node2_reached=n2 is not None,full_actions_node1=n1['full_action_count'],selected_node1=n1['selected_indices'],node2=n2,probe_output=p['output']))
    if n2 is None:
     assert p['terminal']['valid_terminal'],'node2-unreached is not terminal; unknown not loss';cells.append(cell(p,a1,None,g1,None));continue
    g2=n2['greedy_action'];expected2=n2['public_observation_sha256'];pref=assignment(p['output'],2)['prefix_before_sha256']
    for a2 in n2['selected_indices']:
     if a1==g1 and a2==g2:q=ref
     else:q=teacher(row,f'branch_{a1}_{a2}',a1=a1,a2=a2,e1=expected1,e2=expected2)
     assert assignment(q['output'],2)['prefix_before_sha256']==pref,'true pre-action replay prefix mismatch';assert q['terminal']['valid_terminal'],'terminal error/censor is NOT failure label';cells.append(cell(q,a1,a2,g1,g2))
     write(D/'worlds'/row['id']/'partial_grid.json',dict(row=row,cells=cells,plans=plans,complete=False))
   allrows=True
   if row['id']=='world_0':
    n2=readnode(ref['output'],2);q=teacher(row,'exact_greedy_path_replay',a1=g1,a2=n2['greedy_action'] if n2 else -1,e1=expected1,e2=n2['public_observation_sha256'] if n2 else '')
    assert q['terminal']['valid_terminal'];keys=['y_win','floor','act','steps','won_fact','dead_fact'];assert all(q['terminal'][k]==baseline[k] for k in keys);same=(Path(q['output'])/'PRIVATE_LABELS/events.jsonl').read_bytes()==(Path(ref['output'])/'PRIVATE_LABELS/events.jsonl').read_bytes();assert same,'full greedy forced replay events differ';replay=True
  status='complete'
 except Exception as e:
  status='incomplete_or_error';traceback.print_exc();print('WORLD_INCOMPLETE',row['id'],stage,repr(e),flush=True);allrows=False
 finally:
  result=dict(row=row,status=status,complete=allrows,stage=stage,baseline=baseline,cells=cells,plans=plans,exact_full_greedy_replay=replay,finished_hkt=now(),calls=CALLS.get(row['id'],0));write(D/'worlds'/row['id']/'result.json',result)
  with LOCK:WORLDS[row['id']]=dict(status=status,grid_cells=len(cells),baseline_win=baseline['y_win'] if baseline and baseline['valid_terminal'] else None);progress()
  summarize();print('WORLD',row['id'],status,'cells',len(cells),flush=True)

def summarize():
 with LOCK:
  subprocess.run([sys.executable,str(D/'summarize.py')],cwd=R,timeout=30,check=True)

def main():
 global STOP
 # Historical failed DONE/logs must not be deleted, reused, or overwritten.
 if any((D/name).exists() for name in ['RUNNING.json','DONE','FAILED','runs']):
  raise FileExistsError('historical output exists; preserve it; no automatic restart/resume')
 if time.time()>=END:
  raise TimeoutError('original frozen deadline expired; do not reset/reuse its budget')
 lock=(D/'DRIVER.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 write(D/'RUNNING.json',dict(driver_pid=os.getpid(),started_hkt=now(),absolute_deadline=C['hard_overall_deadline_hkt'],config_sha256=hashlib.sha256((D/'config.json').read_bytes()).hexdigest()))
 for f,v in json.loads((D/'protected.before.json').read_text()).items():assert hashlib.sha256((R/f).read_bytes()).hexdigest()==v['sha256']
 wdlog=(D/'watchdog.log').open('w');subprocess.Popen([sys.executable,str(D/'watchdog.py'),str(os.getpid())],cwd=R,stdout=wdlog,stderr=wdlog,start_new_session=True)
 def handle(*a):kill_owned();raise RuntimeError('driver interrupted; owned game groups stopped')
 signal.signal(signal.SIGTERM,handle);signal.signal(signal.SIGINT,handle)
 state=dict(status='RUNNING',success=False,canary_passed=False)
 def body():
  canary_report=canary();state.update(canary_passed=True,canary_validation_scope=canary_report['validation_scope'],full_trajectory_verified=canary_report['full_trajectory_verified']);print('MAIN_START',now(),flush=True)
  with concurrent.futures.ThreadPoolExecutor(max_workers=C['max_game_parents']) as pool:
   futures=[pool.submit(study,row) for row in C['main_worlds']]
   for f in concurrent.futures.as_completed(futures):f.result()
  expected={row['id'] for row in C['main_worlds']}
  if set(WORLDS)!=expected or any(w.get('status')!='complete' for w in WORLDS.values()):
   raise RuntimeError('not all preregistered worlds complete; no success DONE')
  state['completed_worlds']=len(expected)
 def emit(name,value):
  value.update(hkt=now(),worlds=WORLDS,ended_by_absolute_budget=time.time()>=END)
  write(D/name,value)
  if name!='EXIT_STATUS.json':print(name,now(),flush=True)
 guarded_execution(body,[('kill_owned',kill_owned),('progress',progress),('summarize',summarize)],emit,state)
if __name__=='__main__':main()
