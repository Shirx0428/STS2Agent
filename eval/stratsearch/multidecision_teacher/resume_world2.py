#!/usr/bin/env python3
"""User-invoked, one-shot offline resume. --check is read-only; never calls main/study.
Place alongside the already patched run_experiment.py. No old launcher invocation.
"""
from pathlib import Path
import sys,os,json,hashlib,datetime,time,copy,shutil,importlib.util,signal,subprocess,fcntl,traceback
sys.dont_write_bytecode=True
TZ=datetime.timezone(datetime.timedelta(hours=8))
PIN={'run_experiment.py':'ef0d3d258be56136826f3b93c1166c6c03625e4219fba9829272de170b4dd7c4','canary_checks.py':'eb81b19aa5a4031ff0727ca93954f11a7b4995f631b65e159f71217eceaf5019'}
ORIGINAL='8844d6135f21c69ef7789d2d05df13a3bed96052f96f97213d2f05f0f5588ab0'
OLD_TIMES={'frozen_hkt':'2026-11-17T07:25:37.892380+08:00','budget_start_hkt':'2026-11-17T07:17:00+08:00','hard_game_deadline_hkt':'2026-11-17T08:01:55+08:00','hard_overall_deadline_hkt':'2026-11-17T08:02:00+08:00'}
TARGET='world_2';ARCHIVE='historical_outputs/failed_batch_20261117_1558';BUDGET=1200
class Refuse(RuntimeError):pass
def require(test,msg):
 if not test:raise Refuse(msg)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.datetime.now(TZ).isoformat()
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,indent=2));tmp.replace(p)
def inside(p,root):
 p=Path(p).resolve();require(p.is_relative_to(root.resolve()),'output path outside world_2: '+str(p));return p

def load_driver(d):
 for f,h in PIN.items():require(sha(d/f)==h,'patched source SHA mismatch: '+f)
 sys.path.insert(0,str(d));spec=importlib.util.spec_from_file_location('_world2_original_driver',d/'run_experiment.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);require(m.D==d and m.R==d.parents[2],'driver D/R mismatch');return m

def idle(d,proc_root=Path('/proc')):
 require(proc_root.is_dir(),'Linux /proc required; refuse blind process check')
 for p in proc_root.iterdir():
  if not p.name.isdigit() or int(p.name)==os.getpid():continue
  try:a=(p/'cmdline').read_bytes().split(b'\0');words=[x.decode(errors='replace') for x in a if x]
  except (FileNotFoundError,PermissionError,ProcessLookupError):continue
  if not words:continue
  binary=Path(words[0]).name
  if ('python' in binary or binary=='dotnet') and any('teachermulti'==x or Path(x).name in ['run_experiment.py','watchdog.py','resume_world2.py','launch_new_batch.py'] or (str(d) in x and 'binary_teacher' in x) for x in words[1:]):
   raise Refuse('related live process, no start: '+p.name+' '+' '.join(words))

def record_at(out,records):
 rr=[r for r in records if Path(r.get('output','!'))==Path(out)]
 require(len(rr)<=1,'duplicate process records for output '+str(out));return rr[0] if rr else None

def valid_record(rec):return bool(rec and rec.get('exit_code')==0 and rec.get('timed_out') is False and isinstance(rec.get('terminal'),dict) and rec['terminal'].get('valid_terminal') is True)
def terminal_record(out,records):
 rec=record_at(out,records);require(valid_record(rec),'output lacks successful non-timeout terminal process record: '+str(out));t=read(Path(out)/'PRIVATE_LABELS/terminal.json');require(t==rec['terminal'],'disk/process terminal mismatch');require(t['y_win'] in [0,1] and t['error'] is None and not t['capped'],'invalid terminal outcome');return rec

def reconcile_cells(result,partial):
 cells={}
 for source in [result.get('cells',[]),partial.get('cells',[])]:
  for c in source:
   require(c.get('valid') is True,'invalid cell must not be a death label');k=(c['a1'],c['a2'])
   if k in cells:require(cells[k]==c,'conflicting result/partial cell '+str(k))
   cells[k]=c
 return cells

def build_plan(m,row,result,partial,records):
 d=m.D;root=d/'runs'/TARGET;baseline=root/'baseline_greedy';ref=terminal_record(baseline,records);n1=m.readnode(baseline,1);require(n1 is not None,'world2 first node absent; unexpected dataset')
 g1=n1['greedy_action'];e1=n1['public_observation_sha256'];p1=m.assignment(baseline,1)['prefix_before_sha256'];cells=reconcile_cells(result,partial);known_plans={}
 for p in result.get('plans',[])+partial.get('plans',[]):
  if p['a1'] in known_plans:require(known_plans[p['a1']]==p,'conflicting row plans')
  known_plans[p['a1']]=p
 rows=[];needed=0;expected=set();reused=0
 def check_cell(c,a1,a2,n2,prefix2=None):
  out=inside(c['output'],root);rec=terminal_record(out,records);m.validate_public(out);a=m.assignment(out,1)
  require(a['public_observation_sha256']==e1 and a['prefix_before_sha256']==p1 and a['chosen']==a1,'node1 replay/cell mismatch')
  g2=n2['greedy_action'] if n2 else None
  if n2:
   b=m.assignment(out,2);require(b['public_observation_sha256']==n2['public_observation_sha256'] and b['prefix_before_sha256']==prefix2 and b['chosen']==a2,'node2 replay/cell mismatch')
  fresh=m.cell(rec,a1,a2,g1,g2);require(c==fresh,'stored cell differs from validated terminal');return c
 for a1 in n1['selected_indices']:
  probe=baseline if a1==g1 else root/f'probe2_a1_{a1}'
  if a1 in known_plans:
   require(Path(known_plans[a1]['probe_output'])==probe,'unexpected probe path')
  node=m.readnode(probe,2) if probe.exists() else None
  if not probe.exists():
   rows.append(dict(a1=a1,probe=str(probe),need_probe=True,node2=None,missing=None));needed+=5;continue
  pr=record_at(probe,records);require(pr is not None and pr.get('exit_code')==0 and not pr.get('timed_out'),'existing row probe is failed/unknown; explicit review needed')
  m.validate_public(probe);pa=m.assignment(probe,1);require(pa['public_observation_sha256']==e1 and pa['prefix_before_sha256']==p1 and pa['chosen']==a1,'probe prefix mismatch')
  if node is None:
   terminal_record(probe,records);k=(a1,None);expected.add(k)
   if k not in cells:cells[k]=m.cell(pr,a1,None,g1,None)
   check_cell(cells[k],a1,None,None);reused+=1;rows.append(dict(a1=a1,probe=str(probe),need_probe=False,node2=None,missing=[]));continue
  prefix=m.assignment(probe,2)['prefix_before_sha256'];missing=[]
  for a2 in node['selected_indices']:
   k=(a1,a2);expected.add(k)
   if k in cells:check_cell(cells[k],a1,a2,node,prefix);reused+=1;continue
   out=baseline if a1==g1 and a2==node['greedy_action'] else root/f'branch_{a1}_{a2}'
   rec=record_at(out,records)
   if valid_record(rec):
    candidate=m.cell(rec,a1,a2,g1,node['greedy_action']);cells[k]=check_cell(candidate,a1,a2,node,prefix);reused+=1
   else:missing.append(a2);needed+=1
  rows.append(dict(a1=a1,probe=str(probe),need_probe=False,node2=node,prefix2=prefix,missing=missing))
 require(set(cells)<=expected or any(r['need_probe'] for r in rows),'unexpected cells outside selected tree')
 return dict(rows=rows,cells=cells,expected=expected,needed_calls_upper=needed,reused_cells=reused,baseline=ref,n1=n1,e1=e1,prefix1=p1,g1=g1)

def preflight(d,m,check_idle=True):
 require(d.name=='multidecision_teacher' and d.parent.name=='stratsearch' and d.parent.parent.name=='eval','place script beside driver; do not move experiment directory')
 if check_idle:idle(d)
 require(not (d/'DONE').exists(),'DONE already exists: do not resume completed/historical batch')
 require(not (d/'RESUME_BATCH.json').exists(),'resume already attempted; no automatic second budget')
 require(not (d/'FAILED.before_world2_resume').exists(),'prior resume marker exists; no overwrite')
 require(not (d/ARCHIVE).exists(),'resume archive already exists; no overwrite')
 c=read(d/'config.json');digest=sha(d/'config.json');require((d/'config.sha256').read_text().strip()==digest,'config SHA sidecar mismatch')
 batch=read(d/'NEW_BATCH.json');require(batch['new_config_sha256']==digest and batch['original_config_sha256']==ORIGINAL,'NEW_BATCH/config provenance mismatch')
 restored=copy.deepcopy(c);restored.update(OLD_TIMES);require(hashlib.sha256(json.dumps(restored,indent=2).encode()).hexdigest()==ORIGINAL,'non-time original config drift: seeds/limits must remain frozen')
 require(c['max_game_parents']<=2 and c['max_process_calls_per_world']==24 and c['max_full_rollouts_per_world']==24,'CPU/call limits drift')
 require(c['training'] is False and c['online_search'] is False and c['confirm8_used'] is False and c['push'] is False,'offline-only flags drift')
 require(time.time()>=datetime.datetime.fromisoformat(c['hard_overall_deadline_hkt']).timestamp(),'previous budget still active; no overlapping budgets')
 can=read(d/'CANARY.json');require(can['passed'] is True and can['validation_scope']=='terminal_summary_only' and can['full_trajectory_verified'] is False,'expected prior summary-only canary proof missing')
 require(read(d/'FAILED')['success'] is False,'prior FAILED marker absent/invalid');status=read(d/'EXIT_STATUS.json');require(status['success'] is False and status['ended_by_absolute_budget'] is True,'prior budget failure evidence mismatch')
 protected=read(d/'protected.before.json')
 for rel,meta in protected.items():require(sha(m.R/rel)==meta['sha256'],'protected asset changed: '+rel)
 hashes=read(d/'binary_sha256.json')
 for rel,h in hashes.items():require(sha(m.R/rel)==h,'binary/weight hash changed: '+rel)
 snapshots={}
 for wid,count,win in [('world_0',16,1),('world_1',16,0),('world_3',7,0)]:
  p=d/'worlds'/wid/'result.json';w=read(p);require(w['complete'] is True and w['status']=='complete' and len(w['cells'])==count and w['baseline']['y_win']==win,'completed world differs from reported record: '+wid);snapshots[str(p)]=sha(p)
 result=read(d/'worlds'/TARGET/'result.json');partial=read(d/'worlds'/TARGET/'partial_grid.json');require(result['complete'] is False and result['status']=='incomplete_or_error','world2 no longer incomplete')
 row=next(r for r in c['main_worlds'] if r['id']==TARGET);require(result['row']==row and partial['row']==row,'world2 config/result row mismatch')
 records=read(d/'process_results.json');require(isinstance(records,list),'process_results must be a list')
 active=read(d/'ACTIVE.json');counts={}
 for p in records:
  k='canary_ALL' if p['world'].startswith('canary_') else p['world'];counts[k]=counts.get(k,0)+1
 for k,v in active['calls'].items():require(type(v) is int and v>=0,'bad historical count');counts[k]=max(counts.get(k,0),v)
 counts[TARGET]=max(counts.get(TARGET,0),result['calls']);require(counts[TARGET]<=24,'historical world2 calls already over cap')
 failures=[r for r in records if r['world']==TARGET and r['name']=='branch_2_0'];require(len(failures)==1,'need exactly the reported branch_2_0 attempt')
 failed=failures[0]
 for key in ['timed_out','exit_code','has_terminal_file','started_hkt','finished_hkt']:require(key in failed,'failure metadata missing: '+key)
 require(not valid_record(failed),'branch_2_0 is already valid; do not blindly retry')
 oldend=datetime.datetime.fromisoformat(c['hard_game_deadline_hkt']).timestamp();started=datetime.datetime.fromisoformat(failed['started_hkt']).timestamp();finished=datetime.datetime.fromisoformat(failed['finished_hkt']).timestamp()
 diagnosis={k:failed[k] for k in ['timed_out','exit_code','has_terminal_file','started_hkt','finished_hkt']};term=Path(failed['output'])/'PRIVATE_LABELS/terminal.json';diagnosis.update(disk_terminal_exists=term.exists(),disk_terminal_valid=(read(term).get('valid_terminal') if term.exists() else None),seconds_from_old_game_deadline=finished-oldend,old_budget_remaining_at_attempt_start=oldend-started,original_wait_limit_seconds=min(c['per_process_timeout_seconds'],max(0,oldend-started)),consistent_with_budget_cutoff=bool(failed['timed_out'] and abs(finished-oldend)<=8),not_a_causal_diagnosis=True)
 plan=build_plan(m,row,result,partial,records);need=plan['needed_calls_upper'];require(need>0,'no missing cells: do not rerun');require(counts[TARGET]+need<=24,f'quota insufficient: history {counts[TARGET]} + needed upper {need} >24')
 report=dict(status='CHECKED_NOT_STARTED',target=TARGET,historical_calls=counts[TARGET],remaining_quota=24-counts[TARGET],required_calls_upper=need,reused_valid_cells=plan['reused_cells'],failed_branch=diagnosis,skipped_worlds=['world_0','world_1','world_3'],skipped_canary=True,canary_validation_scope='terminal_summary_only',full_trajectory_verified=False,new_independent_budget_seconds=BUDGET,offline_labels_only=True,training=False)
 return dict(report=report,plan=plan,records=records,counts=counts,row=row,result=result,partial=partial,config=c,world_states=active['worlds'],snapshots=snapshots)

def archive(d):
 dest=d/ARCHIVE;require(not dest.exists(),'archive exists');dest.mkdir(parents=True)
 names=['FAILED','EXIT_STATUS.json','driver.log','NEW_BATCH.json','ACTIVE.json','process_results.json','summary.json','RUNNING.json','watchdog.log','CANARY.json','config.json','config.sha256','worlds/world_2/result.json','worlds/world_2/partial_grid.json']
 for name in names:
  p=d/name
  if p.exists():
   q=dest/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q);require(sha(q)==sha(p),'archive copy hash mismatch: '+name)
 return dest

def freeze(c,stamp):
 cfg=copy.deepcopy(c);cfg.update(frozen_hkt=stamp.isoformat(),budget_start_hkt=stamp.isoformat(),hard_game_deadline_hkt=(stamp+datetime.timedelta(seconds=BUDGET-5)).isoformat(),hard_overall_deadline_hkt=(stamp+datetime.timedelta(seconds=BUDGET)).isoformat());require(set(cfg)==set(c),'config keys changed');return cfg

def execute(m,s,batchid):
 row=s['row'];p=s['plan'];cells=p['cells'];plans=copy.deepcopy(s['result'].get('plans',[]));p['executed_plans']=plans;root=m.D/'runs'/TARGET
 def run(name,**kw):
  require(time.time()<m.END,'resume budget expired; unknown, not death');unique='resume_'+batchid+'_'+name;out=root/unique;require(not out.exists() and not Path(str(out)+'.stdout.log').exists(),'resume output collision');return m.teacher(row,unique,**kw)
 for r in p['rows']:
  a1=r['a1'];node=r['node2'];probe=Path(r['probe'])
  if r['need_probe']:
   q=run('probe2_a1_'+str(a1),a1=a1,stop=2,e1=p['e1']);require(m.assignment(q['output'],1)['prefix_before_sha256']==p['prefix1'],'new probe pre-node1 prefix mismatch');probe=Path(q['output']);node=m.readnode(probe,2);plans.append(dict(a1=a1,node2_reached=node is not None,full_actions_node1=p['n1']['full_action_count'],selected_node1=p['n1']['selected_indices'],node2=node,probe_output=str(probe)))
   if node is None:
    require(q['terminal']['valid_terminal'],'unreached second node is not a terminal label');cells[(a1,None)]=m.cell(q,a1,None,p['g1'],None);continue
   missing=node['selected_indices']
  else:missing=r['missing']
  if node is None:continue
  pref=m.assignment(probe,2)['prefix_before_sha256']
  for a2 in missing:
   require((a1,a2) not in cells,'refuse overwriting valid cell');q=run(f'branch_{a1}_{a2}',a1=a1,a2=a2,e1=p['e1'],e2=node['public_observation_sha256']);b=m.assignment(q['output'],2);require(b['prefix_before_sha256']==pref,'replay prefix mismatch');require(q['terminal']['valid_terminal'],'invalid result: never death label');cells[(a1,a2)]=m.cell(q,a1,a2,p['g1'],node['greedy_action']);m.write(m.D/'worlds'/TARGET/'partial_grid.json',dict(row=row,cells=list(cells.values()),plans=plans,complete=False));print('CELL',a1,a2,'win',q['terminal']['y_win'],'calls',m.CALLS[TARGET],flush=True)
 expected=set()
 for r in p['rows']:
  a1=r['a1']
  if r['need_probe']:
   rr=next(x for x in plans if x['a1']==a1);n=rr['node2']
  else:n=r['node2']
  expected.update((a1,a2) for a2 in n['selected_indices']) if n else expected.add((a1,None))
 require(set(cells)==expected,'remaining/extra grid cells; cannot mark complete')
 return dict(row=row,status='complete',complete=True,stage='resume_complete',baseline=s['result']['baseline'],cells=list(cells.values()),plans=plans,exact_full_greedy_replay=s['result'].get('exact_full_greedy_replay'),finished_hkt=now(),calls=m.CALLS[TARGET])

def start(d,m,s):
 lock=(d/'RESUME.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);idle(d);dest=archive(d);(d/'FAILED').rename(d/'FAILED.before_world2_resume');stamp=datetime.datetime.now(TZ);cfg=freeze(s['config'],stamp);atomic(d/'config.json',cfg);(d/'config.sha256').write_text(sha(d/'config.json'));batchid=stamp.strftime('%Y%m%d_%H%M%S')
 record=dict(s['report'],status='STARTING',resume_driver_pid=os.getpid(),started_hkt=stamp.isoformat(),archive=str(dest),independent_new_budget=True,config_sha256=sha(d/'config.json'),hard_game_deadline_hkt=cfg['hard_game_deadline_hkt'],hard_overall_deadline_hkt=cfg['hard_overall_deadline_hkt'],max_concurrent_game_parents=1);atomic(d/'RESUME_BATCH.json',record)
 atomic(d/'RUNNING.json',dict(driver_pid=os.getpid(),started_hkt=stamp.isoformat(),mode='world2_missing_only_resume',skipped_canary=True,config_sha256=sha(d/'config.json')));m.C=cfg;m.END=datetime.datetime.fromisoformat(cfg['hard_game_deadline_hkt']).timestamp();m.START=time.time();m.RESULTS=copy.deepcopy(s['records']);m.CALLS=copy.deepcopy(s['counts']);m.WORLDS=copy.deepcopy(s['world_states']);m.WORLDS[TARGET].update(status='resume_running');m.progress()
 def stop(*_):m.kill_owned();raise RuntimeError('resume interrupted')
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 success=False;error=None
 try:
  with (d/'resume_watchdog.log').open('x') as wdlog:subprocess.Popen([sys.executable,str(d/'watchdog.py'),str(os.getpid())],cwd=m.R,stdout=wdlog,stderr=wdlog,start_new_session=True)
  result=execute(m,s,batchid);m.write(d/'worlds'/TARGET/'result.json',result);m.WORLDS[TARGET]=dict(status='complete',grid_cells=len(result['cells']),baseline_win=result['baseline']['y_win']);require(all(read(d/'worlds'/r['id']/'result.json')['complete'] for r in cfg['main_worlds']),'four-world completeness failed');success=True
 except Exception as exc:
  error=dict(type=type(exc).__name__,message=str(exc));traceback.print_exc();p=s['plan'];result=copy.deepcopy(s['result']);result.update(status='incomplete_or_error',complete=False,cells=list(p['cells'].values()),plans=p.get('executed_plans',result['plans']),finished_hkt=now(),calls=m.CALLS[TARGET],resume_error=error);m.write(d/'worlds'/TARGET/'result.json',result);m.WORLDS[TARGET]=dict(status='incomplete_or_error',grid_cells=len(result['cells']),baseline_win=result['baseline']['y_win'])
 finally:
  m.kill_owned();m.progress()
  for path,h in s['snapshots'].items():
   if sha(path)!=h:success=False;error=dict(type='IntegrityError',message='completed world changed: '+path)
  try:m.summarize()
  except Exception as exc:success=False;error=dict(type=type(exc).__name__,message='summary failed: '+str(exc))
  status=dict(status='SUCCEEDED' if success else 'FAILED',success=success,worlds=m.WORLDS,hkt=now(),ended_by_absolute_budget=time.time()>=m.END,error=error,skipped_canary=True,canary_validation_scope='terminal_summary_only',full_trajectory_verified=False,cumulative_world2_calls=m.CALLS[TARGET]);atomic(d/'EXIT_STATUS.json',status);atomic(d/('DONE' if success else 'FAILED'),status);record.update(status=status['status'],finished_hkt=now(),success=success,cumulative_world2_calls=m.CALLS[TARGET]);atomic(d/'RESUME_BATCH.json',record);print(json.dumps(status,indent=2),flush=True)
 return 0 if success else 1

def main():
 require(sys.argv[1:] in [['--check'],['--start']],'usage: python3 -u resume_world2.py --check|--start');d=Path(__file__).resolve().parent;m=load_driver(d);s=preflight(d,m);print(json.dumps(s['report'],indent=2),flush=True)
 if sys.argv[1]=='--check':return 0
 class Tee:
  def __init__(self,console,log):self.console=console;self.log=log
  def write(self,text):self.console.write(text);self.log.write(text);return len(text)
  def flush(self):self.console.flush();self.log.flush()
 with (d/'resume_world2.log').open('x') as log:
  stdout,stderr=sys.stdout,sys.stderr;sys.stdout=Tee(stdout,log);sys.stderr=Tee(stderr,log)
  try:return start(d,m,s)
  finally:sys.stdout,sys.stderr=stdout,stderr

if __name__=='__main__':
 try:sys.exit(main())
 except Exception as exc:print('REFUSED / NOT STARTED (or start failed):',repr(exc),file=sys.stderr);sys.exit(2)
