from pathlib import Path
import sys,os,json,time,datetime,subprocess,concurrent.futures,math,hashlib,importlib.util,traceback
import numpy as np
import threading,signal
from paired_intervals import conservative_difference_ci
D=Path(__file__).resolve().parent;R=D.parents[3];M=json.loads((D/'manifest.json').read_text());models=json.loads((D/'exports.json').read_text());deadline=float(sys.argv[1]);start=time.time();E=D/'evaluation';E.mkdir(exist_ok=True);env=dict(os.environ,STS2_GAMEBIN=str(R/'gamebin/v0.107.1'),DOTNET_ROOT='/home/shi/.dotnet',DOTNET_PROCESSOR_COUNT='1',OMP_NUM_THREADS='1')
LOCAL_STOP=False
CHILDREN={};CHILD_LOCK=threading.Lock();REAL_POPEN=subprocess.Popen
def tracked_popen(*a,**kw):
 p=REAL_POPEN(*a,**kw)
 with CHILD_LOCK:CHILDREN[p.pid]=p
 return p
subprocess.Popen=tracked_popen

def bounded_stop(*_):
 global LOCAL_STOP
 LOCAL_STOP=True
 with CHILD_LOCK:known=list(CHILDREN.values())
 for p in known:
  if p.poll() is None:
   try:p.kill() # exact owned play PID only; no pattern/group/WSL target
   except ProcessLookupError:pass
signal.signal(signal.SIGTERM,bounded_stop);signal.signal(signal.SIGINT,bounded_stop);signal.signal(signal.SIGALRM,bounded_stop)
signal.setitimer(signal.ITIMER_REAL,max(.05,deadline-time.time()))

spec=importlib.util.spec_from_file_location('official_evaluate',R/'scripts/evaluate.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
def atomic(p,obj):
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(obj,indent=2));q.replace(p)
def one_root(seedrow):
 i=seedrow['index'];seed=seedrow['seed'];out=E/f'{i:02d}';out.mkdir(exist_ok=True);order=['official','control','higher'];order=order[i%3:]+order[:i%3];rows=[]
 for arm in order:
  path=out/(arm+'.json')
  if path.exists():rows.append(json.loads(path.read_text()));continue
  if LOCAL_STOP or time.time()>deadline-2 or(D/'STOP_REQUEST').exists():break
  cmd=['/home/shi/.dotnet/dotnet',str(R/'sim/bin/Release/net9.0/Sts2Sim.dll'),'play','--model',models[arm]['path'],'--character','ironclad','--ascension','10','--runs','1','--game-seed',seed,'--quiet'];t=time.time();row=dict(index=i,seed=seed,arm=arm,won=None,floor=None,error=None,model_sha256=models[arm]['sha256'],command=cmd)
  try:
   p=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=max(1,min(180,deadline-time.time())));(out/(arm+'.stdout.log')).write_text(p.stdout);(out/(arm+'.stderr.log')).write_text(p.stderr);line=next((s for s in p.stdout.splitlines() if s.startswith('run 0:')),'');match=mod.LINE.match(line)
   if p.returncode or not match or match[5]!='-' or f'seed_string={seed} ' not in line:row['error']=dict(kind='engine_or_parse',returncode=p.returncode,line=line,stderr=p.stderr[-1000:])
   else:row.update(won=match[1]=='True',floor=int(match[2]),act=int(match[3]),steps=int(match[4]))
  except subprocess.TimeoutExpired as ex:
   row['error']=dict(kind='timeout',seconds=time.time()-t);(out/(arm+'.timeout.log')).write_text(str(ex))
  except Exception as ex:row['error']=dict(kind='exception',detail=repr(ex))
  row['seconds']=time.time()-t;row['hkt']=datetime.datetime.now().astimezone().isoformat();atomic(path,row);rows.append(row)
 return dict(index=i,arms_completed=len(rows))
try:
 nexti=0;completed=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  active={}
  while nexti<32 or active:
   while nexti<32 and len(active)<2 and time.time()<deadline-2 and not LOCAL_STOP and not(D/'STOP_REQUEST').exists():
    active[pool.submit(one_root,M['eval_rows'][nexti])]=nexti;nexti+=1
   if not active:break
   done,_=concurrent.futures.wait(active,timeout=1,return_when=concurrent.futures.FIRST_COMPLETED)
   for f in done:completed.append(f.result());active.pop(f)
   atomic(E/'progress.json',dict(submitted_roots=nexti,completed=sorted(completed,key=lambda x:x['index']),active_indices=sorted(active.values()),deadline_hkt=datetime.datetime.fromtimestamp(deadline).astimezone().isoformat()))
 rows={};prefix=0
 for i in range(32):
  rr={a:json.loads((E/f'{i:02d}'/(a+'.json')).read_text()) for a in ['official','control','higher'] if(E/f'{i:02d}'/(a+'.json')).exists()};rows[i]=rr
  if i==prefix and len(rr)==3:prefix+=1
 valid=[i for i in range(prefix) if all(rows[i][a]['error'] is None for a in ['official','control','higher'])];table={}
 for arm in ['official','control','higher']:
  wins=sum(rows[i][arm]['won'] for i in valid);n=len(valid);table[arm]=dict(wins=wins,n=n,win_rate=wins/n if n else None,win_wilson95=list(mod.wilson(wins,n)) if n else None,mean_floor=sum(rows[i][arm]['floor'] for i in valid)/n if n else None,errors_among_attempted=sum(bool(rr.get(arm,{}).get('error')) for rr in rows.values()))
 pairs={};rng=np.random.default_rng(202611170520)
 for a,b in [('control','higher'),('official','control'),('official','higher')]:
  onlya=sum(rows[i][a]['won'] and not rows[i][b]['won'] for i in valid);onlyb=sum(rows[i][b]['won'] and not rows[i][a]['won'] for i in valid);nd=onlya+onlyb;pval=min(1.,2*sum(math.comb(nd,k) for k in range(min(onlya,onlyb)+1))/2**nd) if nd else 1.;diff=np.array([int(rows[i][b]['won'])-int(rows[i][a]['won']) for i in valid]);ci=list(np.quantile(diff[rng.integers(0,len(diff),(20000,len(diff)))].mean(1),[.025,.975])) if len(diff) else None;pairs[a+'_vs_'+b]=dict(only_first_won=onlya,only_second_won=onlyb,exact_McNemar_p=pval,second_minus_first_win_rate=float(diff.mean()) if len(diff) else None,paired_root_bootstrap95=ci,conservative95_difference_interval=conservative_difference_ci(onlya,onlyb,len(valid)),n=len(valid))
 S=dict(status=('COMPLETE' if len(valid)==32 else 'COMPLETE_WITH_ERRORS') if prefix==32 else 'INCOMPLETE_PREFIX',hkt=datetime.datetime.now().astimezone().isoformat(),seconds=time.time()-start,planned_roots=32,attempted_three_arm_prefix=prefix,valid_three_arm_prefix_roots=len(valid),valid_indices=valid,invalid_error_indices=[i for i in range(prefix) if i not in valid],table=table,pairs=pairs,selected_update_prefix=json.loads((D/'training_summary.json').read_text())['common_update_prefix'],outside_prefix_completed_rows=sum(len(rr) for i,rr in rows.items() if i>=prefix),caveats=['small exploratory sample, no50%claim','primarypaircontrol_vs_higher; official comparisons secondary, raw exploratory pvalues','bootstrap can degenerate with no discordants; conservative difference interval projects Bonferroni97.5% marginal Clopper-Pearson bounds','errors/timeouts not deaths; valid common three-arm prefix only','new seeds fixed before training, no bestcheckpoint selection, no confirm8','bootstrapCI describes empirical small paired sample, not guarantee']);atomic(E/'summary.json',S);(E/'DONE').write_text(S['status']+'\n');print(json.dumps(S,indent=2))
except BaseException as ex:atomic(E/'FAILURE.json',dict(error=repr(ex),traceback=traceback.format_exc()));raise
