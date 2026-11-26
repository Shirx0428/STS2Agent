from pathlib import Path
import os,json,hashlib,base64,struct,math,signal,subprocess,time,datetime,collections
D=Path(__file__).resolve().parent;R=next(p for p in D.parents if (p/'sim/Sts2Sim.csproj').exists());M=json.loads((D/'manifest.json').read_text());DN='/home/shi/.dotnet/dotnet';MODEL=R/'weights/ironclad.bin';DLL=D/'binary_collection/Sts2Sim.dll';SRC=(D/'source_manifest.sha256').read_text();ENV=os.environ.copy();ENV.update(DOTNET_ROOT='/home/shi/.dotnet',STS2_GAMEBIN=str(R/'gamebin/v0.107.1'),DOTNET_EnableWriteXorExecute='0',DOTNET_TieredCompilation='0',DOTNET_PROCESSOR_COUNT='2',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
for k in ['COMPlus_JitNoInline','DOTNET_JitNoInline','COMPlus_JitMinOpts','DOTNET_JitMinOpts']:ENV.pop(k,None)
def now():return datetime.datetime.now().astimezone().isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def textsha(s):return hashlib.sha256(s.encode()).hexdigest()
def atomic(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def draw(key,domain,bound):
 lim=2**32//bound*bound
 for i in range(128):
  v=int.from_bytes(hashlib.sha256(f'{key}|{domain}|{i:08}'.encode()).digest()[:4],'little')
  if v<lim:return dict(value=v%bound,word=v,counter=i)
 raise ValueError('reject limit')
def obs(row):
 expected={'row_id','num_tokens','num_actions','tok_cat','tok_num_f32_le_b64','act_cat','act_ref','act_num_f32_le_b64'}
 if set(row)!=expected:raise ValueError('unexpected observation input fields')
 nt,na=row['num_tokens'],row['num_actions'];tc=row['tok_cat'];ac=row['act_cat'];ar=row['act_ref'];tb=base64.b64decode(row['tok_num_f32_le_b64'],validate=True);ab=base64.b64decode(row['act_num_f32_le_b64'],validate=True)
 if not(0<nt<=192 and 0<na<=128) or [len(tc),len(tb),len(ac),len(ar),len(ab)]!=[nt*5,nt*32*4,na*3,na*2,na*8*4]:raise ValueError('public shape')
 if not all(math.isfinite(x[0]) for b in [tb,ab] for x in struct.iter_unpack('<f',b)) or not all(-1<=x<nt for x in ar):raise ValueError('finite/ref')
 h=14695981039346656037
 for seq in [[nt,na],tc,[x[0] for x in struct.iter_unpack('<I',tb)],ac,ar,[x[0] for x in struct.iter_unpack('<I',ab)]]:
  for v in seq:h=((h^(int(v)&0xffffffff))*1099511628211)&0xffffffffffffffff
 return h,ab

def launch(r,name,out,deadline_unix,deadline_mono,kmax=12,old=False,omit_kmax=False):
 out=Path(out);name=str(name)
 if out.exists():raise RuntimeError('refuse existing output '+str(out))
 out.parent.mkdir(parents=True,exist_ok=True);(D/'logs').mkdir(exist_ok=True);(D/'processes').mkdir(exist_ok=True)
 dll=D/'binary_before/Sts2Sim.dll' if old else DLL;src=json.loads((D/'source_before.manifest.json').read_text()) if False else None
 expected=draw(r['randomization_key'],'node-k',kmax)['value']+1
 cmd=[DN,str(dll),'stratplay','--critic-intervention','1','--ci-out',str(out),'--ci-id',name,'--ci-seed',r['seed'],'--ci-key',r['randomization_key'],'--ci-expected-k',str(expected),'--ci-split',r['split'],'--ci-source-sha',SRC if not old else (R/'eval/stratsearch/critic_intervention/attempt2/source_manifest.sha256').read_text(),'--model',str(MODEL),'--ascension','10','--quiet']
 if not omit_kmax and not old:cmd+=['--ci-k-max',str(kmax)]
 state=dict(name=name,run_id=r['run_id'],seed=r['seed'],split=r['split'],command=cmd,output=str(out),started_hkt=now(),kmax=kmax);start=time.monotonic();deadline=min(deadline_mono,start+M['resources']['per_run_timeout_seconds']);timeout_reason=None
 assert sha(MODEL)==M['model_sha256'];assert sha(dll)==json.loads((D/('binary_before.sha256.json' if old else 'binary_collection.sha256.json')).read_text())['Sts2Sim.dll']
 with (D/'logs'/(name+'.log')).open('w') as log:
  p=subprocess.Popen(cmd,cwd=R,env=ENV,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);state['pid']=p.pid;atomic(D/'processes'/(name+'.json'),state)
  while p.poll() is None:
   remain=min(deadline-time.monotonic(),deadline_unix-time.time())
   if remain<=0:
    timeout_reason='global_deadline' if time.time()>=deadline_unix or time.monotonic()>=deadline_mono else 'per_run_timeout';break
   try:p.wait(timeout=min(10,remain))
   except subprocess.TimeoutExpired:pass
  if timeout_reason:
   try:os.killpg(p.pid,signal.SIGTERM)
   except ProcessLookupError:pass
   try:p.wait(timeout=3)
   except subprocess.TimeoutExpired:
    try:os.killpg(p.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    p.wait(timeout=3)
 state.update(exit_code=p.returncode,finished_hkt=now(),seconds=time.monotonic()-start,timed_out=timeout_reason is not None,timeout_reason=timeout_reason,has_terminal=(out/'terminal.label.json').exists())
 atomic(D/'processes'/(name+'.json'),state);return state

def validate(r,out,kmax=12,new_version=True):
 p=Path(out);t=json.loads((p/'terminal.label.json').read_text());ev=[json.loads(l) for l in (p/'events.jsonl').read_text().splitlines()];checks={}
 def check(n,v):
  checks[n]=bool(v)
  if not v:raise AssertionError(r['run_id']+': '+n)
 check('seed_and_split',t['seed']==t['actual_canonical_seed']==r['seed'] and t['split']==r['split']);check('target_k_external',t['k']==draw(r['randomization_key'],'node-k',kmax)['value']+1)
 if new_version:check('kmax_parameter',t['k_max']==kmax)
 check('atmost_one',sum(e['phase']=='intervention' for e in ev)==t['interventions']<=1);check('post_and_pre_greedy',all(e['chosen_action']==e['greedy_action'] and e['behavior_probability']==1 for e in ev if e['phase']!='intervention'));check('file_hash',sha(p/'events.jsonl')==t['events_sha256'] and sha(p/'features.jsonl')==t['features_sha256']);check('no_nonroot_Q',t['nonroot_q_labels']==0);check('mask_correct',t['q_label_mask']==(t['interventions']==1 and t['label_mask']) and (t['q_y_win'] is not None)==t['q_label_mask']);check('death_zero_kept',t['status']!='terminal_death' or t['y_win']==0)
 if t['label_mask']:check('won_priority',t['y_win']==(1 if t['won_fact'] else 0))
 if t['interventions']==0:
  check('unreached_not_fake_Q',not(p/'features.jsonl').read_text() and t['q_y_win'] is None and t['unintervened_reason']=='target_eligible_node_not_reached');return t,checks
 raw=(p/'features.jsonl').read_text().splitlines();check('one_raw_root',len(raw)==1);row=json.loads(raw[0]);h,ab=obs(row);b=json.loads((p/'root.behavior.json').read_text());public=json.loads((p/'candidates.public.json').read_text());action=json.loads((p/'action.public.json').read_text());m=b['candidate_count'];check('raw_hash',h==int(b['observation_fnv']));stable=raw[0].replace('"row_id":'+json.dumps(row['row_id']),'"row_id":""',1);check('public_identity',textsha(stable)==public['public_observation_sha256']==b['public_observation_sha256']);check('all_slots_supported',m==len(public['candidates'])==row['num_actions'] and [c['source_action_index'] for c in public['candidates']]==list(range(m)));check('true_skip_support',any(c['kind']=='true_skip' for c in public['candidates']));check('exact_uniform',all(c['probability_numerator']==1 and c['probability_denominator']==m and c['behavior_probability']==1/m for c in b['candidates']) and abs(sum(c['behavior_probability'] for c in b['candidates'])-1)<1e-12);check('isolated_action_draw',b['action_draw']==draw(r['randomization_key'],'action',m) and b['chosen_action']==b['action_draw']['value']);check('selected_action',action['chosen_action_index']==b['chosen_action']==t['chosen_action'] and action['chosen_candidate_id']==b['chosen_candidate_id']==t['chosen_candidate_id']);check('node_design_mass',b['trigger_design_marginal_denominator']==kmax and b['trigger_design_hazard_denominator']==kmax+1-t['k'] and b['joint_design_node_action_denominator']==kmax*m and b['eligible_ordinal']==t['k']);check('Q_target',not t['q_label_mask'] or t['q_y_win']==t['y_win'])
 for i,c in enumerate(public['candidates']):check('candidate_'+str(i),c['candidate_id']==textsha(public['public_observation_sha256']+'|'+str(i)) and c['act_cat']==row['act_cat'][i*3:i*3+3] and c['act_ref']==row['act_ref'][i*2:i*2+2] and c['act_num_f32_le_b64']==base64.b64encode(ab[i*8*4:(i+1)*8*4]).decode())
 for e in ev:
  if e['is_eligible'] and e['phase'] in ['pre','intervention']:
   j=e['eligible_count'];check('hazard_at_'+str(e['event_index']),e['trigger_design_hazard_numerator']==(1 if j<=kmax else 0) and e['trigger_design_hazard_denominator']==(kmax+1-j if j<=kmax else 1))
 return t,checks
