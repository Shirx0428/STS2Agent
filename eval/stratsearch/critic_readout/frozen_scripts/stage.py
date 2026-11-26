from pathlib import Path
import os,sys,json,hashlib,datetime,time,ctypes,select,subprocess,traceback,collections,re,base64,math
D=Path(__file__).resolve().parent;R=next(p for p in D.parents if (p/'sim/Sts2Sim.csproj').exists());A=R/'eval/stratsearch/critic_intervention/attempt2';C=json.loads((D/'config.json').read_text());M=json.loads((A/'manifest.json').read_text());ENV=os.environ.copy();ENV.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',DOTNET_ROOT='/home/shi/.dotnet',DOTNET_PROCESSOR_COUNT='1',DOTNET_EnableWriteXorExecute='0',DOTNET_TieredCompilation='0')
for k in ['COMPlus_JitNoInline','DOTNET_JitNoInline','COMPlus_JitMinOpts','DOTNET_JitMinOpts']:ENV.pop(k,None)
def now():return datetime.datetime.now().astimezone().isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,x):(D/name).write_text(json.dumps(x,indent=2))
def wait_event(path,deadline):
 if path.exists():return True
 libc=ctypes.CDLL(None,use_errno=True);fd=libc.inotify_init1(os.O_NONBLOCK|os.O_CLOEXEC)
 if fd<0:raise OSError(ctypes.get_errno(),'inotify init')
 try:
  if libc.inotify_add_watch(fd,str(path.parent).encode(),0x100|0x80|0x8)<0:raise OSError(ctypes.get_errno(),'inotify watch')
  while not path.exists():
   left=deadline-time.time()
   if left<=0:return False
   ready,_,_=select.select([fd],[],[],min(60,left))
   if ready:
    try:os.read(fd,65536)
    except BlockingIOError:pass
  return True
 finally:os.close(fd)
def run(name,cmd,timeout):
 remaining=datetime.datetime.fromisoformat(C['stage_absolute_deadline_hkt']).timestamp()-time.time()
 if remaining<=0:raise TimeoutError('absolute stage deadline; no further work')
 timeout=min(timeout,remaining)
 with (D/(name+'.log')).open('w') as log:
  p=subprocess.run(cmd,cwd=R,env=ENV,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
 if p.returncode:raise RuntimeError(name+' failed exit'+str(p.returncode))
def audit():
 import numpy as np
 checks={};records=[];files={};planned=[r for r in M['seed_rows'] if r['phase'] in ['pilot','expansion']];missing=[];invalid=[]
 def check(k,v):
  checks[k]=bool(v)
  if not v:raise AssertionError(k)
 check('config_frozen',sha(D/'config.json')==(D/'config.sha256').read_text());check('official_model_frozen',sha(R/'weights/ironclad.bin')==M['model_sha256'])
 check('source_pilot_complete',json.loads((A/'DONE.pilot').read_text())['status']=='COMPLETE');check('source_expansion_complete',json.loads((A/'DONE.expansion').read_text())['status']=='COMPLETE')
 pilot=json.loads((A/'summary.pilot.json').read_text());expand=json.loads((A/'summary.expansion.json').read_text());check('source_validators_passed',pilot['tests_passed']==pilot['tests_total'] and expand['tests_passed']==expand['tests_total'] and pilot['all_contracts_pass'])
 excluded=set(json.loads((A/'exclusion_audit.json').read_text())['excluded']);check('seed_exclusions',not {r['seed'] for r in planned}&excluded);check('whole_seed_unique',len({r['seed'] for r in planned})==len(planned));check('randomization_keys_unique',len({r['randomization_key'] for r in planned})==len(planned));check('confirm8_untouched',not any((A/'runs'/r['run_id']).exists() for r in M['seed_rows'] if r['phase']=='confirmation_sealed'))
 bins=collections.Counter();kinds=collections.Counter();support=collections.Counter();unintervened=[];sums={s:collections.Counter() for s in ['train','validation']};public_paths=[]
 for r in planned:
  p=A/'runs'/r['run_id'];lp=p/'terminal.label.json'
  if not lp.exists():missing.append(r['run_id']);continue
  t=json.loads(lp.read_text());check(r['run_id']+'_seed_split_key_context',t['seed']==t['actual_canonical_seed']==r['seed'] and t['split']==r['split'] and t['k']==r['target_eligible_k'])
  sums[r['split']]['runs']+=1;sums[r['split']]['terminal_wins']+=t['y_win']==1;bins[t['status']]+=1
  check(r['run_id']+'_one_or_zero_root',t['interventions'] in [0,1] and t['nonroot_q_labels']==0)
  check(r['run_id']+'_zero_is_kept',t['status']!='terminal_death' or t['y_win']==0)
  check(r['run_id']+'_mask',t['q_label_mask']==(t['interventions']==1 and t['label_mask']) and (t['q_y_win'] is not None)==t['q_label_mask'])
  check(r['run_id']+'_version',t['dll_sha256']==pilot['dll_sha256'] and t['model_sha256']==M['model_sha256'] and t['source_manifest_sha256']==pilot['source_manifest_sha256'])
  check(r['run_id']+'_file_integrity',sha(p/'features.jsonl')==t['features_sha256'] and sha(p/'events.jsonl')==t['events_sha256'])
  events=[json.loads(x) for x in (p/'events.jsonl').read_text().splitlines()];check(r['run_id']+'_continuation_greedy',all(e['chosen_action']==e['greedy_action'] and e['behavior_probability']==1 for e in events if e['phase']!='intervention'))
  for f in ['terminal.label.json','events.jsonl','features.jsonl','root.behavior.json','candidates.public.json','action.public.json']:
   if (p/f).exists():files[str((p/f).relative_to(R))]=sha(p/f)
  if not t['interventions']:unintervened.append(r['run_id']);continue
  b=json.loads((p/'root.behavior.json').read_text());q=json.loads((p/'candidates.public.json').read_text());a=json.loads((p/'action.public.json').read_text());feature_lines=(p/'features.jsonl').read_text().splitlines();check(r['run_id']+'_one_public_root',len(feature_lines)==1)
  row=json.loads(feature_lines[0]);check(r['run_id']+'_feature_allowlist',set(row)==set(M['feature_schema']['fields']));check(r['run_id']+'_public_candidate_allowlist',set(q)=={'schema','row_id','public_observation_sha256','candidates'} and set(a)=={'row_id','chosen_action_index','chosen_candidate_id'})
  m=b['candidate_count'];check(r['run_id']+'_support',m==len(q['candidates'])==row['num_actions'] and any(c['kind']=='true_skip' for c in q['candidates']));check(r['run_id']+'_uniform_exact',all(c['probability_numerator']==1 and c['probability_denominator']==m and c['behavior_probability']==1/m for c in b['candidates']))
  check(r['run_id']+'_selected_action_join',a['chosen_action_index']==b['chosen_action']==t['chosen_action'] and a['chosen_candidate_id']==t['chosen_candidate_id']==b['chosen_candidate_id'])
  check(r['run_id']+'_Q_terminal_alignment',not t['q_label_mask'] or t['q_y_win']==t['y_win'])
  support.update(c['kind'] for c in q['candidates']);kinds[q['candidates'][a['chosen_action_index']]['kind']]+=1
  if not t['q_label_mask']:invalid.append(r['run_id']);continue
  sums[r['split']]['valid_Q']+=1;sums[r['split']]['positive_Q']+=t['q_y_win']==1;sums[r['split']]['negative_Q']+=t['q_y_win']==0
  records.append(dict(run_id=r['run_id'],seed=r['seed'],split=r['split'],label=t['q_y_win'],root_path=str(p),kind=q['candidates'][a['chosen_action_index']]['kind'],observed_floor=t['observed_floor']));public_paths.append(str(p))
 check('all76_completed',not missing and len(planned)==76);check('nonempty_valid_Q',bool(records));check('constant_or_head_no_val_fit',C['model_count']==1 and C['supervised_parameters']==3)
 # Regression against the actual censor contract; masks, never death0, even after real intervention.
 cap=json.loads((A/'contracts/censored_root/terminal.label.json').read_text());check('real_truncated_root_censored',cap['capped'] and cap['q_y_win'] is None and not cap['q_label_mask'])
 data_manifest=dict(hkt=now(),files=files,planned76=len(planned),records=records,note='Seeds/labels are join metadata only, never passed to frozen-backbone extractor.')
 write('data_manifest.json',data_manifest);(D/'data_manifest.sha256').write_text(sha(D/'data_manifest.json'));write('public_inputs_manifest.json',public_paths)
 out=dict(hkt=now(),completed_runs=len(planned),valid_Q=len(records),unintervened=unintervened,censored_intervened=invalid,missing=missing,splits={k:dict(v) for k,v in sums.items()},terminal_statuses=dict(bins),supported_option_slots=dict(support),chosen_options=dict(kinds),source_errors=pilot['engine_errors']+expand['engine_errors'],source_timeouts=pilot['timeouts']+expand['timeouts'],confirm_used=0,checks_passed=sum(checks.values()),checks_total=len(checks),data_manifest_sha256=sha(D/'data_manifest.json'),source_dll_sha256=pilot['dll_sha256'],model_sha256=M['model_sha256'],scope='first1-3 eligible public CardReward callbacks; not general deckbuilding Q; unseen/censored runs retained in audit, not silently labeled0')
 write('data_audit.json',out);write('audit_checks.json',checks);return out
if (D/'RUNNING.json').exists():raise RuntimeError('Refuse duplicate stage runner')
write('RUNNING.json',dict(pid=os.getpid(),started_hkt=now(),wait_for='existing expansion only',original_collection_deadline=C['collection_original_deadline_hkt'],stage_deadline=C['stage_absolute_deadline_hkt'],new_game_runs=0,config_sha256=sha(D/'config.json')))
try:
 deadline=datetime.datetime.fromisoformat(C['wait_absolute_deadline_hkt']).timestamp()
 if not wait_event(A/'EXPANSION_AUTO_REPORT_DONE',deadline):
  write('DONE',dict(status='WAIT_DEADLINE_NO_TRAINING',hkt=now(),source_done=json.loads((A/'DONE.expansion').read_text()) if (A/'DONE.expansion').exists() else None));sys.exit(0)
 source=json.loads((A/'DONE.expansion').read_text())
 if source['status']!='COMPLETE':
  write('DONE',dict(status='SOURCE_INCOMPLETE_NO_TRAINING',hkt=now(),source=source));sys.exit(0)
 data=audit();write('AUDIT_DONE',dict(hkt=now(),valid_Q=data['valid_Q']))
 source_manifest=json.loads((D/'source_manifest.prebuild.json').read_text());assert all(sha(D/p)==h for p,h in source_manifest['sources'].items())
 run('build',['/home/shi/.dotnet/dotnet','build',str(D/'source/FeatureExport.csproj'),'-c','Release','-m:1','-p:UseSharedCompilation=false','-nodeReuse:false','-o',str(D/'extractor_bin')],90)
 write('extractor_binary_manifest.json',{str(p.relative_to(D/'extractor_bin')):sha(p) for p in (D/'extractor_bin').rglob('*') if p.is_file()});assert all(sha(D/p)==h for p,h in source_manifest['sources'].items())
 run('feature_export',['/home/shi/.dotnet/dotnet',str(D/'extractor_bin/FeatureExport.dll'),str(R/'weights/ironclad.bin'),str(D/'public_inputs_manifest.json'),str(D/'frozen_features.jsonl')],120)
 import shutil
 first=json.loads((D/'public_inputs_manifest.json').read_text())[0];base=D/'canaries/public_only';base.mkdir(parents=True)
 for f in ['features.jsonl','candidates.public.json','action.public.json']:shutil.copy2(Path(first)/f,base/f)
 write('canary_public_manifest.json',[str(base)]);run('public_only_positive',['/home/shi/.dotnet/dotnet',str(D/'extractor_bin/FeatureExport.dll'),str(R/'weights/ironclad.bin'),str(D/'canary_public_manifest.json'),str(D/'canary_positive_features.jsonl')],30)
 original=json.loads((D/'frozen_features.jsonl').read_text().splitlines()[0]);positive=json.loads((D/'canary_positive_features.jsonl').read_text());closure=all(original[k]==positive[k] for k in ['all_action_latents_f32_le_b64','state_pwin','logits','probs','observation_fnv']);canaries={}
 for name,file,field in [('feature_future','features.jsonl','future_win'),('candidate_key','candidates.public.json','randomization_key'),('action_outcome','action.public.json','terminal_floor')]:
  target=D/'canaries'/name;shutil.copytree(base,target);obj=json.loads((target/file).read_text());obj[field]='FORBIDDEN';(target/file).write_text(json.dumps(obj));write('canary_manifest.json',[str(target)])
  with (D/(name+'.log')).open('w') as log:r=subprocess.run(['/home/shi/.dotnet/dotnet',str(D/'extractor_bin/FeatureExport.dll'),str(R/'weights/ironclad.bin'),str(D/'canary_manifest.json'),str(D/(name+'.jsonl'))],cwd=R,env=ENV,stdout=log,stderr=subprocess.STDOUT,timeout=30)
  canaries[name]=r.returncode!=0 and 'unexpected public input columns' in (D/(name+'.log')).read_text()
 write('input_closure_tests.json',dict(public_files_only_same_features=closure,negative_controls=canaries,all_pass=closure and all(canaries.values())));assert closure and all(canaries.values())
 run('train',['python3',str(D/'train.py')],120)
 assert sha(R/'weights/ironclad.bin')==M['model_sha256'];run('report',['python3',str(D/'report.py')],30)
 write('DONE',dict(status='COMPLETE_RESEARCH_ONLY',hkt=now(),new_game_runs=0,official_model_unchanged=True,training_summary_sha256=sha(D/'summary.json')))
except Exception as e:
 write('FAILED.json',dict(hkt=now(),error=repr(e),traceback=traceback.format_exc()));write('DONE',dict(status='FAILED',hkt=now(),error=repr(e),new_game_runs=0))
finally:
 if not (D/'summary.json').exists():
  subprocess.run(['python3',str(D/'report.py')],cwd=R,env=ENV,stdout=(D/'report_failure.log').open('w'),stderr=subprocess.STDOUT,timeout=20)
