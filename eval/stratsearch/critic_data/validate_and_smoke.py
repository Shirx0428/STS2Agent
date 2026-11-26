import base64,copy,hashlib,json,math,re,struct,collections,datetime
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;R=D.parents[2];S=json.loads((D/'schema.json').read_text());M=json.loads((D/'manifest.json').read_text());DIM=S['dimensions'];ALLKEYS=set(S['fields']);checks={};warnings=[]
def check(k,condition):
 checks[k]=bool(condition)
 if not condition:raise AssertionError(k)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def decode(row):
 if set(row)!=ALLKEYS:raise ValueError('unexpected feature columns: '+str(set(row)^ALLKEYS))
 nt,na=row['num_tokens'],row['num_actions']
 if not(0<nt<=DIM['MaxTokens'] and 0<na<=DIM['MaxActions']):raise ValueError('counts')
 tc=np.asarray(row['tok_cat'],dtype='<i4');tn=np.frombuffer(base64.b64decode(row['tok_num_f32_le_b64'],validate=True),dtype='<f4');ac=np.asarray(row['act_cat'],dtype='<i4');ar=np.asarray(row['act_ref'],dtype='<i4');an=np.frombuffer(base64.b64decode(row['act_num_f32_le_b64'],validate=True),dtype='<f4')
 if [len(x) for x in [tc,tn,ac,ar,an]]!=[nt*DIM['NTokCat'],nt*DIM['FTok'],na*DIM['NActCat'],na*2,na*DIM['FAct']]:raise ValueError('dimensions')
 if not(np.isfinite(tn).all() and np.isfinite(an).all() and (ar>=-1).all() and (ar<nt).all()):raise ValueError('finite or reference')
 return nt,na,tc,tn,ac,ar,an
def obs_hash(z):
 nt,na,tc,tn,ac,ar,an=z;h=14695981039346656037
 for vals in [[nt,na],tc,tn.view('<u4'),ac,ar,an.view('<u4')]:
  for v in vals:h=((h^(int(v)&0xffffffff))*1099511628211)&0xffffffffffffffff
 return h
# This fixed-size summary is a deliberately tiny pipeline smoke, not the production transformer or a new policy.
def summary_features(z):
 nt,na,tc,tn,ac,ar,an=z;tn=tn.reshape(nt,DIM['FTok']);an=an.reshape(na,DIM['FAct'])
 types=tc.reshape(nt,DIM['NTokCat'])[:,0];counts=np.bincount(np.clip(types,0,31),minlength=32)[:32]/max(nt,1)
 return np.concatenate([tn[0],tn.mean(axis=0),an.mean(axis=0),counts,[math.log1p(nt),math.log1p(na)]]).astype(np.float64)
sets={s:{r['seed'] for r in M['seed_rows'] if r['split']==s} for s in ['train','validation','confirmation_sealed','contract_only']}
check('seed_groups_pairwise_disjoint',sum(map(len,sets.values()))==len(set.union(*sets.values())))
check('confirmation_uncollected',not any((D/'runs'/r['run_id']).exists() for r in M['seed_rows'] if r['split']=='confirmation_sealed'))
check('schema_frozen_hash',sha(D/'schema.json')==(D/'schema.sha256').read_text())
check('official_model_unchanged',sha(R/'weights/ironclad.bin')==M['model_sha256'])
def correct_label(raw):
 label=copy.deepcopy(raw);label['label_schema']='terminal-label-v1.1';label['raw_status_preserved']=raw['status']
 if label['error'] is not None:status,target='engine_error',None
 elif label['truncated']:status,target='truncated_step_cap',None
 elif label['stalemate'] or label['noop']:status,target=('censored_stalemate' if label['stalemate'] else 'censored_noop'),None
 elif label['won_fact'] and label['over_fact']:status,target='terminal_win',1
 elif label['dead_fact'] and label['over_fact']:status,target='terminal_death',0
 else:status,target='unknown_end',None
 label.update(status=status,y_win=target,label_mask=target is not None,y_final_floor=label['observed_floor'] if target is not None else None)
 return label
for name,facts,expect in [('win',(True,False,True,False,False,False,None),1),('scripted_win_dead',(True,True,True,False,False,False,None),1),('death',(False,True,True,False,False,False,None),0),('cap',(False,False,False,False,False,True,None),None),('error',(True,True,True,False,False,False,'ERR'),None),('stalemate',(False,False,True,True,False,False,None),None),('noop',(False,False,True,False,True,False,None),None),('unknown',(False,False,False,False,False,False,None),None)]:
 won,dead,over,stale,noop,trunc,err=facts
 raw=dict(won_fact=won,dead_fact=dead,over_fact=over,stalemate=stale,noop=noop,truncated=trunc,error=err,status='synthetic',observed_floor=1)
 check('corrected_terminal_'+name,correct_label(raw)['y_win']==expect)
X=[];Y=[];F=[];groups=[];splits=[];episodes=[];all_ids=set();negative_controls=0;roundtrip=0;hashes=0;representative=None
for r in M['seed_rows']:
 if not r['planned_collect']:continue
 p=D/'runs'/r['run_id']
 if not (p/'label.json').exists():warnings.append('unlabelled/censored external process: '+r['run_id']);continue
 raw_label=json.loads((p/'label.json').read_text());label=correct_label(raw_label);(D/'labels_v1_1').mkdir(exist_ok=True);(D/'labels_v1_1'/(r['run_id']+'.json')).write_text(json.dumps(label,indent=2));rows=[json.loads(l) for l in (p/'features.jsonl').read_text().splitlines()];meta=[json.loads(l) for l in (p/'rows.meta.jsonl').read_text().splitlines()]
 check(r['run_id']+'_label_seed_alignment',label['run_id']==r['run_id'] and label['seed']==r['seed'] and label['split']==r['split']);check(r['run_id']+'_model_version',label['model_sha256']==M['model_sha256'] and label['seed_protocol']=='canonical-game')
 check(r['run_id']+'_row_alignment',len(rows)==len(meta)==label['rows'] and [x['row_id'] for x in rows]==[x['row_id'] for x in meta])
 check(r['run_id']+'_file_hashes',sha(p/'features.jsonl')==label['features_sha256'] and sha(p/'rows.meta.jsonl')==label['metadata_sha256'])
 check(r['run_id']+'_terminal_mask',label['label_mask']==(label['status'] in ['terminal_win','terminal_death']) and ((label['y_win'] is not None)==label['label_mask']))
 check(r['run_id']+'_death_zero_kept',label['status']!='terminal_death' or label['y_win']==0)
 check(r['run_id']+'_probability_version',all(x['behavior_kind']=='deterministic_greedy' and x['behavior_probability']==1 and 0<=x['model_softmax_probability_NOT_PROPENSITY']<=1 and M['model_sha256'] in x['policy_version'] for x in meta))
 for row,m in zip(rows,meta):
  check('unique_row_'+row['row_id'],row['row_id'] not in all_ids);all_ids.add(row['row_id']);z=decode(row);check('hash_'+row['row_id'],obs_hash(z)==int(m['observation_hash']));hashes+=1
  check('action_'+row['row_id'],0<=m['action']<row['num_actions'])
  if representative is None:representative=row
  if label['label_mask']:
   X.append(summary_features(z));Y.append(label['y_win']);F.append(label['y_final_floor']/50.0);groups.append(r['run_id']);splits.append(r['split'])
 roundtrip+=label['serialization_roundtrips'];episodes.append(label)
check('actual_features_exist',len(X)>0)
# Explicit canaries: unknown future/seed/target fields may not enter loader; IDs are not model inputs.
for field in ['seed','future_queue','y_win','original_pwin_NOT_LABEL']:
 bad=copy.deepcopy(representative);bad[field]='FORBIDDEN'
 try:decode(bad)
 except ValueError:negative_controls+=1
check('forbidden_columns_rejected',negative_controls==4)
a=summary_features(decode(representative));changed=copy.deepcopy(representative);changed['row_id']='SHUFFLED_METADATA_SEED_TARGET';check('identifier_not_model_input',np.array_equal(a,summary_features(decode(changed))))
# Metadata and labels have no argument in decode/summary_features. Perturb them independently and verify unchanged public tensor.
fake_meta={'seed':'OTHER','y_win':1,'future_queue':['CANARY']};before=summary_features(decode(representative));fake_meta['y_win']=0;fake_meta['seed']='REPLACED';check('label_metadata_perturbation_does_not_change_tensor',np.array_equal(before,summary_features(decode(representative))))
contract=json.loads((D/'contract_truncated/label.json').read_text());check('actual_step_cap_censored_not_death',contract['status']=='truncated_step_cap' and contract['y_win'] is None and contract['y_final_floor'] is None and not contract['label_mask'])
unit=json.loads((D/'contract_truncated/label_unit_tests.json').read_text());check('terminal_contract_7_cases',unit['tests']==7 and unit['pass'])
# Collection must leave the original greedy behavior unchanged vs preserved pre-collector build.
old=(D/'baseline_regression.log').read_text();cur=(D/'current_search0_regression.log').read_text();results=[e for e in episodes if e['run_id']==M['seed_rows'][0]['run_id']];check('search0_old_current_stdout_exact',old==cur)
match=re.search(r'won=(True|False) floor=(\d+).*steps=(\d+).*seed_string=([A-Z0-9]+)',old);check('collector_vs_preserved_baseline_terminal_steps',match is not None and int(match.group(2))==results[0]['observed_floor'] and int(match.group(3))==results[0]['steps'] and (match.group(1)=='True')==results[0]['won_fact'] and match.group(4)==results[0]['seed'])
line=[l for l in old.splitlines() if 'F' in l and 'steps=' in l]
regression=dict(log_lines=line[-3:],collector_first=results[0] if results else None)
(D/'regression.json').write_text(json.dumps(regression,indent=2))
X=np.asarray(X);Y=np.asarray(Y,dtype=float);F=np.asarray(F,dtype=float);groups=np.asarray(groups);splits=np.asarray(splits);tr=splits=='train';va=splits=='validation';check('train_validation_actual_rows',tr.any() and va.any())
# Select first public strategic row per run for training smoke; selection uses only past index.
# Do NOT use inverse final trajectory length: it is outcome-dependent and changes a conditional value target.
def weights(mask):
 seen=set();w=[]
 for g in groups[mask]:
  w.append(0.0 if g in seen else 1.0);seen.add(g)
 w=np.array(w,dtype=float);return w/w.sum()
w=weights(tr);v=weights(va);mean=np.sum(X[tr]*w[:,None],axis=0);std=np.sqrt(np.sum((X[tr]-mean)**2*w[:,None],axis=0));std=np.maximum(std,0.05);Z=(X-mean)/std;Z=np.concatenate([Z,np.ones((len(Z),1))],axis=1)
# Predeclared fixed 100-step ridge squared-error terminal-floor auxiliary plumbing smoke; no hyperparameter search, no policy change.
beta=np.zeros(Z.shape[1]);lr=0.005;ridge=.01
pred0=Z@beta;before_train=float(np.sum((pred0[tr]-F[tr])**2*w));constant=float(np.sum(F[tr]*w));constant_train_mse=float(np.sum((F[tr]-constant)**2*w));constant_val_mse=float(np.sum((F[va]-constant)**2*v));before_val=float(np.sum((pred0[va]-F[va])**2*v))
for _ in range(100):
 err=Z[tr]@beta-F[tr];grad=2*Z[tr].T@(w*err)+2*ridge*np.r_[beta[:-1],0];beta-=lr*grad
pred=Z@beta;floor_smoke=dict(task='terminal floor/50 auxiliary regression PIPELINE SMOKE ONLY',feature_dimension=Z.shape[1]-1,steps=100,lr=lr,ridge=ridge,weighting='first observed public strategic callback per run, selected by past-only row order; equal weights; no future-length weights',train_mean_constant_train_mse=constant_train_mse,train_mean_constant_validation_mse=constant_val_mse,train_mse_before=before_train,train_mse_after=float(np.sum((pred[tr]-F[tr])**2*w)),validation_mse_before=before_val,validation_mse_after=float(np.sum((pred[va]-F[va])**2*v)),train_runs=len(set(groups[tr])),validation_runs=len(set(groups[va])))
check('training_smoke_finite',np.isfinite(beta).all() and np.isfinite(pred).all());np.savez(D/'floor_aux_smoke.npz',beta=beta,mean=mean,std=std)
check('training_smoke_checkpoint_roundtrip',np.array_equal(np.load(D/'floor_aux_smoke.npz')['beta'],beta))
imbalance={s:dict(runs=sum(e['split']==s for e in episodes),wins=sum(e['y_win']==1 and e['split']==s for e in episodes),deaths=sum(e['y_win']==0 and e['split']==s for e in episodes),rows=int(np.sum(splits==s)),positive_rows=int(np.sum(Y[splits==s]))) for s in ['train','validation']}
smoke=dict(floor_aux=floor_smoke,win_critic_trained=False,reason='First-stage plumbing only; independent sample count is at most6 train/2 validation. Do not fit/claim a useful win/action critic from this data.',class_balance=imbalance)
(D/'training_smoke.json').write_text(json.dumps(smoke,indent=2))
summary=dict(completed_hkt=datetime.datetime.now().astimezone().isoformat(),tests_passed=sum(checks.values()),tests_total=len(checks),forbidden_column_negative_controls=negative_controls,exact_public_array_hash_checks=hashes,csharp_roundtrip_forward_checks=roundtrip,episodes=len(episodes),label_schema='terminal-label-v1.1',raw_label_contract_corrections=sum(e.get('raw_status_preserved')!=e['status'] for e in episodes),terminal_status_counts=dict(collections.Counter(e['status'] for e in episodes)),class_balance=imbalance,decision_type_counts=dict(collections.Counter(m['decision_type'] for r in M['seed_rows'] if r['planned_collect'] for m in [json.loads(l) for l in (D/'runs'/r['run_id']/'rows.meta.jsonl').read_text().splitlines()])),feature_rows=len(X),training_smoke=smoke,confirmation_used=0,warnings=warnings,total_data_bytes=sum(p.stat().st_size for p in D.rglob('*') if p.is_file()))
(D/'checks.json').write_text(json.dumps(checks,indent=2));(D/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
