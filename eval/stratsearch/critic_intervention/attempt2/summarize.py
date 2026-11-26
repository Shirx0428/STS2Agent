import argparse,base64,collections,hashlib,json,math,re,struct,datetime
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;R=next(p for p in D.parents if (p/"sim/Sts2Sim.csproj").exists());M=json.loads((D/'manifest.json').read_text());ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['pilot','expansion'],default='pilot');PH=ap.parse_args().phase;checks={};warnings=[];dim=M['feature_schema']['dimensions'];FK=set(M['feature_schema']['fields']);CK={'candidate_id','source_action_index','label','kind','act_cat','act_ref','act_num_f32_le_b64','public_signature_sha256'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def textsha(s):return hashlib.sha256(s.encode()).hexdigest()
def check(name,ok):
 checks[name]=bool(ok)
 if not ok:
  (D/('checks.'+PH+'.json')).write_text(json.dumps(checks,indent=2));raise AssertionError(name)
def draw(key,domain,m):
 lim=2**32//m*m
 for i in range(128):
  word=int.from_bytes(hashlib.sha256(f'{key}|{domain}|{i:08}'.encode()).digest()[:4],'little')
  if word<lim:return dict(value=word%m,word=word,counter=i)
 raise AssertionError('draw')
def obs(row):
 if set(row)!=FK:raise ValueError('forbidden observation input keys')
 nt,na=row['num_tokens'],row['num_actions'];tc=np.asarray(row['tok_cat'],dtype='<i4');tn=np.frombuffer(base64.b64decode(row['tok_num_f32_le_b64'],validate=True),dtype='<f4');ac=np.asarray(row['act_cat'],dtype='<i4');ar=np.asarray(row['act_ref'],dtype='<i4');an=np.frombuffer(base64.b64decode(row['act_num_f32_le_b64'],validate=True),dtype='<f4')
 if not(0<nt<=dim['MaxTokens'] and 0<na<=dim['MaxActions']):raise ValueError('count')
 if list(map(len,[tc,tn,ac,ar,an]))!=[nt*5,nt*32,na*3,na*2,na*8]:raise ValueError('shape')
 if not(np.isfinite(tn).all() and np.isfinite(an).all() and (ar>=-1).all() and (ar<nt).all()):raise ValueError('finite/refs')
 h=14695981039346656037
 for a in [[nt,na],tc,tn.view('<u4'),ac,ar,an.view('<u4')]:
  for x in a:h=((h^(int(x)&0xffffffff))*1099511628211)&0xffffffffffffffff
 return h,(tc,tn,ac,ar,an)
def load_public(p):
 lines=(p/'features.jsonl').read_text().splitlines();assert len(lines)==1;row=json.loads(lines[0]);h,arrays=obs(row);c=json.loads((p/'candidates.public.json').read_text());a=json.loads((p/'action.public.json').read_text())
 if set(c)!={'schema','row_id','public_observation_sha256','candidates'} or set(a)!={'row_id','chosen_action_index','chosen_candidate_id'}:raise ValueError('public candidate/action keys')
 if any(set(x)!=CK for x in c['candidates']):raise ValueError('candidate keys')
 return row,h,arrays,c,a,lines[0]
check('frozen_manifest_hash',sha(D/'manifest.json')==(D/'manifest.sha256').read_text());check('frozen_model_hash',sha(R/'weights/ironclad.bin')==M['model_sha256'])
DLL=sha(D/'binary_collection/Sts2Sim.dll');SRC=(D/'source_manifest.sha256').read_text();check('pinned_dll_hash',DLL==json.loads((D/'binary_collection.sha256.json').read_text())['Sts2Sim.dll']);check('source_manifest_hash',sha(D/'source_manifest.json')==SRC)
allseed=[r['seed'] for r in M['seed_rows']];check('full_seed_groups_disjoint',len(allseed)==len(set(allseed)));excluded=set(json.loads((D/'exclusion_audit.json').read_text())['excluded']);check('prior_and_reserved_excluded',not set(allseed)&excluded);check('confirmation_uncollected',not any((D/'runs'/r['run_id']).exists() for r in M['seed_rows'] if r['phase']=='confirmation_sealed'))
labels=[];missing=[];root_labels=[];kind=collections.Counter();support=collections.Counter();aliased=[];root_ks=collections.Counter();representative=None
for r in M['seed_rows']:
 if r['phase']!=PH:continue
 p=D/'runs'/r['run_id'];tid=r['run_id']
 if not(p/'terminal.label.json').exists():missing.append(tid);continue
 t=json.loads((p/'terminal.label.json').read_text());events=[json.loads(l) for l in (p/'events.jsonl').read_text().splitlines()];labels.append(t)
 check(tid+'_version',t['dll_sha256']==DLL and t['model_sha256']==M['model_sha256'] and t['source_manifest_sha256']==SRC)
 check(tid+'_seed_split',t['seed']==t['actual_canonical_seed']==r['seed'] and t['split']==r['split'])
 check(tid+'_single_intervention',sum(e['phase']=='intervention' for e in events)==t['interventions']<=1)
 check(tid+'_all_other_actions_greedy',all(e['chosen_action']==e['greedy_action'] and e['behavior_probability']==1 for e in events if e['phase']!='intervention'))
 check(tid+'_k_prefixed_and_draw_replay',t['k']==r['target_eligible_k']==draw(r['randomization_key'],'node-k',3)['value']+1)
 check(tid+'_file_hashes',sha(p/'events.jsonl')==t['events_sha256'] and sha(p/'features.jsonl')==t['features_sha256'])
 check(tid+'_nonroot_not_Q',t['nonroot_q_labels']==0 and t['q_label_mask']==bool(t['interventions']==1 and t['label_mask']))
 check(tid+'_terminal_label_priority',t['y_win']==(1 if t['won_fact'] else 0) if t['label_mask'] else t['y_win'] is None)
 if t['interventions']==0:
  check(tid+'_unreached_no_Q_or_features',not(p/'features.jsonl').read_text() and t['q_y_win'] is None and t['unintervened_reason']=='target_eligible_node_not_reached');continue
 row,h,arrays,public,action,raw=load_public(p);b=json.loads((p/'root.behavior.json').read_text());m=b['candidate_count'];root_ks[t['k']]+=1
 check(tid+'_raw_obs_exact',h==int(b['observation_fnv']))
 # C# JSON preserves its escaping; strip only opaque ID to reproduce public-only observation SHA.
 stable=raw.replace('"row_id":'+json.dumps(row['row_id']),'"row_id":""',1)
 check(tid+'_public_sha_no_runid',textsha(stable)==public['public_observation_sha256']==b['public_observation_sha256'])
 check(tid+'_all_legal_slots_supported',m==row['num_actions']==len(public['candidates']) and [c['source_action_index'] for c in public['candidates']]==list(range(m)))
 check(tid+'_uniform_probability_exact',all(c['probability_numerator']==1 and c['probability_denominator']==m and c['behavior_probability']==1/m for c in b['candidates']) and abs(sum(c['behavior_probability'] for c in b['candidates'])-1)<1e-12)
 check(tid+'_true_skip_supported',any(c['kind']=='true_skip' for c in public['candidates']))
 check(tid+'_no_ambiguous_public_duplicates',len({c['public_signature_sha256'] for c in public['candidates']})==m)
 check(tid+'_isolated_action_draw',b['action_draw']==draw(r['randomization_key'],'action',m) and action['chosen_action_index']==b['chosen_action']==b['action_draw']['value'])
 check(tid+'_trigger_probabilities',b['eligible_ordinal']==t['k'] and b['trigger_design_marginal_denominator']==3 and b['trigger_design_hazard_denominator']==4-t['k'] and b['joint_design_node_action_denominator']==3*m)
 check(tid+'_Q_chosen_action_alignment',action['chosen_candidate_id']==b['chosen_candidate_id']==t['chosen_candidate_id'] and t['q_y_win']==t['y_win'] if t['q_label_mask'] else t['q_y_win'] is None)
 for c in public['candidates']:
  i=c['source_action_index'];check(tid+'_candidate_'+str(i),c['candidate_id']==textsha(public['public_observation_sha256']+'|'+str(i)) and c['act_cat']==row['act_cat'][i*3:i*3+3] and c['act_ref']==row['act_ref'][i*2:i*2+2] and c['act_num_f32_le_b64']==base64.b64encode(arrays[4][i*8:i*8+8].tobytes()).decode());support[c['kind']]+=1
 chosen=public['candidates'][action['chosen_action_index']];kind[chosen['kind']]+=1
 groups=collections.defaultdict(list)
 for c in public['candidates']:groups[c['label']].append(c['source_action_index'])
 aliased.extend(dict(run=tid,label=k,slots=v,aggregate_probability=len(v)/m) for k,v in groups.items() if len(v)>1)
 if t['q_label_mask']:root_labels.append(t)
 if representative is None:representative=(row,public,action)
check('all_planned_runs_completed',not missing)
# Explicit leak canaries: model builder accepts only public observation/candidate/action records, never terminal/behavior/key/seed.
neg=0
for col in ['seed','randomization_key','y_win','future_queue','original_pwin_NOT_LABEL']:
 bad=dict(representative[0]);bad[col]='CANARY'
 try:obs(bad)
 except ValueError:neg+=1
check('forbidden_feature_columns_negative_controls',neg==5)
# Bounded PRG correctness: forced rejection arithmetic and many synthetic independent keys, NOT a distributional game-proof.
check('uint32_rejection_boundary',2**32//3*3==2**32-1 and (2**32-1)>=2**32//3*3 and 5%3==2)
synthetic=collections.Counter(draw(hashlib.sha256(f'synthetic{i}'.encode()).hexdigest(),'node-k',3)['value']+1 for i in range(6000));check('synthetic_K_in_range',set(synthetic)=={1,2,3})
contracts={}
if PH=='pilot':
 for rid in M['replays']:
  a=D/'runs'/rid;b=D/'replays'/(rid+'_replay');ta=json.loads((a/'terminal.label.json').read_text());tb=json.loads((b/'terminal.label.json').read_text());contracts[rid+'_replay']=ta['events_sha256']==tb['events_sha256'] and all(ta[k]==tb[k] for k in ['k','chosen_candidate_id','chosen_action','root_observation_sha256','status','steps','won_fact','dead_fact','observed_floor']);check(rid+'_replay_exact',contracts[rid+'_replay'])
 p=D/'contracts/disabled_greedy';disabled=json.loads((p/'terminal.label.json').read_text());old=D/'contracts/legacy_greedy';legacy=json.loads((old/'label.json').read_text());ev=[json.loads(l) for l in (p/'events.jsonl').read_text().splitlines()];me=[json.loads(l) for l in (old/'rows.meta.jsonl').read_text().splitlines()];filt=[e for e in ev if not e['combat_in_progress'] and e['decision_type'] in ['CardReward','CardSelect','Shop','Rest']]
 contracts['greedy_degeneration']=disabled['interventions']==0 and disabled['q_y_win'] is None and [(e['observation_fnv'],e['chosen_action']) for e in filt]==[(e['observation_hash'],e['action']) for e in me] and all(disabled[k]==legacy[k] for k in ['won_fact','dead_fact','observed_floor','steps']);check('disabled_matches_previous_greedy_observations_and_actions',contracts['greedy_degeneration'])
 base=(D/'logs/ordinary_search0.log').read_text();match=re.search(r'won=(True|False) floor=(\d+).*steps=(\d+)',base);contracts['ordinary_search0']=match is not None and (match[1]=='True')==disabled['won_fact'] and int(match[2])==disabled['observed_floor'] and int(match[3])==disabled['steps'];check('search0_matches_disabled_collector',contracts['ordinary_search0'])
 censor=json.loads((D/'contracts/censored_root/terminal.label.json').read_text());contracts['actual_censored_root']=censor['interventions']==1 and censor['capped'] and censor['y_win'] is None and censor['q_y_win'] is None and not censor['q_label_mask'];check('real_intervened_but_truncated_root_not_labeled',contracts['actual_censored_root'])
 check('no_errors_in_contract_processes',all(x['exit_code']==0 for x in json.loads((D/'contract_process_results.json').read_text())))
counts={s:dict(runs=sum(t['split']==s for t in labels),intervened=sum(t['split']==s and t['interventions']==1 for t in labels),valid_Q=sum(t['split']==s for t in root_labels),positive_Q=sum(t['split']==s and t['q_y_win']==1 for t in root_labels),negative_Q=sum(t['split']==s and t['q_y_win']==0 for t in root_labels),reference_wins=sum(t['split']==s and t['y_win']==1 for t in labels)) for s in ['train','validation']}
result=dict(hkt=datetime.datetime.now().astimezone().isoformat(),phase=PH,planned_runs=sum(r['phase']==PH for r in M['seed_rows']),completed_runs=len(labels),eligible_q_samples=len(root_labels),intervened_runs=sum(t['interventions']==1 for t in labels),unintervened_runs=sum(t['interventions']==0 for t in labels),changed_actions=sum(t['changed'] for t in labels),q_wins=sum(t['q_y_win']==1 for t in root_labels),q_deaths=sum(t['q_y_win']==0 for t in root_labels),total_reference_wins=sum(t['y_win']==1 for t in labels),mean_floor=float(np.mean([t['observed_floor'] for t in labels])),class_balance=counts,chosen_kind_counts=dict(kind),supported_kind_slots=dict(support),root_K_counts=dict(root_ks),duplicate_display_label_groups=aliased,rejection_reasons=dict(sum((collections.Counter(t['rejected']) for t in labels),collections.Counter())),terminal_status_counts=dict(collections.Counter(t['status'] for t in labels)),engine_errors=sum(t['error'] is not None for t in labels),timeouts=sum(x.get('timed_out',False) for x in json.loads((D/('process_results.'+PH+'.json')).read_text())),all_contracts_pass=all(contracts.values()) if PH=='pilot' else True,contracts=contracts,tests_passed=sum(checks.values()),tests_total=len(checks),synthetic_K_counts=dict(synthetic),public_roundtrip_forward_checks=sum(t['serialization_forward_checks'] for t in labels),raw_observation_rows=sum(t['interventions'] for t in labels),confirmation_used=0,model_sha256=M['model_sha256'],dll_sha256=DLL,source_manifest_sha256=SRC,mean_episode_seconds=float(np.mean([t['elapsed_seconds'] for t in labels])),warnings=warnings,note='Only data collection, not policy improvement. Each root terminal sample is one MC target, not its expected Q or causal advantage. No Q trained/deployed.')
(D/('checks.'+PH+'.json')).write_text(json.dumps(checks,indent=2));(D/('summary.'+PH+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
