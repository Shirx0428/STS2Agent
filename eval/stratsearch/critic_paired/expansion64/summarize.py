from pathlib import Path
import os,json,datetime,hashlib,subprocess,collections,csv,shutil,statistics,traceback
D=Path(__file__).resolve().parent;R=next(p for p in D.parents if (p/'sim/Sts2Sim.csproj').exists());M=json.loads((D/'manifest.json').read_text());now=lambda:datetime.datetime.now().astimezone().isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,x):(D/n).write_text(json.dumps(x,indent=2))
def read(p):return json.loads(p.read_text())
def ev(p):return [json.loads(l) for l in (p/'events.jsonl').read_text().splitlines()]
def norm(es):return [{k:e[k] for k in ['event_index','decision_type','step','floor','observation_fnv','greedy_action','chosen_action']} for e in es]
def dig(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
checks={};failures=[];rows=[];rootrows=[];deltas=[];rootmeans=[];allwin=alllose=mixed=0;feature_paths=[];valid_branches=0;requested_branches=0;unreached=[];censored=[];replays=[];rngrecords=[]
def check(key,value):
 checks[key]=bool(value)
 if not value:failures.append(key)
for r in M['rows']:
 base=D/'runs'/r['run_id'];probe=base/'probe';pid=r['run_id'];pterm=probe/'terminal.label.json'
 if not pterm.exists():rootrows.append(dict(run_id=pid,status='missing_probe'));continue
 t=read(pterm);check(pid+':canonical',t['seed']==t['actual_canonical_seed']==r['seed'] and t['k']==r['K']);check(pid+':frozen_model',t['model_sha256']==M['model_sha256'])
 if not t['interventions']:
  unreached.append(pid);check(pid+':unreached_noQ',t['q_y_win'] is None and not t['q_label_mask'] and (probe/'features.jsonl').stat().st_size==0);rootrows.append(dict(run_id=pid,split=r['split'],K=r['K'],status='target_not_reached',terminal_status=t['status']));continue
 check(pid+':probe_censored',t['capped'] and not t['q_label_mask'] and t['q_y_win'] is None);b=read(probe/'root.behavior.json');cs=b['candidates'];m=len(cs);requested_branches+=m;greedy=b['greedy_action'];pre=norm([e for e in ev(probe) if e['phase']=='pre']);root_event=next(e for e in ev(probe) if e['phase']=='intervention');expected_rng=read(probe/'rng.before.private.json');branchlabels={};rngends={};full={};choices=[];rootsha=b['public_observation_sha256'];check(pid+':all_legal_and_skip',m==b['candidate_count'] and any(c['kind']=='true_skip' for c in cs) and len({c['candidate_id'] for c in cs})==m)
 check(pid+':offline_no_fake_propensity',b['offline_label_only'] and all(c['behavior_probability'] is None for c in cs))
 for a,c in enumerate(cs):
  p=base/f'action_{a}';term=p/'terminal.label.json';out=None;valid=False;status='missing_or_timeout'
  if term.exists():
   u=read(term);bb=read(p/'root.behavior.json');ee=ev(p);check(pid+f':a{a}_feature_identity',sha(p/'features.jsonl')==sha(probe/'features.jsonl') and sha(p/'candidates.public.json')==sha(probe/'candidates.public.json') and bb['public_observation_sha256']==rootsha);check(pid+f':a{a}_prefix',norm([e for e in ee if e['phase']=='pre'])==pre);check(pid+f':a{a}_rng_initial',read(p/'rng.before.private.json')==expected_rng);check(pid+f':a{a}_chosen_legal',u['chosen_action']==a and u['chosen_candidate_id']==c['candidate_id'] and u['interventions']==1);check(pid+f':a{a}_public_not_mutated',u['serialization_forward_checks']==1)
   valid=u['q_label_mask'] and u['label_mask'] and u['error'] is None and not u['capped'] and u['q_y_win'] in [0,1];status=u['status'];out=u['q_y_win'] if valid else None
   if valid:
    branchlabels[a]=int(out);valid_branches+=1;full[a]=norm(ee);feature_paths.append(str(p));end=read(p/'rng.after.private.json');rngends[a]=end;delta={s:{k:v-expected_rng[s]['counters'].get(k,0) for k,v in end[s]['counters'].items()} for s in ['run','player']};rngrecords.append(dict(run_id=pid,action=a,root_rng_sha256=dig(expected_rng),end_rng_sha256=dig(end),draw_counter_delta=delta,seed_unchanged={s:end[s]['seed']==expected_rng[s]['seed'] for s in ['run','player']}))
   else:censored.append(dict(run_id=pid,action=a,status=status,error=u['error']))
  else:censored.append(dict(run_id=pid,action=a,status=status))
  row=dict(run_id=pid,split=r['split'],K=r['K'],root_floor=root_event['floor'],action=a,candidate_id=c['candidate_id'],label=c['label'],kind=c['kind'],is_greedy=a==greedy,win=out,valid=bool(valid),status=status,root_observation_sha256=rootsha);rows.append(row);choices.append(row)
 complete=len(branchlabels)==m;reference=base/'reference_greedy_old';refmatch=False
 if (reference/'terminal.label.json').exists() and greedy in branchlabels:
  ref=read(reference/'terminal.label.json');u=read(base/f'action_{greedy}'/'terminal.label.json');refmatch=norm(ev(reference))==full[greedy] and all(ref[k]==u[k] for k in ['status','y_win','label_mask','won_fact','dead_fact','over_fact','observed_floor','final_hp','steps','policy_callbacks']);check(pid+':old_greedy_full_replay',refmatch)
 else:failures.append(pid+':missing_old_greedy_reference')
 ds=[branchlabels[a]-branchlabels[greedy] for a in branchlabels if a!=greedy] if greedy in branchlabels else [];ys=list(branchlabels.values())
 if complete:
  deltas+=ds;rootmeans.append(statistics.mean(ds));allwin+=all(y==1 for y in ys);alllose+=all(y==0 for y in ys);mixed+=len(set(ys))>1
 rootrows.append(dict(run_id=pid,split=r['split'],K=r['K'],root_floor=root_event['floor'],M=m,greedy_action=greedy,candidate_labels=branchlabels,complete_common_world=bool(complete),common_world_samples=1 if complete else 0,paired_vs_greedy_deltas=ds,old_greedy_reference_matches=refmatch,all_win=complete and all(y==1 for y in ys),all_lose=complete and all(y==0 for y in ys),discordant=complete and len(set(ys))>1,public_features_sha256=sha(probe/'features.jsonl'),prefix_public_trace_sha256=dig(pre),root_rng_private_sha256=dig(expected_rng),end_rng_counters_differ=bool(rngends) and len({dig(x) for x in rngends.values()})>1))
 replay=base/'action_0_replay'
 if (replay/'terminal.label.json').exists():
  u=read(replay/'terminal.label.json');orig=read(base/'action_0'/'terminal.label.json');ok=norm(ev(replay))==full[0] and sha(replay/'features.jsonl')==sha(probe/'features.jsonl') and u['q_y_win']==orig['q_y_win'] and read(replay/'rng.after.private.json')==read(base/'action_0'/'rng.after.private.json');check(pid+':replay_action0',ok);replays.append(dict(run_id=pid,match=ok))
write('root_records.json',rootrows);write('branch_labels.json',rows);write('rng_consumption.private.json',rngrecords);write('checks.json',checks);write('failures.json',failures)
with (D/'branch_labels.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['run_id']);w.writeheader();w.writerows(rows)
# Public-only extractor copied from previously verified stage: no result/seed/private files read.
E=R/'eval/stratsearch/critic_readout_stagecoverage';write('public_inputs_manifest.json',feature_paths);env=os.environ.copy();env.update(DOTNET_ROOT='/home/shi/.dotnet',DOTNET_PROCESSOR_COUNT='1',DOTNET_EnableWriteXorExecute='0',DOTNET_TieredCompilation='0')
cmd=['/home/shi/.dotnet/dotnet',str(E/'extractor_bin/FeatureExport.dll'),str(R/'weights/ironclad.bin'),str(D/'public_inputs_manifest.json'),str(D/'public_action_latents.jsonl')]
with (D/'feature_export.log').open('w') as log:p=subprocess.run(cmd,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=40)
check('feature_export_exit0',p.returncode==0);features=[json.loads(l) for l in (D/'public_action_latents.jsonl').read_text().splitlines()] if p.returncode==0 else [];byroot=collections.defaultdict(list)
for e in features:byroot[e['row_id']].append(e)
for root,es in byroot.items():check(root+':all_candidate_latents_state_probs_equal_before_action',len({e['all_action_latents_f32_le_b64'] for e in es})==1 and len({e['state_pwin'] for e in es})==1 and len({json.dumps(e['probs']) for e in es})==1)
# Positive public closure and negative outcome-column canary for this dataset.
if feature_paths:
 public=D/'canary_public';public.mkdir();first=Path(feature_paths[0])
 for n in ['features.jsonl','candidates.public.json','action.public.json']:shutil.copy2(first/n,public/n)
 write('canary_inputs.json',[str(public)]);c=cmd.copy();c[-2:]=[str(D/'canary_inputs.json'),str(D/'canary_latents.jsonl')]
 with (D/'canary_public.log').open('w') as log:p=subprocess.run(c,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=15)
 check('public_three_file_closure',p.returncode==0 and all(read(D/'canary_latents.jsonl')[k]==features[0][k] for k in ['all_action_latents_f32_le_b64','state_pwin','observation_fnv']))
 obj=read(public/'features.jsonl');obj['other_branch_win']='FORBIDDEN';(public/'features.jsonl').write_text(json.dumps(obj));c[-1]=str(D/'forbidden_latents.jsonl')
 with (D/'canary_forbidden.log').open('w') as log:p=subprocess.run(c,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=15)
 check('other_branch_outcome_column_rejected',p.returncode!=0 and 'unexpected public input columns' in (D/'canary_forbidden.log').read_text())
check('old_main_DLL_unchanged',sha(R/'sim/bin/Release/net9.0/Sts2Sim.dll')==M['original_dll_sha256']);check('official_policy_unchanged',sha(R/'weights/ironclad.bin')==M['model_sha256']);check('all_planned_worlds_accounted',len(rootrows)==M['planned_worlds']);check('one_replay_verified',len(replays)==1 and replays[0]['match'])
complete_roots=sum(x.get('complete_common_world',False) for x in rootrows);results=read(D/'process_results.json');wall=read(D/'COLLECTION_DONE.json')['wall_seconds'];source=read(D/'source_manifest.json');check('source_still_exact',all(sha(R/p)==h for p,h in source.items()));summary=dict(hkt=now(),planned_worlds=M['planned_worlds'],reached_roots=M['planned_worlds']-len(unreached)-sum(x['status']=='missing_probe' for x in rootrows if 'status' in x),unreached_worlds=unreached,requested_branches=requested_branches,valid_branch_labels=valid_branches,death0_labels=sum(x['win']==0 and x['valid'] for x in rows),win_labels=sum(x['win']==1 and x['valid'] for x in rows),complete_common_roots=complete_roots,all_win_roots=allwin,all_lose_roots=alllose,discordant_roots=mixed,all_win_fraction=allwin/complete_roots if complete_roots else None,all_lose_fraction=alllose/complete_roots if complete_roots else None,discordant_fraction=mixed/complete_roots if complete_roots else None,paired_alt_minus_greedy=dict(n_correlated_contrasts=len(deltas),counts=dict(collections.Counter(deltas)),descriptive_mean=statistics.mean(deltas) if deltas else None,descriptive_sample_variance=statistics.variance(deltas) if len(deltas)>1 else None,variance_across_independent_root_mean_contrasts=statistics.variance(rootmeans) if len(rootmeans)>1 else None,n_independent_root_means=len(rootmeans),note='Pooled contrasts within root are correlated. One world is not expected Q; variance is descriptive, no policy significance claim.'),censored_or_missing=censored,process_failures=sum(x['exit_code']!=0 for x in results),timeouts=sum(x.get('timed_out',False) for x in results),process_executions=len(results),process_seconds=sum(x.get('elapsed_seconds',0) for x in results),collection_wall_seconds=wall,wall_seconds_per_reached_root=wall/(M['planned_worlds']-len(unreached)) if len(unreached)<M['planned_worlds'] else None,max_cpu_simulator_parents=2,old_greedy_references_matched=sum(x.get('old_greedy_reference_matches',False) for x in rootrows),exact_replays=replays,roots_with_divergent_end_rng_counters=sum(x.get('end_rng_counters_differ',False) for x in rootrows),checks_passed=sum(checks.values()),checks_total=len(checks),failures=failures,model_sha256=M['model_sha256'],collection_dll_sha256=sha(D/'binary_collection/Sts2Sim.dll'),original_dll_sha256=M['original_dll_sha256'],feature_export_dll_sha256=sha(E/'extractor_bin/FeatureExport.dll'),manifest_sha256=sha(D/'manifest.json'),frozen_public_latents_sha256=sha(D/'public_action_latents.jsonl'),training=False,expansion=False,online_search=False,confirm_used=0)
prefix=[]
for rr in rootrows:
 if rr.get('status')=='target_not_reached' or (rr.get('complete_common_world') and rr.get('old_greedy_reference_matches')):prefix.append(rr['run_id'])
 else:break
summary['predetermined_accounted_world_prefix']=prefix
summary['prefix_world_count']=len(prefix)
summary['incomplete_or_failed_world_ids']=[rr['run_id'] for rr in rootrows if rr['run_id'] not in prefix and not(rr.get('status')=='target_not_reached' or (rr.get('complete_common_world') and rr.get('old_greedy_reference_matches')))]
write('summary.json',summary);write('checks.json',checks);write('failures.json',failures);print(json.dumps(summary,indent=2));assert not failures,failures
