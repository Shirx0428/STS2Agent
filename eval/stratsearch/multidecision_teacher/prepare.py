from pathlib import Path
import sys,json,hashlib,random,datetime
D=Path(__file__).resolve().parent;R=D.parents[2];sys.path.insert(0,str(R/'train'))
from sts2ai.seed_protocol import from_number,to_number,LIMIT
assert not(D/'config.json').exists();A=R/'eval/stratsearch/credit_assignment/training_ablation';excluded=set(json.loads((A/'excluded.numeric.json').read_text()));excluded.update(json.loads((A/'train_seed_schedule.json').read_text()));reserved=set(json.loads((R/'eval/records/reserved_seeds.json').read_text()));excluded|=reserved
prior_manifest_paths=[R/'eval/stratsearch/critic_paired/manifest.json',R/'eval/stratsearch/critic_paired/expansion64/manifest.json']
def add(v,key=''):
 if isinstance(v,dict):
  for k,x in v.items():add(x,k)
 elif isinstance(v,list):
  for x in v:add(x,key)
 elif isinstance(v,str):
  try:
   n=to_number(v)
   if from_number(n)==v and 5<=len(v)<=10:excluded.add(n)
  except Exception:pass
 elif isinstance(v,int) and not isinstance(v,bool) and 'seed' in key.lower() and v>0:excluded.add(v)
for p in prior_manifest_paths:add(json.loads(p.read_text()))
rng=random.Random(202611170717);rows=[]
while len(rows)<6:
 v=rng.randrange(1,LIMIT)
 if v in excluded:continue
 excluded.add(v);j=len(rows);k1=rng.randrange(1,4);rows.append(dict(id=('canary_'+str(j) if j<2 else 'world_'+str(j-2)),seed=from_number(v),numeric_seed=v,k1=(1 if j<2 else k1),k2=(2 if j<2 else k1+6),role='canary' if j<2 else 'dev_label_only'))
assert all(to_number(x['seed'])==x['numeric_seed'] for x in rows);assert not({x['numeric_seed'] for x in rows}&reserved)
protected=['weights/ironclad.bin','weights/ironclad_released_ema.pt','sim/bin/Release/net9.0/Sts2Sim.dll','runs/ironclad_hi/latest.pt','runs/ironclad_hi/STOP','train/sts2ai/ppo.py']
C=dict(version='offline-two-cardreward-width4-dev4-v1',frozen_hkt=datetime.datetime.now().astimezone().isoformat(),budget_start_hkt='2026-11-17T07:17:00+08:00',hard_game_deadline_hkt='2026-11-17T08:01:55+08:00',hard_overall_deadline_hkt='2026-11-17T08:02:00+08:00',main_worlds=rows[2:],canaries=rows[:2],seed_exclusion_count=len(excluded)-len(rows),reserved_overlap=0,all_prior_local_registered_training4096_including_unused_excluded=True,unknown_released_pretraining_seed_overlap='not provable for unrecorded released training',target_nodes='K1 in1..3, K2=K1+6; eligible public normal CardReward ordinals count rerendered legal callbacks; branch-dependent public history, no selection by future reward',width=4,width_rule='public signature representatives; always frozen-policy greedy and true Skip, then descending policy probability, stable index ties; full candidates when <=4',max_game_parents=2,max_process_calls_per_world=24,max_full_rollouts_per_world=24,planned_full_rollouts_per_complete_width4_world=16,per_process_timeout_seconds=180,total_canary_game_calls_cap=8,retries=0,primary='per world: legal greedy baseline; hindsight best first-node-only; hindsight best second-node-only on greedy first prefix; best at most one change; best within two-node bounded tree; extra wins that REQUIRE two changes',branch_semantics='same actual canonical starting world and frozen combat/other decisions; path-dependent RNG consumption is real, not forcibly recoupled',selection='ALL legal width-capped branches predetermined from public policy/Skip before reading outcomes. Hindsight winners selected OFFLINE only after labels. Never passed to play/worker.',label_isolation='PUBLIC raw PublicCriticRecord arrays and public-derived candidates only; seed, assignment, outcomes, events, cost metadata in PRIVATE_LABELS; student whitelist excludes row_id/path/hash and any label metadata',interpretation='bounded hindsight maximum is an upper envelope ONLY within the enumerated two-node width-capped tree, not a global upper bound and not fair policy performance. With clipping or incomplete branches it is only a best-found lower bound on a wider privileged oracle.',training=False,online_search=False,confirm8_used=False,distribution=False,push=False)
(D/'config.json').write_text(json.dumps(C,indent=2));(D/'config.sha256').write_text(hashlib.sha256((D/'config.json').read_bytes()).hexdigest());(D/'protected.before.json').write_text(json.dumps({f:dict(sha256=hashlib.sha256((R/f).read_bytes()).hexdigest(),mtime_ns=(R/f).stat().st_mtime_ns) for f in protected},indent=2));sources=['sim/Engine/SimMain.cs','sim/Engine/MultiDecisionTeacher.cs','sim/Engine/PublicCriticRecord.cs','shared/Encoding/StateEncoder.cs']
(D/'source_sha256.json').write_text(json.dumps({f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in sources if (R/f).exists()},indent=2));(D/'binary_sha256.json').write_text(json.dumps({str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [D/'binary_teacher/Sts2Sim.dll',R/'sim/bin/Release/net9.0/Sts2Sim.dll',R/'weights/ironclad.bin']},indent=2))
F=dict(schema='public-obs-only-v1',allowed_model_input_keys=['num_tokens','num_actions','tok_cat','tok_num_f32_le_b64','act_cat','act_ref','act_num_f32_le_b64'],metadata_only=['row_id'],forbidden=['seed','numeric_seed','world_id','path','filename','outcome','win','future','assignment','chosen_action','teacher_value','terminal_floor','prefix_hash'],candidate_prior='public-derived frozen policy probabilities; not behavior propensities; optional feature only if recomputed from allowed observation',labels='PRIVATE_LABELS only; future outcome/seed never feature values; source PublicCriticRecord unchanged from prior audited public encoder')
(D/'STUDENT_FEATURE_CONTRACT.json').write_text(json.dumps(F,indent=2));print('FROZEN',C['frozen_hkt'],rows,'configSHA',(D/'config.sha256').read_text())
