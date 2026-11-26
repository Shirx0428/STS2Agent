from pathlib import Path
import json,hashlib,datetime,random,sys
D=Path(__file__).resolve().parent;R=D.parents[3];sys.path.insert(0,str(R/'train'))
from sts2ai.seed_protocol import from_number,to_number,LIMIT
import numpy as np
assert not(D/'manifest.json').exists();old=R/'eval/stratsearch';base=json.loads((old/'credit_assignment/SINGLE_FACTOR_TRAINING_PLAN.json').read_text());excluded=set(json.loads((old/'credit_assignment/excluded.numeric.json').read_text()))
for p in [old/'credit_assignment/collection_summary.json',old/'ppo_hp_ablation/summary.json']:
 d=json.loads(p.read_text())
 for x in d['actual_seeds' if 'actual_seeds' in d else 'actual_numeric_seeds']:excluded.add(int(x['numeric_seed']) if isinstance(x,dict) else int(x))
# Conservative reconstruction of locally recorded historical hi seed RNG prefix. Same source EnvPool RNG; not a claim about unknown released pretraining seeds.
h=json.loads((old/'ppo_hp_ablation/historical_audit.json').read_text());hc=h['cfg'];historical_seed=hc.get('env_seed',-1);historical_seed=hc['seed'] if historical_seed<0 else historical_seed;limit=hc.get('train_seed_limit',0) or 2**hc['train_seed_bits'];excluded.update(map(int,np.random.default_rng(historical_seed).integers(1,limit,size=100000,dtype=np.int64)))
reserved=set(json.loads((R/'eval/records/reserved_seeds.json').read_text()));excluded|=reserved
rng=random.Random(202611170516);ev=[]
while len(ev)<32:
 v=rng.randrange(1,LIMIT)
 if v not in excluded:excluded.add(v);ev.append(dict(index=len(ev),numeric_seed=v,seed=from_number(v)))
train=[]
while len(train)<4096:
 v=rng.randrange(1,2**48)
 if v not in excluded:excluded.add(v);train.append(v)
assert not(set(train)&{r['numeric_seed'] for r in ev});assert all(to_number(r['seed'])==r['numeric_seed'] for r in ev)
# Explicitly block the entire preregistered4096-root training pool from evaluation, including unused suffix.
(D/'train_seed_schedule.json').write_text(json.dumps(train));(D/'eval32.seeds.json').write_text(json.dumps([r['seed'] for r in ev],indent=2));(D/'excluded.numeric.json').write_text(json.dumps(sorted(excluded-set(train))))
common=base['common'].copy();common.update(seed=2026111705,env_seed=2026111705,init_weights='model',save_every=8,seed_protocol='canonical',train_seed_bits=48,expected_initial_sha256=base['initialization'].split()[-1],fail_nonfinite=1,compile=0,actor_device='',coop_prob=0.,boss2_situation=0,boss2_hp_stratified=0,fight_outcome=0,practice_repeats=1,mask_unavailable_restarts=1)
for k in ['updates_per_arm','trained_rows_per_arm','optimizer_steps_per_arm','save_every_updates']:common.pop(k,None)
common['iters']=32;common['device']='cuda:0'
M=dict(version='strategic-lambda-032x8192-v1',frozen_hkt=datetime.datetime.now().astimezone().isoformat(),initial_bin_sha256=hashlib.sha256((R/'weights/ironclad.bin').read_bytes()).hexdigest(),initial_pt_sha256=hashlib.sha256((R/'weights/ironclad_released_ema.pt').read_bytes()).hexdigest(),initial_model_sha256='dfd85ff0f15e4cbdbc58f4c74b0724b771e0131aac78cb75572af644b7004803',common=common,arms=[dict(name='control',lam_strategic=.99,out='runs/credit_lambda_a10_20261117/control'),dict(name='higher',lam_strategic=.999,out='runs/credit_lambda_a10_20261117/higher')],budget=dict(train_and_export_wall_seconds=6000,eval_wall_seconds=3600,total_GPU_retry_limit=1,checkpoint_stride=8,updates_per_arm=32,trained_rows_per_arm=262144,optimizer_and_ema_steps_per_arm=128,eval_per_game_timeout_seconds=180,eval_parent_workers=2),eval_rows=ev,seed_provenance=dict(sampler='Random(202611170516), eval full canonical range then train48-bit range, rejection sampling without replacement',official_reserved=len(reserved),prior_excluded_count=len(excluded)-len(train)-len(ev),historical_hi_seed=historical_seed,historical_hi_raw_prefix_excluded=100000,historical_hi_recorded_completed_episodes=h['completed_episodes'],unknown_public_pretraining_roots='not available, cannot prove disjoint from unrecorded released pretraining roots; all locally recorded/preregistered roots plus conservative hi prefix excluded',train_schedule_count=len(train),train_eval_overlap=0,eval_reserved_overlap=0),lambda_semantics='For each current strategic row use the entire high-lambda GAE estimate traversing future combat and strategic TD deltas up to rollout/terminal boundary; keep nonstrategic current-row advantages exactly baseline. NOT a state-dependent lambda_t recurrence. Return critic targets stay baseline.99, win/floor auxiliary.95, HPfix1 unchanged. Strategic-group normalization changes across all strategic rows; nonstrategic normalization unchanged. Later on-policy trajectories can diverge.',training_reward='unchanged official discounted shaped reward, not pure win; independent final A10win primary evaluation',confirm8_used=False,online_search_enabled=False,training_started=False)
(D/'manifest.json').write_text(json.dumps(M,indent=2));(D/'manifest.sha256').write_text(hashlib.sha256((D/'manifest.json').read_bytes()).hexdigest());(D/'plan_source.json').write_text(json.dumps(base,indent=2))
files=['weights/ironclad.bin','weights/ironclad_released_ema.pt','sim/bin/Release/net9.0/Sts2Sim.dll','train/sts2ai/ppo.py','train/sts2ai/model.py','train/sts2ai/envpool.py','train/sts2ai/export.py','runs/ironclad_hi/STOP','runs/ironclad_hi/latest.pt'];(D/'protected.before.json').write_text(json.dumps({f:dict(sha256=hashlib.sha256((R/f).read_bytes()).hexdigest(),mtime_ns=(R/f).stat().st_mtime_ns) for f in files},indent=2));print('FROZEN',M['frozen_hkt'],'eval32/train4096, no overlaps, manifest SHA', (D/'manifest.sha256').read_text())
