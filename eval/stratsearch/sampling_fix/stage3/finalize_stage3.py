#!/usr/bin/env python3
from pathlib import Path
import json,csv,hashlib,difflib,datetime,shutil
R=Path(__file__).resolve().parent;P=R.parents[3];stamp=datetime.datetime.now().astimezone().isoformat()
def load(p):return json.loads(p.read_text())
s=load(R/'summary.json');inventory=load(R/'predicate_audit_inventory.json');pred=s['predicates']
coverage=[]
for x in sorted(inventory,key=lambda x:x['name']):
 d=pred.get(x['name'],{});coverage.append(dict(name=x['name'],target16=x['stage2Unknown16'],classification=x['classification'],source=x['source'],sourceIsAllowedLine=next((i for i,l in enumerate((R.parent/x['source']).read_text().splitlines(),1) if 'override bool IsAllowed' in l),None),checks=d.get('checks',0),known=d.get('known',0),mismatches=d.get('mismatches',0),generatorMutations=d.get('mutations',0),observedTruthValues='/'.join(map(str,d.get('values',[])))))
with (R/'coverage.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(coverage[0]));w.writeheader();w.writerows(coverage)
seeds=['AX67DW3X0K','WLHSV4VHNZ'];reservedPath=P/'eval/records/reserved_seeds.json';raw=load(reservedPath)
def strings(x):
 if isinstance(x,str):yield x.upper()
 elif isinstance(x,list):
  for y in x:yield from strings(y)
 elif isinstance(x,dict):
  for k,v in x.items():yield str(k).upper();yield from strings(v)
reserved=set(strings(raw));overlap=sorted(set(seeds)&reserved)
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
meta=dict(finishedHkt=stamp,seeds=seeds,seedPurpose='Reused pre-existing diagnostic seeds, NOT independent validation',reservedIntersection=overlap,reservedCheck='Recursive exact case-normalized string/key equality over reserved_seeds.json; no true seed used as sampler input',reservedSha256=sha(reservedPath),modelSha256=sha(P/'weights/ironclad.bin'),gitHead='ab06220cd7409e35e242113533a9b51448cc6303',searchEnabled=False,trainingStarted=False)
(R/'metadata.json').write_text(json.dumps(meta,indent=2))
summary=dict(s);summary['finalizedHkt']=stamp;summary['coverage']=dict(overrideClasses=35,sourceAudited=35,publicPureWithDomain=34,hiddenJoint=1,target16Audited=16,target16OfficialChecks=sum(pred[x['name']]['checks'] for x in inventory if x['stage2Unknown16']),target16BothTruthValues=sum(len(pred[x['name']]['values'])==2 for x in inventory if x['stage2Unknown16']),allClassesBothTruthValues=sum(len(v['values'])==2 for v in pred.values()),luminousKnownNegative=pred['LuminousChoir']['known'],luminousRefused=pred['LuminousChoir']['checks']-pred['LuminousChoir']['known'])
summary['exactComponent']=load(R/'exact_component_validation.json');summary['rngRegression']=load(R/'rng_regression.json');summary['guardedRegression']=load(R/'guarded_regression.json');summary['metadata']=meta
guardedForks=[];guardedPred=[]
for seed in seeds:
 for line in (R/'ledger_on_guarded'/seed/'observer_audit.jsonl').read_text().splitlines():
  row=json.loads(line)
  if 'check' in row:guardedForks.append(row['check'])
 for f in (R/'ledger_on_guarded'/seed/'private_predicate_truth').glob('predicate_*.json'):
  guardedPred.extend(load(f).get('rows',[]))
summary['guardedForkChecks']=dict(forks=len(guardedForks),hung=sum(x['hung'] for x in guardedForks),childErrors=sum(x['status']!=0 for x in guardedForks),parentsUnchanged=all(x['parentUnchanged'] for x in guardedForks),predicateChecks=len(guardedPred),mismatches=sum(x['matched'] is False for x in guardedPred))
summary['guardedReferenceTracesIdentical']=(R/'reference/official_traces.jsonl').read_bytes()==(R/'reference_guarded/official_traces.jsonl').read_bytes()
summary['elapsedWallMinutes']=(datetime.datetime.now().astimezone()-datetime.datetime.fromisoformat('2026-11-16T22:05:00+08:00')).total_seconds()/60
(R/'final_summary.json').write_text(json.dumps(summary,indent=2))
# Patch is a stage2 -> stage3 delta; original decompiled game files are NEVER included.
patch=[]
for name in ['PublicObservationLedger','PosteriorReferenceChecks','StratSearch','AuditedEventPredicates','EventPredicateForkChecks']:
 f=P/f'sim/Engine/{name}.cs';before=R/f'{name}.before.cs'
 a=before.read_text().splitlines(True) if before.exists() else [];b=f.read_text().splitlines(True)
 patch.extend(difflib.unified_diff(a,b,fromfile=f'a/sim/Engine/{name}.cs' if before.exists() else '/dev/null',tofile=f'b/sim/Engine/{name}.cs'))
for name in ['conditional_events.py','summarize.py','validate_event_component.py','finalize_stage3.py','run_stage3.sh']:
 f=R/name;patch.extend(difflib.unified_diff([],f.read_text().splitlines(True),fromfile='/dev/null',tofile='b/eval/stratsearch/sampling_fix/stage3/'+name))
(R/'stage3.patch').write_text(''.join(patch));(R/'source_final').mkdir(exist_ok=True)
for name in ['PublicObservationLedger','PosteriorReferenceChecks','AuditedEventPredicates','EventPredicateForkChecks']:
 shutil.copy2(P/f'sim/Engine/{name}.cs',R/'source_final'/f'{name}.cs')
old=R/'README.md'
if old.exists() and not (R/'README.checkpoint.md').exists():shutil.copy2(old,R/'README.checkpoint.md')
c=summary['coverage'];e=summary['exactComponent'];g=summary['guardedRegression']
text=f'''# Stage3: public event predicates and a bounded event-component posterior

Started 2026-11-16 22:05 HKT; finalized {stamp} (Asia/Hong_Kong). All files stay on this laptop. No game assembly/model upload, clone, push, training or performance experiment. **Strategic search remains fail-closed disabled. This is NOT full-game sampling certification.**

## 中文结论（限本阶段）

- 16类未知事件条件全部完成源码审计；官方35类重写条件中34类可由公开状态判断，LuminousChoir仍需隐藏遗物袋联合采样。未支持时继续拒绝。
- 15个真实事件请求、517个公开预测对照官方方法零不符；8个隐藏条件明确拒绝，不算通过。1016条观察/动作记录与关闭观察器及stage2基线完全一致。
- 新发现并验证：涅奥/古人等公开非队列事件会推进普通事件游标。30项真实游标/揭晓独立核查通过；不是用真实游标做采样输入。
- 均匀排列“事件组件”13/15前缀采足8个样本，共104个；2个前缀达到固定10万提案上限仍0样本，保留失败，不加预算。30条小池事件轨迹、84项前缀、46项条件支持/重数对照通过；不能推出真实共享种子联合分布正确。
- 仍未通过全局公平采样认证，战略搜索保持禁用，没有训练或新胜率实验。下一步优先小范围可见确定性行动反事实，遇隐藏生成即拒绝，而不是继续无边界重建整个模拟器。

## Outcome and actual coverage

| Scope | Total | Source audited | Public pure (documented domain) | Hidden joint state / still refused |
|---|---:|---:|---:|---:|
| Classes overriding IsAllowed (not all event classes) | 35 | 35 | 34 | 1 LuminousChoir |
| Stage2's unknown target classes | 16 | 16 | 16 | 0 in tested noncombat domain |

- All 35 override classes were called in isolated children at each of 15 real requests: 525 official-method checks. Public rules made 517 predictions, **0 mismatches**. The other 8 were explicitly refused LuminousChoir cases, NOT passes. Its 7 low-gold negative certificates matched.
- Target16: {c['target16OfficialChecks']} official checks; {c['target16BothTruthValues']}/16 classes exercised both true and false. All override classes: {c['allClassesBothTruthValues']}/35 both values. Missing branches remain untested; 15 states do not prove every branch or multiplayer case.
- 15/15 actual ordinary-event requests had complete public eligibility and supported component domains. This does NOT certify LuminousChoir in other pools/states.
- 15 timed forks: 0 hung, 0 child errors; parent generator/odds hashes unchanged. 274 observer boundary audits unchanged. Current observer-on/off **1016 policy observation/action records identical**. Final guarded binary additionally matches the saved stage2 greedy traces (417 + 599 callbacks). These are greedy diagnostic trajectories, not win-rate evidence.
- Public primary Neow/Ancient Event visits advance the ordinary-event cursor once. Derived only from publicly entered rooms, never hidden skips/cursors. Independent private truth checks: **30/30 cursor-before / event-selection checks** matched across 3 acts.
- Real-size event component: uniform initial event-permutation prior, 8 accepted states/request, fixed cap100000 proposals/request. **13/15 prefixes complete, 104 accepted states; 2 prefixes failed quota (0 accepted), retained as failures.** Both failed prefixes are act2's fourth observed event, floor30. No retries/cap increases or discarded prefixes. Runtime ~1.05s. Same-key replay, pre-action common sample input, different-key variation and unchanged public input passed; this is component-level CRN only, not whole-rollout CRN certification.
- Independent official synthetic fixtures: **{e['eventTraces']} event traces, {e['eventTrajectoryPrefixChecks']} prefix checks, {e['conditionalSupportMultiplicityChecks']} exact conditional support/multiplicity comparisons, all pass**; 108 prior relic traces still match. Fixtures cover hidden skips, exhaustion fallback, public initial/interleaved nonqueue advances. They use a three-event pool and specified uniform prior, not real finite-seed law.
- In-place RNG regression 8/8 passes (aliases, accumulated odds preserved, seed metadata/lazy generators, replay/different keys). Build succeeded; existing warnings remain, no compile errors.

## Audited dependencies / safeguards

`AuditedEventPredicates.cs`: pinned v0.107.1 SHA256; support16 plus ByrdonisNest, MorphicGrove, WoodCarvings. Source inventory and observed truth branches in `predicate_audit_inventory.json` / `coverage.csv`.

- IsRemovable -> public Eternal keyword. Card Keywords can invoke combat hooks if CombatState exists; all card-dependent additions refuse that domain rather than call hooks as though public.
- Spiral/PerfectFit/SoulsPower CanEnchant depend on public card type, basic tags, upgrade/enchantment/local keywords. No hidden pile or future generator read in the accepted domain.
- Ranwid/RelicTrader inspect owned, publicly used/melted/tradable relic state. Do NOT access RelicTrader's cached generated NewRelics/OwnedRelics. Audited IsUsedUp/SpawnsPets/HasEventPet and constant AddsPet getters.
- LuminousChoir -> RelicGrabBag.HasAvailableRelics -> prune/possible refresh. Never additionally evaluate this original predicate in the parent. Synthetic fixtures show 24 probe mutations, so 0 mutations in these real child states does not establish purity. Original refresh uses original input order, not a newly shuffled list.
- LanternKey is the only official non-identity ModifyNextEvent override found. Act3 with owned LanternKey rejects the simple first-valid component (it forces WarHistorianRepy despite IsAllowed=false).
- Refuse unpinned assemblies, loaded game mods, multiplayer component, unsupported/restored nonqueue contexts, and tutorial-generation domains (TestMode off or ForceDiscoveryOrderModifications on). Final fixture environment: mods={g['environment']['loadedGameMods']}, TestMode={g['environment']['testMode']}, forced tutorial={g['environment']['forcedTutorial']}. Simulator's existing UI-null-safe patches still apply; these are official methods in that simulator, not an unpatched game executable.
- Unknown predicates remain unknown; never replace missing support with true, read actual hidden eligibility as public, or infer skipped IDs from hidden cursor.

Private child files `private_predicate_truth` include actual queue/cursor solely for independent checks. **`conditional_events.py` reads only public.jsonl, never private truth, real queue, game seed or game assembly.** Parent hashes can read private state for invariance verification, never to select a sample/action. Sampler is not connected to stratplay.

## What distribution is / is not established

Rejection proposes uniform permutations and retains orders whose deterministic first-valid transitions match the PUBLIC eligibility/reveal prefix, including known nonqueue advances. Thus, under that declared isolated component model, accepted initial orders have correct conditional multiplicity, retaining latent skipped positions. Exhaustion returns the official current item, even if none is valid. Exact enumeration checks this component against official paths. Hash changes alone are not distribution validation.

**Not** a posterior for the real game: Run UpFront jointly creates encounters/events/bosses/ancients/maps; Player seed derives from Run seed and slot. Conditioning on public maps/bosses/other draws can constrain event order under the real shared finite PRNG. These correlations are not captured by a standalone uniform event-permutation component. Relic filters/probes/refresh/cross-bag and event-specific cached randomness are not globally reconstructed. Two failed real-size rejection prefixes also show brute rejection scales poorly; zero accepted does NOT prove inconsistent public history (the actual order passes independent replay).

## Commands / reproducibility

Working directory `/home/shi/project/sts2ai`; `source eval/stratsearch/env.sh` supplies DN/SIM/M, DOTNET_ROOT, STS2_GAMEBIN and fork-safe runtime env. Official ironclad.bin unchanged, A10. Two seeds AX67DW3X0K, WLHSV4VHNZ are reused diagnostics, NOT holdout, exact recursive reserved-string/key intersection={overlap}. Checksums in metadata.json. Original run seed labels identify recorded trajectories only, never seed the component proposal RNG; sample keys are stage3_event_component_N.

```bash
cd sim && "$DN" build -c Release
# From repository root after sourcing env.sh:
bash eval/stratsearch/sampling_fix/stage3/run_stage3.sh
# Original directories are completed: use NEW output paths for any repeat, never overwrite.
"$DN" "$SIM" stratplay --model "$M" --public-ledger 1 --ledger-enabled 1 --predicate-fork-check 1 --ledger-out NEW_LEDGER_DIR --seeds AX67DW3X0K,WLHSV4VHNZ --seed-protocol canonical --quiet
"$DN" "$SIM" stratplay --posterior-reference 1 --reference-out NEW_REFERENCE_DIR
"$DN" "$SIM" stratplay --sampling-units 1 --sampling-out NEW_RNG_JSON
python3 eval/stratsearch/sampling_fix/stage3/conditional_events.py
python3 eval/stratsearch/sampling_fix/stage3/summarize.py
python3 eval/stratsearch/sampling_fix/stage3/validate_event_component.py
python3 eval/stratsearch/sampling_fix/stage3/finalize_stage3.py
```

Original bounded driver: PID440, completed 22:18:23 HKT; on/off arms 240s caps, reference100s, RNG60s; final guarded observer180s and reference60s. At most one simulator parent plus one predicate child (10s child cap), no training/GPU/performance workers. `arm_status.txt`, DRIVER_DONE, guarded_regression.json preserve completion evidence. `source_final/` and `stage3.patch` record final own-code delta; `sim/bin/Release/net9.0.before_stage3` retains pre-stage3 executable, all older backups unchanged.

Initial Python validator syntax error and duplicate-key TypeError are preserved as `exact_component_validation_initial_*_error.log`; fixed without rerunning/changing game outcome samples. Final exact validation passes. Proposal-cap failures remain in event_component_samples.json.

## Engineering scope / next most effective direction

A full conditional sampler is not a small threshold patch. Remaining coupled subsystems: public operation ledger for relic front/back/filter/probe/refresh and cross-bag interactions; joint Run/Player UpFront histories and aliases; visible boss/ancient/map constraints; lazy perentity RNG and event minigame/cached state; generated card/relic interactions. Neither uniform small-pool success nor 34 pure predicates resolves these. A credible full implementation needs multiple separately bounded subsystem stages plus cross-component validation; no evidence supports promising completion in one short session or a 50% win rate.

**Prefer a smaller legal research scope next:** instrument immediate visible, deterministic reward/removal/upgrade counterfactuals, stop BEFORE any hidden generator/queue access, and evaluate only branches reaching a valid policy-observation boundary without hidden consumption. Whitelist must be tested with failure-on-generation and parent invariance; do not manually fabricate out-of-distribution network inputs. Audit Skip/removal/upgrade candidate coverage there. This tests whether visible deck changes/value ranking help without rebuilding the entire hidden world. Some nodes will be unavailable; reject them rather than quietly resume leaked multiroom rollouts. This is a proposed next bounded instrumentation stage, NOT an experiment run here. No new training justified yet.

## Resume state

Full strategic search and long rollout diagnostics remain disabled. No win-rate claims. Inspect final_processes.json for the last exact process snapshot; no old training job was restarted. This stage is complete locally; next coordinator can use this README/final_summary.json/patch without rerunning diagnostics.
'''
old.write_text(text)
(R/'STAGE3_FINAL_DONE').write_text(json.dumps(dict(finishedHkt=stamp,scope=summary['status'],fullSamplerPassed=False,searchEnabled=False),indent=2))
print(json.dumps(dict(finishedHkt=stamp,coverage=c,patchBytes=(R/'stage3.patch').stat().st_size,reservedIntersection=overlap),indent=2))
