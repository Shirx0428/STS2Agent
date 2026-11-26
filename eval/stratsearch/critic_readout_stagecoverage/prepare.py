from pathlib import Path
import json,os,hashlib,datetime,shutil,subprocess,sys,collections
D=Path(__file__).resolve().parent;R=D.parents[2];A=R/'eval/stratsearch/critic_intervention/expansion_stagecoverage';OLD=R/'eval/stratsearch/critic_readout'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,x):(D/n).write_text(json.dumps(x,indent=2))
now=lambda:datetime.datetime.now().astimezone().isoformat()
assert not(D/'config.json').exists(),'Do not overwrite a frozen stage'
P=json.loads((A/'FUTURE_READOUT_PREREG.json').read_text());assert P['weight_ridge']==10 and P['intercept_ridge']==.1
C=dict(frozen_hkt=now(),absolute_deadline_hkt='2026-11-17T02:42:00+08:00',model_count=1,feature='full256 policy_mlp p2(action,state) minus same-state mean all legal candidates',normalization='train mean per coordinate; one scalar RMS over all centered train entries',formula='logitQ = logit(clipped pretrained state PWin proxy) + bias + beta256 dot z',weight_ridge=10.,intercept_ridge=.1,loss='unweighted mean Bernoulli BCE + .5*10*||beta||^2 + .5*.1*bias^2',supervised_parameters=257,selection='No CV or hyperparameter selection. Follow previously frozen FUTURE_READOUT_PREREG.json.',optimizer='deterministic float64 Newton with Armijo backtracking',iterations=100,tolerance=1e-9,probability_clip=1e-6,bootstrap_replicates=10000,bootstrap_seed=202611170212,bootstrap_unit='independent validation run, paired indices across all fixed predictors',calibration_bins=[0,.1,.25,1.000001],minimum_support=P['min_support'],training_source='new stagecoverage valid Q train only',validation='one fixed whole-seed validation evaluation; no tuning; no confirm',baselines=['exact unsmoothed train prevalence','official state PWin proxy NOT certified V_greedy or action Q','old PCA2 model transported without refit; changed distribution, descriptive only'],extra_train_pooling=False,deployment=False,new_game_runs=0,new_data_collection=False)
write('config.json',C);(D/'config.sha256').write_text(sha(D/'config.json'));shutil.copy2(A/'FUTURE_READOUT_PREREG.json',D/'PRIOR_PREREG.json')
# Copy only our own feature-export source/binaries locally; no network or model copy.
shutil.copytree(OLD/'source',D/'extractor_source',ignore=shutil.ignore_patterns('obj','bin'))
shutil.copytree(OLD/'extractor_bin',D/'extractor_bin')
source_manifest=json.loads((OLD/'source_manifest.prebuild.json').read_text());assert all(sha(OLD/p)==h for p,h in source_manifest['sources'].items())
binary=json.loads((OLD/'extractor_binary_manifest.json').read_text());assert all(sha(D/'extractor_bin'/p)==h for p,h in binary.items());write('extractor_binary_manifest.json',binary)
write('extractor_source_manifest.json',{str(p.relative_to(D)):sha(p) for p in (D/'extractor_source').rglob('*') if p.is_file()})
write('prior_model_provenance.json',dict(model=sha(OLD/'readout_model.npz'),manifest=sha(OLD/'model_manifest.json')))
shutil.copy2(OLD/'readout_model.npz',D/'old_PCA2_reference.npz')
S=json.loads((A/'summary.json').read_text());assert S['full256_all_terminal_validated'] and S['engine_errors']==S['timeouts']==0
manifest=json.loads((A/'manifest.json').read_text());assert sha(A/'manifest.json')==(A/'manifest.sha256').read_text();write('source_collection_manifest.json',manifest)
assert sha(R/'weights/ironclad.bin')==manifest['model_sha256']
public=[];records=[];files={};checks={};unreached=[];roots=[r for r in manifest['seed_rows'] if r['phase']=='main'];assert len(roots)==256
sys.path.insert(0,str(A));from common import validate
for r in roots:
 p=A/'runs'/r['run_id'];t,c=validate(r,p);assert all(c.values());checks.update({r['run_id']+':'+k:v for k,v in c.items()})
 for f in p.iterdir():
  if f.is_file():files[str(f.relative_to(R))]=sha(f)
 assert t['dll_sha256']==S['source_dll_sha256'] and t['source_manifest_sha256']==S['source_manifest_sha256']
 assert t['model_sha256']==manifest['model_sha256'] and t['seed']==t['actual_canonical_seed']==r['seed']
 assert t['label_mask'] and not t['capped'] and t['error'] is None
 if not t['q_label_mask']:
  assert t['interventions']==0 and t['q_y_win'] is None and (p/'features.jsonl').stat().st_size==0;unreached.append(r['run_id']);continue
 assert t['interventions']==1 and t['q_y_win']==t['y_win'] and t['q_y_win'] in [0,1]
 a=json.loads((p/'action.public.json').read_text());b=json.loads((p/'root.behavior.json').read_text());cand=next(c for c in b['candidates'] if c['source_action_index']==a['chosen_action_index']);events=[json.loads(l) for l in (p/'events.jsonl').read_text().splitlines()];e=next(e for e in events if e['phase']=='intervention')
 records.append(dict(run_id=r['run_id'],seed=r['seed'],split=r['split'],label=t['q_y_win'],root_path=str(p),chosen_action=a['chosen_action_index'],chosen_candidate=a['chosen_candidate_id'],kind=cand['kind'],root_floor=e['floor'],K=t['k'],M=b['candidate_count']));public.append(str(p))
assert len(records)==230 and len(unreached)==26 and len({r['seed'] for r in records})==230
for s,n,w in [('train',170,25),('validation',60,9)]:
 rows=[r for r in records if r['split']==s];assert len(rows)==n and sum(r['label'] for r in rows)==w
assert not({r['seed'] for r in records if r['split']=='train'}&{r['seed'] for r in records if r['split']=='validation'})
confirm=[r for r in json.loads((R/'eval/stratsearch/critic_intervention/attempt2/manifest.json').read_text())['seed_rows'] if r['phase']=='confirmation_sealed'];assert len(confirm)==8 and not set(r['seed'] for r in confirm)&set(r['seed'] for r in records)
write('data_manifest.json',dict(hkt=now(),records=records,unintervened=unreached,files=files,collection_manifest_sha256=sha(A/'manifest.json'),model_sha256=manifest['model_sha256'],collection_dll_sha256=S['source_dll_sha256'],collection_source_manifest_sha256=S['source_manifest_sha256'],gamebuild=manifest['gamebuild_dlls'],excluded_seed_audit_sha256=sha(A/'exclusion_audit.json'),confirm_used=0));(D/'data_manifest.sha256').write_text(sha(D/'data_manifest.json'));write('audit_checks.json',checks);write('public_inputs_manifest.json',public)
(D/'PLAN.md').write_text('''# 冻结action-Q验证设计\n\n只用新K1–12批170独立train（25胜）训练，固定60val（9胜）一次评估；26未介入不造Q，旧K1–3不合并，confirm8不动。\n\n遵循采集前已冻结的PRIOR_PREREG：完整256维官方冻结policy_mlp动作条件p2，减同状态候选均值；训练均值与单个RMS标准化，PWin logit固定offset+b+beta·z。lambda_beta=10、lambda_b=.1，未加权最终胜负BCE，不调参/不CV。257名义参数，报告有效自由度和训练过拟合；不把强正则当足够样本的保证。\n\n表示源路径extractor_source/PolicyNet.frozen.cs：动作type/vocab/数字/对应公开token编码，经ref_proj与state summary拼接，两层policy_mlp得p2；state PWin另从summary经value_trunk生成。实测候选latent差异、网络原PWin/完整动作概率float32一致、只公开三文件重放、非法future列拒绝。\n\n基线：训练真实比例25/170常数、官方state PWin（未校准且非动作Q）、旧PCA2只作跨分布描述。一次val报告logloss/Brier、预定校准bins、10000次同run配对bootstrap差CI，条件于本次训练，不含训练集不确定性。未采动作无标签，只做预测分布/动作差诊断，不用其真实未来。\n\nCPU单线程、无GPU、无新增游戏/采集/部署，绝对截止02:42 HKT；日志/失败保留，重复运行拒绝。\n''')
print(json.dumps(dict(status='AUDIT_AND_FREEZE_PASS',hkt=now(),valid_Q=len(records),unintervened=len(unreached),checks=len(checks),config_sha256=sha(D/'config.json')),indent=2))
