from pathlib import Path
import json,hashlib,random,re,os,datetime,shutil,collections
D=Path(__file__).resolve().parent;R=next(p for p in D.parents if (p/'sim/Sts2Sim.csproj').exists());B=R/'eval/stratsearch';assert not (D/'manifest.json').exists(),'refuse refreeze'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def strs(x):
 if isinstance(x,str):yield x
 elif isinstance(x,list):
  for v in x:yield from strs(v)
 elif isinstance(x,dict):
  for k,v in x.items():yield str(k);yield from strs(v)
alpha='0123456789ABCDEFGHJKLMNPQRSTUVWXYZ';pat=re.compile(r'(?<![A-Z0-9])['+alpha+r']{10}(?![A-Z0-9])');excluded=set(strs(json.loads((R/'eval/records/reserved_seeds.json').read_text())));scanned=[]
for p in B.rglob('*'):
 if not p.is_file() or D in p.parents or any(x in p.parts for x in ['local_audit','binary_before','binary_collection','source_collection','source_before_edit','source_pre_public_split','source_final','extractor_bin','canaries','obj','bin']):continue
 if p.suffix.lower() not in ['.json','.jsonl','.txt','.log','.md','.seeds','.sh','.py','.csv']:continue
 if p.stat().st_size>24*1024*1024:raise RuntimeError('explicit audit needed for oversized text '+str(p))
 raw=p.read_bytes();excluded.update(pat.findall((str(p)+'\n'+raw.decode(errors='replace')).upper()));scanned.append(dict(path=str(p.relative_to(R)),sha256=hashlib.sha256(raw).hexdigest()))
rng=random.Random(202611170022)
def canon(v):
 s=''
 for _ in range(10):s+=alpha[v%34];v//=34
 return s
def draw(key,domain,n):
 lim=2**32//n*n
 for i in range(128):
  word=int.from_bytes(hashlib.sha256(f'{key}|{domain}|{i:08}'.encode()).digest()[:4],'little')
  if word<lim:return dict(value=word%n,word=word,counter=i)
 raise RuntimeError('reject limit')
rows=[]
for i in range(256):
 while True:
  s=canon(rng.randrange(34**10))
  if s not in excluded and s not in {r['seed'] for r in rows}:break
 key=os.urandom(32).hex();k=draw(key,'node-k',12)
 rows.append(dict(run_id=f'sc_{i:04}',seed=s,split='validation' if i%4==3 else 'train',randomization_key=key,target_eligible_k=k['value']+1,k_draw=k,phase='main'))
# Development cases are outcome-independent, deliberately stratified K, never enter train/val.
for i,kgoal in enumerate([1,4,8,12,1,4,8,12]):
 while True:
  s=canon(rng.randrange(34**10))
  if s not in excluded and s not in {r['seed'] for r in rows}:break
 while True:
  key=os.urandom(32).hex();k=draw(key,'node-k',12)
  if k['value']+1==kgoal:break
 rows.append(dict(run_id=f'dev_{i:02}',seed=s,split='development_only',randomization_key=key,target_eligible_k=kgoal,k_draw=k,phase='development'))
prior=json.loads((B/'critic_intervention/attempt2/DONE.expansion').read_text());seconds=prior['wall_seconds'];expected=seconds*256/64
now=datetime.datetime.now().astimezone().isoformat();game=R/'gamebin/v0.107.1';game_dlls={str(p.relative_to(game)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in game.rglob('*') if p.is_file() and p.suffix.lower()=='.dll'};assert game_dlls,'no game DLL provenance'
manifest=dict(version='stagecoverage-K1to12-v1',frozen_hkt=now,seed_sampler='Random(202611170022), canonical34^10; explicit reserved/prior/diagnostic/all prior confirm exclusions',seed_rows=rows,planned_main_runs=256,planned_train=192,planned_validation=64,scheduling='fixed sc_0000..sc_0255; train,train,train,val repeating; no winner-dependent replacement',node_distribution='K independently uniform1..12 via external key node-k domain, before game; kth eligible normal CardReward only; no rescue if never reached',node_marginal_probability='1/12; design conditional hazard1/(13-j) given no prior intervention and arrival at eligiblej; given storedK trigger deterministic; unconditional reach unknown',action_distribution='uniform over ALL legal visible unique execution slots including actual Skip,1/M; joint design node/action mass1/(12*M), not an unconditional environment reach probability',dedup='unchanged conservative current public signatures; ambiguous exact signatures reject node; same model-name slots are not unsafely merged',root_target='one terminal-Won MC Q sample only at actual intervened action then frozen greedy; no Q for unreached target or other nodes; death0 retained, error/cap censored',k_max=12,resources=dict(max_workers=2,per_run_timeout_seconds=120,hard_seconds=7200,stop_new_jobs_seconds_before_hard_end=180,kill_grace_seconds=3,stage_disk_cap_bytes=2147483648,min_free_bytes=10737418240,stop_new_after_failures=3),timing_estimate=dict(prior64_seconds=seconds,expected256_minutes=expected/60,planning_range_minutes=[55,90],hard_minutes=120,rationale='Measured64 at2 CPU parents; new later roots may change runtime and reachability.256 retained before outcomes; not reduced after wins.'),smoke=dict(initial_dev_ids=['dev_00','dev_01','dev_02','dev_03'],optional_reserve_dev_ids=['dev_04','dev_05','dev_06','dev_07'],reserve_rule='only if first4 have no actual K>3 root; all attempted development data retained',replay_id='dev_01',default3_backcompat_id='dev_00',required='schema/probability/key exact,atmost1 root,postrootgreedy,unreached hasnoQ,one actual K>3 root,one replay,default3 old/new regression; no performance criterion'),model_sha256=sha(R/'weights/ironclad.bin'),reserved_sha256=sha(R/'eval/records/reserved_seeds.json'),gamebuild_dlls=game_dlls,prior_confirm_untouched=True,do_not_merge_evaluation_with_old_K1to3=True,automatic_training=False)
(D/'manifest.json').write_text(json.dumps(manifest,indent=2));(D/'manifest.sha256').write_text(sha(D/'manifest.json'));(D/'exclusion_audit.json').write_text(json.dumps(dict(excluded=sorted(excluded),scanned_files=scanned,main_and_dev_intersection=[],note='Over-exclusion of ordinary uppercase ten-character strings is possible; no current outcomes used.'),indent=2))
# Preserve actual executable and full source BEFORE modifying/recompiling.
shutil.copytree(B/'critic_intervention/attempt2/binary_collection',D/'binary_before');(D/'binary_before.sha256.json').write_text(json.dumps({str(p.relative_to(D/'binary_before')):sha(p) for p in (D/'binary_before').rglob('*') if p.is_file()},indent=2));src={}
for root in ['sim','shared']:
 for p in (R/root).rglob('*'):
  if not p.is_file() or any(x in p.parts for x in ['bin','obj']) or p.suffix not in ['.cs','.csproj','.props','.targets']:continue
  rel=p.relative_to(R);dst=D/'source_before'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst);src[str(rel)]=sha(p)
(D/'source_before.manifest.json').write_text(json.dumps(dict(frozen_hkt=now,sources=src),indent=2))
future=dict(frozen_hkt=now,enabled_now=False,source_data='new stagecoverage data ONLY for primary train/val; K1to3 old data not pooled unconditionally',maximum_candidate_models=1,model='frozen official256-d action-centered policy_mlp penultimate readout; NO rank2 PCA',formula='logitQ = logit(uncertified official state PWin proxy) + b + beta256.dot((selected-minus-mean_candidates latent - train_mean)/train_scalar_RMS)',penalty='mean BCE + .5*10*||beta||^2 + .5*.1*b^2',weight_ridge=10,intercept_ridge=0.1,normalization='train-only mean256 and one scalar per-coordinate RMS; no PCA; no class weights',baselines=['train Jeffreys-smoothed constant','official state PWin proxy, not true Q'],min_support=dict(train_valid_roots=100,train_wins=15,validation_valid_roots=30,validation_wins=5),validation='whole-seed fixed192/64 assignments; no hyperparameter sweep or model selection on newval; old8confirm untouched; future policy confirmation needs new independent large set',target='terminal win after actual sampled action then frozen greedy; not floor proxy',notes='This is a future preregistration, NOT automatically trained after collection. Report audit/coverage first.')
(D/'FUTURE_READOUT_PREREG.json').write_text(json.dumps(future,indent=2));(D/'PLAN.md').write_text(f'''# K1–12真实介入扩展，冻结{now} HKT\n主批256个新独立seed，192train/64val按3:1交错；另8个开发seed只作smoke。排除全部已有、诊断和所有旧confirm；不碰旧8confirm。K开局前独立均匀1..12，未到达不补抽、保留整局记录不造Q。候选仍全部合法可见槽位含Skip，概率1/M，节点设计质量1/12、hazard1/(13-j)、联合设计质量1/(12M)，实际到达率未知。仅介入root标终局Q，未来只是离线标签。\n\n前轮64局{seconds:.1f}秒；256按实测约{expected/60:.1f}分钟，保守55–90分钟。预先保留256，不按结局改128；整体硬限120分钟，提前180秒停止新任务、逐局120秒、3秒清理，最多2CPU父进程，无fork/GPU。3个引擎/进程失败或超时触发停新，磁盘2GiB上限。所有失败/未介入/未完成和预定前缀自动报告，不自动续批。\n\n先开发K1/4/8/12小smoke、重放与默认K3兼容，必要时用预先保留的另4开发seed确认一个实际较晚root。开发结果不混主训练/验证。不以smoke胜负作为启动门槛。\n\n与旧K1–3的root分布不同，不能无条件合并评价；本轮不训练。未来唯一候选256维强正则线性读出已预注册FUTURE_READOUT_PREREG.json，避免看到新val后刷参数；后续仍需先审核实际root/胜局/阶段支持。\n''')
print(json.dumps(dict(hkt=now,main=256,train=192,val=64,dev=8,excluded=len(excluded),expected_minutes=expected/60,game_dll_count=len(game_dlls),model_sha=manifest['model_sha256']),indent=2))
