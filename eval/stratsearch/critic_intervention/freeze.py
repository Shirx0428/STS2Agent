from pathlib import Path
import json,hashlib,random,re,os,datetime,shutil,struct
D=Path(__file__).resolve().parent;R=D.parents[2];B=D.parent
assert not (D/'manifest.json').exists(),'refuse refreeze'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def strs(x):
 if isinstance(x,str):yield x
 elif isinstance(x,list):
  for v in x:yield from strs(v)
 elif isinstance(x,dict):
  for k,v in x.items():yield str(k);yield from strs(v)
alpha='0123456789ABCDEFGHJKLMNPQRSTUVWXYZ';pat=re.compile(r'(?<![A-Z0-9])['+alpha+r']{10}(?![A-Z0-9])');excluded=set(strs(json.loads((R/'eval/records/reserved_seeds.json').read_text())));files=[]
for p in B.rglob('*'):
 if not p.is_file() or D in p.parents or 'local_audit' in p.parts or 'binary' in str(p) or 'source_' in str(p):continue
 if p.suffix.lower() not in ['.json','.jsonl','.txt','.log','.md','.seeds','.sh','.py','.csv']:continue
 if p.stat().st_size>20*1024*1024:raise RuntimeError('oversize text requires explicit exclusion audit: '+str(p))
 raw=p.read_bytes();excluded.update(pat.findall((str(p)+'\n'+raw.decode(errors='replace')).upper()));files.append(dict(path=str(p.relative_to(R)),sha256=hashlib.sha256(raw).hexdigest()))
rng=random.Random(202611162340)
def canon(n):
 s=''
 for _ in range(10):s+=alpha[n%34];n//=34
 return s
def draw(key,domain,bound):
 limit=(2**32//bound)*bound
 for c in range(128):
  v=int.from_bytes(hashlib.sha256(f'{key}|{domain}|{c:08}'.encode()).digest()[:4],'little')
  if v<limit:return dict(value=v%bound,word=v,counter=c)
 raise RuntimeError('rejections')
rows=[]
for phase,split,n in [('pilot','train',8),('pilot','validation',4),('expansion','train',48),('expansion','validation',16),('confirmation_sealed','confirmation_sealed',8),('contract','contract_only',2)]:
 for _ in range(n):
  while True:
   s=canon(rng.randrange(34**10))
   if s not in excluded and s not in {x['seed'] for x in rows}:break
  key=os.urandom(32).hex();k=draw(key,'node-k',3)
  rows.append(dict(run_id=f'ci_{len(rows):03}',seed=s,phase=phase,split=split,randomization_key=key,target_eligible_k=k['value']+1,k_draw=k))
now=datetime.datetime.now().astimezone().isoformat();schema=json.loads((B/'critic_data/schema.json').read_text())
manifest=dict(version='single-card-reward-intervention-v1',frozen_hkt=now,seed_sampling='Python Random(202611162340), uniform34^10 canonical strings, explicit prior exclusions',seed_rows=rows,excluded_count=len(excluded),model_sha256=sha(R/'weights/ironclad.bin'),reserved_sha256=sha(R/'eval/records/reserved_seeds.json'),feature_schema=schema,randomization='independent os.urandom32-byte key per run before results; SHA256 counter PRG with independent node-k/action domains; bounded uint32 rejection',trigger='K uniform1..3 before game; kth eligible NORMAL CardReward callback; no later fallback if never reached',eligibility='noncombat CardReward, all legal actions encoded, true skip label skip/alt SKIP present, at least one card, no exact public-signature duplicate; all legal displayed execution slots supported',candidates='unique source action indices; no unsafe semantic merging of same-model cards; exact public duplicate signature makes node ineligible; reroll/other visible alternatives remain supported',propensities='uniform over M legal execution choices at root, 1/M; greedy1 elsewhere; P(K=j)=1/3; design hazard1/(4-j) given no earlier intervention and arrival; conditional on storedK trigger0/1; overall reach probability is not known',target='ONLY root chosen action gets terminal Q_frozen_greedy_continuation label; no other node Q labels; actual game future only offline label',phases=dict(pilot=12,expansion_optional=64,confirmation_untouched=8,contract=2),resources='max2 CPU parents,120s/run,phase hard deadline; no forks/GPU',replays=['ci_000','ci_001'],expansion_start_gate='Pilot contracts/replays/probabilities must pass; report and inspect coverage before optional expansion. No policy win-rate claim or deployed Q.')
(D/'manifest.json').write_text(json.dumps(manifest,indent=2));(D/'manifest.sha256').write_text(sha(D/'manifest.json'));(D/'exclusion_audit.json').write_text(json.dumps(dict(excluded=sorted(excluded),intersection=[],scanned_files=files),indent=2))
(D/'StratSearch.before.cs').write_bytes((R/'sim/Engine/StratSearch.cs').read_bytes())
shutil.copytree(R/'sim/bin/Release/net9.0',D/'binary_before')
(D/'binary_before.sha256.json').write_text(json.dumps({str(p.relative_to(D/'binary_before')):sha(p) for p in (D/'binary_before').rglob('*') if p.is_file()},indent=2))
(D/'DESIGN.md').write_text(f'''# 单次真实选牌介入，设计冻结 {now} HKT\n12初始run(train8/val4)，64可选扩展(train48/val16)，confirm8不运行，contract2分离；全部seed和独立实验随机key预先固定。K均匀1..3，第K个合格CardReward回调才介入，未到达记录未介入。候选是全部可见合法执行槽位，含真正Skip；不把相同CardID冒称同动作。完全相同公开签名的歧义槽位使该节点不合格而不擅自合并。真实REROLL等替代仍在支持集。根部均匀1/M，随后冻结greedy，非根行为概率1；网络softmax不是行为propensity。\n节点边际选择质量1/3、未提前介入条件hazard=1/(4-j)仅针对到达的合格第j节点；给定存下的K触发本身确定。未到达的总体概率不能伪造。所有root前后事件仅审计hash/动作，不标Q；只保存root的完整公开token/动作与所有候选编码。真实结局是离线标签，无fork/无读取隐藏队列、无用未来给当前动作评分。一次固定seed结局不是候选期望Q实证，支持集/上下文泛化仍有限。\n胜利参考采用已修正合同：error/cap/循环优先censor，然后终局Won优先于IsDead；真实死亡0保留。原始观察、候选、行为元数据与终局分离；未介入没有Q样本。保存采集前后DLL与源码SHA，脚本固定2CPU并发、自动summary/DONE/FAIL和硬时限。\n本阶段只验证采集，不部署或训练Q。独立单位是完整run seed，按run分train/val；confirm8永不参与此次检查。前两run预定重放，另有关闭介入的greedy退化与截断合同。\n''')
print(json.dumps(dict(frozen_hkt=now,excluded=len(excluded),seed_count=len(rows),pilot12_seeds=[r['seed'] for r in rows if r['phase']=='pilot']),indent=2))
