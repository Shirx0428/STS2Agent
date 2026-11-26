from pathlib import Path
import json,hashlib,random,secrets,datetime,shutil,re,difflib
D=Path(__file__).resolve().parent;R=D.parents[2];A=R/'eval/stratsearch/critic_intervention/expansion_stagecoverage'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,x):(D/n).write_text(json.dumps(x,indent=2))
assert not(D/'manifest.json').exists()
excluded=set(json.loads((A/'exclusion_audit.json').read_text())['excluded']);scanned={}
for base in [R/'eval/stratsearch',R/'eval/records']:
 for p in base.rglob('*'):
  if not p.is_file() or D in p.parents or p.suffix not in ['.json','.jsonl','.txt','.md','.log','.csv','.py','.sh'] or p.stat().st_size>5_000_000:continue
  text=p.read_text(errors='ignore');excluded.update(re.findall(r'(?<![A-Z0-9])[0-9A-Z]{10}(?![A-Z0-9])',text));scanned[str(p.relative_to(R))]=sha(p)
rng=random.Random(202611170219);alphabet='0123456789ABCDEFGHJKLMNPQRSTUVWXYZ';rows=[]
import sys;sys.path.insert(0,str(A));from common import draw
for i in range(8):
 while True:
  seed=''.join(rng.choice(alphabet) for _ in range(10))
  if seed not in excluded and seed not in [r['seed'] for r in rows]:break
 key=secrets.token_hex(32);v=draw(key,'node-k',12)
 rows.append(dict(run_id=f'pair_{i:02}',seed=seed,split='train_diagnostic' if i<6 else 'validation_diagnostic',randomization_key=key,K=v['value']+1))
M=dict(frozen_hkt=datetime.datetime.now().astimezone().isoformat(),planned_worlds=8,seed_sampler='random.Random(202611170219), uniform 10 canonical alphabet chars, rejection of all prior/reserved/confirm/dev seeds; manifest fixed before outcomes',rows=rows,root_timing='independent external SHA counter draw K uniform1..12; first K eligible normal CardReward, no outcome selection or replacement if unreached',branch_rule='ALL original legal execution slots including true Skip, conservative duplicate rejection; greedy candidate reference and all alternatives; seed+greedy-prefix replay from run start, NO fork, NO determinization',target='offline Y(s,a;world) terminal win under chosen action then frozen greedy; paired D=Y(a)-Y(greedy) is one correlated world contrast, NOT expected Q or optimal advantage',constraints='public input frozen before branch; no branch labels/seed/id/future as network features. Never select main gameplay action using these outcomes. No online multiroom search.',model_sha256=sha(R/'weights/ironclad.bin'),original_dll_sha256=sha(R/'sim/bin/Release/net9.0/Sts2Sim.dll'),max_workers=2,per_process_timeout_seconds=120,hard_deadline_hkt='2026-11-17T02:46:00+08:00',stop_new_hkt='2026-11-17T02:43:00+08:00',branch_error_rule='death0 valid; error/cap/timeout censored, never0; root complete common candidate set required for complete-root summaries; retain all incomplete/no-discordance roots',reference='old unchanged verified DLL, collector ci-enabled0 greedy, full observed decision/action sequence and terminal facts must match new greedy-at-root branch',pilot_only=True,confirmation8_used=0,automatic_expansion=False)
write('manifest.json',M);(D/'manifest.sha256').write_text(sha(D/'manifest.json'));write('exclusion_audit.json',dict(excluded=sorted(excluded),scanned_files=scanned,intersection=sorted(set(r['seed'] for r in rows)&excluded)))
shutil.copytree(R/'sim/bin/Release/net9.0',D/'binary_before');(D/'source_before').mkdir()
for n in ['CardInterventionCollector.cs','StratSearch.cs']:shutil.copy2(R/'sim/Engine'/n,D/'source_before'/n)
(D/'PLAN.md').write_text('''# 离线同world全合法选牌分支小试\n\n预注册8独立world，外部独立K~Uniform1..12，未到K不替换，前6train_diagnostic/后2validation_diagnostic，全部只是诊断、不是训练/确认集。每world到真实公开root前全greedy，root只捕获公开token与合法动作；随后逐候选从seed+greedy prefix独立重放并实际执行一次动作，再greedy真实终局，不fork、不改RNG、不条件采样。当前未来只作离线结果标签，绝不回传给在线动作选择。\n\n每个world只是一组相关potential outcomes，D=Y(a)-Y(greedy)不是期望Q。所有兄弟同split，跨world才可拟合公开条件均值；保留全赢全输、不挑分歧，死亡0保留，错误/截断censor。模型特征严格public三文件schema，不含id/seed/未来/其他branch label。\n\n原DLL独立greedy run参考：逐决策公开hash/动作/终局与新greedy分支一致。probe与全部branch的pre-action观察SHA/候选/前缀一致；完整公开特征重复导出，候选latent一致。控制器本身没有运行中的游戏世界可被branch改动，所有分支是独立进程重放；不将此冒称fork父内存隔离测试。\n\n私有RNG审计只调用已有Run/PlayerRngSet.ToSerializable，独立private文件，不进公开schema；root前后draw counters/摘要用于说明CRN耦合，行动改变消耗后不保证相同未来。两次连续序列化应相同，旧DLLgreedy匹配检查审计无实际策略影响。\n\n全局最多2CPU模拟器父进程，每进程120秒，02:43停止新增、02:46 HKT硬截止，自动summary/DONE；无模型训练、无性能试验、无自动扩采。小试结束才判断是否值得预注册新<=64 worlds，不能因小试有分歧就宣称策略提升。\n''')
print(json.dumps(M,indent=2))
